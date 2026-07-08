"""
app.py — FastAPI surveillance pipeline with threaded inference for maximum FPS
"""
import os
import sys
import uuid
import shutil
import asyncio
import threading
import queue
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

sys.path.append(str(Path(__file__).resolve().parent.parent))
import scripts.config as config
from scripts.track import run_tracking, parse_polygon

# ── App setup ────────────────────────────────────────────────────────────────
app = FastAPI(title="Aerial Surveillance Streaming API", version="4.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

RUNS_DIR = config.BASE_DIR / "app_runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)


# ── Stream State ─────────────────────────────────────────────────────────────
class StreamState:
    def __init__(self):
        self.active       = False
        self.source_path  = None
        self.zone         = None
        self.fps          = None
        self.events       = []
        self.current_fps  = 0.0
        self._stop_event  = threading.Event()
        # Frame queue: holds (jpeg_bytes,) — maxsize keeps it fresh (drops stale frames)
        self.frame_queue  = queue.Queue(maxsize=4)
        self._thread      = None

    def stop(self):
        self.active = False
        self._stop_event.set()
        # Drain the queue so the producer thread can exit
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break

    def reset(self):
        self.stop()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._stop_event.clear()
        self.events = []
        self.frame_queue = queue.Queue(maxsize=4)


stream_state = StreamState()


# ── Background Inference Thread ───────────────────────────────────────────────
def inference_worker(state: StreamState):
    """
    Runs in a background thread. Calls run_tracking which owns the model
    and feeds JPEG bytes into a bounded queue for the MJPEG streamer to consume.
    """
    model_path = config.MODELS_DIR / "best.pt"
    if not model_path.exists():
        model_path = config.MODELS_DIR / "best.onnx"

    zone_pts = parse_polygon(state.zone)
    
    import time as _t
    _t0, _fc = _t.perf_counter(), 0

    try:
        for frame_bytes, events in run_tracking(
            video_path        = state.source_path,
            output_video_path = None,
            model_path        = str(model_path),
            zone_points       = zone_pts,
            conf_threshold    = 0.15,
            log_path          = None,
            yield_frames      = True,
            fps_override      = state.fps,
            infer_every       = 2,   # Run AI every 2nd frame → ~2x FPS, full quality display
        ):
            if state._stop_event.is_set():
                break

            # Track pipeline FPS
            _fc += 1
            _elapsed = _t.perf_counter() - _t0
            if _elapsed >= 1.0:
                state.current_fps = round(_fc / _elapsed, 1)
                _t0, _fc = _t.perf_counter(), 0

            # Update events (thread-safe for simple assignment)
            state.events = events

            # Non-blocking put: drop frame if consumer is slow (keeps stream fresh)
            try:
                state.frame_queue.put_nowait(frame_bytes)
            except queue.Full:
                # Drop the oldest frame and push the new one
                try:
                    state.frame_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    state.frame_queue.put_nowait(frame_bytes)
                except queue.Full:
                    pass

    except Exception as e:
        print(f"[inference_worker] Error: {e}", flush=True)
    finally:
        state.active = False
        print("[inference_worker] Thread exited.", flush=True)


# ── MJPEG Streaming Generator ─────────────────────────────────────────────────
async def generate_mjpeg_stream(state: StreamState):
    """
    Async generator that reads frames from the queue and yields MJPEG parts.
    Runs in the async event loop — no blocking.
    """
    loop = asyncio.get_event_loop()

    while state.active or not state.frame_queue.empty():
        try:
            # Non-blocking get so we don't freeze the event loop
            frame_bytes = await loop.run_in_executor(
                None,
                lambda: state.frame_queue.get(timeout=1.0)
            )
            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n'
                + frame_bytes +
                b'\r\n'
            )
        except queue.Empty:
            if not state.active:
                break
            await asyncio.sleep(0.005)
        except Exception:
            break


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/start_stream", summary="Start a new video or RTSP stream")
async def start_stream(
    file     : Optional[UploadFile] = File(None),
    rtsp_url : Optional[str]        = Form(None),
    zone     : Optional[str]        = Form(None),
    fps      : Optional[float]      = Form(None),
):
    global stream_state

    # Stop and clean up any previous stream
    stream_state.reset()

    if not file and not rtsp_url:
        raise HTTPException(400, "Must provide either 'file' or 'rtsp_url'")

    if rtsp_url:
        stream_state.source_path = rtsp_url
    else:
        ext = Path(file.filename).suffix.lower()
        if ext not in {".mp4", ".avi", ".mov", ".mkv"}:
            raise HTTPException(400, "Unsupported format.")
        input_path = RUNS_DIR / f"upload_{uuid.uuid4()}{ext}"
        with open(input_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        stream_state.source_path = str(input_path)

    stream_state.zone   = zone
    stream_state.fps    = fps
    stream_state.active = True

    # Launch inference in a daemon background thread
    t = threading.Thread(target=inference_worker, args=(stream_state,), daemon=True)
    stream_state._thread = t
    t.start()

    return {"status": "Stream initialized", "source": stream_state.source_path}


@app.post("/stop_stream", summary="Stop the active stream")
async def stop_stream():
    global stream_state
    stream_state.stop()
    return {"status": "stopped"}


@app.get("/video_feed", summary="MJPEG Video Stream")
async def video_feed():
    global stream_state
    if not stream_state.active and stream_state.frame_queue.empty():
        raise HTTPException(400, "No active stream")

    return StreamingResponse(
        generate_mjpeg_stream(stream_state),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.get("/events", summary="Get current zone events")
async def get_events():
    return {"events": stream_state.events}


@app.get("/fps", summary="Get current pipeline FPS")
async def get_fps():
    return {"fps": stream_state.current_fps}


@app.get("/health", summary="Health check")
async def health():
    return {
        "status"        : "healthy",
        "stream_active" : stream_state.active,
        "gpu_available" : True,
        "model_loaded"  : (config.MODELS_DIR / "best.pt").exists(),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
