# Aerial Surveillance & Zone Monitoring System

Real-time object detection, tracking, and zone analytics for aerial/drone footage, built on YOLOv8 fine-tuned on VisDrone, with ByteTrack for multi-object tracking and a polygon-zone dwell-time analytics layer on top.

I built this to explore how far a fairly standard detection + tracking stack could be pushed toward something closer to a real surveillance/analytics tool — not just "detect objects in a video," but track individual objects over time, know when they enter/leave a monitored area, and serve that as a usable API and web UI.
<img width="1908" height="890" alt="Screenshot 2026-07-08 013303" src="https://github.com/user-attachments/assets/6fa76df2-08b0-4d0f-8575-fc42d1bea8c0" />
<img width="1193" height="715" alt="image" src="https://github.com/user-attachments/assets/7d1773e6-e1a9-441b-8fad-8ec365938bd8" />
<img width="1193" height="712" alt="image" src="https://github.com/user-attachments/assets/dca552ff-8922-4398-a22c-09113d34cdbe" />


---

## Results

Fine-tuned YOLOv8s on the full VisDrone dataset (6,471 images), 50 epochs, cosine LR schedule, Mosaic/MixUp augmentation:

| Metric | Value |
|---|---|
| mAP@0.5 | 0.378 |
| mAP@0.5:0.95 | 0.218 |
| Best class (car) | 0.781 mAP@0.5 |
| Weakest classes | pedestrian, bicycle (small, occluded objects — expected on aerial imagery) |

VisDrone is a genuinely difficult dataset — small objects, steep camera angles, dense scenes — so these numbers reflect a real, non-trivial detection task rather than an easy benchmark.

---

## Features

- **Detection** — YOLOv8s fine-tuned on VisDrone classes (car, van, truck, bus, motorcycle, pedestrian, bicycle, etc.), exported to ONNX for faster inference
- **Tracking** — ByteTrack maintains persistent IDs across frames, with a spatial-temporal re-association heuristic layered on top to reduce ID fragmentation during brief occlusion
- **Zone monitoring** — define any polygon zone (normalized 0–1 coordinates); the system logs entry/exit events and computes dwell time per tracked object
- **Two serving modes** — a local OpenCV preview window for fast iteration, and a FastAPI backend with MJPEG streaming + REST endpoints for browser/API use
- **RTSP support** — works on live camera/drone feeds as well as recorded MP4s

---

## Project Structure

```
aerial-surveillance/
├── app/
│   └── app.py                  # FastAPI backend (MJPEG streaming, REST endpoints)
├── frontend/
│   ├── index.html
│   └── app.js
├── scripts/
│   ├── config.py               # Model paths, thresholds, device config
│   ├── track.py                # Detection + tracking + zone analytics pipeline
│   ├── custom_tracker.yaml     # Tuned ByteTrack config (track_buffer=15)
│   └── train.py                # YOLOv8 training script
├── models/                     # best.pt / best.onnx (git-ignored)
├── data/                       # Input videos (git-ignored)
├── output/                     # Annotated outputs, metrics (git-ignored)
└── requirements.txt
```

---

## Setup

```bash
git clone https://github.com/bhushanz16/aerial-surveillance.git
cd aerial-surveillance
pip install -r requirements.txt
```

GPU is used automatically if a CUDA-compatible setup is detected; the pipeline also runs on CPU (slower, especially for training).

Place a trained model at `models/best.pt`, or fine-tune your own with `python scripts/train.py` (dataset path/epochs/image size configured in `scripts/config.py`).

---

## Usage

**Local preview (fastest, for iterating):**
```bash
python scripts/track.py --input YOUR_VIDEO.mp4 --preview --no-save \
  --zone "[[0.2,0.2],[0.8,0.2],[0.8,0.8],[0.2,0.8]]" --fps 30
```

**Save annotated output:**
```bash
python scripts/track.py --input YOUR_VIDEO.mp4 \
  --output output/pipeline/annotated_output.mp4 --fps 30
```

**Web UI:**
```bash
python -m uvicorn app.app:app --host 127.0.0.1 --port 8000
```
Then open `frontend/index.html`, upload a video (or point it at an RTSP URL), set a zone, and start the stream.

### CLI reference

| Argument | Default | Description |
|---|---|---|
| `--input` | *(required)* | Video path or RTSP URL |
| `--output` | `output/pipeline/annotated_output.mp4` | Output MP4 path |
| `--model` | `models/best.pt` | Model weights |
| `--zone` | Full frame | Polygon as JSON `[[x,y],...]`, normalized 0–1 |
| `--conf` | `0.2` | Detection confidence threshold |
| `--fps` | Auto-detect | Override FPS for timestamp math |
| `--preview` | `False` | Open local OpenCV window |
| `--no-save` | `False` | Skip writing output MP4 |
| `--infer-every` | `2` | Run inference every N frames in preview mode (higher = faster, less precise) |
| `--debug` | `False` | Print verbose zone entry/exit/re-association logs |

For saved/offline output, inference always runs on every frame regardless of `--infer-every`, since dwell-time accuracy depends on not skipping frames.

---

## Zone analytics output

```json
[
  {
    "track_id": 4,
    "class_name": "car",
    "entry_timestamp": 2.40,
    "exit_timestamp": 5.60,
    "dwell_seconds": 3.20,
    "confidence": 0.87
  }
]
```

Dwell time is computed as `(exit_frame - entry_frame) / actual_video_fps`, using the video's real FPS rather than an assumed value — an earlier version of this pipeline computed it incorrectly and produced dwell times in the tens of milliseconds, which didn't hold up once checked against the raw frame numbers.

---

## Architecture

```
Video Frame
    │
    ▼
YOLOv8 Inference (ONNX, imgsz=640)
    │
    ▼
ByteTrack Association (custom_tracker.yaml, track_buffer=15)
    │
    ├─► Spatial-temporal re-association (gap ≤ 1.5s, distance ≤ 150px)
    │
    ▼
Zone Point-in-Polygon Test (cv2.pointPolygonTest)
    │
    ├─► Entry event → frame number, timestamp
    ├─► Exit event  → dwell = (exit_frame - entry_frame) / fps
    │
    ▼
Preview window / Saved MP4 / Web API (MJPEG + REST)
```

---

## Design choices & known limitations

**Why ByteTrack over a heavier tracker (e.g. DeepSORT with a Re-ID embedding model):** ByteTrack is fast enough to run alongside detection in real time and doesn't need a separate appearance-embedding model, which matters for the live-preview and RTSP use cases. The tradeoff is that it relies more on motion/IoU continuity than appearance, so it's more prone to ID switches under occlusion.

**Track fragmentation is a real, known limitation, not fully solved here.** Under occlusion or fast motion, ByteTrack can lose a track and assign a new ID to the same physical object — I confirmed this happens on the sample footage (e.g. the same car generating two separate zone-entry events a few frames apart). The spatial-temporal re-association heuristic (matching a new track to a recently-lost one within a short time gap and small pixel distance) reduces this but doesn't eliminate it — it's a heuristic with tuned thresholds, not a guarantee, and can occasionally merge two genuinely different objects if they happen to be close in space and time.

**Why `track_buffer=15` and the specific re-association thresholds:** these were tuned empirically against the sample footage rather than derived analytically — they work reasonably well for typical highway-speed vehicle footage at 30fps, but would need re-tuning for very different camera heights, frame rates, or object speeds.

---

## Tech stack

| Component | Technology |
|---|---|
| Detection | YOLOv8s (Ultralytics), ONNX export |
| Tracking | ByteTrack + custom re-association heuristic |
| Video I/O | OpenCV |
| Web API | FastAPI + Uvicorn |
| Frontend | HTML / CSS / Vanilla JS |

## License

MIT — feel free to use and build on this.
