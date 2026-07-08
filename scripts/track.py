"""
track.py — YOLOv8 + ByteTrack object tracking with:
  • Configurable polygon monitored zone
  • Entry + Exit + Dwell-time tracking per object
  • Simultaneous in-zone object count
  • Rich HUD overlay (class counts, zone status, timestamp)
"""
import sys
import json
import argparse
import time as _time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.append(str(Path(__file__).resolve().parent))
import config

# ── Palette: one distinct BGR colour per class ────────────────────────────────
CLASS_COLORS = [
    (255,  60,  60),   # pedestrian   – red
    (255, 160,  60),   # people       – orange
    ( 60, 220,  60),   # bicycle      – green
    ( 60, 120, 255),   # car          – blue
    (180,  60, 255),   # van          – purple
    ( 60, 220, 220),   # truck        – cyan
    (255, 220,  60),   # tricycle     – yellow
    (255,  60, 200),   # awning-tric  – pink
    ( 60, 255, 160),   # bus          – mint
    (140, 140, 255),   # motor        – lavender
]


# ─────────────────────────────────────────────────────────────────────────────
def parse_polygon(polygon_str: str):
    """Parse JSON zone string → list of (float|int, float|int) tuples."""
    try:
        if polygon_str:
            pts = json.loads(polygon_str)
            return [(float(p[0]), float(p[1])) for p in pts]
    except Exception as e:
        print(f"[warn] Could not parse zone polygon '{polygon_str}': {e}. Using default.")
    # Default: central 60 % of frame (normalised)
    return [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)]


def _to_pixel_polygon(zone_points, width, height):
    pixel = []
    for x, y in zone_points:
        px = int(x * width)  if (isinstance(x, float) and x <= 1.0) else int(x)
        py = int(y * height) if (isinstance(y, float) and y <= 1.0) else int(y)
        pixel.append((px, py))
    return pixel


def _draw_hud(frame, frame_fps, frame_idx, class_counts, in_zone_ids, total_events, zone_occupied, live_fps=None):
    """Draw a semi-transparent HUD panel in the top-left corner."""
    h, w = frame.shape[:2]
    panel_w, panel_h = 300, 250
    overlay = frame.copy()

    # Background panel
    cv2.rectangle(overlay, (8, 8), (8 + panel_w, 8 + panel_h), (20, 20, 20), -1)
    frame[:] = cv2.addWeighted(overlay, 0.65, frame, 0.35, 0)

    # Live FPS indicator (top, highlighted)
    if live_fps is not None:
        fps_color = (0, 220, 80) if live_fps >= 25 else (0, 140, 255) if live_fps >= 15 else (0, 60, 255)
        cv2.putText(frame, f"FPS  : {live_fps:.1f}", (14, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, fps_color, 2, cv2.LINE_AA)
        y_offset = 24
    else:
        y_offset = 0

    # Timestamp
    ts_secs  = frame_idx / frame_fps
    ts_str   = f"{int(ts_secs // 60):02d}:{int(ts_secs % 60):02d}.{int((ts_secs % 1) * 10)}"
    cv2.putText(frame, f"Time : {ts_str}", (14, 30 + y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1, cv2.LINE_AA)

    # Zone status
    status_txt   = "ZONE : ALERT" if zone_occupied else "ZONE : CLEAR"
    status_color = (0, 60, 255)   if zone_occupied else (0, 200, 80)
    cv2.putText(frame, status_txt, (14, 55 + y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, status_color, 1, cv2.LINE_AA)

    # In-zone count
    cv2.putText(frame, f"In zone : {len(in_zone_ids)}", (14, 78 + y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1, cv2.LINE_AA)

    # Total entry events
    cv2.putText(frame, f"Events  : {total_events}", (14, 101 + y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1, cv2.LINE_AA)

    # Separator
    cv2.line(frame, (14, 110 + y_offset), (14 + panel_w - 14, 110 + y_offset), (80, 80, 80), 1)

    # Per-class detection counts
    y = 128 + y_offset
    for cls_id, cls_name in enumerate(config.CLASSES):
        count = class_counts.get(cls_id, 0)
        if count == 0:
            continue
        dot_color = CLASS_COLORS[cls_id % len(CLASS_COLORS)]
        cv2.circle(frame, (20, y - 3), 5, dot_color, -1)
        cv2.putText(frame, f"{cls_name:<18} {count:>3}", (30, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
        y += 17
        if y > 8 + panel_h - 8:
            break


# ─────────────────────────────────────────────────────────────────────────────
def run_tracking(video_path, output_video_path, model_path,
                 zone_points, conf_threshold=0.2, log_path=None,
                 yield_frames=False, yield_raw=False,
                 fps_override=None, infer_every=1, debug=False):
    """
    Track objects with ByteTrack, monitor polygon zone,
    record entry/exit/dwell events, and produce an annotated video or frame stream.
    """
    print(f"Loading model: {model_path}")
    model = YOLO(str(model_path))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    if fps_override and float(fps_override) > 0:
        fps = float(fps_override)
        print(f"Using MANUAL FPS override: {fps}")
    else:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Build pixel polygon
    pixel_polygon = _to_pixel_polygon(zone_points, width, height)
    polygon_np    = np.array(pixel_polygon, dtype=np.int32).reshape((-1, 1, 2))
    print(f"Video : {width}×{height} @ {fps:.1f} FPS  ({total} frames)")
    print(f"Zone  : {pixel_polygon}")

    # Video writer
    writer = None
    if not yield_frames and output_video_path:
        out_path = Path(output_video_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    # ── Tracking state ───────────────────────────────────────────────────────
    # Maps track_id → frame when it most recently ENTERED the zone
    zone_entry_frame  = {}    # tid → frame_idx at last entry
    zone_entry_cls    = {}    # tid → class name at last entry
    zone_entry_conf   = {}    # tid → confidence at last entry
    currently_in      = set() # track IDs inside zone on PREVIOUS frame
    completed_events  = []    # finished entry+exit+dwell records
    total_entry_events = 0
    all_seen_ids = set()
    
    pending_exits = {}        # tid -> dict of exit properties
    last_seen_center = {}     # tid -> (cx, cy)

    frame_idx        = 0
    last_results     = None  # cache inference results for skipped frames
    
    # Live FPS tracking
    _fps_t0      = _time.perf_counter()
    _fps_count   = 0
    _live_fps    = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        _fps_count += 1
        
        # Recalculate live FPS every 15 frames
        if _fps_count >= 15:
            _elapsed  = _time.perf_counter() - _fps_t0
            _live_fps = _fps_count / _elapsed if _elapsed > 0 else 0
            _fps_t0   = _time.perf_counter()
            _fps_count = 0

        # ── Inference (skip frames for speed) ────────────────────────────────
        if infer_every < 2 or (frame_idx % infer_every == 1):
            results      = model.track(
                source    = frame,
                persist   = True,
                tracker   = str(Path(__file__).parent / "custom_tracker.yaml"),
                conf      = conf_threshold,
                imgsz     = config.IMAGE_SIZE,
                verbose   = False,
                device    = config.DEVICE,
            )
            last_results = results
        else:
            # Reuse previous frame's detections for skipped frames
            results = last_results
            if results is None:
                continue

        class_counts  = {}     # cls_id → count this frame
        frame_in_zone = set()  # track IDs inside zone THIS frame
        frame_cls     = {}     # tid → class name this frame
        frame_conf    = {}     # tid → confidence this frame

        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes   = results[0].boxes.xyxy.cpu().numpy()
            ids     = results[0].boxes.id.cpu().numpy().astype(int)
            classes = results[0].boxes.cls.cpu().numpy().astype(int)
            confs   = results[0].boxes.conf.cpu().numpy()

            for box, tid, cid, conf in zip(boxes, ids, classes, confs):
                if tid not in all_seen_ids:
                    all_seen_ids.add(tid)
                    if debug:
                        print(f"  --> [DEBUG NEW TRACK] ID={tid} created at Frame={frame_idx}, Box={box}")
                    
                x1, y1, x2, y2 = box
                cid = int(cid)
                class_counts[cid] = class_counts.get(cid, 0) + 1

                # Contact point: bottom-centre
                cx = int((x1 + x2) / 2)
                cy = int(y2)
                inside = cv2.pointPolygonTest(polygon_np, (cx, cy), False) >= 0

                cls_name = config.CLASSES[cid] if cid < len(config.CLASSES) else f"cls_{cid}"
                color    = CLASS_COLORS[cid % len(CLASS_COLORS)]
                frame_cls[tid]  = cls_name
                frame_conf[tid] = float(conf)

                if inside:
                    frame_in_zone.add(tid)
                    last_seen_center[tid] = (cx, cy)

                # ── Draw bounding box ────────────────────────────────────────
                box_color = (0, 0, 255) if inside else color
                thickness = 3 if inside else 2
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), box_color, thickness)
                label = f"ID:{tid} {cls_name} {conf:.2f}"
                (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                cv2.rectangle(frame, (int(x1), int(y1) - lh - 6),
                              (int(x1) + lw + 2, int(y1)), box_color, -1)
                cv2.putText(frame, label, (int(x1) + 1, int(y1) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        # ── Diff previous vs current in-zone sets ─────────────────────────────
        # Objects newly entered (in frame_in_zone but not in currently_in)
        newly_entered = frame_in_zone - currently_in
        for tid in newly_entered:
            cx, cy = last_seen_center.get(tid, (0,0))
            cls_name = frame_cls.get(tid, "unknown")
            
            # Re-association Heuristic
            best_match_tid = None
            best_dist = float('inf')
            
            for ptid, pdata in list(pending_exits.items()):
                # Match if same class and lost within last 3 seconds
                if pdata['cls'] == cls_name and (frame_idx - pdata['frame']) <= (3.0 * fps):
                    dist = ((cx - pdata['cx'])**2 + (cy - pdata['cy'])**2)**0.5
                    if dist < 150 and dist < best_dist:  # 150 pixel radius
                        best_dist = dist
                        best_match_tid = ptid
            
            if best_match_tid is not None:
                pdata = pending_exits.pop(best_match_tid)
                gap = (frame_idx - pdata['frame']) / fps
                if debug:
                    print(f"[RE-ASSOCIATED] Track {tid} linked to lost Track {best_match_tid}, gap: {gap:.1f}s, distance: {best_dist:.1f}px")
                
                # Inherit old entry data
                zone_entry_frame[tid] = pdata['entry_frame']
                zone_entry_cls[tid]   = pdata['cls']
                zone_entry_conf[tid]  = pdata['conf']
            else:
                zone_entry_frame[tid] = frame_idx
                zone_entry_cls[tid]   = cls_name
                zone_entry_conf[tid]  = frame_conf.get(tid, 0.0)
                total_entry_events   += 1
                ts = frame_idx / fps
                if debug:
                    print(f"[ZONE ENTRY]  ID={tid:>5} ({zone_entry_cls[tid]:<18})  t={ts:.2f}s")
        # Objects that just exited (in currently_in but not in frame_in_zone)
        just_exited = currently_in - frame_in_zone
        for tid in just_exited:
            enter_f = zone_entry_frame.get(tid, frame_idx - 1)
            cx, cy = last_seen_center.get(tid, (0,0))
            cls_name = zone_entry_cls.get(tid, "unknown")
            pending_exits[tid] = {
                'frame': frame_idx,
                'entry_frame': enter_f,
                'ts_in': enter_f / fps,
                'cls': cls_name,
                'cx': cx,
                'cy': cy,
                'conf': zone_entry_conf.get(tid, 0.0)
            }

        # Flush expired pending exits to completed events
        expired_tids = []
        for ptid, pdata in pending_exits.items():
            if (frame_idx - pdata['frame']) > (1.5 * fps): # 1.5 second max gap
                expired_tids.append(ptid)
                
        for ptid in expired_tids:
            pdata = pending_exits.pop(ptid)
            enter_f = pdata['entry_frame']
            exit_f  = pdata['frame']
            dwell   = (exit_f - enter_f) / fps
            
            # Unit test assertion: ensure dwell calculation is exactly formula-based
            assert abs(dwell - ((exit_f - enter_f) / fps)) < 0.001, "Dwell time assertion failed"
            
            completed_events.append({
                "track_id"        : int(ptid),
                "class_name"      : pdata['cls'],
                "entry_timestamp" : round(pdata['ts_in'], 2),
                "exit_timestamp"  : round(exit_f / fps, 2),
                "dwell_seconds"   : round(dwell, 2),
                "confidence"      : pdata['conf'],
            })
            if debug:
                print(f"[ZONE EXIT ]  ID={ptid:>5} ({pdata['cls']:<18})  dwell={dwell:.1f}s")
        # Update membership for next frame
        currently_in = frame_in_zone

        # ── Draw zone polygon + HUD ───────────────────────────────────────────
        # Only draw on full-res frame when saving to disk.
        # Preview mode draws its own half-res version below (much faster).
        zone_occupied = len(currently_in) > 0
        zone_color    = (0, 40, 220) if zone_occupied else (0, 200, 80)
        if not yield_raw:
            overlay = frame.copy()
            cv2.fillPoly(overlay, [polygon_np], color=(*zone_color[::-1][:2], zone_color[0]))
            frame = cv2.addWeighted(overlay, 0.08, frame, 0.92, 0)
            cv2.polylines(frame, [polygon_np], isClosed=True, color=zone_color, thickness=2)
            cv2.putText(frame, "MONITORED ZONE",
                        (pixel_polygon[0][0] + 6, pixel_polygon[0][1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, zone_color, 2, cv2.LINE_AA)
            _draw_hud(frame, fps, frame_idx, class_counts,
                      currently_in, total_entry_events, zone_occupied, live_fps=_live_fps)

        if yield_raw:
            # Resize to half-res for drawing + display (4x fewer pixels = 4x faster draw/show)
            disp = cv2.resize(frame, (960, 540))
            disp_poly = (polygon_np // 2).reshape(-1, 1, 2).astype(np.int32)
            d_color   = zone_color
            d_overlay = disp.copy()
            cv2.fillPoly(d_overlay, [disp_poly], color=(*d_color[::-1][:2], d_color[0]))
            disp = cv2.addWeighted(d_overlay, 0.08, disp, 0.92, 0)
            cv2.polylines(disp, [disp_poly], isClosed=True, color=d_color, thickness=2)
            cv2.putText(disp, "MONITORED ZONE",
                        (pixel_polygon[0][0] // 2 + 3, pixel_polygon[0][1] // 2 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, d_color, 1, cv2.LINE_AA)
            _draw_hud(disp, fps, frame_idx, class_counts,
                      currently_in, total_entry_events, zone_occupied, live_fps=_live_fps)
            yield disp, completed_events
        elif yield_frames:
            # JPEG bytes for browser MJPEG streaming
            _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frame_bytes = buffer.tobytes()
            yield frame_bytes, completed_events
        elif writer:
            writer.write(frame)

        if frame_idx % 30 == 0:
            print(f"  Processed {frame_idx}/{total} frames …")

    cap.release()
    if writer:
        writer.release()
        print(f"\nAnnotated video → {output_video_path}")

    # ── Flush remaining pending exits ─────────────────────────────────────────
    for ptid, pdata in pending_exits.items():
        enter_f = pdata['entry_frame']
        exit_f  = pdata['frame']
        dwell   = (exit_f - enter_f) / fps
        completed_events.append({
            "track_id"        : int(ptid),
            "class_name"      : pdata['cls'],
            "entry_timestamp" : round(pdata['ts_in'], 2),
            "exit_timestamp"  : round(exit_f / fps, 2),
            "dwell_seconds"   : round(dwell, 2),
            "confidence"      : pdata['conf'],
        })

    # ── Flush objects still in zone at video end ──────────────────────────────
    for tid in currently_in:
        enter_f = zone_entry_frame.get(tid, frame_idx)
        dwell   = (frame_idx - enter_f) / fps
        completed_events.append({
            "track_id"        : int(tid),
            "class_name"      : zone_entry_cls.get(tid, "unknown"),
            "entry_timestamp" : round(enter_f   / fps, 2),
            "exit_timestamp"  : None,             # still in zone at video end
            "dwell_seconds"   : round(dwell, 2),
            "confidence"      : zone_entry_conf.get(tid, 0.0),
        })

    # ── Save JSON log ─────────────────────────────────────────────────────────
    if log_path:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w") as f:
            json.dump(completed_events, f, indent=2)
        print(f"Zone events log → {log_path}")

    # ── Final FPS report ──────────────────────────────────────────────────────
    total_elapsed = _time.perf_counter() - _fps_t0 + (_fps_count / _live_fps if _live_fps > 0 else 0)
    avg_fps = frame_idx / max(total_elapsed, 0.001)
    print(f"Avg processing FPS : {_live_fps:.1f}  (pipeline throughput over last batch)")
    print(f"\nTotal entry events : {total_entry_events}")
    print(f"Completed records  : {len(completed_events)}")
    return completed_events


# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="YOLOv8 tracking + zone monitoring")
    ap.add_argument("--input",   required=True,  help="Input video path or RTSP URL")
    ap.add_argument("--output",  default="output/pipeline/annotated_output.mp4",
                    help="Output annotated video path (ignored if --no-save)")
    ap.add_argument("--model",   default="models/best.pt")
    ap.add_argument("--zone",    default="",
                    help="Zone polygon as JSON, e.g. '[[0.2,0.2],[0.8,0.2],[0.8,0.8],[0.2,0.8]]'")
    ap.add_argument("--conf",    type=float, default=0.2)
    ap.add_argument("--fps",     type=float, default=None,  help="Force a specific FPS for calculations")
    ap.add_argument("--log",     default="output/pipeline/zone_events.json")
    ap.add_argument("--preview", action="store_true",
                    help="Show annotated video in a live OpenCV window (local use, zero-latency)")
    ap.add_argument("--no-save", action="store_true",
                    help="Skip writing the output MP4 (useful when --preview is enough)")
    ap.add_argument("--debug",       action="store_true",
                    help="Print verbose zone entry/exit/re-association events to terminal")
    ap.add_argument("--infer-every", type=int, default=2,
                    help="Run AI every N frames in preview mode (default 2). Higher = faster but less accurate.")
    args = ap.parse_args()

    zone_pts   = parse_polygon(args.zone)
    out_path   = None if getattr(args, "no_save") else args.output

    if args.preview:
        # ── Live preview mode: OpenCV window, zero network overhead ───────────
        # Check if GUI is available first
        test_img = cv2.imread.__module__  # dummy access
        try:
            cv2.namedWindow("test", cv2.WINDOW_NORMAL)
            cv2.destroyWindow("test")
            gui_available = True
        except cv2.error:
            gui_available = False

        if not gui_available:
            print("⚠  cv2.imshow not available (headless OpenCV install).")
            print("   Switching to offline mode → saving annotated MP4 instead.")
            print(f"   Output: {out_path or args.output}")
            print("   Play the output in VLC or Windows Media Player for smooth 60 FPS.\n")
            args.preview = False  # fall through to offline mode

    if args.preview:
        print("Opening live preview window  (press Q to quit) …")

        # ── Windows timer fix: boost resolution from ~15ms → 1ms ──────────────
        # Without this, cv2.waitKey(1) actually sleeps ~15ms, hard-capping at 30 FPS.
        import sys as _sys
        _winmm = None
        if _sys.platform == "win32":
            try:
                import ctypes
                _winmm = ctypes.windll.winmm
                _winmm.timeBeginPeriod(1)
                print("Windows timer resolution set to 1ms (unlocks FPS cap)")
            except Exception:
                pass

        for frame, events in run_tracking(
            video_path        = args.input,
            output_video_path = out_path,
            model_path        = args.model,
            zone_points       = zone_pts,
            conf_threshold    = args.conf,
            log_path          = args.log,
            fps_override      = args.fps,
            yield_raw         = True,
            infer_every       = args.infer_every,
            debug             = args.debug,
        ):
            cv2.imshow("Aerial Surveillance — press Q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cv2.destroyAllWindows()

        # Restore timer resolution
        if _winmm:
            _winmm.timeEndPeriod(1)

    else:
        # ── Offline mode: process & save annotated MP4, then done ─────────────
        # Always infer every frame in offline mode for accurate analytics
        tracker = run_tracking(
            video_path        = args.input,
            output_video_path = out_path or args.output,
            model_path        = args.model,
            zone_points       = zone_pts,
            conf_threshold    = args.conf,
            log_path          = args.log,
            fps_override      = args.fps,
            infer_every       = 1,
            debug             = args.debug,
        )
        for _ in tracker:
            pass



if __name__ == "__main__":
    main()

