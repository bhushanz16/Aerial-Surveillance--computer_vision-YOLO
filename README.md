# 🛰️ Aerial Surveillance & Zone Monitoring System

> Real-time object detection, tracking, and zone analytics for aerial/drone footage — powered by **YOLOv8 + ByteTrack** with GPU acceleration.

---

## 📸 Features

- **Multi-class detection** — pedestrians, cars, vans, trucks, motorcycles, buses, bicycles and more
- **Persistent object tracking** — ByteTrack algorithm maintains IDs across frames with a spatial re-association heuristic to handle occlusion and ID fragmentation
- **Polygon zone monitoring** — define any quadrilateral zone; track entry events, exit events, and dwell time per object
- **Live preview window** — OpenCV local display at 40–60 FPS with GPU acceleration
- **Web UI streaming** — browser-based MJPEG stream with threaded inference queue
- **Offline processing** — annotate and save full-resolution output MP4
- **Live FPS indicator** — color-coded HUD overlay (green ≥25, amber ≥15, red <15)
- **REST API** — FastAPI backend for integration with external systems

---

## 🗂️ Project Structure

```
aerial-surveillance/
├── app/
│   └── app.py                  # FastAPI backend (threaded MJPEG streaming)
├── frontend/
│   ├── index.html              # Web UI
│   └── app.js                  # Frontend JS logic
├── scripts/
│   ├── config.py               # Central config (model paths, thresholds, device)
│   ├── track.py                # Core tracking pipeline
│   ├── custom_tracker.yaml     # Tuned ByteTrack config (track_buffer=15)
│   └── train.py                # YOLOv8 training script
├── models/                     # Place your best.pt here (git-ignored)
├── data/                       # Input videos (git-ignored)
├── output/                     # Annotated outputs (git-ignored)
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/aerial-surveillance.git
cd aerial-surveillance
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

> **GPU support:** Ensure you have CUDA-compatible drivers installed. PyTorch with CUDA is used automatically if a GPU is detected.

### 3. Add your model
Place your trained YOLOv8 model at:
```
models/best.pt
```

> If you don't have a trained model, download a pretrained YOLOv8 checkpoint from [Ultralytics](https://docs.ultralytics.com/models/) and fine-tune on your drone dataset.

---

## 🚀 Usage

### Option 1 — Live Preview Window (fastest, local)

Opens a native OpenCV window with real-time annotations at **40–60 FPS**:

```bash
python scripts/track.py --input YOUR_VIDEO.mp4 --preview --no-save
```

**With a custom zone** (normalized 0–1 coordinates, clockwise):
```bash
python scripts/track.py \
  --input YOUR_VIDEO.mp4 \
  --preview --no-save \
  --zone "[[0.2,0.2],[0.8,0.2],[0.8,0.8],[0.2,0.8]]" \
  --fps 30
```

### Option 2 — Save Annotated MP4

Processes at full GPU speed, saves result. Open in VLC for smooth 60 FPS playback:

```bash
python scripts/track.py \
  --input YOUR_VIDEO.mp4 \
  --output output/pipeline/annotated_output.mp4 \
  --fps 30
```

### Option 3 — Web UI (browser streaming)

**Start the API server:**
```bash
python -m uvicorn app.app:app --host 127.0.0.1 --port 8000
```

**Open in browser:**
```
frontend/index.html
```

Upload a video → draw zone → click **Start Surveillance Stream**.

---

## 🎛️ CLI Reference

| Argument | Default | Description |
|---|---|---|
| `--input` | *(required)* | Input video path or RTSP URL |
| `--output` | `output/pipeline/annotated_output.mp4` | Output MP4 path |
| `--model` | `models/best.pt` | YOLOv8 model weights |
| `--zone` | Full frame | Zone polygon as JSON `[[x,y],...]` (normalized 0–1) |
| `--conf` | `0.2` | Detection confidence threshold |
| `--fps` | Auto-detect | Override FPS for timestamp calculations |
| `--preview` | `False` | Open live OpenCV window |
| `--no-save` | `False` | Skip writing output MP4 |
| `--infer-every` | `2` | Run AI every N frames (preview mode). Higher = faster FPS, lower accuracy |
| `--debug` | `False` | Print verbose zone entry/exit/re-association events |

### FPS vs Accuracy trade-off

| `--infer-every` | Approx FPS | Use case |
|---|---|---|
| `1` | ~14 FPS | Maximum accuracy, offline analysis |
| `2` | ~40 FPS | Balanced (default) |
| `3` | ~52 FPS | Real-time surveillance |
| `4` | ~60+ FPS | High-speed feeds |

> **Tip:** For offline saved MP4, `infer-every` is always `1` (every frame) to ensure accurate dwell-time analytics regardless of preview settings.

---

## 📊 Analytics Output

Zone events are saved to `output/pipeline/zone_events.json`:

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

---

## 🧠 Architecture

```
Video Frame
    │
    ▼
YOLOv8 GPU Inference (imgsz=640)
    │
    ▼
ByteTrack CPU Association (custom_tracker.yaml, track_buffer=15)
    │
    ├─► Re-association Heuristic (spatial-temporal, gap ≤ 1.5s, distance ≤ 150px)
    │
    ▼
Zone Point-in-Polygon Test (cv2.pointPolygonTest)
    │
    ├─► Entry Event → record frame number, timestamp
    ├─► Exit Event  → compute dwell = (exit_frame - entry_frame) / fps
    │
    ▼
┌─────────────────────────────────┐
│  Preview     │  Save MP4  │ Web │
│  (960×540)   │  (1080p)   │ API │
└─────────────────────────────────┘
```

---

## 🏋️ Training Your Own Model

```bash
python scripts/train.py
```

Configure dataset path, epochs, and image size in `scripts/config.py`.

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Detection | YOLOv8 (Ultralytics) |
| Tracking | ByteTrack |
| GPU Inference | PyTorch + CUDA |
| Video I/O | OpenCV |
| Web API | FastAPI + Uvicorn |
| Frontend | HTML / CSS / Vanilla JS |

---

## 📄 License

MIT License — feel free to use and build on this project.
