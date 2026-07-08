import os
from pathlib import Path

# Base Paths — auto-switches for Docker container
if os.environ.get("CONTAINER_ENV") == "true":
    BASE_DIR = Path("/app").resolve()
else:
    BASE_DIR = Path("D:/drdo project").resolve()

DATA_DIR         = BASE_DIR / "data"
DATASETS_DIR     = BASE_DIR / "datasets"
MODELS_DIR       = BASE_DIR / "models"
OUTPUT_DIR       = BASE_DIR / "output"
ZIP_PATH         = BASE_DIR / "archive.zip"

# Raw VisDrone Paths (after extraction)
RAW_VISDRONE_DIR = DATA_DIR / "visdrone"

# Converted YOLO Dataset Paths
YOLO_IMAGES_DIR  = DATASETS_DIR / "images"
YOLO_LABELS_DIR  = DATASETS_DIR / "labels"
YOLO_YAML_PATH   = DATASETS_DIR / "visdrone_yolo.yaml"

# VisDrone 10 target classes (VisDrone IDs 1–10 → YOLO 0–9)
CLASSES = [
    "pedestrian",       # 0
    "people",           # 1
    "bicycle",          # 2
    "car",              # 3
    "van",              # 4
    "truck",            # 5
    "tricycle",         # 6
    "awning-tricycle",  # 7
    "bus",              # 8
    "motor",            # 9
]

# ─── Training Hyperparameters ─────────────────────────────────────────────────
# Upgraded: yolov8s (small) instead of nano for better accuracy
MODEL_CHECKPOINT = "yolov8s.pt"

# Epochs: 50 — cosine LR scheduler, early-stop patience = 20
EPOCHS      = 50
PATIENCE    = 20        # stop early if no improvement for 20 consecutive epochs
BATCH_SIZE  = 8         # safe for RTX 3050 6 GB VRAM
IMAGE_SIZE  = 640       # inference resolution; reduce to 480 for ~40% faster preview at slight accuracy cost
DEVICE      = "0"       # GPU index; set to "cpu" for CPU training

# Augmentation parameters (passed to model.train)
AUGMENT_PARAMS = dict(
    mosaic      = 1.0,   # mosaic augmentation probability
    mixup       = 0.15,  # MixUp augmentation probability
    fliplr      = 0.5,   # horizontal flip probability
    degrees     = 5.0,   # rotation ± 5°
    scale       = 0.5,   # random scale ± 50%
    hsv_h       = 0.015, # HSV hue augmentation
    hsv_s       = 0.7,   # HSV saturation augmentation
    hsv_v       = 0.4,   # HSV value augmentation
    close_mosaic= 10,    # disable mosaic for last N epochs for stable convergence
    cos_lr      = True,  # cosine learning-rate schedule
)
