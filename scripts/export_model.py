"""
export_model.py — Export YOLOv8 to ONNX format for faster inference.
"""
import sys
from pathlib import Path
from ultralytics import YOLO

sys.path.append(str(Path(__file__).resolve().parent))
import config

def main():
    model_path = config.MODELS_DIR / "best.pt"
    if not model_path.exists():
        print(f"Error: {model_path} not found.")
        sys.exit(1)

    print(f"Loading {model_path} ...")
    model = YOLO(str(model_path))

    print("Exporting model to ONNX format ...")
    # Export the model
    # dynamic=True allows variable image sizes, but usually static is faster
    # half=True exports in FP16 for even faster inference if supported
    path = model.export(format="onnx", imgsz=config.IMAGE_SIZE, half=True, dynamic=False)
    print(f"Export successful! Saved to: {path}")

if __name__ == "__main__":
    main()
