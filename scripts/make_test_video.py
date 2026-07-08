import os
import sys
import cv2
from pathlib import Path

# Import configurations
sys.path.append(str(Path(__file__).resolve().parent))
import config

def create_video_from_images(images_dir, output_video_path, fps=10):
    images_dir = Path(images_dir)
    output_video_path = Path(output_video_path)
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Sort files alphabetically to keep sequence frames consecutive
    img_files = sorted(list(images_dir.glob("*.jpg")))
    
    if not img_files:
        print(f"Error: No images found in {images_dir}")
        return
        
    print(f"Stitching {len(img_files)} images into a video at {fps} FPS...")
    
    # Read first image to get dimensions
    first_img = cv2.imread(str(img_files[0]))
    h, w, c = first_img.shape
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_video_path), fourcc, fps, (w, h))
    
    for i, img_path in enumerate(img_files):
        img = cv2.imread(str(img_path))
        if img is not None:
            # Resize if dimensions differ, but they should be the same
            if img.shape[0] != h or img.shape[1] != w:
                img = cv2.resize(img, (w, h))
            out.write(img)
            
    out.release()
    print(f"Successfully saved test video to: {output_video_path.as_posix()}")

if __name__ == "__main__":
    create_video_from_images(
        images_dir=config.YOLO_IMAGES_DIR / "val",
        output_video_path=config.DATA_DIR / "test_input.mp4",
        fps=5  # 5 FPS makes 100 images a 20-second video
    )
