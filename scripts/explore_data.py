import os
import sys
import random
import cv2
import numpy as np
from pathlib import Path

# Import configurations
sys.path.append(str(Path(__file__).resolve().parent))
import config

def get_class_distribution(labels_dir):
    """
    Scans YOLO label files and counts occurrences of each class.
    """
    class_counts = {i: 0 for i in range(len(config.CLASSES))}
    total_boxes = 0
    
    label_files = list(labels_dir.glob("*.txt"))
    for label_file in label_files:
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                try:
                    class_id = int(parts[0])
                    if class_id in class_counts:
                        class_counts[class_id] += 1
                        total_boxes += 1
                except ValueError:
                    continue
                    
    return class_counts, total_boxes

def print_distribution(split_name, counts, total):
    """
    Prints a formatted table of class distribution.
    """
    print(f"\n================ Class Distribution: {split_name} split ================")
    print(f"{'Class ID':<10}{'Class Name':<20}{'Count':<10}{'Percentage':<10}")
    print("-" * 55)
    
    if total == 0:
        print("No bounding boxes found.")
        return
        
    for class_id in sorted(counts.keys()):
        class_name = config.CLASSES[class_id]
        count = counts[class_id]
        pct = (count / total) * 100
        print(f"{class_id:<10}{class_name:<20}{count:<10}{pct:.2f}%")
    print(f"Total Bounding Boxes: {total}")
    print("=" * 55)

def save_annotated_samples(images_dir, labels_dir, output_dir, split_name, num_samples=3):
    """
    Draws bounding boxes on a few sample images and saves them to verify YOLO coordinate conversion.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    image_files = list(images_dir.glob("*.jpg"))
    if not image_files:
        print(f"No images found in {images_dir} to visualize.")
        return
        
    # Select sample images
    samples = random.sample(image_files, min(len(image_files), num_samples))
    
    # Pre-define colors for each class (10 distinct colors in BGR)
    colors = [
        (255, 0, 0),    # Blue (pedestrian)
        (255, 128, 0),  # Light Blue (people)
        (0, 255, 0),    # Green (bicycle)
        (0, 0, 255),    # Red (car)
        (0, 255, 255),  # Yellow (van)
        (255, 0, 255),  # Magenta (truck)
        (128, 0, 128),  # Purple (tricycle)
        (0, 128, 128),  # Teal (awning-tricycle)
        (128, 128, 0),  # Olive (bus)
        (128, 128, 128) # Gray (motor)
    ]
    
    for idx, img_path in enumerate(samples):
        # Read image
        img = cv2.imread(str(img_path))
        if img is None:
            continue
            
        h, w, c = img.shape
        
        # Load corresponding labels
        label_path = labels_dir / (img_path.stem + ".txt")
        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                        
                    class_id = int(parts[0])
                    x_c_n = float(parts[1])
                    y_c_n = float(parts[2])
                    w_n = float(parts[3])
                    h_n = float(parts[4])
                    
                    # De-normalize coordinates
                    x_c = x_c_n * w
                    y_c = y_c_n * h
                    bbox_w = w_n * w
                    bbox_h = h_n * h
                    
                    x1 = int(x_c - bbox_w / 2.0)
                    y1 = int(y_c - bbox_h / 2.0)
                    x2 = int(x1 + bbox_w)
                    y2 = int(y1 + bbox_h)
                    
                    # Bound to image boundaries
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w - 1, x2), min(h - 1, y2)
                    
                    # Draw box
                    color = colors[class_id % len(colors)]
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                    
                    # Draw label text
                    class_name = config.CLASSES[class_id]
                    label_text = f"{class_name}"
                    # Draw background rectangle for text readability
                    text_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
                    cv2.rectangle(img, (x1, y1 - 20), (x1 + text_size[0], y1), color, -1)
                    cv2.putText(img, label_text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    
        # Save output image
        out_name = f"{split_name}_sample_{idx + 1}_{img_path.name}"
        out_path = output_dir / out_name
        cv2.imwrite(str(out_path), img)
        print(f"Saved annotated sample: {out_path.as_posix()}")

def main():
    print("Starting data exploration...")
    
    # Train stats
    train_labels = config.YOLO_LABELS_DIR / "train"
    train_images = config.YOLO_IMAGES_DIR / "train"
    train_counts, train_total = get_class_distribution(train_labels)
    print_distribution("Train", train_counts, train_total)
    save_annotated_samples(train_images, train_labels, config.OUTPUT_DIR / "samples", "train")
    
    # Val stats
    val_labels = config.YOLO_LABELS_DIR / "val"
    val_images = config.YOLO_IMAGES_DIR / "val"
    val_counts, val_total = get_class_distribution(val_labels)
    print_distribution("Val", val_counts, val_total)
    save_annotated_samples(val_images, val_labels, config.OUTPUT_DIR / "samples", "val")
    
    print("\nData exploration and verification sample generation completed!")

if __name__ == "__main__":
    main()
