import os
import sys
import zipfile
import shutil
import argparse
from pathlib import Path
from PIL import Image

# Import configurations
sys.path.append(str(Path(__file__).resolve().parent))
import config

def extract_zip(zip_path, extract_to, mode="full", mini_limit=50):
    """
    Extracts files from zip_path to extract_to.
    If mode is 'mini', only extracts up to mini_limit images and their annotations for train and val.
    """
    print(f"Opening zip file: {zip_path}")
    if not zip_path.exists():
        print(f"Error: Zip file {zip_path} not found!")
        sys.exit(1)

    extract_to.mkdir(parents=True, exist_ok=True)
    
    with zipfile.ZipFile(zip_path, 'r') as z:
        namelist = z.namelist()
        total_files = len(namelist)
        print(f"Zip contains {total_files} files.")
        
        if mode == "full":
            print("Extracting all files (this may take 1-2 minutes)...")
            z.extractall(extract_to)
            print("Extraction complete.")
        else:
            print(f"Extracting in MINI mode (limit {mini_limit} images per split)...")
            # We want to extract only a subset of train and val images and their annotations
            train_images = []
            train_annos = []
            val_images = []
            val_annos = []
            other_files = []
            
            for name in namelist:
                # Find matching annotations and images
                if "VisDrone2019-DET-train" in name:
                    if name.endswith(".jpg") and "/images/" in name:
                        train_images.append(name)
                    elif name.endswith(".txt") and "/annotations/" in name:
                        train_annos.append(name)
                elif "VisDrone2019-DET-val" in name:
                    if name.endswith(".jpg") and "/images/" in name:
                        val_images.append(name)
                    elif name.endswith(".txt") and "/annotations/" in name:
                        val_annos.append(name)
                elif name.endswith(".yaml") or name.endswith(".txt"):
                    other_files.append(name)
            
            # Sort to keep selection consistent
            train_images.sort()
            val_images.sort()
            
            # Select subset
            selected_train_images = train_images[:mini_limit]
            selected_val_images = val_images[:mini_limit]
            
            # Find corresponding annotations
            extracted_count = 0
            
            # Helper to extract a file if not already extracted
            def extract_file(filepath):
                target = extract_to / filepath
                if not target.exists():
                    z.extract(filepath, extract_to)
            
            # Extract other metadata files
            for f in other_files:
                extract_file(f)
                
            print(f"Extracting {len(selected_train_images)} train images and annotations...")
            for img_path in selected_train_images:
                extract_file(img_path)
                # Corresponding annotation
                base_name = Path(img_path).stem
                anno_path = [a for a in train_annos if Path(a).stem == base_name]
                if anno_path:
                    extract_file(anno_path[0])
                extracted_count += 1
                
            print(f"Extracting {len(selected_val_images)} val images and annotations...")
            for img_path in selected_val_images:
                extract_file(img_path)
                # Corresponding annotation
                base_name = Path(img_path).stem
                anno_path = [a for a in val_annos if Path(a).stem == base_name]
                if anno_path:
                    extract_file(anno_path[0])
                extracted_count += 1
                
            print(f"Mini extraction completed. Extracted {extracted_count} image-annotation pairs.")

def find_dataset_subdirs(base_dir, split_name):
    """
    Finds the images and annotations directories for a given split (train/val).
    Handles potential nested folders from zip extraction.
    """
    split_dir = base_dir / split_name
    if not split_dir.exists():
        print(f"Warning: {split_dir} does not exist.")
        return None, None
        
    # Search for images and annotations recursively
    img_dirs = list(split_dir.glob("**/images"))
    anno_dirs = list(split_dir.glob("**/annotations"))
    
    if not img_dirs or not anno_dirs:
        # Check if the split directory itself is the target
        img_dir = split_dir / "images"
        anno_dir = split_dir / "annotations"
        if img_dir.exists() and anno_dir.exists():
            return img_dir, anno_dir
        print(f"Error: Could not find images/annotations under {split_dir}")
        return None, None
        
    # Prefer the most nested directory containing images/annotations
    # e.g., VisDrone2019-DET-train/VisDrone2019-DET-train/images
    img_dir = sorted(img_dirs, key=lambda p: len(p.parts))[-1]
    anno_dir = sorted(anno_dirs, key=lambda p: len(p.parts))[-1]
    
    return img_dir, anno_dir

def convert_annotations(src_img_dir, src_anno_dir, dest_img_dir, dest_anno_dir):
    """
    Converts VisDrone annotations to YOLO format and copies images.
    """
    dest_img_dir.mkdir(parents=True, exist_ok=True)
    dest_anno_dir.mkdir(parents=True, exist_ok=True)
    
    img_files = list(src_img_dir.glob("*.jpg"))
    print(f"Found {len(img_files)} images in {src_img_dir}")
    
    converted_count = 0
    
    for i, img_path in enumerate(img_files):
        img_name = img_path.name
        anno_path = src_anno_dir / (img_path.stem + ".txt")
        
        if not anno_path.exists():
            # Skip images without annotations
            continue
            
        # Copy image to destination
        shutil.copy(img_path, dest_img_dir / img_name)
        
        # Get image size
        try:
            with Image.open(img_path) as img:
                width, height = img.size
        except Exception as e:
            print(f"Error reading image {img_path}: {e}")
            continue
            
        yolo_lines = []
        with open(anno_path, 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) < 8:
                    continue
                
                try:
                    bbox_left = float(parts[0])
                    bbox_top = float(parts[1])
                    bbox_width = float(parts[2])
                    bbox_height = float(parts[3])
                    object_category = int(parts[5])
                    
                    # VisDrone classes map to config.CLASSES
                    # VisDrone IDs:
                    # 0: ignored, 1: pedestrian, 2: people, 3: bicycle, 4: car, 5: van, 
                    # 6: truck, 7: tricycle, 8: awning-tricycle, 9: bus, 10: motor, 11: others
                    # We only want classes 1 to 10.
                    if 1 <= object_category <= 10:
                        class_id = object_category - 1  # 0-indexed for YOLO
                        
                        # Convert to normalized xywh
                        x_center = bbox_left + bbox_width / 2.0
                        y_center = bbox_top + bbox_height / 2.0
                        
                        x_center_norm = x_center / width
                        y_center_norm = y_center / height
                        width_norm = bbox_width / width
                        height_norm = bbox_height / height
                        
                        # Clip values to [0.0, 1.0]
                        x_center_norm = max(0.0, min(1.0, x_center_norm))
                        y_center_norm = max(0.0, min(1.0, y_center_norm))
                        width_norm = max(0.0, min(1.0, width_norm))
                        height_norm = max(0.0, min(1.0, height_norm))
                        
                        yolo_lines.append(f"{class_id} {x_center_norm:.6f} {y_center_norm:.6f} {width_norm:.6f} {height_norm:.6f}\n")
                except Exception as e:
                    # Skip invalid lines
                    continue
                    
        # Write YOLO annotation file
        dest_anno_path = dest_anno_dir / (img_path.stem + ".txt")
        with open(dest_anno_path, 'w') as f:
            f.writelines(yolo_lines)
            
        converted_count += 1
        if (i + 1) % 500 == 0:
            print(f"Processed {i + 1}/{len(img_files)} images...")
            
    print(f"Successfully processed {converted_count} images.")

def write_yolo_yaml():
    """
    Writes the visdrone_yolo.yaml file required for training.
    """
    yaml_content = f"""# VisDrone2019-DET dataset converted to YOLO format
path: {config.DATASETS_DIR.as_posix()}
train: images/train
val: images/val

# Classes
nc: {len(config.CLASSES)}
names:
"""
    for idx, class_name in enumerate(config.CLASSES):
        yaml_content += f"  {idx}: {class_name}\n"
        
    config.YOLO_YAML_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(config.YOLO_YAML_PATH, 'w') as f:
        f.write(yaml_content)
    print(f"Wrote YOLO YAML config file to: {config.YOLO_YAML_PATH}")

def main():
    parser = argparse.ArgumentParser(description="Prepare VisDrone dataset")
    parser.add_argument("--mode", type=str, default="full", choices=["mini", "full"],
                        help="Extraction mode: 'mini' extracts a subset for testing, 'full' extracts all")
    parser.add_argument("--mini-limit", type=int, default=50,
                        help="Number of images to extract in mini mode per split")
    args = parser.parse_args()

    # Step 1: Extract Zip
    extract_zip(config.ZIP_PATH, config.RAW_VISDRONE_DIR, mode=args.mode, mini_limit=args.mini_limit)
    
    # Step 2: Convert Train Split
    print("\n--- Processing Train Split ---")
    src_train_img, src_train_anno = find_dataset_subdirs(config.RAW_VISDRONE_DIR, "VisDrone2019-DET-train")
    if src_train_img and src_train_anno:
        dest_train_img = config.YOLO_IMAGES_DIR / "train"
        dest_train_anno = config.YOLO_LABELS_DIR / "train"
        convert_annotations(src_train_img, src_train_anno, dest_train_img, dest_train_anno)
    
    # Step 3: Convert Val Split
    print("\n--- Processing Val Split ---")
    src_val_img, src_val_anno = find_dataset_subdirs(config.RAW_VISDRONE_DIR, "VisDrone2019-DET-val")
    if src_val_img and src_val_anno:
        dest_val_img = config.YOLO_IMAGES_DIR / "val"
        dest_val_anno = config.YOLO_LABELS_DIR / "val"
        convert_annotations(src_val_img, src_val_anno, dest_val_img, dest_val_anno)
        
    # Step 4: Write YOLO dataset configuration file
    print("\n--- Generating Dataset Config ---")
    write_yolo_yaml()
    
    print("\nDataset preparation completed successfully!")

if __name__ == "__main__":
    main()
