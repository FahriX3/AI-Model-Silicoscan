"""
prepare_setB_yolo.py - Full Pipeline Set B Dataset to YOLO11 Ready
==================================================================
Pipeline:
  1. AI Masking semua images pakai UNet model (konsisten)
  2. Parse XML annotations
  3. Convert ke YOLO format (normalized xywh)
  4. Validasi dataset (corrupt, format, bbox range)
  5. Split train/val (80/20)
  6. Generate data.yaml

Output: set_B_yolo_dataset folder
"""

import os
import sys
import time
import shutil
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter, defaultdict

import cv2
import numpy as np

# =====================================================================
# CONFIG
# =====================================================================
BASE_DIR = Path(r"C:\Users\fahri\Desktop\Medis 2")
SET_B_DIR = BASE_DIR / "Silicodata_Updated_Feb2025" / "set_B_folder"
IMAGES_DIR = SET_B_DIR / "set_B_images"
XML_DIR = SET_B_DIR / "set_B_Annotation_XML"

AI_MASKING_DIR = BASE_DIR / "AI Masking"
MODEL_PATH = AI_MASKING_DIR / "best_model.pth"

OUTPUT_DIR = BASE_DIR / "set_B_yolo_dataset"

TRAIN_RATIO = 0.8
RANDOM_SEED = 42
IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# =====================================================================
# CLASS MAPPING
# =====================================================================
# Mapping semua class label dari annotation ke class ID YOLO
# Digroup berdasarkan kategori medis untuk meminimalkan class yang terlalu sedikit data
CLASS_MAPPING = {
    # Group 0: Nodules (semua variasi nodule)
    "Nodules": 0,
    "nodules": 0,
    "Nodule": 0,
    "nodule": 0,
    "Calcified Nodule": 0,
    "calcified nodule": 0,
    "Calcified nodules": 0,
    "Non calcified nodule": 0,
    "Miliary nodules": 0,
    "Multiple nodules": 0,
    "Miliary nodular": 0,
    
    # Group 1: Reticulonodular opacity
    "Reticulonodular opacity": 1,
    "reticulonodular opacity": 1,
    "Reticulonodular Opacity": 1,
    "Reticular opacity": 1,
    "Nodular opacity": 1,
    "nodular opacity": 1,
    "Reticulonodular opacities": 1,
    
    # Group 2: Consolidation
    "Consolidation": 2,
    "consolidation": 2,
    
    # Group 3: Fibrosis
    "Fibrosis": 3,
    "fibrosis": 3,
    "Scarring": 3,
    "scarring": 3,
    "Fibrosis/Scarring": 3,
    
    # Group 4: Hilar abnormality
    "Hilar Vascular prominence": 4,
    "Hilar vascular prominence": 4,
    "hilar vascular prominence": 4,
    "Hilar lymphadenopathy": 4,
    "hilar lymphadenopathy": 4,
    "Hilar Lymphadenopathy": 4,
    "Hilar prominence": 4,
    "hilar prominence": 4,
    "Bilateral hilar lymphadenopathy": 4,
    "Bilateral Hilar Lymphadenopathy": 4,
    "Hilar elevation": 4,
    "Calcified hilar lymphadenopathy": 4,
    "Hilar lymph nodes": 4,
    "Calcified hilar lymph nodes": 4,
    "Hilum elevation": 4,
    
    # Group 5: Cavity
    "Cavity": 5,
    "cavity": 5,
    "Cavitary lesion": 5,
    
    # Group 6: Pleural abnormality
    "Pleural thickening": 6,
    "pleural thickening": 6,
    "Pleural effusion": 6,
    "pleural effusion": 6,
    "Pleural plaque": 6,
    "CP angle blunting": 6,
    "Blunting of CP angle": 6,
    "Hydropneumothorax": 6,
    
    # Group 7: Ground Glass Opacity
    "Ground Glass Opacity": 7,
    "ground glass opacity": 7,
    "Ground glass opacity": 7,
    "GGO": 7,
    "Ground Glass Opacities": 7,
    
    # Group 8: Emphysema
    "Emphysema": 8,
    "emphysema": 8,
    "Hyperinflation": 8,
    "Hyperinflated lung": 8,
    
    # Group 9: Bronchiectasis
    "Bronchiectasis": 9,
    "bronchiectasis": 9,
    "Cystic bronchiectasis": 9,
    
    # Group 10: Other/Mass
    "Mass": 10,
    "mass": 10,
    "Atelectasis": 10,
    "atelectasis": 10,
    "Collapse": 10,
    "Pneumothorax": 10,
    "Volume loss": 10,
    "Collapse/Atelectasis": 10,
    "Diaphragm Elevation": 10,
    "Diaphragmatic tenting": 10,
    "Bronchial Wall Thickening": 10,
    "Tracheal Deviation": 10,
}

CLASS_NAMES = {
    0: "Nodules",
    1: "Reticulonodular_opacity",
    2: "Consolidation",
    3: "Fibrosis",
    4: "Hilar_abnormality",
    5: "Cavity",
    6: "Pleural_abnormality",
    7: "Ground_glass_opacity",
    8: "Emphysema",
    9: "Bronchiectasis",
    10: "Other",
}


# =====================================================================
# STEP 1: AI MASKING
# =====================================================================
def run_ai_masking():
    """Masking semua images pakai AI model UNet+ResNet34."""
    import torch
    
    # Add AI Masking directory to path so we can import the model
    sys.path.insert(0, str(AI_MASKING_DIR))
    from model import UNet, UNetResNet34
    
    print("=" * 70)
    print("  STEP 1: AI LUNG MASKING (UNet + ResNet34)")
    print("=" * 70)
    
    # Output dirs
    masked_images_dir = OUTPUT_DIR / "masked_images_temp"
    masked_images_dir.mkdir(parents=True, exist_ok=True)
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device}")
    if device.type == "cuda":
        print(f"  GPU   : {torch.cuda.get_device_name(0)}")
    
    # Load model
    print(f"\n  Loading model: {MODEL_PATH}")
    checkpoint = torch.load(str(MODEL_PATH), map_location=device, weights_only=False)
    model_type = checkpoint.get("model_type", "unet")
    img_size = checkpoint.get("img_size", 256)
    val_dice = checkpoint.get("val_dice", None)
    
    if model_type == "resnet34":
        model = UNetResNet34(out_channels=1, pretrained=False).to(device)
    else:
        model = UNet(in_channels=1, out_channels=1).to(device)
    
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"  Model type: {model_type}")
    print(f"  Dice score: {val_dice:.4f}" if val_dice else "  Dice score: N/A")
    print(f"  Input size: {img_size}x{img_size}")
    
    # Find all images
    image_files = sorted([
        f for f in IMAGES_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in IMG_EXTENSIONS
    ])
    print(f"\n  Found {len(image_files)} images to process")
    
    success = 0
    failed = 0
    failed_files = []
    start_time = time.time()
    
    for i, img_path in enumerate(image_files, 1):
        fname = img_path.stem
        progress = i / len(image_files) * 100
        elapsed = time.time() - start_time
        eta = (elapsed / i) * (len(image_files) - i) if i > 0 else 0
        
        print(f"  [{i:4d}/{len(image_files)}] ({progress:5.1f}%) ETA:{eta:5.0f}s | {img_path.name}", end="")
        
        try:
            # Load image
            original = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
            if original is None:
                print(" [FAIL: cannot read]")
                failed += 1
                failed_files.append(img_path.name)
                continue
            
            orig_h, orig_w = original.shape[:2]
            
            # Preprocess
            if len(original.shape) == 3:
                gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
            else:
                gray = original.copy()
            
            resized = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(resized)
            normalized = enhanced.astype(np.float32) / 255.0
            tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0).to(device)
            
            # Predict
            with torch.no_grad():
                output = model(tensor)
                prob_mask = torch.sigmoid(output)
            
            raw_mask = prob_mask.squeeze().cpu().numpy()
            
            # Post-process mask
            binary_mask = (raw_mask > 0.5).astype(np.uint8) * 255
            
            # Morphological ops
            kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            opened = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel_open, iterations=2)
            kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_close, iterations=2)
            
            # Connected components - keep top 2 (left + right lung)
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(closed)
            if num_labels > 1:
                areas = stats[1:, cv2.CC_STAT_AREA]
                label_indices = np.arange(1, num_labels)
                valid = areas >= 500
                valid_indices = label_indices[valid]
                valid_areas = areas[valid]
                
                if len(valid_indices) > 0:
                    sorted_order = np.argsort(valid_areas)[::-1][:2]
                    top_indices = valid_indices[sorted_order]
                    cleaned = np.zeros_like(closed)
                    for lid in top_indices:
                        cleaned[labels == lid] = 255
                else:
                    cleaned = np.zeros_like(closed)
            else:
                cleaned = closed
            
            # Resize mask to original size
            final_mask = cv2.resize(cleaned, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
            
            # Check mask quality
            mask_ratio = np.count_nonzero(final_mask) / (orig_h * orig_w)
            if mask_ratio < 0.05:
                print(f" [WARN: mask too small {mask_ratio:.1%}]")
                failed += 1
                failed_files.append(f"{img_path.name} (mask={mask_ratio:.1%})")
                continue
            
            # Apply mask
            if len(original.shape) == 3:
                mask_3ch = cv2.merge([final_mask, final_mask, final_mask])
                masked = cv2.bitwise_and(original, mask_3ch)
            else:
                masked = cv2.bitwise_and(original, original, mask=final_mask)
            
            # Save masked image as JPG (same name)
            out_path = masked_images_dir / f"{fname}.jpg"
            cv2.imwrite(str(out_path), masked, [cv2.IMWRITE_JPEG_QUALITY, 95])
            
            print(f" [OK] mask={mask_ratio:.0%}")
            success += 1
            
        except Exception as e:
            print(f" [FAIL: {e}]")
            failed += 1
            failed_files.append(img_path.name)
    
    total_time = time.time() - start_time
    print(f"\n  {'=' * 60}")
    print(f"  Masking done! {success}/{len(image_files)} success, {failed} failed")
    print(f"  Time: {total_time:.1f}s ({total_time/60:.1f} min)")
    if failed_files:
        print(f"\n  Failed files:")
        for f in failed_files:
            print(f"    - {f}")
    print(f"  {'=' * 60}")
    
    # Cleanup sys.path
    sys.path.pop(0)
    
    return masked_images_dir, success, failed_files


# =====================================================================
# STEP 2 & 3: PARSE XML + CONVERT TO YOLO FORMAT
# =====================================================================
def parse_xml_to_yolo(xml_dir, masked_images_dir):
    """Parse all XML annotations and convert to YOLO format."""
    print("\n" + "=" * 70)
    print("  STEP 2: PARSE XML ANNOTATIONS -> YOLO FORMAT")
    print("=" * 70)
    
    labels_dir = OUTPUT_DIR / "labels_temp"
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all masked images that we successfully created
    masked_files = {f.stem: f for f in masked_images_dir.iterdir() if f.suffix.lower() in IMG_EXTENSIONS}
    print(f"\n  Masked images available: {len(masked_files)}")
    
    # Get all XML files
    xml_files = sorted([f for f in xml_dir.iterdir() if f.suffix.upper() == ".XML"])
    print(f"  XML annotations found : {len(xml_files)}")
    
    total_labels = 0
    total_boxes = 0
    skipped_no_image = 0
    skipped_no_objects = 0
    unknown_classes = Counter()
    class_distribution = Counter()
    matched_pairs = []
    issues = []
    
    for xml_path in xml_files:
        xml_stem = xml_path.stem
        
        # Match XML to masked image
        # The names should be identical (both come from set_B naming)
        if xml_stem not in masked_files:
            skipped_no_image += 1
            issues.append(f"No masked image for XML: {xml_path.name}")
            continue
        
        # Parse XML
        try:
            tree = ET.parse(str(xml_path))
            root = tree.getroot()
        except ET.ParseError as e:
            issues.append(f"XML parse error: {xml_path.name} — {e}")
            continue
        
        # Get image dimensions from XML
        size_elem = root.find("size")
        if size_elem is None:
            issues.append(f"No <size> element in {xml_path.name}")
            continue
        
        img_w = int(size_elem.find("width").text)
        img_h = int(size_elem.find("height").text)
        
        if img_w <= 0 or img_h <= 0:
            issues.append(f"Invalid dimensions in {xml_path.name}: {img_w}x{img_h}")
            continue
        
        # Parse objects
        objects = root.findall("object")
        if not objects:
            skipped_no_objects += 1
            # Still create empty label file (YOLO needs it for negative examples)
            label_path = labels_dir / f"{xml_stem}.txt"
            label_path.touch()
            matched_pairs.append((xml_stem, 0))
            continue
        
        yolo_lines = []
        for obj in objects:
            class_name = obj.find("name").text.strip()
            
            # Lookup class ID
            class_id = CLASS_MAPPING.get(class_name)
            if class_id is None:
                # Try case-insensitive lookup
                for key, val in CLASS_MAPPING.items():
                    if key.lower() == class_name.lower():
                        class_id = val
                        break
            
            if class_id is None:
                unknown_classes[class_name] += 1
                continue
            
            # Parse bounding box
            bndbox = obj.find("bndbox")
            if bndbox is None:
                issues.append(f"No bndbox for object in {xml_path.name}")
                continue
            
            try:
                xmin = float(bndbox.find("xmin").text)
                ymin = float(bndbox.find("ymin").text)
                xmax = float(bndbox.find("xmax").text)
                ymax = float(bndbox.find("ymax").text)
            except (ValueError, TypeError) as e:
                issues.append(f"Bad bbox values in {xml_path.name}: {e}")
                continue
            
            # Validate & clamp
            xmin = max(0, min(xmin, img_w))
            ymin = max(0, min(ymin, img_h))
            xmax = max(0, min(xmax, img_w))
            ymax = max(0, min(ymax, img_h))
            
            if xmax <= xmin or ymax <= ymin:
                issues.append(f"Invalid bbox in {xml_path.name}: ({xmin},{ymin},{xmax},{ymax})")
                continue
            
            # Convert to YOLO format: class_id x_center y_center width height (normalized)
            x_center = ((xmin + xmax) / 2) / img_w
            y_center = ((ymin + ymax) / 2) / img_h
            w = (xmax - xmin) / img_w
            h = (ymax - ymin) / img_h
            
            # Sanity check
            if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 0 < w <= 1 and 0 < h <= 1):
                issues.append(f"YOLO coords out of range in {xml_path.name}: "
                            f"({x_center:.4f}, {y_center:.4f}, {w:.4f}, {h:.4f})")
                continue
            
            yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}")
            class_distribution[class_id] += 1
            total_boxes += 1
        
        # Write label file
        label_path = labels_dir / f"{xml_stem}.txt"
        with open(label_path, "w") as f:
            f.write("\n".join(yolo_lines))
            if yolo_lines:
                f.write("\n")
        
        total_labels += 1
        matched_pairs.append((xml_stem, len(yolo_lines)))
    
    # Summary
    print(f"\n  Results:")
    print(f"    Labels created    : {total_labels}")
    print(f"    Total bboxes      : {total_boxes}")
    print(f"    Skipped (no image): {skipped_no_image}")
    print(f"    Skipped (no objs) : {skipped_no_objects}")
    
    if unknown_classes:
        print(f"\n  !  Unknown classes (not mapped):")
        for cls_name, count in unknown_classes.most_common():
            print(f"      '{cls_name}': {count} occurrences")
    
    print(f"\n  Class Distribution:")
    for cls_id in sorted(class_distribution.keys()):
        cls_name = CLASS_NAMES.get(cls_id, "Unknown")
        count = class_distribution[cls_id]
        bar = "=" * min(count, 50)
        print(f"    [{cls_id:2d}] {cls_name:30s}: {count:4d} {bar}")
    
    if issues:
        print(f"\n  !  Issues found ({len(issues)}):")
        for issue in issues[:20]:
            print(f"      - {issue}")
        if len(issues) > 20:
            print(f"      ... and {len(issues) - 20} more")
    
    return labels_dir, matched_pairs, class_distribution, unknown_classes


# =====================================================================
# STEP 4: VALIDATE DATASET
# =====================================================================
def validate_dataset(masked_images_dir, labels_dir, matched_pairs):
    """Validate all images and labels."""
    print("\n" + "=" * 70)
    print("  STEP 3: VALIDATE DATASET")
    print("=" * 70)
    
    valid_pairs = []
    invalid_pairs = []
    
    for stem, num_boxes in matched_pairs:
        img_path = masked_images_dir / f"{stem}.jpg"
        lbl_path = labels_dir / f"{stem}.txt"
        
        issues = []
        
        # Check image exists and is readable
        if not img_path.exists():
            issues.append("image missing")
        else:
            img = cv2.imread(str(img_path))
            if img is None:
                issues.append("image corrupt/unreadable")
            else:
                h, w = img.shape[:2]
                if h < 50 or w < 50:
                    issues.append(f"image too small: {w}x{h}")
        
        # Check label exists
        if not lbl_path.exists():
            issues.append("label missing")
        else:
            # Validate label content
            with open(lbl_path, "r") as f:
                lines = [l.strip() for l in f.readlines() if l.strip()]
            
            for line_idx, line in enumerate(lines):
                parts = line.split()
                if len(parts) != 5:
                    issues.append(f"label line {line_idx}: wrong format ({len(parts)} fields)")
                    continue
                
                try:
                    cls_id = int(parts[0])
                    x, y, w, h = [float(p) for p in parts[1:]]
                    
                    if cls_id not in CLASS_NAMES:
                        issues.append(f"label line {line_idx}: unknown class {cls_id}")
                    
                    if not (0 <= x <= 1 and 0 <= y <= 1):
                        issues.append(f"label line {line_idx}: center out of [0,1]")
                    
                    if not (0 < w <= 1 and 0 < h <= 1):
                        issues.append(f"label line {line_idx}: w/h out of (0,1]")
                        
                except ValueError:
                    issues.append(f"label line {line_idx}: parse error")
        
        if issues:
            invalid_pairs.append((stem, issues))
        else:
            valid_pairs.append(stem)
    
    print(f"\n  Valid pairs  : {len(valid_pairs)}")
    print(f"  Invalid pairs: {len(invalid_pairs)}")
    
    if invalid_pairs:
        print(f"\n  !  Invalid samples:")
        for stem, issues in invalid_pairs[:15]:
            print(f"      {stem}: {', '.join(issues)}")
        if len(invalid_pairs) > 15:
            print(f"      ... and {len(invalid_pairs) - 15} more")
    
    return valid_pairs


# =====================================================================
# STEP 5: SPLIT + ORGANIZE
# =====================================================================
def split_and_organize(valid_stems, masked_images_dir, labels_dir, class_dist):
    """Split into train/val and organize into YOLO folder structure."""
    print("\n" + "=" * 70)
    print("  STEP 4: SPLIT TRAIN/VAL & ORGANIZE YOLO STRUCTURE")
    print("=" * 70)
    
    random.seed(RANDOM_SEED)
    
    # Shuffle and split
    stems = list(valid_stems)
    random.shuffle(stems)
    
    split_idx = int(len(stems) * TRAIN_RATIO)
    train_stems = stems[:split_idx]
    val_stems = stems[split_idx:]
    
    print(f"\n  Total valid : {len(stems)}")
    print(f"  Train       : {len(train_stems)} ({len(train_stems)/len(stems)*100:.0f}%)")
    print(f"  Val         : {len(val_stems)} ({len(val_stems)/len(stems)*100:.0f}%)")
    
    # Create YOLO directory structure
    dirs = {
        "train_images": OUTPUT_DIR / "images" / "train",
        "val_images": OUTPUT_DIR / "images" / "val",
        "train_labels": OUTPUT_DIR / "labels" / "train",
        "val_labels": OUTPUT_DIR / "labels" / "val",
    }
    
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    
    # Copy files
    def copy_files(stem_list, img_dest, lbl_dest, split_name):
        copied = 0
        for stem in stem_list:
            src_img = masked_images_dir / f"{stem}.jpg"
            src_lbl = labels_dir / f"{stem}.txt"
            
            if src_img.exists():
                shutil.copy2(str(src_img), str(img_dest / f"{stem}.jpg"))
            if src_lbl.exists():
                shutil.copy2(str(src_lbl), str(lbl_dest / f"{stem}.txt"))
            copied += 1
        
        print(f"  Copied {copied} files to {split_name}")
    
    copy_files(train_stems, dirs["train_images"], dirs["train_labels"], "train")
    copy_files(val_stems, dirs["val_images"], dirs["val_labels"], "val")
    
    # Check class distribution per split
    print(f"\n  Class distribution per split:")
    for split_name, stem_list in [("train", train_stems), ("val", val_stems)]:
        split_dist = Counter()
        lbl_dir = dirs[f"{split_name}_labels"]
        for stem in stem_list:
            lbl_path = lbl_dir / f"{stem}.txt"
            if lbl_path.exists():
                with open(lbl_path, "r") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            cls_id = int(line.split()[0])
                            split_dist[cls_id] += 1
        
        print(f"\n    {split_name.upper()}:")
        for cls_id in sorted(split_dist.keys()):
            cls_name = CLASS_NAMES.get(cls_id, "Unknown")
            print(f"      [{cls_id:2d}] {cls_name:30s}: {split_dist[cls_id]:4d}")
    
    return train_stems, val_stems


# =====================================================================
# STEP 6: GENERATE data.yaml
# =====================================================================
def generate_data_yaml(class_dist):
    """Generate YOLO data.yaml configuration file."""
    print("\n" + "=" * 70)
    print("  STEP 5: GENERATE data.yaml")
    print("=" * 70)
    
    # Only include classes that actually exist in the dataset
    active_classes = sorted(class_dist.keys())
    
    # For YOLO, we need contiguous class IDs starting from 0
    # If there are gaps, YOLO still works but we should list all up to max
    max_class = max(active_classes) if active_classes else 0
    
    yaml_path = OUTPUT_DIR / "data.yaml"
    
    # Use relative paths (from data.yaml location)
    yaml_content = f"""# YOLO11 Dataset Configuration — Set B Silicosis
# Auto-generated by prepare_setB_yolo.py
# Date: {time.strftime('%Y-%m-%d %H:%M:%S')}

path: {str(OUTPUT_DIR).replace(chr(92), '/')}
train: images/train
val: images/val

# Number of classes
nc: {max_class + 1}

# Class names
names:
"""
    
    for i in range(max_class + 1):
        name = CLASS_NAMES.get(i, f"class_{i}")
        count = class_dist.get(i, 0)
        yaml_content += f"  {i}: {name}  # {count} boxes\n"
    
    with open(yaml_path, "w") as f:
        f.write(yaml_content)
    
    print(f"\n  Saved: {yaml_path}")
    print(f"  Active classes: {len(active_classes)}")
    print(f"  Total classes (nc): {max_class + 1}")
    
    return yaml_path


# =====================================================================
# MAIN
# =====================================================================
def main():
    print("\n" + "=" * 70)
    print("  PREPARE SET B DATASET -> YOLO11 TRAINING")
    print("  " + "=" * 66)
    print(f"  Source  : {SET_B_DIR}")
    print(f"  Output  : {OUTPUT_DIR}")
    print(f"  Masking : {MODEL_PATH}")
    print("=" * 70)
    
    start_total = time.time()
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # ---- Step 1: AI Masking ----
    masked_images_dir, mask_success, mask_failed = run_ai_masking()
    
    # ---- Step 2 & 3: Parse XML → YOLO ----
    labels_dir, matched_pairs, class_dist, unknown_classes = parse_xml_to_yolo(XML_DIR, masked_images_dir)
    
    # ---- Step 4: Validate ----
    valid_stems = validate_dataset(masked_images_dir, labels_dir, matched_pairs)
    
    # ---- Step 5: Split + Organize ----
    train_stems, val_stems = split_and_organize(valid_stems, masked_images_dir, labels_dir, class_dist)
    
    # ---- Step 6: data.yaml ----
    yaml_path = generate_data_yaml(class_dist)
    
    # ---- Cleanup temp dirs ----
    print("\n  Cleaning up temp directories...")
    shutil.rmtree(str(masked_images_dir), ignore_errors=True)
    shutil.rmtree(str(labels_dir), ignore_errors=True)
    
    # ---- Final Summary ----
    total_time = time.time() - start_total
    
    print("\n" + "=" * 70)
    print("  FINAL SUMMARY")
    print("  " + "=" * 66)
    print(f"  Total images processed : {mask_success}")
    print(f"  Valid data pairs       : {len(valid_stems)}")
    print(f"  Train set              : {len(train_stems)}")
    print(f"  Val set                : {len(val_stems)}")
    print(f"  Active classes         : {len([c for c in class_dist if class_dist[c] > 0])}")
    print(f"  Total bounding boxes   : {sum(class_dist.values())}")
    print(f"  Total time             : {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"\n  Output directory: {OUTPUT_DIR}")
    print(f"  data.yaml       : {yaml_path}")
    print(f"\n  Structure:")
    print(f"    {OUTPUT_DIR}/")
    print(f"    |-- images/")
    print(f"    |   |-- train/  ({len(train_stems)} images)")
    print(f"    |   +-- val/    ({len(val_stems)} images)")
    print(f"    |-- labels/")
    print(f"    |   |-- train/  ({len(train_stems)} labels)")
    print(f"    |   +-- val/    ({len(val_stems)} labels)")
    print(f"    +-- data.yaml")
    
    if unknown_classes:
        print(f"\n  !  Unmapped classes found in annotations:")
        for cls_name, count in unknown_classes.most_common():
            print(f"      '{cls_name}': {count}")
        print(f"      -> Add these to CLASS_MAPPING if needed!")
    
    print("=" * 70)


if __name__ == "__main__":
    main()
