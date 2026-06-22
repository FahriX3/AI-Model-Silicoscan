"""
detect_with_masking.py - Deteksi Silicosis dengan AI Masking + YOLO
===================================================================
Pipeline:
  1. Load image original (raw)
  2. Masking pakai AI model (UNet + ResNet34) -> masked image
  3. Run YOLO detection pada masked image -> dapat bounding boxes + confidence
  4. Gambar bounding boxes di image ORIGINAL (raw) -> output enak dipandang

Jadi model YOLO analisis pakai masked image (fokus paru-paru),
tapi hasil visualisasi bbox-nya digambar di image raw biar cantik.

Usage:
  python detect_with_masking.py --image path/to/xray.jpg
  python detect_with_masking.py --image_dir path/to/folder
  python detect_with_masking.py --image path/to/xray.jpg --conf 0.3
"""

import os
import sys
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# =====================================================================
# CONFIG
# =====================================================================
BASE_DIR = Path(r"C:\Users\fahri\Desktop\Medis 2")

# AI Masking model (UNet + ResNet34)
AI_MASKING_DIR = BASE_DIR / "AI Masking"
MASKING_MODEL_PATH = AI_MASKING_DIR / "best_model.pth"

# YOLO detection model
YOLO_MODEL_PATH = BASE_DIR / "runs" / "detect" / "YOLO11_Silicosis_SetB_v2" / "train_run2_small_640" / "weights" / "best.pt"

# Default output
OUTPUT_DIR = BASE_DIR / "detection_results"

# Confidence threshold (ubah nilai ini sesuai kebutuhan)
CONF_THRESHOLD = 0.6

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Class info (sama seperti di training)
CLASS_NAMES = {
    0: "Silicosis_Nodular",
    1: "Silicosis_Advanced_Fibrotic",
    2: "Other_Lung_Abnormality",
}

# Warna per class (BGR format) - warna cerah dan distinct
CLASS_COLORS = {
    0: (0, 255, 255),    # Kuning - Nodular
    1: (0, 0, 255),      # Merah  - Advanced Fibrotic
    2: (255, 165, 0),    # Orange - Other Abnormality
}


# =====================================================================
# STEP 1: LOAD AI MASKING MODEL
# =====================================================================
def load_masking_model(device):
    """Load UNet model untuk lung masking."""
    sys.path.insert(0, str(AI_MASKING_DIR))
    from model import UNet, UNetResNet34
    
    print(f"  Loading masking model: {MASKING_MODEL_PATH.name}")
    checkpoint = torch.load(str(MASKING_MODEL_PATH), map_location=device, weights_only=False)
    
    model_type = checkpoint.get("model_type", "unet")
    img_size = checkpoint.get("img_size", 256)
    val_dice = checkpoint.get("val_dice", None)
    
    if model_type == "resnet34":
        model = UNetResNet34(out_channels=1, pretrained=False).to(device)
    else:
        model = UNet(in_channels=1, out_channels=1).to(device)
    
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    
    print(f"    Type : {model_type}")
    print(f"    Dice : {val_dice:.4f}" if val_dice else "    Dice : N/A")
    print(f"    Input: {img_size}x{img_size}")
    
    # Cleanup sys.path
    sys.path.pop(0)
    
    return model, img_size


# =====================================================================
# STEP 2: CREATE LUNG MASK
# =====================================================================
def create_lung_mask(image, masking_model, device, img_size):
    """
    Buat lung mask dari image menggunakan UNet model.
    
    Returns:
        masked_image: image yang sudah di-mask (area luar paru hitam)
        mask: binary mask (0/255)
    """
    orig_h, orig_w = image.shape[:2]
    
    # Preprocess untuk UNet (grayscale)
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    resized = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(resized)
    normalized = enhanced.astype(np.float32) / 255.0
    tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0).to(device)
    
    # Predict mask
    with torch.no_grad():
        output = masking_model(tensor)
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
    
    # Apply mask ke image
    if len(image.shape) == 3:
        mask_3ch = cv2.merge([final_mask, final_mask, final_mask])
        masked = cv2.bitwise_and(image, mask_3ch)
    else:
        masked = cv2.bitwise_and(image, image, mask=final_mask)
    
    mask_ratio = np.count_nonzero(final_mask) / (orig_h * orig_w)
    
    return masked, final_mask, mask_ratio


# =====================================================================
# STEP 3: DRAW DETECTIONS ON ORIGINAL IMAGE
# =====================================================================
def draw_detections_on_original(original_image, detections, conf_threshold=0.25):
    """
    Gambar bounding boxes hasil YOLO di atas image ORIGINAL (raw).
    
    Args:
        original_image: image asli (raw, belum di-mask)
        detections: YOLO results[0].boxes
        conf_threshold: minimum confidence untuk ditampilkan
    
    Returns:
        annotated_image: image original dengan bbox
        detection_info: list of dict dengan info tiap detection
    """
    annotated = original_image.copy()
    img_h, img_w = annotated.shape[:2]
    detection_info = []
    
    if detections is None or len(detections) == 0:
        return annotated, detection_info
    
    boxes = detections.xyxy.cpu().numpy()     # [x1, y1, x2, y2]
    confs = detections.conf.cpu().numpy()      # confidence scores
    classes = detections.cls.cpu().numpy().astype(int)  # class ids
    
    for i in range(len(boxes)):
        conf = confs[i]
        if conf < conf_threshold:
            continue
        
        cls_id = classes[i]
        x1, y1, x2, y2 = boxes[i].astype(int)
        
        # Clamp to image bounds
        x1 = max(0, min(x1, img_w - 1))
        y1 = max(0, min(y1, img_h - 1))
        x2 = max(0, min(x2, img_w - 1))
        y2 = max(0, min(y2, img_h - 1))
        
        cls_name = CLASS_NAMES.get(cls_id, f"class_{cls_id}")
        color = CLASS_COLORS.get(cls_id, (255, 255, 255))
        
        # Draw bbox
        thickness = max(2, int(min(img_w, img_h) / 300))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
        
        # Label text
        label = f"{cls_name} {conf:.2f}"
        font_scale = max(0.5, min(img_w, img_h) / 1500)
        font_thickness = max(1, int(font_scale * 2))
        
        # Background untuk text
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
        )
        
        # Label di atas bbox
        label_y1 = max(0, y1 - text_h - baseline - 6)
        label_y2 = y1
        cv2.rectangle(annotated, (x1, label_y1), (x1 + text_w + 4, label_y2), color, -1)
        
        # Text putih di atas background warna
        cv2.putText(
            annotated, label,
            (x1 + 2, label_y2 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale,
            (0, 0, 0), font_thickness, cv2.LINE_AA
        )
        
        detection_info.append({
            "class_id": cls_id,
            "class_name": cls_name,
            "confidence": float(conf),
            "bbox": [int(x1), int(y1), int(x2), int(y2)],
        })
    
    return annotated, detection_info


# =====================================================================
# STEP 4: CREATE COMPARISON IMAGE (side by side)
# =====================================================================
def create_comparison(original, masked, annotated, image_name=""):
    """
    Buat image perbandingan side-by-side:
    [Original] [Masked (input YOLO)] [Result (bbox on original)]
    """
    h, w = original.shape[:2]
    
    # Pastikan semua 3-channel
    if len(original.shape) == 2:
        original = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)
    if len(masked.shape) == 2:
        masked = cv2.cvtColor(masked, cv2.COLOR_GRAY2BGR)
    if len(annotated.shape) == 2:
        annotated = cv2.cvtColor(annotated, cv2.COLOR_GRAY2BGR)
    
    # Resize semua ke ukuran yang sama
    target_h = 600
    scale = target_h / h
    target_w = int(w * scale)
    
    orig_resized = cv2.resize(original, (target_w, target_h))
    mask_resized = cv2.resize(masked, (target_w, target_h))
    anno_resized = cv2.resize(annotated, (target_w, target_h))
    
    # Header
    header_h = 40
    header = np.zeros((header_h, target_w * 3, 3), dtype=np.uint8)
    
    titles = ["Original (Raw)", "Masked (YOLO Input)", "Detection (on Original)"]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    
    for i, title in enumerate(titles):
        (tw, th), _ = cv2.getTextSize(title, font, font_scale, 2)
        tx = i * target_w + (target_w - tw) // 2
        ty = header_h - 10
        cv2.putText(header, title, (tx, ty), font, font_scale, (255, 255, 255), 2, cv2.LINE_AA)
    
    # Combine
    combined = np.hstack([orig_resized, mask_resized, anno_resized])
    result = np.vstack([header, combined])
    
    return result


# =====================================================================
# MAIN PIPELINE
# =====================================================================
def process_single_image(image_path, masking_model, yolo_model, device, img_size, 
                         output_dir, conf_threshold=0.25, save_comparison=True):
    """
    Process satu image:
    1. Load original
    2. Mask pakai UNet
    3. Detect pakai YOLO (pada masked image)
    4. Gambar bbox di original
    5. Save results
    """
    fname = Path(image_path).stem
    
    # Load original
    original = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if original is None:
        print(f"    [FAIL] Cannot read: {image_path}")
        return None
    
    # Pastikan BGR (3 channel)
    if len(original.shape) == 2:
        original = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)
    
    orig_h, orig_w = original.shape[:2]
    
    # Step 1: Create lung mask
    masked_image, mask, mask_ratio = create_lung_mask(original, masking_model, device, img_size)
    
    if mask_ratio < 0.05:
        print(f"    [WARN] Mask too small ({mask_ratio:.1%}), skipping...")
        return None
    
    # Step 2: Run YOLO on masked image
    # Save masked image temporarily for YOLO
    temp_masked_path = output_dir / f"_temp_{fname}.jpg"
    cv2.imwrite(str(temp_masked_path), masked_image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    
    # Run YOLO inference
    results = yolo_model.predict(
        source=str(temp_masked_path),
        conf=conf_threshold,
        imgsz=640,
        verbose=False,
    )
    
    # Cleanup temp
    if temp_masked_path.exists():
        temp_masked_path.unlink()
    
    # Step 3: Draw detections on ORIGINAL image
    detections = results[0].boxes if len(results) > 0 else None
    annotated, detection_info = draw_detections_on_original(original, detections, conf_threshold)
    
    # Step 4: Save results
    # Annotated original
    result_path = output_dir / f"{fname}_detected.jpg"
    cv2.imwrite(str(result_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 95])
    
    # Comparison image (optional)
    if save_comparison:
        comparison = create_comparison(original, masked_image, annotated, fname)
        comp_path = output_dir / f"{fname}_comparison.jpg"
        cv2.imwrite(str(comp_path), comparison, [cv2.IMWRITE_JPEG_QUALITY, 95])
    
    return {
        "file": fname,
        "image_size": f"{orig_w}x{orig_h}",
        "mask_ratio": mask_ratio,
        "num_detections": len(detection_info),
        "detections": detection_info,
    }


def main():
    parser = argparse.ArgumentParser(description="Deteksi Silicosis: AI Masking + YOLO")
    parser.add_argument("--image", type=str, default=None, help="Path ke single image")
    parser.add_argument("--image_dir", type=str, default=None, help="Path ke folder images")
    parser.add_argument("--conf", type=float, default=CONF_THRESHOLD, help=f"Confidence threshold (default: {CONF_THRESHOLD})")
    parser.add_argument("--output", type=str, default=None, help="Output directory")
    parser.add_argument("--no-comparison", action="store_true", help="Jangan buat comparison image")
    args = parser.parse_args()
    
    print("\n" + "=" * 70)
    print("  SILICOSIS DETECTION — AI Masking + YOLO")
    print("  " + "=" * 66)
    print(f"  Masking model : {MASKING_MODEL_PATH}")
    print(f"  YOLO model    : {YOLO_MODEL_PATH}")
    print(f"  Confidence    : {args.conf}")
    print("=" * 70)
    
    # Output dir
    output_dir = Path(args.output) if args.output else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n  Output: {output_dir}")
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")
    if device.type == "cuda":
        print(f"  GPU   : {torch.cuda.get_device_name(0)}")
    
    # Load models
    print(f"\n  Loading models...")
    masking_model, img_size = load_masking_model(device)
    
    print(f"\n  Loading YOLO model: {YOLO_MODEL_PATH.name}")
    yolo_model = YOLO(str(YOLO_MODEL_PATH))
    print(f"    Loaded: {YOLO_MODEL_PATH}")
    
    # Collect images
    if args.image:
        image_paths = [Path(args.image)]
    elif args.image_dir:
        img_dir = Path(args.image_dir)
        image_paths = sorted([
            f for f in img_dir.iterdir()
            if f.is_file() and f.suffix.lower() in IMG_EXTENSIONS
        ])
        print(f"\n  Found {len(image_paths)} images in {img_dir}")
    else:
        print("\n  [ERROR] Kasih --image atau --image_dir!")
        print("  Usage:")
        print("    python detect_with_masking.py --image path/to/xray.jpg")
        print("    python detect_with_masking.py --image_dir path/to/folder")
        return
    
    if not image_paths:
        print("  [ERROR] No images found!")
        return
    
    # Process
    print(f"\n{'=' * 70}")
    print(f"  Processing {len(image_paths)} images...")
    print(f"{'=' * 70}")
    
    all_results = []
    start_time = time.time()
    
    for i, img_path in enumerate(image_paths, 1):
        elapsed = time.time() - start_time
        eta = (elapsed / i) * (len(image_paths) - i) if i > 1 else 0
        
        print(f"\n  [{i}/{len(image_paths)}] {img_path.name}", end="")
        if i > 1:
            print(f" (ETA: {eta:.0f}s)", end="")
        print()
        
        result = process_single_image(
            img_path, masking_model, yolo_model, device, img_size,
            output_dir, conf_threshold=args.conf,
            save_comparison=not args.no_comparison,
        )
        
        if result:
            all_results.append(result)
            print(f"    Mask: {result['mask_ratio']:.0%} | Detections: {result['num_detections']}")
            for det in result["detections"]:
                print(f"      - {det['class_name']} ({det['confidence']:.2f}) "
                      f"bbox: [{det['bbox'][0]},{det['bbox'][1]},{det['bbox'][2]},{det['bbox'][3]}]")
    
    # Summary
    total_time = time.time() - start_time
    total_detections = sum(r["num_detections"] for r in all_results)
    
    # Count per class
    class_counts = {}
    for r in all_results:
        for det in r["detections"]:
            cls_name = det["class_name"]
            class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
    
    print(f"\n{'=' * 70}")
    print(f"  SUMMARY")
    print(f"  {'=' * 66}")
    print(f"  Images processed   : {len(all_results)}/{len(image_paths)}")
    print(f"  Total detections   : {total_detections}")
    print(f"  Time               : {total_time:.1f}s")
    
    if class_counts:
        print(f"\n  Detections per class:")
        for cls_name, count in sorted(class_counts.items()):
            print(f"    {cls_name:35s}: {count}")
    
    print(f"\n  Output saved to: {output_dir}")
    print(f"  Files per image:")
    print(f"    - *_detected.jpg    : bbox on original image")
    if not args.no_comparison:
        print(f"    - *_comparison.jpg  : side-by-side (original | masked | detected)")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    main()
