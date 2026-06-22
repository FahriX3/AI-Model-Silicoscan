"""
inference.py — Inference & Post-processing Segmentasi Paru-Paru
===============================================================
Script utama untuk memprediksi mask paru-paru dari gambar X-ray baru.

Pipeline:
    Input X-ray
        → Pre-processing (Resize, CLAHE, Normalize)
        → U-Net Prediction (mask probabilitas)
        → Post-processing (Morphological cleanup, kontur terbesar)
        → Bitwise-AND (area luar jadi hitam, paru-paru tetap utuh)
        → Output

Usage:
    python inference.py --image semple/E000001948-SI.jpg
    python inference.py --image path/to/xray.jpg --model best_model.pth
    python inference.py --image_dir path/to/folder  (batch processing)
"""

import os
import argparse
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt

from model import UNet, UNetResNet34


# ==================== PRE-PROCESSING ====================

def preprocess_image(image, img_size=256, clahe_clip=2.0):
    """
    Pre-processing gambar X-ray untuk inference.

    Steps:
        1. Convert ke grayscale
        2. Resize ke img_size × img_size
        3. CLAHE enhancement
        4. Normalize ke [0, 1]

    Args:
        image: numpy array (H, W) atau (H, W, 3)
        img_size: ukuran output
        clahe_clip: CLAHE clip limit

    Returns:
        torch.FloatTensor (1, 1, img_size, img_size) — siap masuk model
    """
    # Grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Resize
    resized = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_LINEAR)

    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
    enhanced = clahe.apply(resized)

    # Normalize [0, 1]
    normalized = enhanced.astype(np.float32) / 255.0

    # Convert ke tensor: (1, 1, H, W) — batch=1, channel=1
    tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0)

    return tensor


# ==================== POST-PROCESSING ====================

def clean_binary_mask(mask_uint8, min_size=500):
    """
    Menghapus objek/noise kecil di luar paru-paru (di bawah min_size piksel)
    dan hanya menyisakan maksimal 2 area terbesar (paru-paru kanan & kiri).
    """
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_uint8)
    
    if num_labels <= 1:
        return mask_uint8

    # Area tiap label (kecuali label 0 / background)
    areas = stats[1:, cv2.CC_STAT_AREA]
    labels_indices = np.arange(1, num_labels)
    
    # Filter area yang ukurannya >= min_size
    valid_indices = labels_indices[areas >= min_size]
    valid_areas = areas[areas >= min_size]
    
    if len(valid_indices) == 0:
        return np.zeros_like(mask_uint8)
        
    # Ambil maksimal 2 area terbesar
    top_indices = valid_indices[np.argsort(valid_areas)[::-1][:2]]
    
    # Rekonstruksi mask baru yang bersih
    cleaned_mask = np.zeros_like(mask_uint8)
    for label in top_indices:
        cleaned_mask[labels == label] = 255
        
    return cleaned_mask


def postprocess_mask(raw_mask, original_size, threshold=0.5):
    """
    Post-processing mask hasil prediksi AI.

    Steps:
        1. Threshold → binary mask
        2. Morphological Opening — hapus noise titik-titik kecil
        3. Morphological Closing — tutup lubang kecil dalam mask
        4. Connected Components Filter — hapus objek < 500px dan sisakan 2 paru utama
        5. Resize kembali ke ukuran gambar asli
    """
    # Step 1: Threshold → binary (0 atau 255)
    binary_mask = (raw_mask > threshold).astype(np.uint8) * 255

    # Step 2: Morphological Opening — hapus noise kecil di luar paru
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel_open, iterations=2)

    # Step 3: Morphological Closing — tutup lubang kecil di dalam paru
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_close, iterations=2)

    # Step 4: Connected Components Filter (Hapus noise & sisakan 2 paru terbesar)
    cleaned = clean_binary_mask(closed, min_size=500)

    # Step 5: Resize ke ukuran asli
    clean_mask = cv2.resize(cleaned, original_size, interpolation=cv2.INTER_NEAREST)

    return clean_mask


# ==================== BITWISE-AND MASKING ====================

def apply_mask(original_image, mask):
    """
    Terapkan mask ke gambar asli dengan bitwise-AND.
    Area luar paru-paru → hitam pekat (0)
    Area dalam paru-paru → tetap utuh

    Args:
        original_image: numpy array (H, W) atau (H, W, 3)
        mask: numpy array (H, W) uint8, binary {0, 255}

    Returns:
        masked_image: numpy array sama shape dengan original
    """
    # Pastikan mask single channel
    if len(mask.shape) == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    # Bitwise-AND: piksel * mask
    # Dimana mask = 0 → hasil = 0 (hitam)
    # Dimana mask = 255 → hasil = piksel asli
    masked = cv2.bitwise_and(original_image, original_image, mask=mask)

    return masked


# ==================== INFERENCE PIPELINE ====================

def segment_lungs(image_path, model, device, img_size=256):
    """
    Pipeline lengkap: Image → Mask → Result.

    Args:
        image_path: path ke gambar X-ray
        model: U-Net model yang sudah di-load
        device: torch device (cuda/cpu)
        img_size: ukuran input model

    Returns:
        dict dengan keys:
            'original': gambar asli
            'raw_mask': mask mentah dari AI (before post-processing)
            'clean_mask': mask setelah post-processing
            'result': gambar asli dengan mask diterapkan
    """
    # Load gambar asli
    original = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if original is None:
        raise FileNotFoundError(f"Gagal membaca gambar: {image_path}")

    original_h, original_w = original.shape[:2]

    # ---- 1. Pre-processing ----
    input_tensor = preprocess_image(original, img_size=img_size)
    input_tensor = input_tensor.to(device)

    # ---- 2. Segmentation (Model AI) ----
    model.eval()
    with torch.no_grad():
        output = model(input_tensor)
        # Sigmoid untuk convert logits → probabilitas [0, 1]
        prob_mask = torch.sigmoid(output)

    # Convert ke numpy (H, W)
    raw_mask = prob_mask.squeeze().cpu().numpy()

    # ---- 3. Post-processing ----
    clean_mask = postprocess_mask(
        raw_mask,
        original_size=(original_w, original_h),
        threshold=0.5,
    )

    # ---- 4. Bitwise-AND ----
    result = apply_mask(original, clean_mask)

    return {
        "original": original,
        "raw_mask": raw_mask,
        "clean_mask": clean_mask,
        "result": result,
    }


# ==================== VISUALISASI ====================

def visualize_results(results, image_name="", save_path=None):
    """
    Tampilkan 4 gambar side-by-side:
    1. Original X-ray
    2. Raw mask dari AI
    3. Clean mask (setelah post-processing)
    4. Final result (bitwise-AND)
    """
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    titles = [
        "1. Original X-ray",
        "2. Raw Mask (AI)",
        "3. Clean Mask (Post-proc)",
        "4. Final Result (Masked)",
    ]

    images = [
        results["original"],
        results["raw_mask"],
        results["clean_mask"],
        results["result"],
    ]

    for ax, img, title in zip(axes, images, titles):
        if len(img.shape) == 3:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(img, cmap="gray")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.axis("off")

    fig.suptitle(f"Lung Segmentation — {image_name}", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Saved] Visualisasi disimpan ke: {save_path}")

    plt.show()


# ==================== MAIN ====================

def main(args):
    print("=" * 60)
    print("  LUNG SEGMENTATION — Inference")
    print("=" * 60)

    # ---- Device ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Config]")
    print(f"  Device: {device}")

    # ---- Load Model ----
    print(f"  Model:  {args.model}")

    if os.path.exists(args.model):
        checkpoint = torch.load(args.model, map_location=device, weights_only=False)
        
        model_type = checkpoint.get("model_type", "unet")
        img_size = checkpoint.get("img_size", 256)
        
        if model_type == "resnet34":
            model = UNetResNet34(out_channels=1, pretrained=False).to(device)
            print(f"  * Model loaded: UNetResNet34 (Dice: {checkpoint.get('val_dice', 'N/A'):.4f}, "
                  f"Epoch: {checkpoint.get('epoch', 'N/A')})")
        else:
            model = UNet(in_channels=1, out_channels=1).to(device)
            print(f"  * Model loaded: Standard UNet (Dice: {checkpoint.get('val_dice', 'N/A'):.4f}, "
                  f"Epoch: {checkpoint.get('epoch', 'N/A')})")
            
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        print(f"  [WARNING] Model file '{args.model}' tidak ditemukan!")
        print(f"  Jalankan 'python train.py' terlebih dahulu untuk melatih model.")
        return

    # ---- Output Directory ----
    os.makedirs(args.output_dir, exist_ok=True)

    # ---- Process ----
    if args.image:
        # Single image
        image_paths = [args.image]
    elif args.image_dir:
        # Batch: semua gambar di folder
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        image_paths = [
            os.path.join(args.image_dir, f)
            for f in sorted(os.listdir(args.image_dir))
            if os.path.splitext(f)[1].lower() in exts
        ]
        print(f"\n[Batch] Ditemukan {len(image_paths)} gambar di {args.image_dir}")
    else:
        print("[ERROR] Berikan --image atau --image_dir!")
        return

    # Process setiap gambar
    for i, img_path in enumerate(image_paths, 1):
        fname = os.path.basename(img_path)
        print(f"\n[{i}/{len(image_paths)}] Processing: {fname}")

        try:
            results = segment_lungs(img_path, model, device, img_size=img_size)

            # Simpan hasil
            name_no_ext = os.path.splitext(fname)[0]

            # Simpan masked result
            result_path = os.path.join(args.output_dir, f"{name_no_ext}_masked.jpg")
            cv2.imwrite(result_path, results["result"])

            # Simpan mask
            mask_path = os.path.join(args.output_dir, f"{name_no_ext}_mask.jpg")
            cv2.imwrite(mask_path, results["clean_mask"])

            # Simpan visualisasi
            viz_path = os.path.join(args.output_dir, f"{name_no_ext}_visualization.png")
            visualize_results(results, image_name=fname, save_path=viz_path)

            print(f"  ✓ Tersimpan di {args.output_dir}/")

        except Exception as e:
            print(f"  ✗ Error: {e}")

    print(f"\n{'=' * 60}")
    print(f"  Selesai! Hasil ada di folder: {args.output_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inference Segmentasi Paru-Paru")

    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path ke gambar X-ray untuk inference (single image)",
    )
    parser.add_argument(
        "--image_dir",
        type=str,
        default=None,
        help="Path ke folder gambar untuk batch processing",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="best_model.pth",
        help="Path ke file model (.pth)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="output",
        help="Folder output hasil inference",
    )

    args = parser.parse_args()

    # Default: process sample image jika tidak ada argumen
    if args.image is None and args.image_dir is None:
        sample_img = os.path.join("semple", "E000001948-SI.jpg")
        if os.path.exists(sample_img):
            args.image = sample_img
            print(f"[Default] Menggunakan sample image: {sample_img}")
        else:
            print("Usage:")
            print("  python inference.py --image path/to/xray.jpg")
            print("  python inference.py --image_dir path/to/folder")
            exit(1)

    main(args)
