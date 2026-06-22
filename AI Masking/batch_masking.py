"""
batch_masking.py — Batch Lung Masking dari Folder X-Ray
========================================================
Script ini memproses semua gambar X-ray dalam folder yang ditentukan,
menghasilkan mask paru-paru menggunakan model U-Net terlatih,
lalu menyimpan hasilnya di folder output.

Post-processing:
    1. Morphological Opening — hapus noise titik-titik kecil
    2. Morphological Closing — tutup lubang kecil di dalam mask
    3. Connected Components Filter (cv2.connectedComponentsWithStats)
       → Hapus objek < min_size piksel
       → Sisakan maksimal 2 area terbesar (paru kanan & kiri)
    4. Optional Gaussian blur pada boundary agar transisi lebih halus

Output folder otomatis diberi nama: {nama_folder_sumber}_Masking

Usage:
    python batch_masking.py --input_dir "Silicodata_Updated_Feb2025/set_A_folder/train_images/folder_normal"
    python batch_masking.py --input_dir "path/ke/folder" --model best_model.pth --min_size 500
    python batch_masking.py --input_dir "path/ke/folder" --save_overlay  (simpan juga overlay)
"""

import os
import sys
import time
import argparse
import cv2
import numpy as np
import torch
from pathlib import Path

from model import UNet, UNetResNet34


# ==================== POST-PROCESSING ====================

def clean_mask_connected_components(mask_uint8, min_size=500, keep_top_n=2):
    """
    Membersihkan binary mask menggunakan cv2.connectedComponentsWithStats().
    
    Langkah:
        1. Hitung semua komponen terkoneksi (connected components)
        2. Hitung luas setiap komponen
        3. Hapus komponen yang luasnya < min_size piksel
        4. Sisakan hanya keep_top_n komponen terbesar (default: 2 = paru kiri & kanan)
    
    Args:
        mask_uint8: Binary mask (0/255), dtype uint8
        min_size: Minimal ukuran piksel agar komponen dipertahankan
        keep_top_n: Jumlah komponen terbesar yang dipertahankan
    
    Returns:
        cleaned_mask: Binary mask yang sudah dibersihkan
    """
    # Hitung connected components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_uint8)
    
    # Kalau cuma ada background (label 0), kembalikan apa adanya
    if num_labels <= 1:
        return mask_uint8
    
    # Ambil area dari setiap label (skip label 0 = background)
    areas = stats[1:, cv2.CC_STAT_AREA]
    label_indices = np.arange(1, num_labels)
    
    # Filter: hanya ambil yang luasnya >= min_size
    valid_mask = areas >= min_size
    valid_indices = label_indices[valid_mask]
    valid_areas = areas[valid_mask]
    
    if len(valid_indices) == 0:
        # Tidak ada komponen yang cukup besar → kembalikan mask kosong
        return np.zeros_like(mask_uint8)
    
    # Ambil top-N komponen terbesar
    sorted_order = np.argsort(valid_areas)[::-1][:keep_top_n]
    top_indices = valid_indices[sorted_order]
    
    # Rekonstruksi mask bersih
    cleaned_mask = np.zeros_like(mask_uint8)
    for label_id in top_indices:
        cleaned_mask[labels == label_id] = 255
    
    return cleaned_mask


def postprocess_mask(raw_mask, original_size, threshold=0.5, min_size=500):
    """
    Post-processing lengkap untuk mask prediksi AI.
    
    Pipeline:
        1. Threshold → binary mask (0/255)
        2. Morphological Opening → hapus noise kecil di luar paru
        3. Morphological Closing → tutup lubang kecil di dalam paru
        4. Connected Components Filter → hapus artefak, sisakan 2 paru utama
        5. Resize ke ukuran gambar asli
    
    Args:
        raw_mask: numpy array float [0,1] dari output sigmoid model
        original_size: tuple (width, height) ukuran gambar asli
        threshold: threshold probabilitas untuk binarisasi
        min_size: ukuran minimum komponen yang dipertahankan
    
    Returns:
        clean_mask: Binary mask uint8 (0/255) pada ukuran asli
    """
    # Step 1: Binarisasi
    binary_mask = (raw_mask > threshold).astype(np.uint8) * 255
    
    # Step 2: Morphological Opening — buang noise kecil (titik-titik di luar paru)
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel_open, iterations=2)
    
    # Step 3: Morphological Closing — tutup lubang kecil di dalam paru
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    
    # Step 4: Connected Components Filter — hapus artefak, sisakan 2 paru terbesar
    cleaned = clean_mask_connected_components(closed, min_size=min_size, keep_top_n=2)
    
    # Step 5: Resize ke ukuran gambar asli
    final_mask = cv2.resize(cleaned, original_size, interpolation=cv2.INTER_NEAREST)
    
    return final_mask


# ==================== PREPROCESSING ====================

def preprocess_image(image, img_size=256, clahe_clip=2.0):
    """
    Pre-processing gambar X-ray untuk inference.
    
    Steps:
        1. Convert ke grayscale (jika belum)
        2. Resize ke img_size × img_size
        3. CLAHE enhancement
        4. Normalize ke [0, 1]
    
    Returns:
        torch.FloatTensor (1, 1, img_size, img_size)
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    resized = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
    enhanced = clahe.apply(resized)
    
    normalized = enhanced.astype(np.float32) / 255.0
    tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0)
    
    return tensor


# ==================== LOAD MODEL ====================

def load_model(model_path, device):
    """
    Load model dari file checkpoint .pth
    
    Returns:
        model: Model yang sudah di-load dan siap inference
        img_size: Ukuran input yang dipakai saat training
    """
    if not os.path.exists(model_path):
        print(f"[ERROR] File model '{model_path}' tidak ditemukan!")
        print(f"        Jalankan 'python train.py' dulu untuk melatih model.")
        sys.exit(1)
    
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    model_type = checkpoint.get("model_type", "unet")
    img_size = checkpoint.get("img_size", 256)
    val_dice = checkpoint.get("val_dice", None)
    epoch = checkpoint.get("epoch", None)
    
    if model_type == "resnet34":
        model = UNetResNet34(out_channels=1, pretrained=False).to(device)
        model_name = "UNetResNet34"
    else:
        model = UNet(in_channels=1, out_channels=1).to(device)
        model_name = "Standard UNet"
    
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    
    dice_str = f"{val_dice:.4f}" if val_dice is not None else "N/A"
    epoch_str = str(epoch) if epoch is not None else "N/A"
    
    print(f"  Model     : {model_name}")
    print(f"  Dice Score: {dice_str}")
    print(f"  Epoch     : {epoch_str}")
    print(f"  Image Size: {img_size}x{img_size}")
    
    return model, img_size


# ==================== BATCH MASKING ====================

def process_single_image(image_path, model, device, img_size, min_size=500):
    """
    Proses satu gambar: load → preprocess → predict → postprocess.
    
    Returns:
        dict: {
            'original': gambar asli,
            'mask': binary mask bersih (0/255),
            'masked': gambar asli yang sudah di-masking
        }
        atau None jika gagal
    """
    # Load gambar asli
    original = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if original is None:
        return None
    
    original_h, original_w = original.shape[:2]
    
    # Preprocessing
    input_tensor = preprocess_image(original, img_size=img_size)
    input_tensor = input_tensor.to(device)
    
    # Inference
    with torch.no_grad():
        output = model(input_tensor)
        prob_mask = torch.sigmoid(output)
    
    raw_mask = prob_mask.squeeze().cpu().numpy()
    
    # Post-processing dengan connected components filter
    clean_mask = postprocess_mask(
        raw_mask,
        original_size=(original_w, original_h),
        threshold=0.5,
        min_size=min_size,
    )
    
    # Bitwise-AND: area luar paru → hitam, area paru → tetap
    if len(original.shape) == 3:
        mask_3ch = cv2.merge([clean_mask, clean_mask, clean_mask])
        masked = cv2.bitwise_and(original, mask_3ch)
    else:
        masked = cv2.bitwise_and(original, original, mask=clean_mask)
    
    return {
        "original": original,
        "mask": clean_mask,
        "masked": masked,
    }


def batch_masking(input_dir, model_path, output_base_dir, min_size=500, save_mask=True, save_overlay=False):
    """
    Proses batch masking untuk semua gambar dalam folder.
    
    Args:
        input_dir: Path folder sumber gambar X-ray
        model_path: Path ke file model .pth
        output_base_dir: Path base untuk folder output
        min_size: Ukuran minimum komponen (piksel) yang dipertahankan
        save_mask: Simpan file mask (binary hitam-putih)
        save_overlay: Simpan juga overlay (gambar asli + mask semi-transparan)
    """
    print("=" * 65)
    print("  BATCH LUNG MASKING — Post-processed with Connected Components")
    print("=" * 65)
    
    # ---- Validasi input ----
    input_path = Path(input_dir)
    if not input_path.exists() or not input_path.is_dir():
        print(f"\n[ERROR] Folder '{input_dir}' tidak ditemukan!")
        sys.exit(1)
    
    # ---- Cari semua gambar ----
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    image_files = sorted([
        f for f in input_path.iterdir()
        if f.is_file() and f.suffix.lower() in image_extensions
    ])
    
    if not image_files:
        print(f"\n[ERROR] Tidak ada gambar ditemukan di '{input_dir}'!")
        sys.exit(1)
    
    # ---- Buat nama folder output: {nama_folder_sumber}_Masking ----
    folder_name = input_path.name
    output_folder_name = f"{folder_name}_Masking"
    output_dir = Path(output_base_dir) / output_folder_name
    
    # Sub-folders
    masked_dir = output_dir / "masked_images"
    mask_dir = output_dir / "masks"
    
    masked_dir.mkdir(parents=True, exist_ok=True)
    if save_mask:
        mask_dir.mkdir(parents=True, exist_ok=True)
    if save_overlay:
        overlay_dir = output_dir / "overlays"
        overlay_dir.mkdir(parents=True, exist_ok=True)
    
    # ---- Device & Model ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"\n[Config]")
    print(f"  Device    : {device}")
    if device.type == "cuda":
        print(f"  GPU       : {torch.cuda.get_device_name(0)}")
    
    model, img_size = load_model(model_path, device)
    
    print(f"\n[Input]")
    print(f"  Folder    : {input_dir}")
    print(f"  Jumlah    : {len(image_files)} gambar")
    print(f"  Min size  : {min_size} piksel (komponen < ini dihapus)")
    
    print(f"\n[Output]")
    print(f"  Folder    : {output_dir}")
    print(f"  Masked    : {masked_dir}")
    if save_mask:
        print(f"  Masks     : {mask_dir}")
    if save_overlay:
        print(f"  Overlays  : {overlay_dir}")
    
    # ---- Proses Semua Gambar ----
    print(f"\n{'-' * 65}")
    print(f"  Memulai batch processing...")
    print(f"{'-' * 65}")
    
    success_count = 0
    error_count = 0
    start_time = time.time()
    
    for i, img_path in enumerate(image_files, 1):
        fname = img_path.name
        name_no_ext = img_path.stem
        
        # Progress bar sederhana
        progress = i / len(image_files) * 100
        elapsed = time.time() - start_time
        avg_time = elapsed / i if i > 0 else 0
        eta = avg_time * (len(image_files) - i)
        
        print(f"  [{i:4d}/{len(image_files)}] ({progress:5.1f}%) "
              f"ETA: {eta:5.1f}s | {fname}", end="")
        
        try:
            result = process_single_image(
                str(img_path), model, device, img_size, min_size=min_size
            )
            
            if result is None:
                print(f" [FAIL] (gagal baca)")
                error_count += 1
                continue
            
            # Simpan hasil masked (gambar asli yang sudah di-crop paru-parunya)
            masked_path = masked_dir / f"{name_no_ext}.png"
            cv2.imwrite(str(masked_path), result["masked"])
            
            # Simpan mask (binary hitam-putih)
            if save_mask:
                mask_path = mask_dir / f"{name_no_ext}_mask.png"
                cv2.imwrite(str(mask_path), result["mask"])
            
            # Simpan overlay (gambar asli + mask hijau semi-transparan)
            if save_overlay:
                overlay = result["original"].copy()
                if len(overlay.shape) == 2:
                    overlay = cv2.cvtColor(overlay, cv2.COLOR_GRAY2BGR)
                
                # Buat overlay hijau di area paru
                green_overlay = np.zeros_like(overlay)
                green_overlay[:, :, 1] = result["mask"]  # channel hijau
                overlay = cv2.addWeighted(overlay, 0.7, green_overlay, 0.3, 0)
                
                overlay_path = overlay_dir / f"{name_no_ext}_overlay.png"
                cv2.imwrite(str(overlay_path), overlay)
            
            print(f" [OK]")
            success_count += 1
            
        except Exception as e:
            print(f" [FAIL] Error: {e}")
            error_count += 1
    
    # ---- Summary ----
    total_time = time.time() - start_time
    
    print(f"\n{'=' * 65}")
    print(f"  SELESAI!")
    print(f"{'=' * 65}")
    print(f"  Berhasil  : {success_count}/{len(image_files)} gambar")
    if error_count > 0:
        print(f"  Gagal     : {error_count} gambar")
    print(f"  Waktu     : {total_time:.1f} detik ({total_time/60:.1f} menit)")
    if success_count > 0:
        print(f"  Rata-rata : {total_time/success_count:.2f} detik/gambar")
    print(f"  Output    : {output_dir}")
    print(f"{'=' * 65}")


# ==================== MAIN ====================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Batch Lung Masking — Proses semua gambar X-ray dalam folder",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Contoh penggunaan:
  python batch_masking.py --input_dir "Silicodata_Updated_Feb2025/set_A_folder/train_images/folder_normal"
  python batch_masking.py --input_dir "path/ke/folder" --model best_model.pth
  python batch_masking.py --input_dir "path/ke/folder" --min_size 800 --save_overlay
        """
    )
    
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Path ke folder berisi gambar X-ray yang akan di-masking"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="best_model.pth",
        help="Path ke file model .pth (default: best_model.pth)"
    )
    parser.add_argument(
        "--output_base",
        type=str,
        default="output",
        help="Folder base untuk output (default: output/)"
    )
    parser.add_argument(
        "--min_size",
        type=int,
        default=500,
        help="Ukuran minimum komponen (piksel) yang dipertahankan (default: 500)"
    )
    parser.add_argument(
        "--no_mask",
        action="store_true",
        help="Jangan simpan file mask terpisah"
    )
    parser.add_argument(
        "--save_overlay",
        action="store_true",
        help="Simpan juga overlay (gambar + mask hijau semi-transparan)"
    )
    
    args = parser.parse_args()
    
    batch_masking(
        input_dir=args.input_dir,
        model_path=args.model,
        output_base_dir=args.output_base,
        min_size=args.min_size,
        save_mask=not args.no_mask,
        save_overlay=args.save_overlay,
    )
