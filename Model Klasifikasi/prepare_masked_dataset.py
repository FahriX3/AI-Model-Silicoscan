import sys
import os
import time
import cv2
import torch
from pathlib import Path

# Tambahkan folder 'AI Masking' ke path agar bisa import dari sana
sys.path.append(os.path.join(os.path.dirname(__file__), "AI Masking"))
from batch_masking import process_single_image, load_model

def prepare_dataset():
    input_base_dir = Path("Silicodata_Updated_Feb2025/set_A_folder")
    output_base_dir = Path("dataset_masked_setA")
    model_path = Path("AI Masking/best_model.pth")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    model, img_size = load_model(str(model_path), device)
    
    splits = ["train_images", "test_images"]
    classes = ["folder_STB", "folder_TB", "folder_normal", "folder_silicosis"]
    
    total_images = 0
    processed_count = 0
    error_count = 0
    start_time = time.time()
    
    # Hitung total gambar terlebih dahulu
    for split in splits:
        for cls in classes:
            input_dir = input_base_dir / split / cls
            if input_dir.exists():
                total_images += len([f for f in input_dir.iterdir() if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}])
                
    print(f"Total images to process: {total_images}")
    print("=" * 50)
    
    for split in splits:
        # Peta: train_images -> train, test_images -> test
        out_split = "train" if split == "train_images" else "test"
        
        for cls in classes:
            input_dir = input_base_dir / split / cls
            output_dir = output_base_dir / out_split / cls
            
            if not input_dir.exists():
                print(f"Warning: {input_dir} tidak ditemukan!")
                continue
                
            output_dir.mkdir(parents=True, exist_ok=True)
            
            image_files = sorted([f for f in input_dir.iterdir() if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}])
            
            for img_path in image_files:
                processed_count += 1
                out_path = output_dir / f"{img_path.stem}.png"
                
                # Skip jika sudah pernah di proses (fitur resumeable)
                if out_path.exists():
                    print(f"[{processed_count}/{total_images}] Skip (sudah ada): {split}/{cls}/{img_path.name}")
                    continue
                    
                print(f"[{processed_count}/{total_images}] Proses: {split}/{cls}/{img_path.name} ... ", end="", flush=True)
                
                try:
                    result = process_single_image(str(img_path), model, device, img_size, min_size=500)
                    if result is None:
                        print("FAIL (gagal baca)")
                        error_count += 1
                    else:
                        cv2.imwrite(str(out_path), result["masked"])
                        print("OK")
                except Exception as e:
                    print(f"FAIL Error: {e}")
                    error_count += 1
                    
    total_time = time.time() - start_time
    print("\n" + "=" * 50)
    print("SELESAI!")
    print(f"Berhasil: {processed_count - error_count} / {total_images}")
    print(f"Gagal: {error_count}")
    print(f"Waktu Proses: {total_time:.1f} detik ({total_time/60:.1f} menit)")
    print(f"Output disimpan di: {output_base_dir.absolute()}")

if __name__ == '__main__':
    prepare_dataset()
