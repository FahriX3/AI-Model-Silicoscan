# AI Masking Paru-Paru (Lung Segmentation)

Selamat datang di modul **AI Masking Paru-Paru**.
AI ini dikembangkan secara khusus untuk mendeteksi letak paru-paru pada gambar X-Ray mentah (Raw X-Ray) dan menghapus area di luar paru-paru (seperti tulang, bahu, jantung, dan perut) menjadi hitam pekat (Masking).

Dengan menghilangkan area-area tidak relevan, model deteksi penyakit lanjutan (seperti YOLO atau RT-DETR) dapat mencapai tingkat presisi klinis yang sangat tinggi tanpa mengalami halusinasi di area non-paru.

---

## 🧠 Arsitektur Model

Model ini menggunakan arsitektur **U-Net** dengan tulang punggung (**Backbone**) **ResNet-34**.
U-Net adalah standar emas (Gold Standard) dalam dunia *Medical Image Segmentation* berkat mekanisme *Skip Connections* yang dimilikinya.

- **Encoder**: ResNet-34 (Pre-trained pada ImageNet). Berfungsi untuk mengekstrak fitur gambar dari yang paling kasar hingga yang paling detail (tepi tulang, tulang rusuk, dll).
- **Decoder**: Blok *Upsampling* khusus yang dibangun untuk mengembalikan resolusi gambar ke ukuran aslinya.
- **Fungsi Loss**: Kombinasi **BCE (Binary Cross Entropy) + Dice Loss**, yang memaksa AI untuk sangat teliti dalam menggambar garis tepi paru-paru.
- **Akurasi Validasi (Dice Score)**: Mencapai `~98%` akurasi kecocokan dengan kunci jawaban asli dokter.

---

## 📂 Struktur Folder Ini

Folder ini dirancang **Sangat Portabel**. Anda bisa menyalin (Copy-Paste) seluruh folder ini ke *Flashdisk* atau komputer mana saja, dan Anda langsung bisa menggunakannya!

| Nama File | Deskripsi |
| :--- | :--- |
| `best_model.pth` | File Bobot (Weights) Model. **Ini adalah otak utamanya.** Jangan dihapus! |
| `model.py` | Definisi struktur jaringan saraf tiruan (U-Net + ResNet34). Dipakai oleh semua script lain. |
| `inference.py` | Script untuk melakukan Masking pada **1 Gambar Saja**. |
| `batch_masking.py` | Script untuk melakukan Masking massal pada **1 Folder Sekaligus**. |
| `train.py` | Script *training* (bekas pelatihan). Gunakan ini kalau mau ngelatih ulang AI Masking. |
| `dataset.py` | Script yang dipakai oleh `train.py` untuk menyiapkan datanya. |

---

## 🚀 Cara Penggunaan

Pastikan Anda sudah menginstall library wajib:
```bash
pip install torch torchvision opencv-python numpy
```

### 1. Masking 1 Gambar Saja
Buka terminal di dalam folder ini, lalu jalankan:
```bash
python inference.py --image path/to/gambar_xray.jpg --output hasil_masking.jpg
```
Script ini akan membaca `best_model.pth` dan mengeluarkan gambar paru-paru yang sudah di-mask.

### 2. Masking Massal (1 Folder Penuh)
Kalau Anda punya folder berisi ribuan gambar mentah dan mau dimasking semua otomatis, jalankan:
```bash
python batch_masking.py --input_dir path/to/folder_mentah --output_dir path/to/folder_hasil
```
Script ini sangat pintar, dia otomatis membuang gambar yang dianggap terlalu rusak/hancur (Gagal Masking).

### 3. Training Ulang (Optional)
Kalau suatu saat Anda punya dataset *Ground Truth Mask* tambahan dan mau ngelatih AI ini supaya lebih pintar lagi:
```bash
python train.py --image_dir path/to/images --mask_dir path/to/masks --batch_size 16 --epochs 150
```

---
> **Developer Note**:
> AI Masking ini adalah salah satu komponen *Game Changer* yang mengantarkan kita ke akurasi tinggi pada model Deteksi Penyakit RT-DETR V8 Experimental. Rawat baik-baik! 🍻
