# Kumpulan Model AI - Medical Screening

Repositori/folder ini berisi kumpulan model kecerdasan buatan (AI) yang dikembangkan untuk sistem skrining medis. Folder ini dibagi menjadi beberapa sub-direktori berdasarkan fungsi dari masing-masing model, mulai dari prapemrosesan (masking), deteksi objek (detection), hingga klasifikasi (classification).

Berikut adalah penjelasan untuk masing-masing model yang ada di dalam folder ini:

## 1. AI Masking (`/AI Masking`)
Model ini berfungsi untuk melakukan segmentasi atau *masking* pada area citra medis yang relevan, memisahkan objek utama dari latar belakang (background) atau area yang tidak diperlukan. Proses ini sangat penting sebagai langkah pra-pemrosesan sebelum citra diumpankan ke model deteksi atau klasifikasi untuk meningkatkan akurasi.
*   **Isi Utama:**
    *   `model.py`, `dataset.py`, `train.py`: Skrip utama untuk melatih model masking menggunakan PyTorch.
    *   `inference.py`, `batch_masking.py`: Skrip untuk melakukan pengujian/inferensi dan pemrosesan masking secara massal (*batch*).
    *   `best_model.pth`: Bobot (weights) model terbaik yang sudah dilatih.

## 2. Model Deteksi (`/Model Deteksi`)
Model ini difokuskan pada deteksi objek (mencari koordinat/lokasi pasti dari suatu kelainan atau objek spesifik dalam citra medis). Model ini menggunakan arsitektur YOLO (kemungkinan YOLOv11 berdasarkan nama filenya).
*   **Isi Utama:**
    *   `prepare_setB_yolo_v2.py`: Skrip untuk mempersiapkan dan mengonversi format dataset agar sesuai dengan format yang dibutuhkan oleh YOLO.
    *   `train_yolo11_setB_v2.py`: Skrip untuk melatih model YOLO.
    *   `detect_with_masking.py`: Skrip untuk melakukan inferensi deteksi dengan menggabungkan hasil dari model *AI Masking* sebelumnya.
    *   `train_run2_small_640/`: Folder hasil pelatihan (*runs*), berisi bobot dan metrik evaluasi model.

## 3. Model Deteksi Full (`/Model Deteksi Full`)
Versi alternatif atau versi penuh dari *Model Deteksi*. Kemungkinan model ini dilatih menggunakan dataset yang lebih besar ("FULL") atau parameter yang berbeda dibandingkan model deteksi standar di atas.
*   **Isi Utama:**
    *   `prepare_setB_yolo.py`: Skrip penyiapan data.
    *   `train_yolo11_setB_v2_FULL.py`: Skrip utama untuk pelatihan model deteksi versi *Full*.
    *   `train_run2_small_640_full/`: Folder hasil pelatihan model versi *Full*.

## 4. Model Klasifikasi (`/Model Klasifikasi`)
Model yang bertugas untuk mengklasifikasikan citra medis ke dalam kategori/kelas tertentu (misalnya tingkat keparahan, jinak/ganas, dll). Model ini menggunakan arsitektur **Swin Transformer** yang terkenal tangguh untuk tugas-tugas *computer vision*.
*   **Isi Utama:**
    *   `prepare_masked_dataset.py`: Skrip untuk menyiapkan dataset klasifikasi, kemungkinan mengambil data citra yang sudah diproses oleh model masking.
    *   `train_swin1.py`: Skrip utama untuk melatih model klasifikasi berbasis Swin Transformer.
    *   `exp/`: Direktori yang menyimpan hasil eksperimen/pelatihan (seperti log dan bobot model klasifikasi).

---

## Alur Kerja Umum (Pipeline)
Berdasarkan struktur folder yang ada, alur kerja sistem AI secara keseluruhan kurang lebih adalah sebagai berikut:
1.  **Masking:** Citra medis mentah diproses terlebih dahulu oleh **AI Masking** untuk memisahkan area yang relevan.
2.  **Deteksi:** Citra yang telah di-mask (atau citra asli) dimasukkan ke **Model Deteksi** (YOLO) untuk mencari lokasi spesifik (misalnya area lesi/tumor).
3.  **Klasifikasi:** Area yang telah terdeteksi, atau keseluruhan citra yang sudah bersih, dimasukkan ke **Model Klasifikasi** (Swin Transformer) untuk mendapatkan hasil diagnosis akhir.
