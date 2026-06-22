"""
dataset.py — Dataset & Pre-processing untuk Segmentasi Paru-Paru
================================================================
Class LungDataset yang menangani:
1. Loading pasangan image-mask dari folder
2. Pre-processing: Resize, CLAHE, Normalize
3. Augmentasi opsional (flip, rotation)
4. Konversi ke PyTorch tensor
"""

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class LungDataset(Dataset):
    """
    Dataset untuk pasangan gambar X-ray dan mask paru-paru.

    Args:
        image_dir (str): Path ke folder gambar X-ray
        mask_dir (str): Path ke folder mask paru-paru
        img_size (int): Ukuran output gambar (square). Default: 256
        augment (bool): Aktifkan augmentasi data. Default: False
        clahe_clip (float): CLAHE clip limit. Default: 2.0
    """

    def __init__(self, image_dir, mask_dir, img_size=256, augment=False, clahe_clip=2.0, filenames=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.img_size = img_size
        self.augment = augment
        self.clahe_clip = clahe_clip

        # Cari pasangan image-mask yang nama filenya cocok
        self.image_filenames = []
        self.mask_filenames = []

        if filenames is None:
            image_files = set(os.listdir(image_dir))
            mask_files = set(os.listdir(mask_dir))
            matched_files = sorted(list(image_files & mask_files))
        else:
            matched_files = filenames

        for fname in matched_files:
            img_path = os.path.join(image_dir, fname)
            mask_path = os.path.join(mask_dir, fname)
            # Pastikan file bisa dibaca
            if os.path.isfile(img_path) and os.path.isfile(mask_path):
                self.image_filenames.append(img_path)
                self.mask_filenames.append(mask_path)

        print(f"[Dataset] Ditemukan {len(self.image_filenames)} pasangan image-mask (Augment: {self.augment})")

    def __len__(self):
        return len(self.image_filenames)

    def preprocess_image(self, image):
        """
        Pre-processing pipeline untuk gambar X-ray:
        1. Resize ke ukuran target
        2. CLAHE untuk enhancement kontras (acak jika augment=True)
        3. Normalize ke [0, 1]
        """
        # Step 1: Resize
        image = cv2.resize(image, (self.img_size, self.img_size),
                           interpolation=cv2.INTER_LINEAR)

        # Step 2: CLAHE — memperjelas tekstur paru-paru
        clip_limit = self.clahe_clip
        if self.augment:
            # Kontras acak pada CLAHE: clip limit acak antara 1.0 s.d 3.0
            clip_limit = np.random.uniform(1.0, 3.0)
            
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        image = clahe.apply(image)

        # Step 3: Normalize ke [0, 1]
        image = image.astype(np.float32) / 255.0

        # Convert ke tensor (1, H, W)
        image = torch.from_numpy(image).unsqueeze(0)

        return image

    def preprocess_mask(self, mask):
        """
        Pre-processing mask paru-paru:
        1. Resize
        2. Threshold ke binary (0 atau 1)
        """
        # Resize (NEAREST untuk mask agar tetap binary sharp)
        mask = cv2.resize(mask, (self.img_size, self.img_size),
                           interpolation=cv2.INTER_NEAREST)

        # Threshold: > 127 = paru-paru (1), sisanya = background (0)
        mask = (mask > 127).astype(np.float32)

        # Convert ke tensor (1, H, W)
        mask = torch.from_numpy(mask).unsqueeze(0)

        return mask

    def apply_position_augmentation(self, image, mask):
        """
        Rotasi, skala, dan translasi acak yang sinkron menggunakan OpenCV
        untuk menghindari distorsi bentuk anatomis yang tidak realistis.
        """
        h, w = image.shape[:2]
        
        # Rotasi acak ringan (-10 s.d +10 derajat)
        angle = np.random.uniform(-10, 10)
        
        # Zoom acak ringan (0.95 s.d 1.05)
        scale = np.random.uniform(0.95, 1.05)
        
        # Pergeseran acak (maksimal 5% dari lebar/tinggi)
        tx = np.random.uniform(-0.05, 0.05) * w
        ty = np.random.uniform(-0.05, 0.05) * h
        
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        M[0, 2] += tx
        M[1, 2] += ty
        
        # Warp affine secara sinkron
        image_aug = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        mask_aug = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        
        return image_aug, mask_aug

    def apply_intensity_and_flip_augmentation(self, image, mask):
        """
        Augmentasi intensitas piksel (kontras & kecerahan acak) dan flip horizontal.
        Tidak ada flip vertikal karena secara medis foto dada X-ray tidak terbalik secara vertikal.
        """
        # Random Horizontal Flip (50% chance)
        if np.random.random() > 0.5:
            image = torch.flip(image, dims=[2])
            mask = torch.flip(mask, dims=[2])

        # Random contrast adjustment: kontras acak (faktor 0.8 s.d 1.2)
        if np.random.random() > 0.5:
            factor = np.random.uniform(0.8, 1.2)
            image = torch.clamp((image - 0.5) * factor + 0.5, 0.0, 1.0)

        # Random brightness adjustment: kecerahan acak (-0.1 s.d 0.1)
        if np.random.random() > 0.5:
            brightness = np.random.uniform(-0.1, 0.1)
            image = torch.clamp(image + brightness, 0.0, 1.0)

        return image, mask

    def __getitem__(self, idx):
        # Load image dan mask
        image = cv2.imread(self.image_filenames[idx], cv2.IMREAD_UNCHANGED)
        mask = cv2.imread(self.mask_filenames[idx], cv2.IMREAD_UNCHANGED)

        if image is None:
            raise FileNotFoundError(f"Gagal membaca image: {self.image_filenames[idx]}")
        if mask is None:
            raise FileNotFoundError(f"Gagal membaca mask: {self.mask_filenames[idx]}")

        # Konversi ke grayscale terlebih dahulu agar dimensi konsisten
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if len(mask.shape) == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

        # 1. Augmentasi Posisi (numpy level) sebelum resize
        if self.augment:
            image, mask = self.apply_position_augmentation(image, mask)

        # 2. Pre-processing (Resize, CLAHE, Normalize)
        image = self.preprocess_image(image)
        mask = self.preprocess_mask(mask)

        # 3. Augmentasi Intensitas & Flip (tensor level)
        if self.augment:
            image, mask = self.apply_intensity_and_flip_augmentation(image, mask)

        return image, mask


# ==================== TEST ====================
if __name__ == "__main__":
    # Quick test dengan data yang ada
    IMAGE_DIR = r"Silicodata_Updated_Feb2025\set_B_folder\set_B_images"
    MASK_DIR = r"Silicodata_Updated_Feb2025\set_B_folder\set_B_masks"

    if os.path.exists(IMAGE_DIR) and os.path.exists(MASK_DIR):
        # Test dataset dengan augmentasi aktif
        dataset = LungDataset(IMAGE_DIR, MASK_DIR, img_size=512, augment=True)
        print(f"Total samples: {len(dataset)}")

        if len(dataset) > 0:
            img, msk = dataset[0]
            print(f"Image shape: {img.shape}, dtype: {img.dtype}")
            print(f"Mask shape:  {msk.shape}, dtype: {msk.dtype}")
            print(f"Image range: [{img.min():.3f}, {img.max():.3f}]")
            print(f"Mask unique:  {msk.unique().tolist()}")
    else:
        print("[Test] Folder dataset tidak ditemukan di local path default.")

