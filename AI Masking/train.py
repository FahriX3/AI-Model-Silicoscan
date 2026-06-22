"""
train.py — Script Training U-Net untuk Segmentasi Paru-Paru (RTX Optimized)
"""

import os
import argparse
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from model import UNet, UNetResNet34
from dataset import LungDataset

# ==================== LOSS FUNCTIONS ====================
class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, predictions, targets):
        predictions = torch.sigmoid(predictions)
        # Hitung Dice per gambar di dalam batch lalu dirata-rata
        predictions = predictions.view(predictions.size(0), -1)
        targets = targets.view(targets.size(0), -1)
        intersection = (predictions * targets).sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (
            predictions.sum(dim=1) + targets.sum(dim=1) + self.smooth
        )
        return 1.0 - dice.mean()

class BCEDiceLoss(nn.Module):
    def __init__(self):
        super(BCEDiceLoss, self).__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

    def forward(self, predictions, targets):
        return self.bce(predictions, targets) + self.dice(predictions, targets)

# ==================== METRICS ====================
def dice_coefficient(predictions, targets, threshold=0.5):
    predictions = torch.sigmoid(predictions)
    predictions = (predictions > threshold).float()
    smooth = 1.0
    intersection = (predictions * targets).sum()
    dice = (2.0 * intersection + smooth) / (
        predictions.sum() + targets.sum() + smooth
    )
    return dice.item()

def iou_score(predictions, targets, threshold=0.5):
    predictions = torch.sigmoid(predictions)
    predictions = (predictions > threshold).float()
    smooth = 1.0
    intersection = (predictions * targets).sum()
    union = predictions.sum() + targets.sum() - intersection
    iou = (intersection + smooth) / (union + smooth)
    return iou.item()

# ==================== TRAINING DENGAN AMP ====================
def train_one_epoch(model, dataloader, criterion, optimizer, scaler, device):
    model.train()
    total_loss = 0.0
    total_dice = 0.0

    for images, masks in dataloader:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()

        # Gunakan autocast (AMP) biar komputasi jalan di presisi FP16 (ngebut & hemat VRAM)
        with torch.amp.autocast('cuda'):
            outputs = model(images)
            loss = criterion(outputs, masks)

        # Backward pass pakai scaler
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        # Harus disable gradient saat hitung metrik agar tidak nyedot memory
        with torch.no_grad():
            total_dice += dice_coefficient(outputs, masks)

    avg_loss = total_loss / len(dataloader)
    avg_dice = total_dice / len(dataloader)
    return avg_loss, avg_dice

def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0

    with torch.no_grad():
        for images, masks in dataloader:
            images = images.to(device)
            masks = masks.to(device)

            with torch.amp.autocast('cuda'):
                outputs = model(images)
                loss = criterion(outputs, masks)

            total_loss += loss.item()
            total_dice += dice_coefficient(outputs, masks)
            total_iou += iou_score(outputs, masks)

    avg_loss = total_loss / len(dataloader)
    avg_dice = total_dice / len(dataloader)
    avg_iou = total_iou / len(dataloader)
    return avg_loss, avg_dice, avg_iou

# ==================== MAIN PIPELINE ====================
def main(args):
    print("=" * 60)
    print("  LUNG SEGMENTATION — U-Net Training (RTX Optimized)")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Config]")
    print(f"  Device:     {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'})")
    print(f"  Image size: {args.img_size}x{args.img_size}")
    print(f"  Epochs:     {args.epochs} (Max)")
    print(f"  Batch size: {args.batch_size}")
    print(f"  LR:         {args.lr}")

    # Cocokkan pasangan file gambar-mask secara langsung untuk split
    image_files = set(os.listdir(args.image_dir))
    mask_files = set(os.listdir(args.mask_dir))
    matched_files = sorted(list(image_files & mask_files))

    if len(matched_files) == 0:
        print("[ERROR] Tidak ada pasangan image-mask yang ditemukan!")
        return

    # Split dataset secara manual menggunakan random seed 42
    import random
    random.seed(42)
    random.shuffle(matched_files)

    total = len(matched_files)
    train_size = int(0.8 * total)
    train_filenames = matched_files[:train_size]
    val_filenames = matched_files[train_size:]

    # Train dataset dengan augmentasi aktif
    train_dataset = LungDataset(
        image_dir=args.image_dir,
        mask_dir=args.mask_dir,
        img_size=args.img_size,
        augment=True,
        filenames=train_filenames,
    )

    # Validation dataset tanpa augmentasi
    val_dataset = LungDataset(
        image_dir=args.image_dir,
        mask_dir=args.mask_dir,
        img_size=args.img_size,
        augment=False,
        filenames=val_filenames,
    )

    # num_workers=2 agar data ditarik ke GPU lebih cepat
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=2, pin_memory=True, persistent_workers=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=2, pin_memory=True, persistent_workers=True
    )

    # Muat model sesuai model_type
    if args.model_type == "resnet34":
        model = UNetResNet34(out_channels=1, pretrained=True).to(device)
        print(f"\n[Model] U-Net ResNet-34 Backbone loaded")
    else:
        model = UNet(in_channels=1, out_channels=1).to(device)
        print(f"\n[Model] Standard U-Net loaded")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    criterion = BCEDiceLoss()
    # Ganti Adam dengan AdamW (Weight Decay 1e-4) untuk akurasi generalisasi yang lebih baik
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=7, factor=0.5
    )
    
    # Inisialisasi AMP Scaler
    scaler = torch.amp.GradScaler('cuda')

    best_dice = 0.0
    best_epoch = 0
    patience_counter = 0  # Untuk Early Stopping
    
    save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_model.pth")
    print(f"\n[Training] Model akan disimpan ke: {save_path}")
    print("-" * 75)
    print(f"{'Epoch':>5} | {'Train Loss':>10} | {'Train Dice':>10} | "
          f"{'Val Loss':>9} | {'Val Dice':>9} | {'Val IoU':>8} | {'LR':>10}")
    print("-" * 75)

    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss, train_dice = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device
        )
        val_loss, val_dice, val_iou = validate(
            model, val_loader, criterion, device
        )

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_dice)

        print(
            f"{epoch:>5} | {train_loss:>10.4f} | {train_dice:>10.4f} | "
            f"{val_loss:>9.4f} | {val_dice:>9.4f} | {val_iou:>8.4f} | "
            f"{current_lr:>10.6f}"
        )

        # Logika Save Model & Early Stopping
        if val_dice > best_dice:
            best_dice = val_dice
            best_epoch = epoch
            patience_counter = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_dice": val_dice,
                    "val_iou": val_iou,
                    "img_size": args.img_size,
                    "model_type": args.model_type,
                },
                save_path,
            )
            print(f"       * Model terbaik baru disimpan! (Dice: {val_dice:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\n[!] Early stopping di-trigger pada epoch {epoch}. Val Dice tidak naik selama {args.patience} epoch.")
                break

    elapsed = time.time() - start_time
    print("\n" + "=" * 60)
    print(f"  Training selesai dalam {elapsed:.1f} detik ({elapsed/60:.1f} menit)")
    print(f"  Best Dice: {best_dice:.4f} pada epoch {best_epoch}")
    print("=" * 60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", type=str, default=os.path.join("Silicodata_Updated_Feb2025", "set_B_folder", "set_B_images"))
    parser.add_argument("--mask_dir", type=str, default=os.path.join("Silicodata_Updated_Feb2025", "set_B_folder", "set_B_masks"))
    # Default dinaikkan untuk memaksimalkan VRAM 16GB
    parser.add_argument("--img_size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=16) 
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--patience", type=int, default=20, help="Batas epoch sebelum early stopping")
    parser.add_argument("--model_type", type=str, choices=["unet", "resnet34"], default="resnet34", help="Arsitektur model: 'unet' atau 'resnet34'")
    
    args = parser.parse_args()
    main(args)