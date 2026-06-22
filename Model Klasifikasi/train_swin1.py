import os
import time
import copy
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, f1_score, accuracy_score

def get_save_dir(project="runs/swin1", name="exp"):
    os.makedirs(project, exist_ok=True)
    base = os.path.join(project, name)
    if not os.path.exists(base):
        os.makedirs(base, exist_ok=True)
        return base
    for i in range(2, 10000):
        save_dir = os.path.join(project, f"{name}{i}")
        if not os.path.exists(save_dir):
            os.makedirs(save_dir, exist_ok=True)
            return save_dir
    raise RuntimeError("Tidak bisa membuat folder eksperimen baru.")

def train_model():
    data_dir = 'dataset_masked_setA'
    num_epochs = 30
    batch_size = 32
    
    save_dir = get_save_dir()
    print(f"📁 Output eksperimen akan disimpan di: {save_dir}")
    
    # 1. Setup Data Augmentation & Normalization
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'test': transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    # 2. Dataset & DataLoaders
    image_datasets = {x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x]) for x in ['train', 'test']}
    
    dataloaders = {
        'train': DataLoader(image_datasets['train'], batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True),
        'test': DataLoader(image_datasets['test'], batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True)
    }
    
    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'test']}
    class_names = image_datasets['train'].classes

    with open(os.path.join(save_dir, "class_names.json"), "w") as f:
        json.dump({"class_names": class_names}, f, indent=2)

    # Print Info Sistem & Dataset
    print(f"=====================================")
    print(f"🚀 SWIN TRANSFORMER FINE-TUNING")
    print(f"=====================================")
    print(f"Classes        : {class_names}")
    print(f"Train Dataset  : {dataset_sizes['train']} images")
    print(f"Test Dataset   : {dataset_sizes['test']} images")
    print(f"Batch Size     : {batch_size}")

    # Setup Device GPU
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device         : {device}")
    if torch.cuda.is_available():
        print(f"GPU Name       : {torch.cuda.get_device_name(0)}")
    print(f"=====================================\n")

    # 3. Load Pre-trained Swin Transformer V2 Tiny
    print("Loading pre-trained Swin_V2_T model...")
    model = models.swin_v2_t(weights=models.Swin_V2_T_Weights.DEFAULT)
    
    # Modify the classification head for your classes
    num_ftrs = model.head.in_features
    model.head = nn.Linear(num_ftrs, len(class_names))
    model = model.to(device)

    # 4. Optimizer, Criterion, & Scheduler
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    # History tracking
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    best_f1 = 0.0
    best_epoch = 0
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    train_f1s, val_f1s = [], []

    # 5. Training Loop
    since = time.time()
    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        print('-' * 25)

        for phase in ['train', 'test']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            all_preds = []
            all_labels = []

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

            if phase == 'train':
                scheduler.step()

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = accuracy_score(all_labels, all_preds)
            epoch_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)

            print(f'[{phase.upper()}] Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f} | F1: {epoch_f1:.4f}')

            if phase == 'train':
                train_losses.append(epoch_loss)
                train_accs.append(epoch_acc)
                train_f1s.append(epoch_f1)
            else:
                val_losses.append(epoch_loss)
                val_accs.append(epoch_acc)
                val_f1s.append(epoch_f1)

                # Cek jika dapet akurasi terbaik
                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_f1 = epoch_f1
                    best_epoch = epoch + 1
                    best_model_wts = copy.deepcopy(model.state_dict())
                    torch.save(best_model_wts, os.path.join(save_dir, 'best_swin_model.pth'))
                    print(f"--> 🌟 New Best Accuracy Tracked: {best_acc:.4f} (Model Saved!)")
                    
                    with open(os.path.join(save_dir, "best_metrics.json"), "w") as f:
                        json.dump({
                            "epoch": best_epoch,
                            "val_loss": epoch_loss,
                            "val_acc": best_acc,
                            "val_f1": best_f1,
                            "classes": class_names
                        }, f, indent=2)
        print()

    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best Test Acc: {best_acc:.4f}')

    # Save weights terbaik ke file setelah seluruh training beres (Lebih I/O Efficient)
    model.load_state_dict(best_model_wts)

    # 6. Final Evaluation & Metrics Generation
    print("\n" + "=" * 40)
    print("📈 FINAL EVALUATION & METRICS GENERATION")
    print("=" * 40)
    
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in dataloaders['test']:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    report = classification_report(all_labels, all_preds, target_names=class_names, zero_division=0)
    print("\nClassification Report:")
    print(report)

    # Save text report
    with open(os.path.join(save_dir, "results.txt"), "w") as f:
        f.write("SWIN TRANSFORMER FINE-TUNING\n")
        f.write("=" * 60 + "\n")
        f.write(f"Image size       : 224 (Resize 256)\n")
        f.write(f"Batch size       : {batch_size}\n")
        f.write(f"Epochs           : {num_epochs}\n")
        f.write(f"Best val acc     : {best_acc:.4f}\n")
        f.write(f"Best val f1      : {best_f1:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(report)

    # Plot Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix - Swin Transformer')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'), dpi=150)
    plt.close()
    print("✅ Saved confusion_matrix.png")

    # Plot Training Curves
    plt.figure(figsize=(12,5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss', color='blue')
    plt.plot(val_losses, label='Val Loss', color='orange')
    plt.legend()
    plt.title('Loss Curves')
    plt.grid(True, linestyle='--', alpha=0.6)

    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label='Train Acc', color='blue')
    plt.plot(val_accs, label='Val Acc', color='orange')
    plt.legend()
    plt.title('Accuracy Curves')
    plt.grid(True, linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curves.png'), dpi=150)
    plt.close()
    print("✅ Saved training_curves.png")

    # Plot F1 Curves
    plt.figure(figsize=(12,5))
    plt.plot(train_f1s, label='Train F1', color='blue')
    plt.plot(val_f1s, label='Val F1', color='orange')
    plt.legend()
    plt.title('F1 Curves')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'f1_curves.png'), dpi=150)
    plt.close()
    print("✅ Saved f1_curves.png")

    print(f"\n[OK] Semua data & visualisasi lengkap tersimpan di: {os.path.abspath(save_dir)}")

if __name__ == '__main__':
    train_model()