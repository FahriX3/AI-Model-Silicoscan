from ultralytics import YOLO


def main():
    print("Mulai inisialisasi model YOLO11s...")
    model = YOLO("yolo11s.pt")

    print("Mulai proses training dengan dataset Set B v2 (3 Kelas)...")
    model.train(
        data=r"C:\Users\fahri\Desktop\Medis 2\set_B_yolo_dataset\data.yaml",
        project="YOLO11_Silicosis_SetB",
        name="train_run2_small_640_full",

        imgsz=640,
        epochs=300,
        batch=-1,
        device=0,
        amp=True,

        optimizer="AdamW",
        lr0=0.0005,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=5,
        cos_lr=True,
        patience=60,

        freeze=0,
        cache=True,

        mosaic=0.10,
        close_mosaic=40,
        mixup=0.0,
        copy_paste=0.0,

        degrees=0.0,
        translate=0.05,
        scale=0.15,
        shear=0.0,
        perspective=0.0,
        fliplr=0.0,
        flipud=0.0,

        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
    )


if __name__ == "__main__":
    main()