"""
Training model YOLO untuk deteksi PPE (helmet + vest, 2 class).

Cara pakai:
    python src/train.py --data datasets/ppe/data.yaml --epochs 100 --imgsz 640 --model yolov8s.pt

Saran model (trade-off kecepatan vs akurasi):
    yolov8n.pt / yolo11n.pt  -> paling cepat, akurasi paling rendah (bagus untuk uji cepat)
    yolov8s.pt / yolo11s.pt  -> keseimbangan bagus (REKOMENDASI untuk mulai)
    yolov8m.pt / yolo11m.pt  -> lebih akurat, butuh GPU lebih kuat

Tips:
    - Mulai dari bobot pretrained (COCO) agar konvergen lebih cepat (transfer learning).
    - Di Colab GPU T4: yolov8s 100 epoch pada ~1-2 ribu gambar biasanya masih wajar.
    - Pantau mAP50-95 pada validasi; hentikan jika sudah plateau (patience).
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser(description="Train YOLO untuk deteksi helmet & vest")
    ap.add_argument("--data", default="datasets/ppe/data.yaml",
                    help="Path ke data.yaml")
    ap.add_argument("--model", default="yolov8s.pt",
                    help="Bobot awal (pretrained), mis. yolov8s.pt atau yolo11s.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16,
                    help="Batch size (-1 untuk auto sesuai VRAM)")
    ap.add_argument("--patience", type=int, default=20,
                    help="Early stopping: berhenti jika tidak membaik N epoch")
    ap.add_argument("--name", default="ppe_helmet_vest",
                    help="Nama run (folder output di runs/detect/)")
    ap.add_argument("--device", default=0,
                    help="GPU id (0) atau 'cpu'")
    args = ap.parse_args()

    # muat model pretrained -> transfer learning
    model = YOLO(args.model)

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        name=args.name,
        device=args.device,
        plots=True,          # simpan grafik hasil training
    )

    print("\n[SELESAI] Training selesai.")
    print("Bobot terbaik ada di:", f"runs/detect/{args.name}/weights/best.pt")
    print("Grafik & metrik:", f"runs/detect/{args.name}/")
    return results


if __name__ == "__main__":
    main()
