"""
Evaluasi model YOLO hasil training pada split validasi/test.

Menampilkan metrik: mAP50, mAP50-95, precision, recall (keseluruhan & per-class).

Cara pakai:
    python src/evaluate.py --weights runs/detect/ppe_helmet_vest/weights/best.pt \
        --data datasets/ppe/data.yaml --split val
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser(description="Evaluasi model YOLO (helmet & vest)")
    ap.add_argument("--weights", required=True, help="Path ke best.pt")
    ap.add_argument("--data", default="datasets/ppe/data.yaml")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=0)
    args = ap.parse_args()

    model = YOLO(args.weights)
    metrics = model.val(data=args.data, split=args.split,
                        imgsz=args.imgsz, device=args.device)

    print("\n=========== HASIL EVALUASI ===========")
    print(f"mAP50-95 (keseluruhan): {metrics.box.map:.4f}")
    print(f"mAP50    (keseluruhan): {metrics.box.map50:.4f}")
    print(f"Precision (rata-rata) : {metrics.box.mp:.4f}")
    print(f"Recall    (rata-rata) : {metrics.box.mr:.4f}")

    # metrik per-class
    print("\n--- Per class ---")
    names = model.names
    for i, c in enumerate(metrics.box.ap_class_index):
        print(f"  {names[int(c)]:<10} | mAP50-95={metrics.box.maps[int(c)]:.4f}")
    print("======================================")


if __name__ == "__main__":
    main()
