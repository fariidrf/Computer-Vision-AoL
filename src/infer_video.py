"""
Inferensi model YOLO (helmet + vest) pada sebuah video.

Menghasilkan video baru dengan bounding box + label, dan mencetak ringkasan
jumlah deteksi per class.

Cara pakai:
    python src/infer_video.py \
        --weights runs/detect/ppe_helmet_vest/weights/best.pt \
        --source test_video.mp4 \
        --out output_annotated.mp4 \
        --conf 0.35
"""
import argparse
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser(description="Inferensi YOLO pada video (helmet & vest)")
    ap.add_argument("--weights", required=True, help="Path ke best.pt")
    ap.add_argument("--source", required=True, help="Path video input (mp4/avi/...)")
    ap.add_argument("--out", default="output_annotated.mp4", help="Path video output")
    ap.add_argument("--conf", type=float, default=0.35,
                    help="Ambang confidence minimal")
    ap.add_argument("--iou", type=float, default=0.5, help="Ambang IoU NMS")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=0)
    args = ap.parse_args()

    model = YOLO(args.weights)
    names = model.names

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise FileNotFoundError(f"Tidak bisa membuka video: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.out, fourcc, fps, (w, h))

    counts = Counter()
    frame_idx = 0
    print(f"[INFO] Memproses {total} frame ({w}x{h} @ {fps:.1f} fps)...")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        # inferensi 1 frame
        results = model.predict(
            frame, conf=args.conf, iou=args.iou,
            imgsz=args.imgsz, device=args.device, verbose=False
        )
        r = results[0]
        for c in r.boxes.cls.tolist():
            counts[names[int(c)]] += 1

        # gambar bounding box + label ke frame
        annotated = r.plot()
        writer.write(annotated)

        if frame_idx % 50 == 0:
            print(f"  ... {frame_idx}/{total} frame")

    cap.release()
    writer.release()

    print("\n[SELESAI] Video hasil disimpan ke:", args.out)
    print("Ringkasan deteksi (total kotak di seluruh frame):")
    for cls_name, n in counts.items():
        print(f"  {cls_name:<10}: {n}")
    if not counts:
        print("  (tidak ada objek terdeteksi — coba turunkan --conf)")


if __name__ == "__main__":
    main()
