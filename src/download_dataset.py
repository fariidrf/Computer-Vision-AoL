"""
Download dataset PPE (helmet + vest) dari Roboflow Universe dalam format YOLO.

Kenapa Roboflow?
- Banyak dataset "PPE / safety vest helmet" sudah dianotasi (bounding box) dan
  bisa di-export langsung dalam format YOLOv8/YOLO11.
- Gratis dengan akun Roboflow (butuh API key).

Cara pakai:
    1. Buat akun gratis di https://roboflow.com, ambil API key di Settings.
    2. Cari dataset di https://universe.roboflow.com/search?q=helmet%20vest
       lalu catat: workspace, project, version.
    3. Jalankan:
        python src/download_dataset.py \
            --api-key YOUR_KEY \
            --workspace WORKSPACE \
            --project PROJECT \
            --version 1 \
            --out datasets/ppe

CATATAN PENTING tentang class:
    Banyak dataset PPE punya lebih dari 2 class (mis. Hardhat, Mask, Person,
    Safety Vest, NO-Hardhat, dll). Target proyek ini TEPAT 2 class:
        0 -> helmet
        1 -> vest
    Fungsi remap_to_two_classes() di bawah memfilter & memetakan ulang label
    agar hanya menyisakan 2 class tersebut. Sesuaikan SOURCE_CLASS_MAP dengan
    nama class dataset yang Anda pilih (lihat data.yaml bawaan dataset).
"""
import argparse
import os
import shutil
from pathlib import Path

import yaml


# ---------------------------------------------------------------------------
# Pemetaan class dataset sumber -> class target (helmet=0, vest=1)
# SESUAIKAN kunci di sebelah kiri dengan nama class pada data.yaml dataset Anda.
# Nama yang tidak ada di sini akan DIBUANG (misalnya Person, Mask, dll).
# ---------------------------------------------------------------------------
SOURCE_CLASS_MAP = {
    # variasi nama untuk HELMET -> 0
    "helmet": 0,
    "hardhat": 0,
    "hard-hat": 0,
    "hard hat": 0,
    "safety helmet": 0,
    "safety-helmet": 0,
    # variasi nama untuk VEST -> 1
    "vest": 1,
    "safety vest": 1,
    "safety-vest": 1,
    "reflective vest": 1,
}

TARGET_NAMES = {0: "helmet", 1: "vest"}


def download_from_roboflow(api_key, workspace, project, version, out_dir, fmt="yolov8"):
    """Download dataset dari Roboflow Universe."""
    from roboflow import Roboflow

    rf = Roboflow(api_key=api_key)
    proj = rf.workspace(workspace).project(project)
    dataset = proj.version(version).download(fmt, location=out_dir)
    print(f"[OK] Dataset di-download ke: {dataset.location}")
    return dataset.location


def _read_source_names(dataset_dir):
    """Baca nama class dari data.yaml bawaan dataset Roboflow."""
    yaml_path = Path(dataset_dir) / "data.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"Tidak menemukan {yaml_path}")
    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)
    names = cfg.get("names", [])
    # names bisa list atau dict
    if isinstance(names, dict):
        return {int(k): v for k, v in names.items()}
    return {i: n for i, n in enumerate(names)}


def remap_to_two_classes(dataset_dir):
    """
    Memetakan ulang semua file label (.txt) agar hanya berisi 2 class:
    helmet(0) dan vest(1). Baris dengan class yang tidak dikenal dibuang.
    """
    dataset_dir = Path(dataset_dir)
    source_names = _read_source_names(dataset_dir)
    print(f"[INFO] Class asli dataset: {source_names}")

    # bangun peta: index_lama -> index_baru
    old_to_new = {}
    for old_idx, name in source_names.items():
        key = str(name).strip().lower()
        if key in SOURCE_CLASS_MAP:
            old_to_new[old_idx] = SOURCE_CLASS_MAP[key]
    if not old_to_new:
        raise ValueError(
            "Tidak ada class sumber yang cocok dengan SOURCE_CLASS_MAP. "
            "Edit SOURCE_CLASS_MAP sesuai nama class dataset Anda."
        )
    print(f"[INFO] Peta remap (idx_lama -> idx_baru): {old_to_new}")

    # proses semua folder labels
    label_files = list(dataset_dir.rglob("labels/*.txt"))
    kept_lines = 0
    for lf in label_files:
        new_lines = []
        for line in lf.read_text().splitlines():
            parts = line.split()
            if not parts:
                continue
            old_cls = int(parts[0])
            if old_cls in old_to_new:
                parts[0] = str(old_to_new[old_cls])
                new_lines.append(" ".join(parts))
        lf.write_text("\n".join(new_lines) + ("\n" if new_lines else ""))
        kept_lines += len(new_lines)
    print(f"[OK] Remap selesai. {len(label_files)} file label, {kept_lines} anotasi dipertahankan.")

    # tulis ulang data.yaml dengan 2 class
    _write_two_class_yaml(dataset_dir)


def _write_two_class_yaml(dataset_dir):
    dataset_dir = Path(dataset_dir)
    cfg = {
        "path": str(dataset_dir.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "names": TARGET_NAMES,
        "nc": 2,
    }
    out = dataset_dir / "data.yaml"
    with open(out, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"[OK] data.yaml (2 class) ditulis ke: {out}")


def main():
    ap = argparse.ArgumentParser(description="Download & siapkan dataset PPE 2-class")
    ap.add_argument("--api-key", required=True, help="Roboflow API key")
    ap.add_argument("--workspace", required=True, help="Roboflow workspace slug")
    ap.add_argument("--project", required=True, help="Roboflow project slug")
    ap.add_argument("--version", type=int, default=1, help="Versi dataset")
    ap.add_argument("--out", default="datasets/ppe", help="Folder output")
    ap.add_argument("--format", default="yolov8", help="Format export (yolov8)")
    ap.add_argument("--no-remap", action="store_true",
                    help="Lewati langkah remap ke 2 class")
    args = ap.parse_args()

    location = download_from_roboflow(
        args.api_key, args.workspace, args.project, args.version, args.out, args.format
    )
    if not args.no_remap:
        remap_to_two_classes(location)
    print("\n[SELESAI] Dataset siap untuk training. Gunakan data.yaml di:", location)


if __name__ == "__main__":
    main()
