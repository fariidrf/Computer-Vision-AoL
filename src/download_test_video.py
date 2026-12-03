"""
Download video test (gratis, royalty-free) untuk inferensi.

Dua cara:
  A) Pakai Pexels API (direkomendasikan, stabil) — butuh API key gratis dari
     https://www.pexels.com/api/
  B) Manual — buka link di DAFTAR_VIDEO lalu klik "Free Download" di Pexels.

Cara pakai (A):
    python src/download_test_video.py --pexels-id 8965526 --api-key YOUR_PEXELS_KEY

Daftar video yang cocok (pekerja pakai helmet & vest):
"""
import argparse
from pathlib import Path

import requests

# (id Pexels, deskripsi) — halaman: https://www.pexels.com/video/<id>/
DAFTAR_VIDEO = [
    (8965526, "Dua pekerja pakai vest & helmet jalan di lokasi konstruksi"),
    (19832500, "Grup pekerja pakai vest oranye & hard hat membangun dinding"),
    (10817415, "Pekerja dengan helm berjalan di gudang industri"),
]


def download_via_pexels_api(video_id, api_key, out_path):
    """Ambil URL file video via Pexels API lalu download."""
    headers = {"Authorization": api_key}
    url = f"https://api.pexels.com/videos/videos/{video_id}"
    resp = requests.get(url, headers=headers, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    # pilih file dengan resolusi "sedang" agar tidak terlalu besar
    files = sorted(data["video_files"], key=lambda f: (f.get("width") or 0))
    chosen = None
    for f in files:
        if (f.get("width") or 0) >= 1280:   # minimal ~720p
            chosen = f
            break
    chosen = chosen or files[-1]

    print(f"[INFO] Download {chosen['width']}x{chosen['height']} dari Pexels id={video_id}")
    with requests.get(chosen["link"], stream=True, timeout=120) as r:
        r.raise_for_status()
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 16):
                fh.write(chunk)
    print(f"[OK] Tersimpan ke: {out_path}")


def main():
    ap = argparse.ArgumentParser(description="Download video test dari Pexels")
    ap.add_argument("--pexels-id", type=int, default=8965526,
                    help="ID video Pexels (lihat DAFTAR_VIDEO)")
    ap.add_argument("--api-key", help="Pexels API key (https://www.pexels.com/api/)")
    ap.add_argument("--out", default="test_video.mp4")
    ap.add_argument("--list", action="store_true", help="Tampilkan daftar video")
    args = ap.parse_args()

    if args.list:
        print("Daftar video test (buka https://www.pexels.com/video/<id>/):")
        for vid, desc in DAFTAR_VIDEO:
            print(f"  {vid:>10}  - {desc}")
        return

    if not args.api_key:
        print("Tidak ada --api-key. Pilihan manual:")
        print("  1. Buka salah satu link berikut, klik 'Free Download':")
        for vid, desc in DAFTAR_VIDEO:
            print(f"       https://www.pexels.com/video/{vid}/   ({desc})")
        print("  2. Simpan sebagai test_video.mp4 di root proyek.")
        print("\nAtau ambil API key gratis di https://www.pexels.com/api/ lalu ulangi.")
        return

    download_via_pexels_api(args.pexels_id, args.api_key, args.out)


if __name__ == "__main__":
    main()
