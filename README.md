# PPE Detection — Deteksi Vest & Helmet (2 Class) dengan YOLO

Proyek deteksi objek untuk mendeteksi **2 class**: `helmet` dan `vest`, menggunakan
**Ultralytics YOLO** (YOLOv8/YOLO11). Dirancang untuk dijalankan di **Google Colab (GPU)**.

Alur kerja lengkap:
1. Setup environment & install dependencies
2. Download dataset dari Roboflow (2 class: helmet, vest)
3. Siapkan `data.yaml`
4. Train model YOLO
5. Evaluasi (mAP, precision, recall)
6. Download video test & jalankan inferensi pada video

---

## Cara Pakai (Ringkas)

### Opsi 1 — Google Colab (DIREKOMENDASIKAN)
1. Buka [Google Colab](https://colab.research.google.com/)
2. Upload file `notebooks/PPE_Detection_Colab.ipynb`
3. Aktifkan GPU: menu **Runtime → Change runtime type → T4 GPU**
4. Jalankan sel dari atas ke bawah

### Opsi 2 — Lokal (jika punya GPU)
```bash
pip install -r requirements.txt
python src/train.py --data data/data.yaml --epochs 100 --imgsz 640
python src/infer_video.py --weights runs/detect/train/weights/best.pt --source test_video.mp4
```

---

## Struktur Proyek

```
.
├── README.md                       # File ini
├── requirements.txt                # Dependencies Python
├── data/
│   └── data.yaml                   # Konfigurasi dataset (2 class)
├── src/
│   ├── download_dataset.py         # Download dataset dari Roboflow
│   ├── train.py                    # Script training YOLO
│   ├── evaluate.py                 # Script evaluasi model
│   ├── infer_video.py              # Inferensi pada video
│   └── download_test_video.py      # Download video test dari Pexels
└── notebooks/
    └── PPE_Detection_Colab.ipynb   # Notebook Colab end-to-end
```

---

## Sumber Dataset (publik)

Proyek ini menargetkan **tepat 2 class: `helmet` dan `vest`**. Dataset publik
yang tersedia (lihat `src/download_dataset.py` untuk detail):

- **Roboflow Universe** — banyak dataset "PPE / safety vest helmet" sudah dalam
  format YOLO dan siap di-export. Contoh pencarian: <https://universe.roboflow.com/search?q=helmet%20vest>
- **Kaggle — Hard Hat Detection**: <https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection>
- **SH17 PPE dataset**: <https://github.com/ahmadmughees/SH17dataset>

> Banyak dataset PPE punya >2 class (Hardhat, Mask, Person, Safety Vest, dll).
> Script `download_dataset.py` menyertakan langkah **remap/filter** agar hanya
> menyisakan 2 class: `helmet` dan `vest`.

## Sumber Video Test (gratis, royalty-free dari Pexels)

- Dua pekerja pakai vest & helmet: <https://www.pexels.com/video/construction-workers-walking-at-the-construction-site-8965526/>
- Grup pekerja pakai vest oranye & hard hat: <https://www.pexels.com/video/a-group-of-men-in-orange-vests-and-hard-hats-working-on-a-construction-site-19832500/>
- Pekerja dengan helm di gudang: <https://www.pexels.com/video/workers-with-safety-helmets-in-warehouse-10817415/>

> Catatan: konten eksternal di atas adalah data referensi. Patuhi lisensi masing-masing sumber.
