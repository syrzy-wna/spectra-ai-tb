# Perkhidmatan Analisis CNN & Penjanaan Laporan (TFLite) — SPECTRA AI-TB

> Mikroservis REST API berasaskan Flask yang menerima imej X-Ray dada (dalam format Base64 atau fail DICOM `.dcm`), menjalankan inferens menggunakan model **DenseNet121 TensorFlow Lite (`.tflite`)**, dan menjana **Laporan Saringan Radiologi AI** berformat rasmi KKM.

---

## Ciri-Ciri Utama

- **Sokongan Imej & DICOM**: Menerima imej PNG/JPG (Base64) serta fail DICOM (`.dcm`) dengan pemprosesan VOI LUT automatik.
- **Prapemprosesan CLAHE**: Meningkatkan kontras kawasan paru-paru pada imej X-Ray bersaiz `224x224` sebelum inferens.
- **Inferens Pantas TFLite**: Menggunakan `ai-edge-litert` (serasi Python 3.10–3.14) atau `tensorflow.lite`.
- **Penjanaan Laporan HTML Rasmi**: Menghasilkan laporan lengkap dengan skor peratusan TB, anggaran parameter radiologi (Peronggaan, Konsolidasi, Fibrosis, Efusi Pleura, Nodul), dan cadangan tindakan klinikal.

---

## Struktur Direktori

```
backend-cnn/
├── server.py              # Kod utama pelayan Flask (Port 10000)
├── model/
│   └── model.tflite       # Model CNN DenseNet121 terlatih
├── requirements.txt       # Senarai pakej Python
└── render.yaml            # Konfigurasi deployment Render
```

---

## Cara Menjalankan Perkhidmatan

1. **Pasang pakej keperluan**
   ```bash
   pip install -r requirements.txt
   ```

2. **Mulakan pelayan**
   ```bash
   python server.py
   ```
   Pelayan akan berjalan pada `http://0.0.0.0:10000`.

---

## Endpoint API

- `GET /ping`: Semakan status kesihatan pelayan.
- `POST /analyze-image`: Menerima imej Base64 serta maklumat pesakit dan memulangkan `probability`, `diagnosis`, dan `report` (HTML).
- `POST /convert-dicom`: Menukarkan fail `.dcm` yang dimuat naik kepada imej PNG Base64.
