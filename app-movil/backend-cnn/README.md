# Perkhidmatan Analisis CNN & Penjanaan Laporan Rasmi — `backend-cnn`

> Mikroservis REST API berasaskan Flask yang menerima imej Chest X-Ray (`PNG/JPG/WEBP/TIFF` atau fail **DICOM `.dcm`** 12/16-bit hingga 50 MB), menjalankan inferens utama **`SPECTRA-LHI v2.1 FT2 (ConvNeXt-Tiny 512px)`** (dengan sandaran env-var **`v2` 384px** dan fallback **`DenseNet121 TFLite`**), mengira **Nisbah Kardiotorasik (CTR)**, melukis peta haba CAM + kontur organ licin, dan menjana **Laporan Saringan Radiologi AI A4 (ketat 2 halaman, cap masa `MYT UTC+8`, dwibahasa BM/EN)**.

---

## Seni Bina Enjin Inferens (`SPECTRA_MODEL_VERSION`)

| Versi (`SPECTRA_MODEL_VERSION`) | Artifak & Resolusi | Tandatangan Output TorchScript | Penentukuran & Nota |
|----------------------------------|--------------------|--------------------------------|---------------------|
| **`v2_1`** *(Lalai / Utama)* | [`artifacts_v2_1_512_convnext_tiny/`](../../deep-learning/spectra-lhi-v2/artifacts_v2_1_512_convnext_tiny/) (`spectra_lhi_v2_1.ts`, `512×512`) | **4-tuple Logits**: `(pathology_logits, qa_logits, seg_logits, cam_maps)` | `MaskedLogSumExpPool2d` terbina dalam graf + `calibrator_v2_1.npz` + `PLEURA_EFFUSION` kiri/kanan. Local TB AUROC `0.9988`, Seg Dice `0.9678`, CTR MAE `0.0152`. |
| **`v2`** *(Sandaran / Rollback)* | [`artifacts_v2_384_convnext_tiny/`](../../deep-learning/spectra-lhi-v2/artifacts_v2_384_convnext_tiny/) (`spectra_lhi_v2.ts`, `384×384`) | **5-tuple Probs**: `(p_raw, qa_probs, seg_probs, cam_maps, ctr)` | Sandaran segera tanpa binaan semula jika `SPECTRA_MODEL_VERSION=v2` ditetapkan atau artifak `v2.1` tiada. |
| **`tflite-v1`** *(Fallback)* | [`model/model.tflite`](model/model.tflite) (`DenseNet121`, `224×224`) | Skor binari TFLite | Aktif jika `SPECTRA_USE_TFLITE=1` atau kedua-dua TorchScript tiada. Memulangkan **HTTP `503`** jika tiada satu pun model wujud. |

---

## Struktur Direktori

```text
app-movil/backend-cnn/
├── server.py                     # Pelayan Flask (Port 10000), penyahkod DICOM, ROI, QA & titik akhir API
├── spectra_lhi_v2_runtime.py     # Enjin TorchScript v2.1 (512px) / v2 (384px), Vector Platt, Bayes & CTR
├── report_generator.py           # Penjana laporan A4 dwibahasa 2-halaman (MYT UTC+8 & footer pembangun)
├── model_isolation_gradcam.py    # Utiliti pemvisualan Grad-CAM sokongan
├── test_smoke_v2_1.py            # Ujian asap 512px (tensor dummy, CXR sebenar, latensi CPU, Peak RAM, rollback v2)
├── model/
│   └── model.tflite              # Model sandaran DenseNet121 TensorFlow Lite
└── requirements.txt              # Kebergantungan Python tempatan
```

*(Nota penyelenggaraan: `backend-cnn/report_generator.py` dimuatkan terlebih dahulu pada `sys.path` berbanding [`app-movil/report_generator.py`](../report_generator.py); pastikan kedua-dua fail sentiasa disegerakkan).*

---

## Cara Menjalankan & Menguji

1. **Mulakan pelayan setempat (Port `10000`):**
   ```powershell
   python app-movil/backend-cnn/server.py
   ```
2. **Jalankan ujian asap `v2.1 FT2` & semakan rollback `v2`:**
   ```powershell
   python app-movil/backend-cnn/test_smoke_v2_1.py
   python -m unittest deep-learning/spectra-lhi-v2/tests/test_backend_v2_integration.py -v
   ```

---

## Titik Akhir API

- **`GET /ping`**: Status kesihatan pelayan termasuk `engine` (`spectra-lhi-v2.1` / `spectra-lhi-v2` / `tflite-v1`), `model_version`, `schema_version`, `input_size`, `benchmark_metrics`, dan `model_available`.
- **`POST /analyze-image`**: Menerima payload JSON `{ image, lang, patient_name, patient_age, patient_gender, patient_category, lhi_setting, risk_factors, symptoms, spirometry_status }` dan memulangkan `probability`, `raw_probability`, `diagnosis`, `annotated_image`, `original_image`, `detected_zones`, `detail_scores`, `calibration_bayes`, `quality_assessment`, `lhi_triage`, `spectra_v2`, dan `report` (HTML A4 2-halaman).
- **`POST /convert-dicom`**: Menukarkan fail `.dcm` kepada imej PNG Base64 dengan `apply_voi_lut`.
