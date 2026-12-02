# SPECTRA-LHI v2 & v2.1 — Multi-Task CXR Training, Curation & Calibration Suite

Seni bina latihan, kurasi multi-sumber tanpa kebocoran, dan kalibrasi klinikal **SPECTRA-LHI (`v2` & `v2.1`)** sejajar dengan **Pelan Strategik Inisiatif Kesihatan Paru-Paru Kebangsaan Malaysia (LHI) 2025–2030 (`MOH/K/EPI/88.26(BP)-e · WHA78.5`)** dan piawaian **CPG Management of Tuberculosis KKM**.

---

## Generasi Model & Status Produksi

| Versi | Resolusi | Tulang Belakang & Pooled Head | Status & Lokasi Artifak |
|-------|----------|-------------------------------|-------------------------|
| **`v2.1 FT2`** *(Produksi Aktif)* | **`512×512`** | `ConvNeXt-Tiny` + FPN + **`MaskedLogSumExpPool2d (r=5.0)`** terbina dalam graf TorchScript (4-tuple logits) | Aktif di `backend-cnn` & Cloud Run (`artifacts_v2_1_512_convnext_tiny/`, *gitignored*) |
| **`v2`** *(Sandaran / Rollback)* | `384×384` | `ConvNeXt-Tiny` + FPN + Global `LogSumExpPool2d` (5-tuple probs) | Tersedia sebagai rollback via `SPECTRA_MODEL_VERSION=v2` (`artifacts_v2_384_convnext_tiny/`, *gitignored*) |

---

## Penanda Aras Verifikasi `v2.1 FT2` (NVIDIA L4 `bfloat16`)

Daripada `training_report_v2_1.json` & `gate_report_v2_1.json`:
- **Pemisahan Dataset Berkurasi:** `29,427` Train · `7,354` Val · `571` Local Test (`Local_TB_Cohort`) · `600` OOD Vault
- **Ujian Tempatan (`TB_ACT_INFILTRATE`):** AUROC **`0.9988`**, AUPRC **`0.9989`**, Sensitivity @ 95% Specificity **`0.9896`**
- **Pengesahan In-Distribution (`16` kelas):** Macro AUROC **`0.9499`**, `ECE-10 = 0.00915`, Median Fibrosis Normal = **`0.6%`**, `pi_val = 0.2235`
- **Pengesahan VinDr-CXR (`12` kelas):** Macro AUROC **`0.9781`** (`PLEURA_EFFUSION_LEFT = 0.9960`, `CARDIO_CARDIOMEGALY = 0.9937`, `CA_MASS = 0.9926`)
- **Segmentasi & CTR:** Mean Dice 6-Topeng = **`0.9678`** (`>= 0.96`), CTR MAE = **`0.0152`** (`<= 0.02`)
- **Get Fokus LHI (`5/5` Lulus):** `CA_MASS` (`0.9741`), `AIR_HYPERINFLATION` (`0.9531`), `CARDIO_CARDIOMEGALY` (`0.9829`), `CA_SPN_NODULE` (`0.8960`), `TB_ACT_CAVITATION` (`0.8558`, `n_pos=15`)

---

## Struktur Modul (`deep-learning/spectra-lhi-v2/`)

### Teras Bersama (`v2` & `v2.1`)
- [`ontology_v2.py`](ontology_v2.py): **21 label primitif merentas 5 domain**, konvensyen 4-keadaan (`0`, `1`, `-1`, `-9`), penghala 5-laluan LHI (`route_lhi_pathway`), dan guardrail pembumian anti-halusinasi.
- [`dicom_windowing_and_cr_restore.py`](dicom_windowing_and_cr_restore.py): Penyahkodan DICOM `apply_voi_lut` + `MONOCHROME1`, **`letterbox_1to1`**, **`build_3ch_radiological_tensor`** (`CLAHE 1.5`, `CLAHE 3.0 + gamma 1.35`, `P0.1–P99.9`), `restore_cr_monitor_capture` (`CIE L*` + `2D FFT` notch anti-moire), dan **`SafeCXRAugmentor`** (melarang `horizontal_flip` secara kekal).
- `dataset_curate.py`, `losses_v2.py`, `model_v2.py`, `train_v2.py`, `calibrate_bayes.py`, `export_verify.py`: Pelaksanaan asal v2 `384px`, penentukuran Vector Platt + Bayes Prior Odds Shift, dan get kesetaraan TorchScript/ONNX.

### Suite Naik Taraf `v2_1/` (`512px` Colab L4)
- [`v2_1/prepare_dataset_v2_1.py`](v2_1/prepare_dataset_v2_1.py): Muat turun dwi-auth Kaggle + penyatuan multi-sumber (`Local_TB_Cohort`, `VinDr-CXR`, `TBX11K`, `Shenzhen`, `Montgomery`, `NIH_ChestXray14`, `Guangzhou_Pediatric`, `PadChest`), penyelarasan topeng segmentasi CheXmask/Montgomery, penyahduaan pantas `O(N)` 256-bit dHash, dan pengawal *anti-silent-skip*.
- [`v2_1/model_v2_1.py`](v2_1/model_v2_1.py): `SpectraLHIV21Net` dengan `MaskedLogSumExpPool2d (r=5.0)` terbina dalam graf + penalaan kepala ruang `P3+P4` + pembalut eksport TorchScript.
- [`v2_1/losses_v2_1.py`](v2_1/losses_v2_1.py) & [`v2_1/augment_v2_1.py`](v2_1/augment_v2_1.py): Kehilangan berbilang tugas bertopeng (`-9` diabaikan), `CAMBoxAlignmentLoss`, dan `DomainRobustCXRAugmentor` tanpa `horizontal_flip`.
- [`v2_1/train_v2_1.py`](v2_1/train_v2_1.py) & [`v2_1/evaluate_v2_1_gate.py`](v2_1/evaluate_v2_1_gate.py): Latihan 2-fasa pada `512px` + EMA, penentukuran `fit_stratified_vector_platt`, audit subkumpulan (projeksi & sumber), dan get pelepasan 5-semakan + eksport TorchScript.
- [`v2_1/SPECTRA_LHI_v2_1_Colab_L4.ipynb`](v2_1/SPECTRA_LHI_v2_1_Colab_L4.ipynb) & [`v2_1/build_colab_kit_v2_1.py`](v2_1/build_colab_kit_v2_1.py): Buku nota Colab L4 & pembina kit `spectra_lhi_v2_1_colab_kit.zip`.

---

## Arahan Ujian Suite (`deep-learning/spectra-lhi-v2/tests/`)

```powershell
# Ujian integrasi runtime backend-cnn + Flask (default v2_1 & rollback v2)
python -m unittest deep-learning/spectra-lhi-v2/tests/test_backend_v2_integration.py -v

# Ujian penuh kurasi, kehilangan, model Masked-LSE & get v2.1
python -m unittest deep-learning/spectra-lhi-v2/tests/test_pipeline_v2_1.py -v

# Ujian regresi v2, kalibrasi, DICOM windowing & report_generator
python -m unittest deep-learning/spectra-lhi-v2/tests/test_pipeline_v2.py -v
```
