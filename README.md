# SPECTRA AI-TB · Lung Health Initiative (SPECTRA-LHI v2.1)

**Sistem Sokongan Keputusan Klinikal (CDSS) Saringan Radiografi Dada AI Bersepadu**  
**Unit Tibi & Kusta, Pejabat Kesihatan Daerah (PKD) Kuala Nerus · Kementerian Kesihatan Malaysia (KKM)**  
Selaras dengan **Pelan Strategik Inisiatif Kesihatan Paru-Paru Kebangsaan Malaysia (LHI) 2025–2030 (`MOH/K/EPI/88.26(BP)-e · WHA78.5`)** & **Garis Panduan Amalan Klinikal (CPG) Management of Tuberculosis KKM**

[![Model Engine](https://img.shields.io/badge/Engine-SPECTRA--LHI%20v2.1%20FT2%20(512px)-005BAC)](#spesifikasi-teknikal-enjin-spectra-lhi-v21-ft2)
[![Local TB AUROC](https://img.shields.io/badge/Local%20TB%20AUROC-0.9988-10B981)](#prestasi--penanda-aras-tertentukur-ft2)
[![Segmentation Dice](https://img.shields.io/badge/Lung%2FHeart%20Seg%20Dice-0.9678-0EA5E9)](#prestasi--penanda-aras-tertentukur-ft2)
[![CTR MAE](https://img.shields.io/badge/CTR%20MAE-0.0152-6366F1)](#prestasi--penanda-aras-tertentukur-ft2)
[![Frontend](https://img.shields.io/badge/Frontend-Ionic%208%20%2B%20Angular%2019%20%2B%20Capacitor%207-3880FF)](#struktur-repositori)
[![Cloud Run](https://img.shields.io/badge/Production-Google%20Cloud%20Run%20(4Gi)-4285F4)](#panduan-deployment-produksi)

---

## Ringkasan Eksekutif Sistem

**SPECTRA AI-TB** ialah platform saringan radiologi dada (*Chest X-Ray / CXR*) berteraskan kecerdasan buatan yang direka khusus untuk kegunaan fasiliti kesihatan primer (Klinik Kesihatan, saringan komuniti NHSI, saringan pekerjaan, serta pengesanan kontak rapat TB). Sistem ini menggabungkan pengesahan modaliti automatik, rangkaian penglihatan radiologi multi-tugas **SPECTRA-LHI v2.1 FT2 (ConvNeXt-Tiny `512×512`)**, pengukuran **Nisbah Kardiotorasik (CTR)** berasaskan segmentasi anatomi 6-topeng, penentukuran kebarangkalian **Vector Platt + Anjakan Prior Bayes**, dan pembantu klinikal **RAG FAISS + DeepSeek** dalam satu gerbang monolitik hibrid (**Cloud Run**) atau mikroservis setempat (**LAN / Localhost / Android APK**).

### Keupayaan Teras Platform
- **Pengesahan Modaliti & Penukaran DICOM (`backend-validate-xrays`)**: Menyaring imej bukan-CXR (foto rawak, swafoto, kartun, lakaran, imbasan CT) menggunakan **OpenAI CLIP (`ViT-B/32`)** serta menukar fail DICOM **12/16-bit (`.dcm`)** hingga 50 MB dengan `apply_voi_lut` dan pengendalian songsangan `MONOCHROME1`.
- **Enjin Radiologi Multi-Tugas `SPECTRA-LHI v2.1 FT2` (`backend-cnn`)**:
  - Resolusi tetap **`512×512`**, tulang belakang **`ConvNeXt-Tiny` + FPN + `MaskedLogSumExpPool2d (r=5.0)`**, penyahkod segmentasi anatomi 6-topeng (`128×128`), dan peta keaktifan ruang **CAM (`64×64`)** merentas 17 kelas patologi + 4 metrik kawalan kualiti (QA).
  - Menyokong **tangkapan skrin monitor CR/PACS telefon pintar** melalui pemulihan pencahayaan `CIE L*` dan penapis takuk `2D FFT` anti-moire (`restore_cr_monitor_capture`).
  - Penukaran versi pantas tanpa binaan semula melalui pemboleh ubah `SPECTRA_MODEL_VERSION` (`v2_1` utama, `v2` 384px sandaran, dan `DenseNet121 TFLite` sebagai fallback terakhir).
- **Pembantu Klinikal LHI RAG (`backend-chat`)**: Indeks vektor **FAISS** + pembenaman pelbagai bahasa **`distiluse-base-multilingual-cased`** di atas korpus CPG TB KKM & Pelan Strategik LHI 2025–2030, disambungkan kepada **OpenRouter (`deepseek/deepseek-chat-v3.1`)** berserta mod sandaran luar talian deterministik.
- **Laporan Saringan Rasmi KKM Dwibahasa (BM & Medical English) 2 Halaman Ketat**: Dijana oleh `report_generator.py` dengan nota rujukan SBAR, jadual 8 keadaan patologi utama `SPECTRA-LHI v2.1`, penemuan radiologi dinamik (`Tompokan Infiltrat TB`, CTR, efusi, kavitas, nodul, hiperinflasi), laluan integrasi LHI 3-Peringkat, kotak tandatangan Pegawai Perubatan (MO), cap masa waktu Malaysia (**`MYT / Asia/Kuala_Lumpur UTC+8`**), dan susun atur cetak A4 **2 halaman tanpa limpahan**.
- **Pengesahan Identiti, Gerbang Laporan & Arkib Peribadi (`auth_service.py`, `gcs_archive.py`)**: Sokongan log masuk E-mel + Google/Firebase Auth dengan kuki sesi ditandatangani (12 jam), gerbang tuntutan laporan (`SPECTRA_AUTH_ENFORCE_REPORT`), Panel Pembangun, serta arkib tidak menyekat ke bucket GCS peribadi (`UBLA + Public Access Prevention`).

---

## Seni Bina Sistem (`Cloud Run` Monolitik & Mod Mikroservis)

```mermaid
flowchart TD
    UI["Klien Web / Mudah Alih<br/>(Ionic 8 + Angular 19 + Capacitor 7 / DWV DICOM)"] -->|HTTPS / REST JSON| GW["Gerbang WSGI Cloud Run<br/>(app-movil/cloud_run_server.py · Gunicorn 1w×8t)"]

    GW -->|/api/validate/*| CLIP["Pengesah Modaliti CLIP<br/>(OpenAI CLIP ViT-B/32 · DICOM -> PNG)"]
    GW -->|/api/cnn/analyze-image| CNN["Enjin Inferens CNN<br/>(SpectraV2Engine · SPECTRA_MODEL_VERSION)"]
    GW -->|/api/chat/*| RAG["Pembantu Klinikal RAG<br/>(FAISS + distiluse-multilingual + DeepSeek v3.1)"]
    GW -->|/api/auth/*, /api/reports/*| AUTH["Auth & Gerbang Laporan<br/>(Firebase ID Token / PBKDF2 + Cookie 12j)"]

    CNN -->|Utama: v2_1| TS21["SPECTRA-LHI v2.1 FT2<br/>(TorchScript 512px · 4-Tuple Logits + Platt v2.1)"]
    CNN -.->|Rollback: v2| TS20["SPECTRA-LHI v2<br/>(TorchScript 384px · 5-Tuple Probs + Platt v2)"]
    CNN -.->|Sandaran Terakhir| TFL["DenseNet121 TFLite<br/>(ai_edge_litert 224px)"]

    CNN --> REP["Penjana Laporan Rasmi A4<br/>(report_generator.py · BM/EN · 2 Halaman · MYT UTC+8)"]
    GW -->|Non-Blocking ThreadPool| GCS[("Arkib GCS Peribadi Dev-Only<br/>(original.png, annotated.png, report.html, metadata.json)")]
```

---

## Spesifikasi Teknikal Enjin `SPECTRA-LHI v2.1 FT2`

### 1. Prapemprosesan Radiologi 3-Saluran & Invarian Keselamatan
Prapemprosesan inferens masa nyata (`SpectraV2Engine.preprocess_rgb`) meniru **100% pariti pengesahan** latihan (`dicom_windowing_and_cr_restore.py` & `train_v2_1.py`):
1. **1:1 Letterbox Padding (`letterbox_1to1`)**: Imej skala kelabu diskalakan mengikut nisbah aspek asal dan dipad ke **`512×512`** (`pad_value=0`) supaya geometri **Nisbah Kardiotorasik (CTR)** tidak pernah diherotkan.
2. **Tensor Fizikal 3-Saluran (`build_3ch_radiological_tensor`)**:
   - **Saluran 0 (Tingkap Paru-paru)**: `CLAHE (clipLimit=1.5, tileGridSize=8×8)` untuk fokus parenkim paru-paru.
   - **Saluran 1 (Tingkap Mediastinum/Retrokardiak)**: Pembetulan gamma (`x^1.35`) + `CLAHE (clipLimit=3.0)` untuk tisu padat, tulang belakang, dan retrokardiak.
   - **Saluran 2 (Julat Dinamik Penuh)**: Penormalan persentil tegar `P0.1 – P99.9` mengekalkan kelegapan relatif fizikal.
3. **Penormalan ImageNet**: `(x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]`.
4. **Invarian Lateraliti Mutlak**: `horizontal_flip` **diharamkan secara kekal** semasa latihan (`DomainRobustCXRAugmentor`) dan inferens bagi menjamin ketepatan sisi kanan/kiri (`PLEURA_EFFUSION_RIGHT` vs `PLEURA_EFFUSION_LEFT`, arkus aorta, jantung).

### 2. Tandatangan Graf TorchScript & Kalibrasi
- **Fail Artifak Utama** (`deep-learning/spectra-lhi-v2/artifacts_v2_1_512_convnext_tiny/`, *gitignored*):
  - `spectra_lhi_v2_1.ts` (`126.60 MB` / `132,749,310` bait — dieksport daripada berat EMA ConvNeXt-Tiny)
  - `calibrator_v2_1.npz` (`scales (17,)`, `biases (17,)`, `temperature [0.7618]`, `labels (17,)`)
  - `training_report_v2_1.json` (`schema_version: "spectra-v2.1"`, `pi_val: 0.2235`)
  - `gate_report_v2_1.json` (semua 5 kelas fokus LHI & segmentasi lulus)
- **Tandatangan Output 4-Tuple Logit (`spectra_lhi_v2_1.ts`)**:
  - `out[0]` `pathology_logits` `(B, 17)`: Sudah melepasi **`MaskedLogSumExpPool2d (r=5.0)`** di dalam graf TorchScript bagi 11 kelas parenkim (menolak isyarat pinggir jantung). *Enjin runtime v2.1 tidak menulis ganti semula logit daripada `cam_maps` supaya kalibrasi Platt kekal tepat.*
  - `out[1]` `qa_logits` `(B, 4)`: Logit kawalan kualiti imej (`sigmoid` -> peratusan).
  - `out[2]` `seg_logits` `(B, 6, 128, 128)`: Logit topeng anatomi (`right_lung`, `left_lung`, `heart`, `mediastinum`, `right_costophrenic`, `left_costophrenic`).
  - `out[3]` `cam_maps` `(B, 17, 64, 64)`: Peta haba ruang multi-skala (`P3 + P4`) untuk tindanan Grad-CAM/JET dan kotak ROI.
- **Formula Penentukuran**:
  - **Vector Platt Scaling Berstrata**: $p_{\text{cal}} = \sigma(z \cdot \text{scales} + \text{biases})$ (diaplikasikan ke atas `pathology_logits` dengan semakan 1-ke-1 ke atas susunan `PATHOLOGY_LABELS`).
  - **Anjakan Prior Bayes (`compute_bayes_post_test`)**: Menukar skor Platt seimbang pengesahan ($\pi_{\text{val}} = 22.35\%$) kepada Anggaran Positif Sebenar (**PPV**) mengikut profil LHI lapangan:
    - Klinik Kesihatan / Hospital (`health_facility`): `8.0%`
    - Pengesanan Kontak Tibi Rapat (`contact_tracing`): `5.0%`
    - Saringan Pekerjaan / PERKESO (`workplace_screening`): `1.5%`
    - Saringan Komuniti / Outreach Bergerak (`community_outreach`): `0.8%`

### 3. Ontologi Klinikal 5-Domain (17 Patologi + 4 QA)

| Domain | Kod Label (`PATHOLOGY_LABELS` / `QA_LABELS`) |
|--------|----------------------------------------------|
| **1. Tuberkulosis Aktif (`LABELS_DOMAIN_1_TB_ACT`)** | `TB_ACT_INFILTRATE`, `TB_ACT_CONSOLIDATION`, `TB_ACT_CAVITATION`, `TB_ACT_MILIARY`, `TB_ACT_HILAR_ADENOPATHY` |
| **2. Sekuela / TB Tidak Aktif (`LABELS_DOMAIN_2_TB_INACT`)** | `TB_INACT_FIBROSIS`, `TB_INACT_CALCIFICATION` |
| **3. Kanser Paru-Paru, Salur Udara & ILD (`LABELS_DOMAIN_3_CA_AIR`)** | `CA_SPN_NODULE`, `CA_MASS`, `CA_MEDIASTINAL_WIDENING`, `AIR_BRONCHIECTASIS`, `AIR_HYPERINFLATION`, `ILD_RETICULAR` |
| **4. Pleura & Kardiotorasik (`LABELS_DOMAIN_4_PLEURA_CARDIO`)** | `CRIT_PNEUMOTHORAX`, `PLEURA_EFFUSION_RIGHT`, `PLEURA_EFFUSION_LEFT`, `CARDIO_CARDIOMEGALY` |
| **5. Kawalan Kualiti Teknikal (`LABELS_DOMAIN_5_QA`)** | `QA_PAC_ROTATED_INCOMPLETE`, `QA_EXTRAPULM_ARTIFACTS`, `QA_PORTABLE_AP_LOW_INSP`, `QA_OVER_UNDER_EXPOSED` |

---

## Prestasi & Penanda Aras Tertentukur (FT2)

Semua metrik di bawah dipetik terus daripada `training_report_v2_1.json`, `gate_report_v2_1.json` (latihan NVIDIA L4 `bfloat16`, `29,427` latihan / `7,354` pengesahan / `571` ujian tempatan / `600` OOD vault), dan ujian asap CPU tempatan (`test_smoke_v2_1.py`):

| Metrik Penanda Aras | Keputusan `v2.1 FT2 (512px)` | Nota / Sasaran |
|---------------------|------------------------------|----------------|
| **Local TB Cohort AUROC / AUPRC** | **`0.9988`** / **`0.9989`** | `Sens@95Spec = 0.9896` (`n=571`, `n_pos=288`) |
| **In-Distribution Val Macro AUROC** | **`0.9499`** (`16` kelas dinilai) | `TB_ACT_INFILTRATE = 0.9710` |
| **VinDr-CXR Val Macro AUROC** | **`0.9781`** (`12` kelas dinilai) | `PLEURA_EFFUSION_LEFT = 0.9960`, `CARDIOMEGALY = 0.9937` |
| **Segmentasi Anatomi (6 Topeng) Mean Dice** | **`0.9678`** | Sasaran get `>= 0.9600` (Lulus) |
| **Ralat Mutlak Purata CTR (`ctr_mae`)** | **`0.0152`** | Sasaran get `<= 0.0200` (Lulus) |
| **Penentukuran `ECE-10` / Fibrosis Normal Median** | **`0.00915`** / **`0.6%`** | Kalibrasi Platt berstrata |
| **Pendam CPU Tempatan (`512px` warm mean)** | **`459.5 ms`** (`440.2–492.4 ms`) | Memori proses memuncak **`677.7 MB`** RSS (`4Gi` Cloud Run) |

### Peningkatan 5 Kelas Fokus LHI (`v2` 384px vs `v2.1 FT2` 512px)

| Kelas Fokus LHI | Sampel Positif Val (`v2.1`) | AUROC `v2` | AUROC `v2.1 FT2` | Status Get |
|-----------------|-----------------------------|------------|------------------|------------|
| `CA_MASS` | `150` | `0.7905` | **`0.9741`** | Lulus |
| `AIR_HYPERINFLATION` | `91` | `0.8107` | **`0.9531`** | Lulus |
| `CARDIO_CARDIOMEGALY` | `573` | `0.9385` | **`0.9829`** | Lulus |
| `CA_SPN_NODULE` | `232` | `0.8319` | **`0.8960`** | Lulus |
| `TB_ACT_CAVITATION` | `15` | `0.9968` *(n=4)* | **`0.8558`** | Lulus (`>= 0.85`) |

---

## Pengawal Selia Keselamatan Klinikal & Ketepatan Visual

- **Penapisan Kelas Tanpa Sokongan (`n_pos == 0`)**: `TB_ACT_MILIARY` (`0` positif pengesahan dalam FT2) dikunci kepada `0.0` dan disenaraikan di bawah `untrained_classes_excluded` bagi menghalang halusinasi.
- **Pengecutan Prior (`1 <= n_pos < 15`)**: Kelas bersokongan rendah (cth. `AIR_BRONCHIECTASIS`, `n_pos=14`) dilembapkan secara automatik dalam `_guard_calibrated_probs` supaya Platt bias tidak menaikkan garis dasar kes normal.
- **Pengesahan Geometri CTR (`compute_validated_ctr`)**: Menolak pengiraan CTR palsu (`ctr_valid = False`, `"obscured_silhouette"`) apabila litupan paru-paru `< 4%`, litupan jantung `< 2%`, nisbah simetri `< 0.38`, atau lebar toraks/kardiak terkeluar daripada batas anatomi — berserta amaran projeksi AP/inspirasi rendah apabila `CTR > 0.50` tetapi `CARDIO_CARDIOMEGALY < 25%`.
- **Pengesan Efusi Pleura Dwi-Lapisan**: Menggabungkan kebarangkalian neural bilateral (`max(PLEURA_EFFUSION_RIGHT, PLEURA_EFFUSION_LEFT)`) dan pengesan kontur U-Net + cerminan kostofrenik kontralateral (`detect_pleural_effusion_v2`).
- **Jaring Keselamatan Bukan-TB (`non_tb_safety_net`)**: Memberi amaran semakan MO / LDCT / Spirometri walaupun skor TB aktif `<= 30%` sekiranya `TB_INACT_FIBROSIS >= 35%`, `CA_MASS >= 20%`, `CA_SPN_NODULE >= 22%/28%`, atau `CRIT_PNEUMOTHORAX >= 25%`.
- **Pelicinan Kontur & Mod Fail-Closed (`HTTP 503`)**: Topeng organ dinaik taraf ke resolusi paparan dengan interpolasi kubik + Gaussian blur + `cv2.approxPolyDP` (garis licin anti-jagged), dan pelayan enggan mengeluarkan skor simulasi (`ModelUnavailableError`, `HTTP 503`) jika model gagal dimuatkan.

---

## Struktur Repositori

| Direktori / Fail | Penerangan |
|------------------|------------|
| [`app-movil/frontend/`](app-movil/frontend/) | Aplikasi web & mudah alih **Ionic 8 + Angular 19 + Capacitor 7** dengan pemapar DICOM `dwv`, dwibahasa BM/EN, semakan kualiti, dan muat turun/cetak laporan. ([README Frontend](app-movil/frontend/README.md)) |
| [`app-movil/cloud_run_server.py`](app-movil/cloud_run_server.py) | Pintu masuk WSGI tunggal Cloud Run menggabungkan SPA Angular, CNN (`v2.1`/`v2`/TFLite), CLIP validator, RAG Chat, Auth & Arkib GCS. |
| [`app-movil/backend-cnn/`](app-movil/backend-cnn/) | Pelayan Flask CNN (`server.py`), enjin [`spectra_lhi_v2_runtime.py`](app-movil/backend-cnn/spectra_lhi_v2_runtime.py), penjana laporan [`report_generator.py`](app-movil/backend-cnn/report_generator.py), dan ujian asap [`test_smoke_v2_1.py`](app-movil/backend-cnn/test_smoke_v2_1.py). ([README Backend CNN](app-movil/backend-cnn/README.md)) |
| [`app-movil/backend-validate-xrays/`](app-movil/backend-validate-xrays/) | Pelayan pengesahan modaliti CXR berasaskan **OpenAI CLIP (`ViT-B/32`)** & prapapar DICOM. ([README Validator](app-movil/backend-validate-xrays/README.md)) |
| [`app-movil/backend-chat/`](app-movil/backend-chat/) | Pelayan Pembantu Klinikal RAG (**FAISS** + `distiluse-base-multilingual-cased` + **OpenRouter DeepSeek v3.1**). ([README Chat](app-movil/backend-chat/README.md)) |
| [`app-movil/auth_service.py`](app-movil/auth_service.py) & [`auth_store.py`](app-movil/auth_store.py) | Pengesahan identiti E-mel/Firebase/Google Sign-In, gerbang tuntutan laporan HTML, jejak audit, dan panel admin dev-only. |
| [`app-movil/gcs_archive.py`](app-movil/gcs_archive.py) | Arkib radiologi GCS tidak menyekat (`original.png`, `annotated.png`, `report.html`, `metadata.json`). |
| [`app-movil/report_generator.py`](app-movil/report_generator.py) | Penjana laporan A4 dwibahasa **2 halaman ketat** (`MYT UTC+8`, disegerakkan bersama salinan di `backend-cnn/report_generator.py`). |
| [`deep-learning/spectra-lhi-v2/`](deep-learning/spectra-lhi-v2/) | Paip kurasi, latihan & kalibrasi `v2` & `v2_1` (Colab L4), termasuk suite ujian [`tests/`](deep-learning/spectra-lhi-v2/tests/). ([README Training Suite](deep-learning/spectra-lhi-v2/README.md)) |
| [`nlp/preprocess-pdfs/`](nlp/preprocess-pdfs/) | Penjana indeks vektor FAISS daripada dokumen CPG TB & [`LHI_Malaysia_2025_2030.pdf`](nlp/preprocess-pdfs/pdfs/LHI_Malaysia_2025_2030.pdf). ([README NLP](nlp/preprocess-pdfs/README.md)) |
| [`Dockerfile`](Dockerfile), [`cloudbuild.yaml`](cloudbuild.yaml), [`deploy_cloud_run.ps1`](deploy_cloud_run.ps1) | Binaan berbilang peringkat (Angular + PyTorch CPU + pra-cache CLIP/HF luar talian) & skrip deployment automatik Google Cloud Run. |

> **Strategi Artifak Model (`Git` vs `Cloud Build`)**: Fail model bersaiz besar (`artifacts_v2_*/`, `*.ts`, `*.npz`, `*.pt`, `*.onnx*`, `*.h5`) **dikecualikan daripada Git** melalui [`.gitignore`](.gitignore). Sebaliknya, [`.gcloudignore`](.gcloudignore) dan [`.dockerignore`](.dockerignore) membenarkan hanya 4 fail produksi `v2.1` (`spectra_lhi_v2_1.ts`, `calibrator_v2_1.npz`, `training_report_v2_1.json`, `gate_report_v2_1.json`) dan 3 fail sandaran `v2` dimuat naik ke dalam imej Docker Cloud Run sambil mengecualikan checkpoint `*.pt` dan `*.onnx*`.

---

## Titik Akhir API Utama (`cloud_run_server.py`)

| Laluan API | Kaedah | Fungsi |
|------------|--------|--------|
| `/ping`, `/api/ping` | `GET` | Kesihatan bersepadu pelayan (`engine`, `model_version`, `schema_version`, `input_size`, `services`). *(Nota: gunakan `/ping` atau `/api/ping`; `/healthz` ditempah oleh Google Front End Cloud Run).* |
| `/api/cnn/ping`, `/api/validate/ping`, `/api/chat/ping` | `GET` | Status kesihatan setiap sub-enjin termasuk `benchmark_metrics` model CNN. |
| `/api/cnn/analyze-image`, `/analyze-image` | `POST` | Inferens penuh CXR/DICOM + pembinaan imej CAD + laporan 2 halaman + gerbang laporan + arkib GCS. |
| `/api/validate/validate-xray`, `/validate-xray` | `POST` | Pengesahan modaliti X-Ray dada menggunakan OpenAI CLIP `ViT-B/32`. |
| `/api/validate/preview-image`, `/preview-image` | `POST` | Penukaran pantas DICOM `.dcm` kepada imej pratonton PNG Base64. |
| `/api/chat/recommendation`, `/recommendation`, `/chat` | `POST` | Cadangan klinikal berpandukan konteks pesakit, CPG KKM & LHI RAG FAISS. |
| `/api/auth/*`, `/api/reports/claim`, `/api/reports/audit`, `/api/admin/*` | `GET/POST/PATCH` | Log masuk E-mel/Google, profil klinikal, penebusan laporan berkunci, dan audit pembangun. |

---

## Pemboleh Ubah Persekitaran Penting

| Pemboleh Ubah | Nilai Lalai / Contoh | Kegunaan |
|---------------|----------------------|----------|
| `SPECTRA_MODEL_VERSION` | `v2_1` *(lalai)* / `v2` | Tukar antara enjin produksi `v2.1 FT2 (512px)` dan sandaran segera `v2 (384px)` tanpa binaan semula. |
| `SPECTRA_V2_1_DIR` / `SPECTRA_V2_DIR` | *folder `artifacts_v2_*`* | Ganti laluan direktori artifak TorchScript secara eksplisit jika perlu. |
| `SPECTRA_USE_TFLITE` | `0` *(lalai)* / `1` | Paksa mod sandaran ringan DenseNet121 TFLite `224px`. |
| `OPENROUTER_API_KEY` | `sk-or-v1-...` | Kunci API LLM bagi Pembantu Klinikal RAG (mod sandaran luar talian aktif secara automatik jika tiada). |
| `OPENROUTER_MODEL` | `deepseek/deepseek-chat-v3.1` | Model OpenRouter bagi cadangan klinikal RAG. |
| `GCS_ARCHIVE_BUCKET` / `GCS_ARCHIVE_ENABLED` | `spectrapkdkn-dev-archive` / `1` | Aktifkan arkib kes radiologi ke Google Cloud Storage peribadi. |
| `SPECTRA_AUTH_ENFORCE_REPORT` / `SPECTRA_AUTH_SECRET` | `1` / *hex 32-bait* | Kawal gerbang tuntutan laporan HTML penuh & tandatangan kuki sesi (12 jam). |
| `SPECTRA_FIREBASE_PROJECT_ID` / `SPECTRA_ADMIN_EMAILS` | `gen-lang-client-0742709224` | Pengesahan token ID Firebase Google Sign-In & kawalan akses panel pembangun. |

---

## Panduan Pembangunan Tempatan & Ujian Automatik

### 1. Keperluan & Permulaan Pantas (Windows / Localhost)
- **Python 3.10 – 3.14** (dengan `torch`, `torchvision`, `ai-edge-litert`, `opencv-python`, `pydicom`, `faiss-cpu`, `sentence-transformers`)
- **Node.js 20+** & **npm**
- Tetapkan kunci pilihan dalam [`app-movil/backend-chat/.env`](app-movil/backend-chat/.env):
  ```env
  OPENROUTER_API_KEY=sk-or-v1-xxxxxx
  ```
- Jalankan kesemua 4 pelayan tempatan serentak melalui [`app-movil/start_all.bat`](app-movil/start_all.bat):
  - Pengesahan X-Ray CLIP: `http://localhost:5002/ping`
  - Analisis CNN (`SPECTRA-LHI v2.1`): `http://localhost:10000/ping`
  - Pembantu Klinikal RAG: `http://localhost:5001/ping`
  - Aplikasi Web Frontend Ionic: `http://localhost:8100`

### 2. Suite Ujian Pengesahan Tempatan

```powershell
# 1. Ujian asap enjin SPECTRA-LHI v2.1 FT2 (tensor dummy 512px, CXR sebenar, latensi CPU, Peak RAM, rollback v2)
python app-movil/backend-cnn/test_smoke_v2_1.py

# 2. Ujian integrasi Flask (mod lalai v2.1 512px)
python -m unittest deep-learning/spectra-lhi-v2/tests/test_backend_v2_integration.py -v

# 3. Ujian integrasi Flask mod rollback (v2 384px)
$env:SPECTRA_MODEL_VERSION = "v2"
python -m unittest deep-learning/spectra-lhi-v2/tests/test_backend_v2_integration.py -v
Remove-Item Env:\SPECTRA_MODEL_VERSION

# 4. Ujian paip kurasi, kehilangan, model Masked-LSE & get kalibrasi v2.1
python -m unittest deep-learning/spectra-lhi-v2/tests/test_pipeline_v2_1.py -v

# 5. Ujian regresi penjanaan laporan 2-halaman & keselamatan klinikal
python -m unittest deep-learning/spectra-lhi-v2/tests/test_pipeline_v2.py -k report_generator -v

# 6. Semakan binaan produksi Angular
cd app-movil/frontend && npm run build:prod
```

---

## Panduan Deployment Produksi

### Mod A: Google Cloud Run (Produksi Rasmi — `spectrapkdkn.cloud.run`)
Konfigurasi semasa di dalam [`cloudbuild.yaml`](cloudbuild.yaml) memperuntukkan **`4 GiB RAM`**, **`2 vCPU`** (`--cpu-boost` & `--no-cpu-throttling`), `--concurrency 4`, dan `--timeout 300` pada rantau `asia-southeast1`:

```powershell
gcloud config set project gen-lang-client-0742709224
powershell -ExecutionPolicy Bypass -File .\deploy_cloud_run.ps1
```

- Skrip [`deploy_cloud_run.ps1`](deploy_cloud_run.ps1) mengaktifkan API GCP berkaitan, mengunci bucket arkib peribadi (`UBLA + public-access-prevention`), mengemas kini domain Firebase Auth, membina imej melalui **Cloud Build (`E2_HIGHCPU_8`)**, menyuntik `SPECTRA_AUTH_SECRET` & `OPENROUTER_API_KEY`, dan mengesahkan titik akhir `/ping`.
- **Rollback Pantas Tanpa Binaan Semula**:
  ```powershell
  gcloud run services update spectrapkdkn --region asia-southeast1 --update-env-vars "SPECTRA_MODEL_VERSION=v2"
  ```

### Mod B: Rangkaian Tempatan Klinik (LAN / Intranet PKD)
Aplikasi frontend mengesan nama hos/IP pelayan secara dinamik melalui `window.location.hostname`:
1. Jalankan pelayan backend (`5001`, `5002`, `10000`) atau `cloud_run_server.py` pada komputer pelayan klinik.
2. Bina aset web (`cd app-movil/frontend && npm run build:prod`) dan hidangkan folder `www/` melalui Nginx, Apache, IIS, atau Waitress/Gunicorn.

### Mod C: Aplikasi Mudah Alih Android (APK via Capacitor 7)
1. Pastikan URL awan / IP LAN disemak dalam [`app-movil/frontend/src/environments/environment.prod.ts`](app-movil/frontend/src/environments/environment.prod.ts).
2. Bina aset web & segerak projek Android (`my.gov.moh.pkdkn.spectraaitb`):
   ```bash
   cd app-movil/frontend
   npm run build:prod
   npx cap sync android
   npx cap open android
   ```
3. Jana `.apk` / `.aab` di dalam **Android Studio** (**Build > Build Bundle(s) / APK(s)**).

---

## Keselamatan Data & Penafian Klinikal

- **Privasi & Tadbir Urus (PDPA / KKM)**: Bucket arkib GCS (`spectrapkdkn-dev-archive`) dikuatkuasakan dengan *Uniform Bucket-Level Access* dan *Public Access Prevention*; akses pengguna luar dihadkan oleh gerbang laporan dan sesi bertempoh 12 jam.
- **Penafian Peranti Perubatan (CDSS)**: Keputusan AI, peta haba CAM, kebarangkalian Platt/Bayes, dan anggaran **CTR** oleh **SPECTRA AI-TB (`SPECTRA-LHI v2.1 FT2`)** adalah untuk tujuan **saringan awal dan sokongan keputusan klinikal sahaja**. Pengesahan diagnosis muktamad kekal di bawah tanggungjawab Pegawai Perubatan (MO) bertauliah melalui korelasi klinikal penuh serta ujian mikrobiologi (**Sputum AFB ×3**, **GeneXpert MTB/RIF**, dan **Kultur MTB**) mengikut Garis Panduan Amalan Klinikal (CPG) Kementerian Kesihatan Malaysia.

---

<div align="center">

*"Chance favors the prepared mind." — Louis Pasteur (1854) | SPECTRA AI TB LHI*  
For any technical issues, please contact dev: [g.dev/syrzy](https://g.dev/syrzy)

</div>
