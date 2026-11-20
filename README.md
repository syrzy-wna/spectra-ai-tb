# SPECTRA AI-TB — Sistem Sokongan Keputusan Klinikal Pengesanan Tuberkulosis

**Unit Tibi & Kusta, Pejabat Kesihatan Daerah (PKD) Kuala Nerus**  
**Kementerian Kesihatan Malaysia (KKM)**

---

## Ringkasan Sistem

**SPECTRA AI-TB** ialah sistem sokongan keputusan klinikal berasaskan kecerdasan buatan (AI) untuk membantu pengesanan awal penyakit **Tuberkulosis (TB) Pulmonari** melalui analisis imej radiografi dada (*Chest X-Ray*) serta cadangan pengurusan klinikal berpandukan Garis Panduan Amalan Klinikal (CPG) KKM dan WHO.

Sistem ini menggunakan seni bina mikroservis pelanggan-pelayan (*client-server*) yang terdiri daripada:
1. **Antara Muka Pengguna (`app-movil/frontend/`)**: Aplikasi web dan mudah alih berasaskan **Ionic + Angular** dalam Bahasa Melayu rasmi.
2. **Perkhidmatan Pengesahan X-Ray (`app-movil/backend-validate-xrays/`)**: Mengesahkan sama ada imej yang dimuat naik ialah imej X-Ray dada yang sah menggunakan model **OpenAI CLIP** (Port `5002`).
3. **Perkhidmatan Analisis CNN & Laporan (`app-movil/backend-cnn/`)**: Melakukan inferens kebarangkalian TB menggunakan model **DenseNet121 (TensorFlow Lite)** dan menjana **Laporan Saringan Radiologi AI** berformat rasmi KKM yang sedia dicetak atau disimpan sebagai PDF (Port `10000`).
4. **Perkhidmatan Pembantu Klinikal AI (`app-movil/backend-chat/`)**: Menyediakan cadangan klinikal pintar berasaskan carian semantik **FAISS + SentenceTransformers (RAG)** dan model **DeepSeek-R1** melalui OpenRouter, lengkap dengan mod sandaran (*fallback*) automatik CPG KKM sekiranya sambungan internet terputus (Port `5001`).

---

## Struktur Repositori

| Direktori / Fail | Penerangan |
|------------------|------------|
| `app-movil/frontend/` | Aplikasi web & mudah alih (Ionic 8 + Angular 18) untuk muat naik X-Ray/DICOM, paparan keputusan, laporan rasmi, dan perbualan AI. |
| `app-movil/backend-validate-xrays/` | Pelayan REST API Flask (Port `5002`) untuk pengesahan imej X-Ray dada menggunakan CLIP. |
| `app-movil/backend-cnn/` | Pelayan REST API Flask (Port `10000`) untuk inferens model CNN `.tflite` dan penjanaan laporan HTML rasmi. |
| `app-movil/backend-chat/` | Pelayan REST API Flask (Port `5001`) untuk Pembantu Klinikal AI (RAG FAISS + OpenRouter DeepSeek-R1). |
| `app-movil/report_generator.py` | Modul penjanaan Laporan Saringan Radiologi AI berformat A4 rasmi KKM / PKD Kuala Nerus. |
| `app-movil/start_all.bat` | Skrip permulaan pantas Windows untuk menjalankan kesemua 4 perkhidmatan secara serentak. |
| `app-movil/test_pipeline.py` | Skrip ujian aliran kerja automatik dari hujung ke hujung (*end-to-end*). |
| `deep-learning/` | Skrip latihan dan penilaian model pembelajaran mendalam (DenseNet121, ResNet50, MobileNetV2). |
| `nlp/` | Modul pemprosesan dokumen garis panduan klinikal PDF kepada indeks vektor FAISS. |
| `render.yaml` | Konfigurasi *Blueprint* untuk deployment awan di platform Render. |

---

## Panduan Permulaan Pantas (Tempatan / Localhost)

### 1. Keperluan Sistem
- **Python 3.10 – 3.14**
- **Node.js 18+** dan **npm**
- Kunci API OpenRouter di dalam fail `app-movil/backend-chat/.env`:
  ```env
  OPENROUTER_API_KEY=sk-or-v1-xxxxxx
  ```
  *(Nota: Sekiranya kunci API tidak ditetapkan atau tiada sambungan internet, sistem akan menggunakan cadangan klinikal sandaran CPG KKM secara automatik).*

### 2. Menjalankan Kesemua Perkhidmatan Secara Serentak (Windows)
Klik dua kali atau jalankan skrip berikut dari terminal:
```bat
cd app-movil
start_all.bat
```
Skrip ini akan membuka 4 tetingkap perkhidmatan:
- **Pengesahan X-Ray (CLIP)**: `http://localhost:5002/ping`
- **Analisis CNN (TFLite)**: `http://localhost:10000/ping`
- **Pembantu Klinikal AI (RAG)**: `http://localhost:5001/ping`
- **Aplikasi Web Frontend**: `http://localhost:8100`

### 3. Menguji Aliran Kerja Sistem
```bash
cd app-movil
python test_pipeline.py
```

---

## Panduan Deployment (Pemasangan Produksi)

Aplikasi ini telah dikonfigurasikan supaya sedia untuk dideploy dalam **3 mod utama**:

### Mod A: Deployment Rangkaian Tempatan Klinik (LAN / Intranet PKD)
Tiada perubahan URL diperlukan kerana aplikasi frontend secara automatik mengesan nama hos atau alamat IP pelayan (`window.location.hostname`):
1. Jalankan ketiga-tiga pelayan backend (`5001`, `5002`, `10000`) pada komputer pelayan klinik.
2. Bina fail produksi frontend:
   ```bash
   cd app-movil/frontend
   npm run build:prod
   ```
3. Hidangkan kandungan folder `app-movil/frontend/www/` menggunakan mana-mana pelayan web (contohnya Nginx, Apache, IIS, atau `npx serve -s www -l 8100`).
4. Pengguna lain dalam rangkaian Wi-Fi/LAN yang sama boleh melayari `http://<IP-PELAYAN>:8100` terus dari pelayar komputer atau telefon pintar.

### Mod B: Deployment Awan (Render / Railway / VPS)
1. **Secara Automatik (Render Blueprint)**:
   - Muat naik repositori ini ke GitHub dan sambungkan ke **Render.com** menggunakan fail [`render.yaml`](file:///c:/Users/Administrator%20KKM/Desktop/spectra-ai-tb/render.yaml).
   - Tetapkan pemboleh ubah persekitaran `OPENROUTER_API_KEY` pada servis `spectra-ai-tb-chat`.
2. **Konfigurasi URL Backend pada Frontend**:
   - Buka fail [`app-movil/frontend/src/environments/environment.prod.ts`](file:///c:/Users/Administrator%20KKM/Desktop/spectra-ai-tb/app-movil/frontend/src/environments/environment.prod.ts) dan masukkan URL awan bagi `chatApiUrl`, `cnnApiUrl`, dan `validateXrayApiUrl`.
   - Jalankan `npm run build:prod` di dalam `app-movil/frontend`. Hasil binaan di dalam `app-movil/frontend/www/` sedia dimuat naik ke Netlify, Vercel, Firebase Hosting, atau Render Static Site.

### Mod C: Aplikasi Mudah Alih Android (APK melalui Capacitor)
1. Pastikan `environment.prod.ts` mempunyai URL pelayan backend (IP LAN klinik atau URL HTTPS awan).
2. Bina aset web produksi dan segerakkan dengan Capacitor:
   ```bash
   cd app-movil/frontend
   npm run build:prod
   npx cap sync android
   npx cap open android
   ```
3. Di dalam **Android Studio**, pilih **Build > Build Bundle(s) / APK(s) > Build APK(s)** untuk menjana fail pemasang `.apk` bagi peranti Android (`my.gov.moh.pkdkn.spectraaitb`).

---

## Penafian Klinikal
Keputusan analisis AI yang dijana oleh **SPECTRA AI-TB** adalah untuk tujuan **saringan awal dan sokongan keputusan klinikal sahaja**. Pengesahan diagnosis muktamad hendaklah dibuat oleh Pegawai Perubatan bertauliah berdasarkan korelasi klinikal serta ujian mikrobiologi (seperti AFB kahak, GeneXpert MTB/RIF, dan kultur MTB) mengikut Garis Panduan Amalan Klinikal (CPG) Kementerian Kesihatan Malaysia.
