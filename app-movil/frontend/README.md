# SPECTRA AI-TB — Antara Muka Pengguna (Frontend Ionic + Angular)

> Antara muka web dan mudah alih rasmi bagi **SPECTRA AI-TB** (Unit Tibi/Kusta, Pejabat Kesihatan Daerah Kuala Nerus, Kementerian Kesihatan Malaysia). Dibina menggunakan **Ionic 8** dan **Angular 18** untuk memuat naik imej X-Ray dada (PNG/JPG/DICOM), memaparkan keputusan analisis kebarangkalian TB, menjana laporan saringan rasmi, serta berinteraksi dengan Pembantu Klinikal AI.

---

## Ciri-Ciri Utama

- **Muat Naik Pelbagai Format**: Menyokong fail imej standard (`PNG`, `JPG`, `JPEG`) dan fail perubatan **DICOM (`.dcm`)**.
- **Pengesahan Imej Pintar**: Menghubungi perkhidmatan CLIP untuk memastikan hanya imej X-Ray dada yang sah dianalisis.
- **Maklumat Pesakit & Laporan Rasmi**: Borang maklumat pesakit (Nama, No. KP/Rujukan, Umur, Jantina, Kategori Saringan) yang dimasukkan terus ke dalam **Laporan Saringan Radiologi AI** berformat A4 KKM.
- **Klasifikasi Risiko Klinikal**: Penunjuk visual automatik bagi Risiko Rendah (`<= 30%`), Risiko Sederhana (`31% - 70%`), dan Risiko Tinggi (`> 70%`).
- **Pembantu Klinikal AI (RAG)**: Sembang interaktif berasaskan konteks diagnosis untuk rujukan pengurusan kes TB.

---

## Struktur Direktori

```
frontend/
├── src/
│   ├── app/
│   │   ├── home/                  # Halaman utama saringan X-Ray & laporan
│   │   ├── chat-recommendation/   # Halaman Pembantu Klinikal AI
│   │   ├── services/              # Servis integrasi API & pengurusan keadaan
│   │   └── shared/                # Utiliti pemprosesan fail & DICOM
│   ├── assets/                    # Logo rasmi KKM, PKDKN & SPECTRA AI-TB
│   ├── environments/              # Konfigurasi URL API ( pembangunan & produksi )
│   └── index.html                 # Dokumen HTML utama
├── capacitor.config.ts            # Konfigurasi aplikasi mudah alih Capacitor
├── angular.json                   # Konfigurasi binaan Angular
└── package.json                   # Pakej keperluan & skrip binaan
```

---

## Pemasangan & Penggunaan

1. **Pasang pakej keperluan**
   ```bash
   npm install
   ```

2. **Jalankan pelayan pembangunan**
   ```bash
   npm start
   ```
   Aplikasi boleh diakses di `http://localhost:8100`.

3. **Bina untuk produksi (Deployment Web / APK)**
   ```bash
   npm run build:prod
   ```
   Fail binaan produksi akan dijana di dalam folder `www/`.
