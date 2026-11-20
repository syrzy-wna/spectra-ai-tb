# Perkhidmatan Pengesahan Imej X-Ray (OpenAI CLIP) — SPECTRA AI-TB

> Mikroservis REST API berasaskan Flask yang menggunakan model **OpenAI CLIP (`ViT-B/32`)** untuk mengesahkan sama ada imej yang dimuat naik oleh pengguna adalah imej radiografi dada (*Chest X-Ray*) yang sah sebelum dianalisis oleh model CNN.

---

## Ciri-Ciri Utama

- **Pengesahan Semantik CLIP**: Membandingkan imej yang dimuat naik dengan pelbagai kelas imej (X-Ray dada, imej perubatan lain, foto manusia, objek umum) untuk menolak imej yang tidak berkaitan.
- **Sokongan DICOM & Imej Standard**: Menyokong input Base64 bagi imej PNG/JPG dan fail DICOM (`.dcm`).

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
   Pelayan akan berjalan pada `http://0.0.0.0:5002`.

---

## Endpoint API

- `GET /ping`: Semakan status kesihatan pelayan.
- `POST /validate-xray`:
  - **Input**: `{"image": "<rentetan base64>"}`
  - **Output**:
    ```json
    {
      "is_xray": true,
      "score": 0.9124,
      "top_label": "a chest X-ray radiograph showing lungs and ribs",
      "all_probs": { ... }
    }
    ```
