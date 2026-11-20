# Perkhidmatan Pembantu Klinikal AI (RAG + DeepSeek-R1) — SPECTRA AI-TB

> Mikroservis REST API berasaskan Flask untuk menjana cadangan pengurusan klinikal Tuberkulosis menggunakan carian semantik **FAISS**, **SentenceTransformers**, dan model **DeepSeek-R1** melalui OpenRouter API, lengkap dengan mod sandaran (*fallback*) Garis Panduan Amalan Klinikal (CPG) KKM.

---

## Ciri-Ciri Utama

- **Carian Semantik (RAG)**: Mencari petikan garis panduan klinikal yang paling relevan menggunakan indeks vektor FAISS (`faiss_index.bin` & `faiss_chunks.pkl`).
- **Integrasi LLM & Mod Sandaran KKM**: Menggunakan model `deepseek/deepseek-r1` melalui OpenRouter dan beralih secara automatik kepada cadangan klinikal CPG KKM sekiranya kunci API tiada atau sambungan internet terputus.
- **Kesedaran Konteks Diagnosis**: Menerima status diagnosis dan peratus kebarangkalian TB daripada analisis CNN untuk memberikan jawapan yang tepat.

---

## Struktur Direktori

```
backend-chat/
├── server.py               # Kod utama pelayan Flask (Port 5001)
├── requirements.txt        # Senarai pakej Python
├── .env                    # Pemboleh ubah persekitaran (OPENROUTER_API_KEY)
├── render.yaml             # Konfigurasi deployment Render
└── resources/
    ├── faiss_index.bin     # Indeks vektor FAISS
    └── faiss_chunks.pkl    # Petikan teks garis panduan perubatan
```

---

## Cara Menjalankan Perkhidmatan

1. **Pasang pakej keperluan**
   ```bash
   pip install -r requirements.txt
   ```

2. **Tetapkan fail `.env` (Pilihan)**
   ```env
   OPENROUTER_API_KEY=sk-or-v1-xxxxxx
   ```

3. **Mulakan pelayan**
   ```bash
   python server.py
   ```
   Pelayan akan berjalan pada `http://0.0.0.0:5001`.

---

## Endpoint API

- `GET /ping`: Semakan status kesihatan pelayan.
- `POST /recommendation` (juga menyokong `POST /chat`): Menerima JSON `{"question": "...", "context": {"diagnosis": "...", "probability": 85.0}}` dan memulangkan `{"ok": true, "answer": "...", "content": "..."}`.
