# ==============================================================================
# STAGE 1: Binaan Produksi Frontend Ionic Angular (`app-movil/frontend/www`)
# ==============================================================================
FROM node:20-alpine AS frontend-builder

WORKDIR /frontend
COPY app-movil/frontend/package*.json ./
RUN npm ci --legacy-peer-deps || npm install --legacy-peer-deps

COPY app-movil/frontend/ ./
RUN npm run build:prod

# ==============================================================================
# STAGE 2: Runtime Python Slim CPU + Model AI Penuh + Fail Statik Angular
# ==============================================================================
FROM python:3.11-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    MALLOC_ARENA_MAX=2 \
    XDG_CACHE_HOME=/app/.cache \
    TORCH_HOME=/app/.cache/torch \
    HF_HOME=/app/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/app/.cache/huggingface \
    SPECTRA_MODEL_VERSION=v2_1

WORKDIR /app

# Pakej sistem minimum untuk OpenCV-headless, FAISS/PyTorch (libgomp1), dan git (OpenAI CLIP)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libgomp1 \
    libglib2.0-0 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Pasang gabungan kebergantungan Python produksi (PyTorch CPU-only wheel)
COPY app-movil/requirements-cloudrun.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt

# Pra-muat turun model CLIP ViT-B/32 & SentenceTransformer ke dalam lapisan imej Docker
# supaya cold-start Cloud Run berjalan luar talian secara pantas & deterministik
RUN mkdir -p /app/.cache/clip && \
    python -c "import clip; clip.load('ViT-B/32', device='cpu')" && \
    python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('distiluse-base-multilingual-cased')"

# Kunci mod luar talian HuggingFace selepas cache tersedia di dalam kontena
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

# 1. Salin modul runtime SPECTRA-LHI v2 / v2.1 & artifak produksi yang diperlukan
COPY deep-learning/spectra-lhi-v2/__init__.py \
     deep-learning/spectra-lhi-v2/ontology_v2.py \
     deep-learning/spectra-lhi-v2/dicom_windowing_and_cr_restore.py \
     /app/deep-learning/spectra-lhi-v2/

COPY deep-learning/spectra-lhi-v2/artifacts_v2_1_512_convnext_tiny/spectra_lhi_v2_1.ts \
     deep-learning/spectra-lhi-v2/artifacts_v2_1_512_convnext_tiny/calibrator_v2_1.npz \
     deep-learning/spectra-lhi-v2/artifacts_v2_1_512_convnext_tiny/training_report_v2_1.json \
     deep-learning/spectra-lhi-v2/artifacts_v2_1_512_convnext_tiny/gate_report_v2_1.json \
     /app/deep-learning/spectra-lhi-v2/artifacts_v2_1_512_convnext_tiny/

COPY deep-learning/spectra-lhi-v2/artifacts_v2_384_convnext_tiny/spectra_lhi_v2.ts \
     deep-learning/spectra-lhi-v2/artifacts_v2_384_convnext_tiny/calibrator_v2.npz \
     deep-learning/spectra-lhi-v2/artifacts_v2_384_convnext_tiny/training_report_v2.json \
     /app/deep-learning/spectra-lhi-v2/artifacts_v2_384_convnext_tiny/

# 2. Salin ketiga-tiga backend, report_generator.py, dan pintu masuk WSGI Cloud Run
COPY app-movil/report_generator.py /app/app-movil/report_generator.py
COPY app-movil/gcs_archive.py /app/app-movil/gcs_archive.py
COPY app-movil/auth_store.py /app/app-movil/auth_store.py
COPY app-movil/auth_service.py /app/app-movil/auth_service.py
COPY app-movil/clinical_assistant_v2.py /app/app-movil/clinical_assistant_v2.py
COPY app-movil/cloud_run_server.py /app/app-movil/cloud_run_server.py
COPY app-movil/backend-cnn/ /app/app-movil/backend-cnn/
COPY app-movil/backend-validate-xrays/ /app/app-movil/backend-validate-xrays/
COPY app-movil/backend-chat/ /app/app-movil/backend-chat/
COPY data/cpg_spectra/ /app/data/cpg_spectra/

# 3. Salin hasil binaan Angular (www/) & aset logo rasmi KKM/PKDKN untuk report_generator.py
COPY --from=frontend-builder /frontend/www /app/app-movil/frontend/www
COPY --from=frontend-builder /frontend/src/assets /app/app-movil/frontend/src/assets

RUN mkdir -p /app/app-movil/backend-chat/logs

EXPOSE 8080

# 1 worker + 8 threads: semua 4 model AI berkongsi memori sama tanpa risiko fork OpenMP / OOM
CMD ["sh", "-c", "exec gunicorn --chdir /app/app-movil cloud_run_server:app --bind 0.0.0.0:${PORT:-8080} --workers 1 --threads 8 --timeout 300 --graceful-timeout 30 --keep-alive 5"]
