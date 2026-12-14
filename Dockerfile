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
    CXR_ENGINE_VERSION=v2.6.1 \
    SPECTRA_V26_GCS_URI=gs://spectrapkdkn-dev-archive/models/spectra-lhi-v2.6.1 \
    SPECTRA_SEG_GCS_URI=gs://spectrapkdkn-dev-archive/models/spectra-lhi-v2.6.5 \
    SPECTRA_MODEL_VERSION=v2_1

WORKDIR /app

# Pakej sistem untuk OpenCV-headless, FAISS/PyTorch (libgomp1), git (OpenAI CLIP), dan WeasyPrint (Pango/Cairo/GDK-PixBuf)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libgomp1 \
    libglib2.0-0 \
    libpango-1.0-0 \
    libpangocairo-1.0-0 \
    libgdk-pixbuf-2.0-0 \
    libcairo2 \
    libffi-dev \
    fonts-dejavu-core \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Pasang gabungan kebergantungan Python produksi (PyTorch CPU-only wheel)
COPY app-movil/requirements-cloudrun.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt

# Pra-muat turun model CLIP ViT-B/32 ke dalam lapisan imej Docker
# supaya cold-start Cloud Run berjalan luar talian secara pantas & deterministik
RUN mkdir -p /app/.cache/clip && \
    python -c "import clip; clip.load('ViT-B/32', device='cpu')"

# Kunci mod luar talian HuggingFace selepas cache tersedia di dalam kontena
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

# 1. Salin modul ontologi asas, konfigurasi v2.6.1 & manifes SHA256 (bobot dimuat turun dari GCS semasa mula)
COPY deep-learning/spectra-lhi-v2/__init__.py \
     deep-learning/spectra-lhi-v2/ontology_v2.py \
     deep-learning/spectra-lhi-v2/dicom_windowing_and_cr_restore.py \
     /app/deep-learning/spectra-lhi-v2/

COPY config/thresholds_v2.6.yaml /app/config/thresholds_v2.6.yaml
COPY deep-learning/spectra-lhi-v2_6/artifacts_v2_6_1/RELEASE_MANIFEST_v2.6.1.json \
     deep-learning/spectra-lhi-v2_6/artifacts_v2_6_1/calibration_report_v2.6.csv \
     /app/deep-learning/spectra-lhi-v2_6/artifacts_v2_6_1/
COPY deep-learning/spectra-lhi-v2_6/artifacts_v2_6_5/SEG_MANIFEST_v2.6.5.json \
     /app/deep-learning/spectra-lhi-v2_6/artifacts_v2_6_5/

# 2. Salin ketiga-tiga backend, modul teras, data CPG, dan pintu masuk WSGI Cloud Run
COPY app-movil/report_generator.py /app/app-movil/report_generator.py
COPY app-movil/gcs_archive.py /app/app-movil/gcs_archive.py
COPY app-movil/auth_store.py /app/app-movil/auth_store.py
COPY app-movil/auth_service.py /app/app-movil/auth_service.py
COPY app-movil/clinical_assistant_v2.py /app/app-movil/clinical_assistant_v2.py
COPY app-movil/dicom_utils.py /app/app-movil/dicom_utils.py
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
