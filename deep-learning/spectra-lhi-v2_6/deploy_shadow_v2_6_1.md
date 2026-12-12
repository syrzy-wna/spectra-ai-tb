# SPECTRA-LHI v2.6.1 Silent Shadow Mode — Cloud Run Deployment Runbook

> **Deployment Policy:** `SPECTRA-LHI v2.1.1` remains 100% authoritative for all clinical outputs and API responses. `SPECTRA-LHI v2.6.1` (`microsoft/rad-dino` merged checkpoint) executes strictly in non-blocking, feature-flagged **Silent Shadow Mode** (`SHADOW_V26_ENABLED=false` by default) and emits Zero-PII telemetry only.

---

## 1. Cloud Run Container Sizing Assessment (Co-Hosted vs Dedicated Shadow)

- **Current Live Production (`spectrapkdkn-00029-pz2`, `asia-southeast1`):**
  - `4 GiB RAM / 1 vCPU`, `concurrency = 4`, `timeout = 300s`, `--workers 1 --threads 8`
  - Already holds **4 models resident in RAM**: `SPECTRA-LHI v2.1.1` ConvNeXt-Tiny TorchScript (~127 MB), DenseNet121 TFLite, OpenAI CLIP `ViT-B/32` (~350 MB), Multilingual SentenceTransformer + FAISS (~540 MB).
- **Incremental `RAD-DINO ViT-B/14` Footprint (`v2.6.1`):**
  - `best_v2_6_merged.pt`: `348.104 MB` (`332.0 MiB`) fp32 weights + `~450–650 MB` activation peak at `518x518` (`1,370` tokens) -> **`~1.0 GiB` incremental RSS** (`~2.8–3.2 GiB` peak RSS across all 5 models under request spikes).
  - Under `1 vCPU`, a `518x518` ViT-B/14 forward pass takes `~3–5s` and contends with live `v2.1.1` Gunicorn threads if `concurrency = 4`.
- **Sizing Recommendation:**
  - **Recommended Co-Hosted Shadow Revision:** **`8 GiB RAM / 4 vCPU`**, `concurrency = 2` (or `4`), `SHADOW_V26_MAX_WORKERS=1`, `SHADOW_V26_QUEUE_MAXSIZE=4`, `SHADOW_V26_TIMEOUT_SEC=15` (`6 GiB RAM / 2 vCPU` minimum safe floor).
  - **Long-Term High-Traffic Scaling:** Isolate `ShadowV26Engine` into an independent async Cloud Run shadow service (`4 GiB RAM / 4 vCPU`) triggered asynchronously so `spectrapkdkn` RAM stays untouched.

---

## 2. Upload Verified Bundle to GCS (One-Shot Cloud Shell)

Run locally (after verifying SHA256 against `RELEASE_MANIFEST_v2.6.1.json`):

```bash
export PROJECT_ID="gen-lang-client-0742709224"
export SHADOW_BUCKET="gs://gen-lang-client-0742709224-spectra-models/spectra-lhi-v2.6.1"

gcloud storage cp \
  deep-learning/spectra-lhi-v2_6/local_release_v2_6_1/best_v2_6_merged.pt \
  deep-learning/spectra-lhi-v2_6/local_release_v2_6_1/calibrator_v2_6.npz \
  deep-learning/spectra-lhi-v2_6/local_release_v2_6_1/thresholds_v2.6.yaml \
  deep-learning/spectra-lhi-v2_6/local_release_v2_6_1/RELEASE_MANIFEST_v2.6.1.json \
  "${SHADOW_BUCKET}/" \
  --project="${PROJECT_ID}"

gcloud storage ls --long "${SHADOW_BUCKET}/"
```

---

## 3. Deploy Tagged Shadow Candidate (`--no-traffic --tag shadow-v261`)

Never replace live production traffic directly. Build & deploy a tagged candidate first with upgraded RAM/CPU:

```bash
export PROJECT_ID="gen-lang-client-0742709224"
export REGION="asia-southeast1"
export SERVICE="spectrapkdkn"
export IMAGE="asia-southeast1-docker.pkg.dev/${PROJECT_ID}/spectra-repo/spectrapkdkn:v2.6.1-shadow"

gcloud builds submit --tag "${IMAGE}" --project="${PROJECT_ID}" .

gcloud run deploy "${SERVICE}" \
  --image="${IMAGE}" \
  --region="${REGION}" \
  --project="${PROJECT_ID}" \
  --memory=8Gi \
  --cpu=4 \
  --concurrency=2 \
  --timeout=300 \
  --no-traffic \
  --tag=shadow-v261 \
  --update-env-vars="\
SHADOW_V26_ENABLED=true,\
SHADOW_V26_GCS_URI=gs://gen-lang-client-0742709224-spectra-models/spectra-lhi-v2.6.1,\
SHADOW_V26_QUEUE_MAXSIZE=4,\
SHADOW_V26_TIMEOUT_SEC=15"
```

*(Note: Ensure existing `GEMINI_API_KEY`, `SPECTRA_DATA_STORE_ID`, and `ENABLE_DISCOVERY_ENGINE` env vars/secrets on `spectrapkdkn` are preserved.)*

---

## 4. Verify `v2.1.1` Parity & Zero-PII Shadow Telemetry Arrival

```bash
export TAGGED_URL="$(gcloud run services describe ${SERVICE} --region=${REGION} --project=${PROJECT_ID} --format='value(status.traffic[?tag==`shadow-v261`].url)')"

# 1. Health & live schema parity
curl -s "${TAGGED_URL}/ping" | jq .

# 2. Run one test CXR against /analyze-image and verify response matches v2.1.1 schema
#    (v2.1.1 response MUST contain zero v2.6.1 overrides)

# 3. Verify Zero-PII structured JSON telemetry arrived in Cloud Logging
gcloud logging read \
  'resource.type="cloud_run_revision" AND resource.labels.service_name="spectrapkdkn" AND textPayload:"spectra_v26_shadow_eval"' \
  --project="${PROJECT_ID}" \
  --limit=5 \
  --format="table(timestamp,textPayload)"
```

Once verified cleanly, shift traffic ONLY if ready to begin silent PKD/clinic shadow logging.

---

## 5. Offline Site Calibration (After >= 100 MO-Reviewed Scans)

Export Cloud Logging shadow records to `shadow_eval.jsonl` and run:

```bash
python deep-learning/spectra-lhi-v2_6/evaluate_local_blind_audit_v2_6.py \
  --mode site-calibrate \
  --shadow-jsonl shadow_eval.jsonl \
  --mo-labels-csv mo_ground_truth.csv \
  --min-samples 100 \
  --output-json deep-learning/spectra-lhi-v2_6/local_site_calibration_v2.6.1.json \
  --output-md deep-learning/spectra-lhi-v2_6/local_site_calibration_v2.6.1.md
```

---

## 6. Instant 1-Command Rollback

Option A (disable shadow engine instantly via env flag without changing code):
```bash
gcloud run services update spectrapkdkn --region=asia-southeast1 --project=gen-lang-client-0742709224 --update-env-vars=SHADOW_V26_ENABLED=false
```

Option B (pin 100% traffic back to pre-shadow baseline `spectrapkdkn-00029-pz2`):
```bash
gcloud run services update-traffic spectrapkdkn --region=asia-southeast1 --project=gen-lang-client-0742709224 --to-revisions=spectrapkdkn-00029-pz2=100
```
