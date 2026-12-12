# SPECTRA-LHI v2.6.1 Single-Engine Primary Cutover & Canary Runbook

> **Cutover Strategy:** Replace `v2.1.1` ConvNeXt-Tiny in container RAM with **`SPECTRA-LHI v2.6.1` (`microsoft/rad-dino` ViT-B/14 merged)** as the sole primary CXR engine (`CXR_ENGINE_VERSION=v2.6.1`), deploy first as a zero-traffic preview tag (`--tag v261 --no-traffic`), verify UI + real CXRs, and promote 100% traffic with instant 1-command rollback to `spectrapkdkn-00029-pz2`.

---

## 1. Cloud Run Single-Engine Sizing Assessment

Because `v2.1.1` `ConvNeXt-Tiny` (`~127 MB` weights + TorchScript buffers + TFLite) is **completely skipped** under `CXR_ENGINE_VERSION=v2.6.1`:
- **Active Models in Container:** `RAD-DINO ViT-B/14 Merged` (`348.104 MB` + `~550 MB` `518x518` activations) + OpenAI CLIP `ViT-B/32` + Multilingual SentenceTransformer + FAISS.
- **Recommended Cloud Run Spec (`spectrapkdkn`, request-based CPU billing):**
  - **`4 GiB RAM / 4 vCPU`**, `concurrency = 2` (or `4`), `timeout = 300s`, `--cpu-throttling` (default request-based allocation; no `--no-cpu-throttling` needed since telemetry emits synchronously before returning).
  - Minimum safe floor: `4 GiB RAM / 2 vCPU`.

---

## 2. Step 1 — Upload Verified `v2.6.1` Weights to Existing GCS Bucket

Target bucket: **`gs://spectrapkdkn-dev-archive/models/spectra-lhi-v2.6.1/`**

Run from repo root (verifying SHA256 against `RELEASE_MANIFEST_v2.6.1.json` first):

```bash
export PROJECT_ID="gen-lang-client-0742709224"
export GCS_V26_URI="gs://spectrapkdkn-dev-archive/models/spectra-lhi-v2.6.1"

# Verify local SHA256 prefixes (expected: 649ad18ca6f9 & aec783e74482)
sha256sum \
  deep-learning/spectra-lhi-v2_6/local_release_v2_6_1/best_v2_6_merged.pt \
  deep-learning/spectra-lhi-v2_6/local_release_v2_6_1/calibrator_v2_6.npz

# Upload weights, calibrator, locked YAML & manifest to GCS
gcloud storage cp \
  deep-learning/spectra-lhi-v2_6/local_release_v2_6_1/best_v2_6_merged.pt \
  deep-learning/spectra-lhi-v2_6/local_release_v2_6_1/calibrator_v2_6.npz \
  deep-learning/spectra-lhi-v2_6/local_release_v2_6_1/thresholds_v2.6.yaml \
  deep-learning/spectra-lhi-v2_6/local_release_v2_6_1/RELEASE_MANIFEST_v2.6.1.json \
  "${GCS_V26_URI}/" \
  --project="${PROJECT_ID}"

gcloud storage ls --long "${GCS_V26_URI}/"
```

---

## 3. Step 2 — Deploy Zero-Traffic Preview Revision (`--tag v261 --no-traffic`)

Ensure your local checkout / Cloud Shell is on branch `v2.6-raddino`, build the container image, and deploy with `--no-traffic --tag v261` (preserving all existing env vars and `GEMINI_API_KEY` secret):

```bash
export PROJECT_ID="gen-lang-client-0742709224"
export REGION="asia-southeast1"
export SERVICE="spectrapkdkn"
export IMAGE="asia-southeast1-docker.pkg.dev/${PROJECT_ID}/spectrapkdkn-repo/spectrapkdkn:v2.6.1"

gcloud builds submit --tag "${IMAGE}" --project="${PROJECT_ID}" .

gcloud run deploy "${SERVICE}" \
  --image="${IMAGE}" \
  --region="${REGION}" \
  --project="${PROJECT_ID}" \
  --memory=4Gi \
  --cpu=4 \
  --concurrency=2 \
  --timeout=300 \
  --no-traffic \
  --tag=v261 \
  --update-env-vars="\
CXR_ENGINE_VERSION=v2.6.1,\
SPECTRA_V26_GCS_URI=gs://spectrapkdkn-dev-archive/models/spectra-lhi-v2.6.1"
```

Retrieve the preview URL:
```bash
gcloud run services describe "${SERVICE}" --region="${REGION}" --project="${PROJECT_ID}" \
  --format='value(status.traffic[?tag==`v261`].url)'
```

---

## 4. Step 3 — Preview Verification Checklist (`https://v261---spectrapkdkn-...run.app`)

1. Open `/ping` and `/api/cnn/ping` — confirm `"engine": "spectra-lhi-v2.6.1"`, `"schema_version": "spectra-v2.6.1"`, `"input_size": 518`.
2. Open web UI in a fresh browser/incognito tab: confirm Splash finishes cleanly, then **First-Visit Version History Modal (`v2.6.1 • TERKINI`)** opens automatically with zero collision and persists dismissal to `localStorage` (`spectra_seen_changelog_version`), while `v2.6.1 • Sejarah Versi` remains clickable in header & footer.
3. Upload **2–3 real CXRs** through `/analyze-image`:
   - Confirm scores, calibrated **PTX** & **SPN** chips (no `[EXPERIMENTAL]` tags), inverse-aligned **`37x37` lung-parenchyma heatmap**, **Verified CPG Q&A (99)** drawer, and 2-page bilingual PDF report.
   - Verify Zero-PII telemetry arrives in Cloud Logging:
     ```bash
     gcloud logging read \
       'resource.type="cloud_run_revision" AND resource.labels.service_name="spectrapkdkn" AND textPayload:"spectra_v26_eval"' \
       --project="${PROJECT_ID}" --limit=5 --format="table(timestamp,textPayload)"
     ```

---

## 5. Step 4 — 1-Command 100% Cutover (Only After Preview Passes)

```bash
gcloud run services update-traffic spectrapkdkn \
  --region=asia-southeast1 \
  --project=gen-lang-client-0742709224 \
  --to-revisions=LATEST=100
```

---

## 6. Step 5 — 1-Command Instant Rollback (`v2.1.1-prod` @ `spectrapkdkn-00029-pz2`)

```bash
gcloud run services update-traffic spectrapkdkn \
  --region=asia-southeast1 \
  --project=gen-lang-client-0742709224 \
  --to-revisions=spectrapkdkn-00029-pz2=100
```
