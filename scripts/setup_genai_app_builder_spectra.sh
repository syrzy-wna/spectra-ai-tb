#!/usr/bin/env bash
# ==============================================================================
# SPECTRA-LHI v2.3 Clinical AI CPG Setup (Google Cloud Shell / gcloud)
# Provisions Vertex AI Search (Discovery Engine) with Layout Parser chunking,
# CheckGrounding smoke test, and Gemini Decision 1 + Gemini 4 Hydrogen smoke test.
# ==============================================================================
set -euo pipefail

PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
if [[ -z "${PROJECT_ID}" || "${PROJECT_ID}" == "(unset)" ]]; then
  echo "ERROR: PROJECT_ID is not set. Run: export PROJECT_ID=your-gcp-project-id"
  exit 1
fi

LOCATION="${DISCOVERY_LOCATION:-global}"
BUCKET_LOCATION="${BUCKET_LOCATION:-asia-southeast1}"
DATA_STORE_ID="${SPECTRA_DATA_STORE_ID:-spectra-cpg-malaysia-ds}"
GCS_BUCKET="${SPECTRA_CPG_BUCKET:-${PROJECT_ID}-spectra-cpg}"
PDF_DIR="${PDF_DIR:-data/cpg_spectra/pdfs}"
SPECTRA_CLINICAL_MODEL="${SPECTRA_CLINICAL_MODEL:-gemini-4-hydrogen}"

echo "=== SPECTRA Clinical AI CPG Provisioner ==="
echo "PROJECT_ID             = ${PROJECT_ID}"
echo "DISCOVERY_LOCATION     = ${LOCATION}"
echo "DATA_STORE_ID          = ${DATA_STORE_ID}"
echo "GCS_BUCKET             = gs://${GCS_BUCKET}"
echo "PDF_DIR                = ${PDF_DIR}"
echo "SPECTRA_CLINICAL_MODEL = ${SPECTRA_CLINICAL_MODEL}"

# 1. Enable required Google Cloud APIs
echo "[1/4] Enabling discoveryengine, aiplatform, and storage APIs..."
gcloud services enable \
  discoveryengine.googleapis.com \
  aiplatform.googleapis.com \
  storage.googleapis.com \
  --project="${PROJECT_ID}"

# 2. Provision GCS bucket & upload verified %PDF- files
echo "[2/4] Ensuring gs://${GCS_BUCKET} exists and uploading CPG PDFs..."
if ! gcloud storage buckets describe "gs://${GCS_BUCKET}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
  gcloud storage buckets create "gs://${GCS_BUCKET}" \
    --project="${PROJECT_ID}" \
    --location="${BUCKET_LOCATION}" \
    --uniform-bucket-level-access
fi

shopt -s nullglob
PDF_FILES=("${PDF_DIR}"/*.pdf)
shopt -u nullglob
if [[ ${#PDF_FILES[@]} -eq 0 ]]; then
  echo "ERROR: No PDFs found in ${PDF_DIR}. Run: python scripts/fetch_spectra_cpg_corpus.py first."
  exit 1
fi
echo "Found ${#PDF_FILES[@]} verified PDF files in ${PDF_DIR}."
gcloud storage cp "${PDF_FILES[@]}" "gs://${GCS_BUCKET}/pdfs/" --project="${PROJECT_ID}"

# 3. Idempotently create Discovery Engine Data Store with Layout Parser & import PDFs
echo "[3/4] Provisioning Discovery Engine Data Store (${DATA_STORE_ID}) with Layout Parser..."
ACCESS_TOKEN="$(gcloud auth print-access-token)"
API_ROOT="https://discoveryengine.googleapis.com/v1/projects/${PROJECT_ID}/locations/${LOCATION}"

CREATE_RESP_FILE="$(mktemp)"
HTTP_CODE="$(
  curl -sS -o "${CREATE_RESP_FILE}" -w "%{http_code}" -X POST \
    -H "Authorization: Bearer ${ACCESS_TOKEN}" \
    -H "Content-Type: application/json" \
    -H "X-Goog-User-Project: ${PROJECT_ID}" \
    "${API_ROOT}/collections/default_collection/dataStores?dataStoreId=${DATA_STORE_ID}" \
    -d '{
      "displayName": "SPECTRA-LHI Malaysia CPG Clinical Corpus",
      "industryVertical": "GENERIC",
      "solutionTypes": ["SOLUTION_TYPE_SEARCH"],
      "contentConfig": "CONTENT_REQUIRED",
      "documentProcessingConfig": {
        "chunkingConfig": {
          "layoutBasedChunkingConfig": {
            "chunkSize": 500,
            "includeAncestorHeadings": true
          }
        },
        "defaultParsingConfig": {
          "layoutParsingConfig": {}
        }
      }
    }'
)"

if [[ "${HTTP_CODE}" == "200" || "${HTTP_CODE}" == "201" ]]; then
  echo "Created Data Store ${DATA_STORE_ID}."
elif [[ "${HTTP_CODE}" == "409" ]]; then
  echo "Data Store ${DATA_STORE_ID} already exists (HTTP 409) — continuing idempotently."
else
  echo "ERROR creating Data Store (HTTP ${HTTP_CODE}):"
  cat "${CREATE_RESP_FILE}"
  rm -f "${CREATE_RESP_FILE}"
  exit 1
fi
rm -f "${CREATE_RESP_FILE}"

echo "Triggering incremental PDF import from gs://${GCS_BUCKET}/pdfs/*.pdf..."
IMPORT_RESP="$(
  curl -sS -X POST \
    -H "Authorization: Bearer ${ACCESS_TOKEN}" \
    -H "Content-Type: application/json" \
    -H "X-Goog-User-Project: ${PROJECT_ID}" \
    "${API_ROOT}/collections/default_collection/dataStores/${DATA_STORE_ID}/branches/0/documents:import" \
    -d "{
      \"gcsSource\": {
        \"inputUris\": [\"gs://${GCS_BUCKET}/pdfs/*.pdf\"],
        \"dataSchema\": \"content\"
      },
      \"reconciliationMode\": \"INCREMENTAL\"
    }"
)"
echo "Import operation response: ${IMPORT_RESP}"

OP_NAME="$(python3 -c 'import json,sys; d=json.loads(sys.stdin.read()); print(d.get("name",""))' <<< "${IMPORT_RESP}")"
if [[ -n "${OP_NAME}" ]]; then
  echo "Polling Discovery Engine import operation ${OP_NAME}..."
  for _ in $(seq 1 60); do
    OP_JSON="$(
      curl -sS \
        -H "Authorization: Bearer ${ACCESS_TOKEN}" \
        -H "X-Goog-User-Project: ${PROJECT_ID}" \
        "https://discoveryengine.googleapis.com/v1/${OP_NAME}"
    )"
    IS_DONE="$(python3 -c 'import json,sys; d=json.loads(sys.stdin.read()); print(str(bool(d.get("done", False))).lower())' <<< "${OP_JSON}")"
    if [[ "${IS_DONE}" == "true" ]]; then
      echo "Import completed: ${OP_JSON}"
      break
    fi
    sleep 10
  done
fi

# 4. Live Smoke Tests (Search + CheckGrounding + gemini-decision-1 + gemini-4-hydrogen)
echo "[4/4] Running live smoke tests..."
SEARCH_OUT="$(
  curl -sS -X POST \
    -H "Authorization: Bearer ${ACCESS_TOKEN}" \
    -H "Content-Type: application/json" \
    -H "X-Goog-User-Project: ${PROJECT_ID}" \
    "${API_ROOT}/collections/default_collection/dataStores/${DATA_STORE_ID}/servingConfigs/default_search:search" \
    -d '{
      "query": "2HRZE 4HR pulmonary tuberculosis GeneXpert KKM CPG",
      "pageSize": 3,
      "contentSearchSpec": {
        "extractiveContentSpec": { "maxExtractiveSegmentCount": 2 }
      }
    }'
)"
echo "Discovery Engine Search preview: ${SEARCH_OUT:0:350}"

GROUND_OUT="$(
  curl -sS -X POST \
    -H "Authorization: Bearer ${ACCESS_TOKEN}" \
    -H "Content-Type: application/json" \
    -H "X-Goog-User-Project: ${PROJECT_ID}" \
    "${API_ROOT}/groundingConfigs/default_grounding_config:check" \
    -d '{
      "answerCandidate": "Standard drug-susceptible pulmonary tuberculosis treatment consists of 2HRZE followed by 4HR.",
      "facts": [
        { "factText": "For newly diagnosed drug-susceptible pulmonary tuberculosis, the standard KKM CPG 4th Ed regimen is 2 months of HRZE (isoniazid, rifampicin, pyrazinamide, ethambutol) followed by 4 months of HR." }
      ],
      "groundingSpec": { "citationThreshold": 0.70 }
    }'
)"
echo "CheckGrounding output: ${GROUND_OUT}"

if [[ -n "${GEMINI_API_KEY:-}" ]]; then
  python3 - <<'PYEOF'
import os
from google import genai
from google.genai import types

key = os.environ["GEMINI_API_KEY"]
dec_client = genai.Client(api_key=key, http_options={"api_version": "v1beta"})
dec_res = dec_client.decisions.create(
    model="gemini-decision-1",
    input="Patient presents with massive hemoptysis and SpO2 82% after CXR shows right tension pneumothorax.",
    questions={
        "is_acute_emergency": {"type": "noul", "instructions": "Does this indicate an immediate life-threatening emergency?"},
        "thinking_effort": {"type": "choice", "instructions": "Select reasoning effort.", "criteria": {"LOW": "Single fact lookup", "HIGH": "Complex case or emergency"}},
    },
)
print("gemini-decision-1 smoke OK:", {k: (getattr(v, "noul", None) or getattr(v, "choice", None)) for k, v in dec_res.answers.items()})

reason_model = os.getenv("SPECTRA_CLINICAL_MODEL", "gemini-4-hydrogen")
reason_client = genai.Client(api_key=key)
resp = reason_client.models.generate_content(
    model=reason_model,
    contents="State in 1 sentence what 2HRZE/4HR stands for under KKM TB CPG.",
    config=types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_level="HIGH"),
        max_output_tokens=1024,
    ),
)
print(f"{reason_model} smoke OK:", (resp.text or "").strip()[:160])
PYEOF
else
  echo "NOTE: GEMINI_API_KEY is unset in Cloud Shell — skipping Python Gemini SDK live smoke test."
fi

echo "=== Setup & Smoke Tests Complete ==="
