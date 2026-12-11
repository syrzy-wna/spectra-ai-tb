#!/usr/bin/env bash
# SPECTRA-LHI v2.6 Turnkey Colab Pro L4 Training, Calibration, LoRA Merge & Tier-1 Evaluation Runner
set -euo pipefail

export HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

REPO_DIR="${REPO_DIR:-/content/spectra-ai-tb}"
DRIVE_V25_DIR="${DRIVE_V25_DIR:-/content/drive/MyDrive/SPECTRA_v2_5}"
DRIVE_V26_DIR="${DRIVE_V26_DIR:-/content/drive/MyDrive/SPECTRA_v2_6}"
SSD_SHARDS_DIR="${SSD_SHARDS_DIR:-/content/ssd_shards_v2_6}"
MANIFEST_JSONL="${SSD_SHARDS_DIR}/dataset_manifest_ssd_v2.2.jsonl"
DEDUP_JSON="${DRIVE_V26_DIR}/artifacts_v2_6/dedup_verification_report_v2.5.json"

mkdir -p "${DRIVE_V26_DIR}/artifacts_v2_6" "${SSD_SHARDS_DIR}"

echo "[1/5] Installing v2.6 dependencies (transformers, peft, accelerate, huggingface_hub)..."
python3 -m pip install -q -r "${REPO_DIR}/deep-learning/spectra-lhi-v2_6/requirements.txt"

echo "[2/5] Unpacking clean v2.5 shards (0 Tier-1 leakage) to local Colab SSD..."
if [[ ! -f "${MANIFEST_JSONL}" ]]; then
  python3 "${REPO_DIR}/deep-learning/spectra-lhi-v2_2/colab_shard_packer_v2_2.py" unpack \
    --shards-dir "${DRIVE_V25_DIR}/shards" \
    --dest-dir "${SSD_SHARDS_DIR}"
fi
cp -f "${DRIVE_V25_DIR}/artifacts_v2_5/dedup_verification_report_v2.5.json" "${DEDUP_JSON}"

echo "[3/5] Training SPECTRA-LHI v2.6 (microsoft/rad-dino + All-Linear LoRA, BF16 on L4)..."
python3 "${REPO_DIR}/deep-learning/spectra-lhi-v2_6/train_raddino_v2_6.py" \
  --manifest-jsonl "${MANIFEST_JSONL}" \
  --output-dir "${DRIVE_V26_DIR}/artifacts_v2_6" \
  --dedup-report-json "${DEDUP_JSON}" \
  --epochs 8 \
  --batch-size 16 \
  --grad-accum-steps 2 \
  --lr-lora 1e-4 \
  --lr-head 5e-4 \
  --loss-type bce \
  --label-smoothing 0.02 \
  --resume-if-exists

echo "[4/5] Running validation-only Per-Head Temperature Scaling vs Platt calibration..."
python3 "${REPO_DIR}/deep-learning/spectra-lhi-v2_6/calibrate_v2_6.py" \
  --val-outputs-npz "${DRIVE_V26_DIR}/artifacts_v2_6/val_outputs_best_v2_6.npz" \
  --artifact-dir "${DRIVE_V26_DIR}/artifacts_v2_6" \
  --thresholds-yaml "${REPO_DIR}/config/thresholds_v2.6.yaml"

echo "[5/5] Running Locked Zero-Refit Tier-1 External Validation (Montgomery 138 + Shenzhen 662)..."
python3 "${REPO_DIR}/deep-learning/spectra-lhi-v2_6/evaluate_tier1_v2_6.py" \
  --ckpt-path "${DRIVE_V26_DIR}/artifacts_v2_6/best_v2_6_merged.pt" \
  --calibrator-npz "${DRIVE_V26_DIR}/artifacts_v2_6/calibrator_v2_6.npz" \
  --thresholds-yaml "${REPO_DIR}/config/thresholds_v2.6.yaml" \
  --exp-log-json "${DRIVE_V26_DIR}/artifacts_v2_6/experiment_log_v2_6.json" \
  --dedup-report-json "${DEDUP_JSON}" \
  --output-json "${DRIVE_V26_DIR}/artifacts_v2_6/tier1_validation_metrics_v2.6.json" \
  --output-md "${DRIVE_V26_DIR}/artifacts_v2_6/tier1_validation_report_v2.6.md"

echo "[DONE] All v2.6 artifacts written to ${DRIVE_V26_DIR}/artifacts_v2_6/"
