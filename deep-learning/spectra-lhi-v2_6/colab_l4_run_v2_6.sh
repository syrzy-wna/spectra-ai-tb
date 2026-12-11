#!/usr/bin/env bash
# SPECTRA-LHI v2.6 Bulletproof Zero-Edit Colab Pro L4 End-to-End Pipeline Runner
# Stages saved idempotently to /content/drive/MyDrive/SPECTRA_LHI_v2_6_artifacts/
set -euo pipefail

export HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

REPO_DIR="${REPO_DIR:-/content/spectra-ai-tb}"
DRIVE_RAW_ZIPS="${DRIVE_RAW_ZIPS:-/content/drive/MyDrive/SPECTRA_CACHE_5TB/raw_zips}"
DRIVE_V25_DIR="${DRIVE_V25_DIR:-/content/drive/MyDrive/SPECTRA_v2_5}"
DRIVE_V26_DIR="${DRIVE_V26_DIR:-/content/drive/MyDrive/SPECTRA_LHI_v2_6_artifacts}"
SSD_SHARDS_DIR="${SSD_SHARDS_DIR:-/content/ssd_shards_v2_6}"
TIER1_CACHE_DIR="${TIER1_CACHE_DIR:-/content/tier1_vault_readonly}"

MANIFEST_JSONL="${SSD_SHARDS_DIR}/dataset_manifest_ssd_v2.2.jsonl"
SHARDS_COMPLETE="${DRIVE_V25_DIR}/shards/_SHARDS_COMPLETE.json"
SHARDS_INDEX="${DRIVE_V25_DIR}/shards/shards_index_512_v2.2.json"

STAGE1_MARKER="${DRIVE_V26_DIR}/STAGE1_TRAIN_DONE"
STAGE2_MARKER="${DRIVE_V26_DIR}/STAGE2_CALIBRATE_DONE"
STAGE3_MARKER="${DRIVE_V26_DIR}/STAGE3_TIER1_DONE"
STAGE4_MARKER="${DRIVE_V26_DIR}/STAGE4_MERGE_DONE"

mkdir -p "${DRIVE_V26_DIR}" "${SSD_SHARDS_DIR}"

echo "[0/4] Installing v2.6 dependencies & validating v2.5 Drive shards (0 Tier-1 leakage)..."
python3 -m pip install -q -r "${REPO_DIR}/deep-learning/spectra-lhi-v2_6/requirements.txt"

if [[ ! -f "${SHARDS_COMPLETE}" || ! -f "${SHARDS_INDEX}" ]]; then
  echo "[ERROR] Missing clean v2.5 Drive shard cache: ${SHARDS_COMPLETE} / ${SHARDS_INDEX}" >&2
  echo "Run SPECTRA_v2_5_Train_Colab_Pro.ipynb once or point DRIVE_V25_DIR to your Drive folder." >&2
  exit 1
fi

DEDUP_JSON="${DRIVE_V26_DIR}/dedup_verification_report_v2.5.json"
FOUND_DEDUP=""
for cand in \
  "${DRIVE_V25_DIR}/artifacts_v2_5/dedup_verification_report_v2.5.json" \
  "${DRIVE_V25_DIR}/manifest/dedup_verification_report_v2.5.json" \
  "${DRIVE_V25_DIR}/manifest/dedup_verification_report_v2.2.json" \
  "${REPO_DIR}/deep-learning/spectra-lhi-v2_2/artifacts_v2_5/dedup_verification_report_v2.5.json"
do
  if [[ -f "${cand}" ]]; then
    FOUND_DEDUP="${cand}"
    break
  fi
done
if [[ -z "${FOUND_DEDUP}" ]]; then
  echo "[ERROR] Clean dedup_verification_report_v2.5.json not found in Drive (${DRIVE_V25_DIR}) or repo!" >&2
  exit 1
fi
cp -f "${FOUND_DEDUP}" "${DEDUP_JSON}"

python3 - "${DEDUP_JSON}" "${SHARDS_COMPLETE}" <<'PY'
import json, sys
from pathlib import Path
dedup = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
comp = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
if not dedup.get("passed") or int(dedup.get("leaked_into_manifest", -1)) != 0:
    raise RuntimeError(f"Tier-1 dedup gate failed: {dedup}")
if not comp.get("completed"):
    raise RuntimeError(f"v2.5 shards incomplete: {comp}")
print(f"[OK] Zero Tier-1 leakage verified: clean_retained={dedup.get('clean_retained')}, leaked={dedup.get('leaked_into_manifest')}")
PY

if [[ ! -f "${MANIFEST_JSONL}" ]]; then
  echo "[UNPACK] Extracting v2.5 shards -> ${SSD_SHARDS_DIR}..."
  python3 - "${REPO_DIR}" "${SHARDS_INDEX}" "${SSD_SHARDS_DIR}" <<'PY'
import sys
from pathlib import Path
repo_dir, idx_p, ssd_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(repo_dir / "deep-learning"))
sys.path.insert(0, str(repo_dir / "deep-learning" / "spectra-lhi-v2_2"))
import _bootstrap  # noqa: F401
from spectra_lhi_v2_2.colab_shard_packer_v2_2 import unpack_shards_to_ssd
out = unpack_shards_to_ssd(shards_index_json=idx_p, ssd_root=ssd_dir)
n = sum(1 for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip())
print(f"[OK] Unpacked {n} CXRs -> {out}")
PY
fi

# Stage 1: Train RAD-DINO + All-Linear LoRA (auto OOM fallback 16x2 -> 8x4)
if [[ -f "${STAGE1_MARKER}" && -f "${DRIVE_V26_DIR}/best_v2_6.pt" && -f "${DRIVE_V26_DIR}/val_outputs_best_v2_6.npz" ]]; then
  echo "[STAGE 1 SKIP] Found ${STAGE1_MARKER} and best_v2_6.pt on Drive."
else
  echo "[STAGE 1] Training SPECTRA-LHI v2.6 (RAD-DINO LoRA, bfloat16 on L4, --resume-if-exists)..."
  TRAIN_LOG="/tmp/v26_train.log"
  set +e
  python3 "${REPO_DIR}/deep-learning/spectra-lhi-v2_6/train_raddino_v2_6.py" \
    --manifest-jsonl "${MANIFEST_JSONL}" \
    --output-dir "${DRIVE_V26_DIR}" \
    --dedup-report-json "${DEDUP_JSON}" \
    --epochs 8 \
    --batch-size 16 \
    --grad-accum-steps 2 \
    --lr-lora 1e-4 \
    --lr-head 5e-4 \
    --loss-type bce \
    --label-smoothing 0.02 \
    --resume-if-exists \
    --no-export-merged-on-best 2>&1 | tee "${TRAIN_LOG}"
  TRAIN_RC=${PIPESTATUS[0]}
  set -e
  if [[ ${TRAIN_RC} -ne 0 ]]; then
    if grep -qiE "out of memory|CUDA out of memory|CUDNN_STATUS_ALLOC_FAILED" "${TRAIN_LOG}"; then
      echo "[WARN] CUDA OOM at batch_size=16; falling back cleanly to batch_size=8, grad_accum=4 (--resume-if-exists)..."
      python3 "${REPO_DIR}/deep-learning/spectra-lhi-v2_6/train_raddino_v2_6.py" \
        --manifest-jsonl "${MANIFEST_JSONL}" \
        --output-dir "${DRIVE_V26_DIR}" \
        --dedup-report-json "${DEDUP_JSON}" \
        --epochs 8 \
        --batch-size 8 \
        --grad-accum-steps 4 \
        --lr-lora 1e-4 \
        --lr-head 5e-4 \
        --loss-type bce \
        --label-smoothing 0.02 \
        --resume-if-exists \
        --no-export-merged-on-best
    else
      exit ${TRAIN_RC}
    fi
  fi
  date -u +"%Y-%m-%dT%H:%M:%SZ" > "${STAGE1_MARKER}"
  echo "[STAGE 1 DONE] Marker written to ${STAGE1_MARKER}"
fi

# Stage 2: Per-Head Temperature Scaling vs Platt Calibration
if [[ -f "${STAGE2_MARKER}" && -f "${DRIVE_V26_DIR}/calibrator_v2_6.npz" && -f "${DRIVE_V26_DIR}/thresholds_v2.6.yaml" ]]; then
  echo "[STAGE 2 SKIP] Found ${STAGE2_MARKER} on Drive."
  cp -f "${DRIVE_V26_DIR}/thresholds_v2.6.yaml" "${REPO_DIR}/config/thresholds_v2.6.yaml"
else
  echo "[STAGE 2] Running validation-only per-head Temperature Scaling vs Platt..."
  if [[ ! -f "${DRIVE_V26_DIR}/best_v2_6.pt" || ! -f "${DRIVE_V26_DIR}/val_outputs_best_v2_6.npz" ]]; then
    echo "[ERROR] Missing best_v2_6.pt or val_outputs_best_v2_6.npz in ${DRIVE_V26_DIR}" >&2
    exit 1
  fi
  python3 "${REPO_DIR}/deep-learning/spectra-lhi-v2_6/calibrate_v2_6.py" \
    --val-outputs-npz "${DRIVE_V26_DIR}/val_outputs_best_v2_6.npz" \
    --artifact-dir "${DRIVE_V26_DIR}" \
    --thresholds-yaml "${REPO_DIR}/config/thresholds_v2.6.yaml"
  date -u +"%Y-%m-%dT%H:%M:%SZ" > "${STAGE2_MARKER}"
  echo "[STAGE 2 DONE] Saved calibrator_v2_6.npz & thresholds_v2.6.yaml"
fi

# Stage 3: Locked Zero-Refit Tier-1 External Validation (Montgomery 138 + Shenzhen 662)
LOCAL_CACHE_ARG=()
if [[ -d "${DRIVE_RAW_ZIPS}/tier1_montgomery" && -d "${DRIVE_RAW_ZIPS}/tier1_shenzhen" ]]; then
  python3 - "${DRIVE_RAW_ZIPS}" "${TIER1_CACHE_DIR}" <<'PY'
import sys, zipfile
from pathlib import Path
zroot, dest = Path(sys.argv[1]), Path(sys.argv[2])
for cname, zdir in (("montgomery", zroot / "tier1_montgomery"), ("shenzhen", zroot / "tier1_shenzhen")):
    out_d = dest / cname
    marker = out_d / ".extracted_ok"
    zips = sorted(zdir.glob("*.zip"))
    if zips and not marker.is_file():
        out_d.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zips[0], "r") as zf:
            zf.extractall(out_d)
        marker.write_text(str(zips[0]), encoding="utf-8")
PY
  if [[ -f "${TIER1_CACHE_DIR}/montgomery/.extracted_ok" && -f "${TIER1_CACHE_DIR}/shenzhen/.extracted_ok" ]]; then
    LOCAL_CACHE_ARG=(--local-cache-dir "${TIER1_CACHE_DIR}")
  fi
fi

if [[ -f "${STAGE3_MARKER}" && -f "${DRIVE_V26_DIR}/tier1_validation_metrics_v2.6.json" && -f "${DRIVE_V26_DIR}/tier1_validation_report_v2.6.md" ]]; then
  echo "[STAGE 3 SKIP] Found ${STAGE3_MARKER} on Drive."
else
  echo "[STAGE 3] Evaluating Locked Tier-1 (Montgomery 138 + Shenzhen 662, 1000-iter bootstrap)..."
  python3 "${REPO_DIR}/deep-learning/spectra-lhi-v2_6/evaluate_tier1_v2_6.py" \
    --ckpt-path "${DRIVE_V26_DIR}/best_v2_6.pt" \
    --calibrator-npz "${DRIVE_V26_DIR}/calibrator_v2_6.npz" \
    --thresholds-yaml "${DRIVE_V26_DIR}/thresholds_v2.6.yaml" \
    --exp-log-json "${DRIVE_V26_DIR}/experiment_log_v2_6.json" \
    --dedup-report-json "${DEDUP_JSON}" \
    --output-json "${DRIVE_V26_DIR}/tier1_validation_metrics_v2.6.json" \
    --output-md "${DRIVE_V26_DIR}/tier1_validation_report_v2.6.md" \
    --batch-size 16 \
    --n-boot 1000 \
    "${LOCAL_CACHE_ARG[@]}"
  date -u +"%Y-%m-%dT%H:%M:%SZ" > "${STAGE3_MARKER}"
  echo "[STAGE 3 DONE] Saved Tier-1 metrics & report -> ${DRIVE_V26_DIR}"
fi

# Stage 4: Conditional LoRA Merge Export (Combined Tier-1 AUROC >= 0.88) & Full Report Output
COMB_AUROC=$(python3 - "${DRIVE_V26_DIR}/tier1_validation_metrics_v2.6.json" <<'PY'
import json, sys
from pathlib import Path
d = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(float(d["cohorts"]["Combined_Tier1_800"]["ptb_metrics"]["auroc"]))
PY
)
MERGE_PASS=$(python3 -c "print('1' if float('${COMB_AUROC}') >= 0.88 else '0')")
if [[ "${MERGE_PASS}" == "1" ]]; then
  if [[ ! -f "${STAGE4_MARKER}" || ! -f "${DRIVE_V26_DIR}/best_v2_6_merged.pt" ]]; then
    echo "[STAGE 4] Combined Tier-1 AUROC=${COMB_AUROC} >= 0.88 -> merging LoRA weights to ${DRIVE_V26_DIR}/best_v2_6_merged.pt..."
    python3 "${REPO_DIR}/deep-learning/spectra-lhi-v2_6/model_raddino_v2_6.py" \
      --ckpt-path "${DRIVE_V26_DIR}/best_v2_6.pt" \
      --output-path "${DRIVE_V26_DIR}/best_v2_6_merged.pt"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "${STAGE4_MARKER}"
  fi
else
  echo "[STAGE 4] Combined Tier-1 AUROC=${COMB_AUROC} < 0.88 -> skipping standalone merged inference export."
fi

echo "========================================================================"
cat "${DRIVE_V26_DIR}/tier1_validation_report_v2.6.md"
echo "========================================================================"
