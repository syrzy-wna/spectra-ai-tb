"""Feature-flagged Silent Shadow Mode engine for SPECTRA-LHI v2.6.1 (RAD-DINO Merged).

Production Safety Guarantees:
1. Disabled by default (`SHADOW_V26_ENABLED=false`): zero GCS downloads, zero model weights
   loaded, and zero RAM/CPU overhead on live Cloud Run containers.
2. Checksum-verified startup: downloads `best_v2_6_merged.pt`, `calibrator_v2_6.npz`, and
   `thresholds_v2.6.yaml` against `RELEASE_MANIFEST_v2.6.1.json`; disables cleanly on error.
3. Non-blocking bounded execution: `max_workers=1`, bounded pending queue (drops newest
   immediately when full), hard per-scan timeout watchdog, strict `try/except`.
4. Zero-PII structured telemetry: strict key allowlist emitting only non-identifying metrics.
"""

from __future__ import annotations

import atexit
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

V26_BACKBONE_IMAGE_SIZE = 518
V26_NORM_MEAN = 0.5307
V26_NORM_STD = 0.2583

V26_DEFAULT_LABELS: Tuple[str, ...] = (
    "TB_ACT_INFILTRATE",
    "TB_ACT_CONSOLIDATION",
    "TB_ACT_CAVITATION",
    "TB_ACT_MILIARY",
    "TB_ACT_HILAR_ADENOPATHY",
    "TB_INACT_FIBROSIS",
    "TB_INACT_CALCIFICATION",
    "CA_SPN_NODULE",
    "CA_MASS",
    "CA_MEDIASTINAL_WIDENING",
    "AIR_BRONCHIECTASIS",
    "AIR_HYPERINFLATION",
    "ILD_RETICULAR",
    "CRIT_PNEUMOTHORAX",
    "PLEURA_EFFUSION_RIGHT",
    "PLEURA_EFFUSION_LEFT",
    "CARDIO_CARDIOMEGALY",
)

MANIFEST_FILENAME = "RELEASE_MANIFEST_v2.6.1.json"
REQUIRED_BUNDLE_FILES: Tuple[str, ...] = (
    "best_v2_6_merged.pt",
    "calibrator_v2_6.npz",
    "thresholds_v2.6.yaml",
)

ALLOWED_SHADOW_TELEMETRY_KEYS: frozenset[str] = frozenset(
    {
        "event",
        "timestamp_utc",
        "ref_id",
        "screening_type",
        "age_bucket",
        "gender",
        "v211_tb_prob",
        "v211_ptx_banner",
        "v261_tb_logit",
        "v261_tb_prob",
        "v261_tb_flag",
        "v261_ptx_prob",
        "v261_ptx_banner",
        "v261_spn_prob",
        "v261_outer12_attn_share",
        "v261_latency_ms",
        "model_version",
        "model_sha256_short",
    }
)

FORBIDDEN_PII_KEYS: frozenset[str] = frozenset(
    {
        "patient_name",
        "name",
        "ic",
        "nric",
        "mrn",
        "passport",
        "email",
        "phone",
        "address",
        "filename",
        "file_path",
        "image",
        "image_b64",
        "original_image",
        "annotated_image",
        "raw_rgb",
        "report",
        "uid",
        "user_id",
    }
)


def is_shadow_v26_enabled() -> bool:
    """Return True only when `SHADOW_V26_ENABLED` is explicitly turned on."""
    raw = os.getenv("SHADOW_V26_ENABLED", "false").strip().lower()
    return raw in ("1", "true", "yes", "on")


def sha256_file(path: Path | str) -> str:
    """Compute SHA256 hex digest of a file in streaming chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def bucket_age(age_years: Optional[float]) -> str:
    """Discretize patient age into privacy-safe coarse buckets."""
    if age_years is None:
        return "unknown"
    try:
        val = float(age_years)
    except (TypeError, ValueError):
        return "unknown"
    if not np.isfinite(val) or val < 0.0:
        return "unknown"
    if val < 18.0:
        return "<18"
    if val < 40.0:
        return "18-39"
    if val < 60.0:
        return "40-59"
    return "60+"


def normalize_gender_token(gender: Any) -> str:
    """Normalize gender metadata to `M`, `F`, or `unknown` without free text."""
    tok = str(gender or "").strip().lower()
    if tok in ("m", "male", "lelaki", "l"):
        return "M"
    if tok in ("f", "female", "perempuan", "wanita", "p"):
        return "F"
    return "unknown"


def sanitize_shadow_telemetry(record: Mapping[str, Any]) -> Dict[str, Any]:
    """Strip any non-allowlisted keys so telemetry strictly remains Zero-PII."""
    clean: Dict[str, Any] = {}
    for k in ALLOWED_SHADOW_TELEMETRY_KEYS:
        if k in record:
            clean[k] = record[k]
    return clean


def validate_zero_pii_telemetry(record: Mapping[str, Any]) -> bool:
    """Verify a telemetry record contains zero PII keys and only allowlisted fields."""
    keys = {str(k) for k in record.keys()}
    lower_keys = {k.lower() for k in keys}
    if lower_keys & FORBIDDEN_PII_KEYS:
        return False
    return keys.issubset(ALLOWED_SHADOW_TELEMETRY_KEYS)


def _trim_dark_borders_safe(
    img: np.ndarray,
    dark_thresh: float = 0.03,
    max_trim_frac: float = 0.14,
    safety_margin_px: int = 4,
) -> np.ndarray:
    """Deterministically trim uniform dark outer margins before lung ROI extraction."""
    if img is None or img.size == 0:
        raise ValueError("Empty image passed to _trim_dark_borders_safe")
    work = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = work.shape[:2]
    if h < 16 or w < 16:
        return work.copy()
    wf = work.astype(np.float32)
    p99 = float(np.percentile(wf, 99.0))
    if p99 <= 1e-6:
        return work.copy()
    norm = np.clip(wf / p99, 0.0, 1.0)
    row_p90 = np.percentile(norm, 90.0, axis=1)
    col_p90 = np.percentile(norm, 90.0, axis=0)
    max_y = int(max_trim_frac * h)
    max_x = int(max_trim_frac * w)

    top = 0
    while top < max_y and row_p90[top] <= dark_thresh:
        top += 1
    bottom = h
    while (h - bottom) < max_y and bottom > top + 1 and row_p90[bottom - 1] <= dark_thresh:
        bottom -= 1
    left = 0
    while left < max_x and col_p90[left] <= dark_thresh:
        left += 1
    right = w
    while (w - right) < max_x and right > left + 1 and col_p90[right - 1] <= dark_thresh:
        right -= 1

    if top > 0:
        top = max(0, top - int(safety_margin_px))
    if bottom < h:
        bottom = min(h, bottom + int(safety_margin_px))
    if left > 0:
        left = max(0, left - int(safety_margin_px))
    if right < w:
        right = min(w, right + int(safety_margin_px))

    min_keep = 1.0 - 2.0 * float(max_trim_frac)
    if (bottom - top) < int(round(min_keep * h)) or (right - left) < int(round(min_keep * w)):
        return work.copy()
    if top == 0 and bottom == h and left == 0 and right == w:
        return work.copy()
    return work[top:bottom, left:right].copy()


def _lung_roi_crop_safe_v26(
    gray: np.ndarray,
    margin_frac: float = 0.03,
    min_keep_frac: float = 0.65,
) -> np.ndarray:
    """Safely strip outer scanner/collimator dark or uniform borders with a 3% buffer."""
    work = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY) if gray.ndim == 3 else gray
    h, w = work.shape[:2]
    if h < 32 or w < 32:
        return work.copy()
    pre = _trim_dark_borders_safe(work, dark_thresh=0.03, max_trim_frac=0.14, safety_margin_px=4)
    ph, pw = pre.shape[:2]
    scale = min(1.0, 256.0 / float(max(ph, pw)))
    sw = max(32, int(round(pw * scale)))
    sh = max(32, int(round(ph * scale)))
    small = cv2.resize(pre, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)

    p1, p99 = np.percentile(small, [1.0, 99.0])
    denom = max(float(p99 - p1), 1e-6)
    norm = np.clip((small - float(p1)) / denom, 0.0, 1.0)
    mu = cv2.blur(norm, (5, 5))
    mu2 = cv2.blur(norm * norm, (5, 5))
    local_std = np.sqrt(np.maximum(mu2 - mu * mu, 0.0))

    fg = ((norm > 0.05) & (~((norm >= 0.96) & (local_std < 0.015)))) | (local_std >= 0.025)
    fg_u8 = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
    _, lbl_map, stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)

    cy0, cy1 = int(round(0.20 * sh)), int(round(0.80 * sh))
    cx0, cx1 = int(round(0.20 * sw)), int(round(0.80 * sw))
    center_labels = set(np.unique(lbl_map[cy0:cy1, cx0:cx1]).tolist()) - {0}
    if not center_labels:
        return pre

    y_min, x_min, y_max, x_max = sh, sw, 0, 0
    min_area = 0.02 * float(sh * sw)
    kept_any = False
    for cid in center_labels:
        area = float(stats[cid, cv2.CC_STAT_AREA])
        if area < min_area and len(center_labels) > 1:
            continue
        x0 = int(stats[cid, cv2.CC_STAT_LEFT])
        y0 = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        x_min = min(x_min, x0)
        y_min = min(y_min, y0)
        x_max = max(x_max, x0 + bw)
        y_max = max(y_max, y0 + bh)
        kept_any = True

    if not kept_any or x_max <= x_min or y_max <= y_min:
        return pre

    ox0 = int(round((x_min / float(sw)) * pw))
    oy0 = int(round((y_min / float(sh)) * ph))
    ox1 = int(round((x_max / float(sw)) * pw))
    oy1 = int(round((y_max / float(sh)) * ph))

    pad_x = max(2, int(round(margin_frac * pw)))
    pad_y = max(2, int(round(margin_frac * ph)))
    ox0 = max(0, ox0 - pad_x)
    oy0 = max(0, oy0 - pad_y)
    ox1 = min(pw, ox1 + pad_x)
    oy1 = min(ph, oy1 + pad_y)

    if (oy1 - oy0) < int(round(min_keep_frac * ph)):
        oy0, oy1 = 0, ph
    if (ox1 - ox0) < int(round(min_keep_frac * pw)):
        ox0, ox1 = 0, pw
    return pre[oy0:oy1, ox0:ox1].copy()


def preprocess_gray_to_v26_tensor(raw_gray: np.ndarray) -> torch.Tensor:
    """Exact deterministic v2.6 RAD-DINO inference preprocessing (`[1, 3, 518, 518]`)."""
    if raw_gray is None or raw_gray.size == 0:
        raise ValueError("Empty radiograph image passed to preprocess_gray_to_v26_tensor")
    work = cv2.cvtColor(raw_gray, cv2.COLOR_BGR2GRAY) if raw_gray.ndim == 3 else raw_gray
    if work.dtype != np.uint8:
        lo, hi = np.percentile(work.astype(np.float32), [0.1, 99.9])
        denom = max(float(hi - lo), 1e-6)
        work = np.clip((work.astype(np.float32) - float(lo)) / denom * 255.0, 0, 255).astype(np.uint8)

    work = _lung_roi_crop_safe_v26(work, margin_frac=0.03, min_keep_frac=0.65)
    p1, p99 = np.percentile(work.astype(np.float32), [1.0, 99.0])
    denom_c = float(p99 - p1)
    if denom_c > 1e-6:
        work = np.clip((work.astype(np.float32) - float(p1)) / denom_c * 255.0, 0, 255).astype(np.uint8)

    h, w = work.shape[:2]
    scale = float(V26_BACKBONE_IMAGE_SIZE) / float(max(h, w))
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    resized = np.clip(cv2.resize(work, (new_w, new_h), interpolation=cv2.INTER_CUBIC), 0, 255).astype(np.uint8)

    top = (V26_BACKBONE_IMAGE_SIZE - new_h) // 2
    bottom = V26_BACKBONE_IMAGE_SIZE - new_h - top
    left = (V26_BACKBONE_IMAGE_SIZE - new_w) // 2
    right = V26_BACKBONE_IMAGE_SIZE - new_w - left
    u8_518 = cv2.copyMakeBorder(resized, top, bottom, left, right, borderType=cv2.BORDER_CONSTANT, value=0)

    arr01 = np.clip(u8_518.astype(np.float32) / 255.0, 0.0, 1.0)
    norm = (arr01 - V26_NORM_MEAN) / V26_NORM_STD
    chw = np.repeat(norm[None, :, :], 3, axis=0).astype(np.float32)
    return torch.from_numpy(chw).unsqueeze(0)


def compute_outer12_attn_share(attn_map_2d: np.ndarray) -> float:
    """Compute fraction of spatial patch attention mass residing in the outer 12% border ring."""
    arr = np.asarray(attn_map_2d, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] < 3:
        return 0.0
    total = float(np.sum(arr))
    if total <= 1e-12:
        return 0.0
    gh, gw = arr.shape
    bh = max(1, int(round(0.12 * gh)))
    bw = max(1, int(round(0.12 * gw)))
    inner = arr[bh : gh - bh, bw : gw - bw] if (gh > 2 * bh and gw > 2 * bw) else np.zeros((0, 0))
    outer_sum = total - float(np.sum(inner))
    return round(float(np.clip(outer_sum / total, 0.0, 1.0)), 5)


class _GatedPatchAttentionPool2d(nn.Module):
    """Exact runtime match to `GatedPatchAttentionPool2d` in merged checkpoints."""

    def __init__(self, hidden_size: int = 768, attn_dim: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.attn_v = nn.Linear(hidden_size, attn_dim)
        self.attn_u = nn.Linear(hidden_size, attn_dim)
        self.drop = nn.Dropout(float(dropout))
        self.attn_score = nn.Linear(attn_dim, 1)

    def forward(self, patch_tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, n_tok, _ = patch_tokens.shape
        gated = torch.tanh(self.attn_v(patch_tokens)) * torch.sigmoid(self.attn_u(patch_tokens))
        scores = self.attn_score(self.drop(gated)).squeeze(-1)
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.bmm(weights.unsqueeze(1), patch_tokens).squeeze(1)
        grid = int(round(np.sqrt(float(n_tok))))
        attn_map = weights.view(bsz, grid, grid) if grid * grid == n_tok else weights.unsqueeze(1)
        return pooled, attn_map


class _SelfContainedMergedRadDinoNet(nn.Module):
    """Self-contained zero-PEFT merged RAD-DINO model (runs strictly offline under HF_HUB_OFFLINE=1)."""

    def __init__(self, backbone: nn.Module, hidden_size: int, num_heads: int, attn_dim: int, head_dropout: float) -> None:
        super().__init__()
        self.backbone = backbone
        cfg = backbone.config
        self.num_register_tokens = int(getattr(cfg, "num_register_tokens", 0) or 0)
        self.patch_pool = _GatedPatchAttentionPool2d(hidden_size=hidden_size, attn_dim=attn_dim, dropout=0.1)
        feat_dim = hidden_size * 2
        self.head_norm = nn.LayerNorm(feat_dim)
        self.head_drop = nn.Dropout(float(head_dropout))
        self.classifier = nn.Linear(feat_dim, int(num_heads))

    def forward(self, pixel_values: torch.Tensor) -> Dict[str, torch.Tensor]:
        hidden = self.backbone(pixel_values=pixel_values, return_dict=True).last_hidden_state
        cls_tok = hidden[:, 0, :]
        n_reg = max(0, int(self.num_register_tokens))
        patch_toks = hidden[:, 1 + n_reg :, :]
        patch_pooled, attn_map = self.patch_pool(patch_toks)
        fused = torch.cat([cls_tok, patch_pooled], dim=-1)
        logits = self.classifier(self.head_drop(self.head_norm(fused)))
        return {"pathology_logits": logits, "patch_attention_map": attn_map}


def _adapt_dinov2_attn_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    target_keys: set[str],
) -> Dict[str, torch.Tensor]:
    """Remap DINOv2 attention keys across Transformers versions (`q_proj` <-> `attention.query`) preserving strict load."""
    src = dict(state_dict)
    if set(src.keys()) == target_keys:
        return src
    pairs = (
        (".attention.q_proj.", ".attention.attention.query."),
        (".attention.k_proj.", ".attention.attention.key."),
        (".attention.v_proj.", ".attention.attention.value."),
        (".attention.o_proj.", ".attention.output.dense."),
    )
    out: Dict[str, torch.Tensor] = {}
    for k, v in src.items():
        new_k = k
        if new_k not in target_keys:
            for a, b in pairs:
                if a in new_k:
                    cand = new_k.replace(a, b)
                    if cand in target_keys:
                        new_k = cand
                        break
                elif b in new_k:
                    cand = new_k.replace(b, a)
                    if cand in target_keys:
                        new_k = cand
                        break
        out[new_k] = v
    return out


def _parse_thresholds_yaml(path: Path) -> Dict[str, Any]:
    raw_text = path.read_text(encoding="utf-8")
    try:
        import yaml

        data = yaml.safe_load(raw_text) or {}
    except Exception:
        data = {}
    return data if isinstance(data, dict) else {}


def _extract_manifest_sha(manifest_data: Mapping[str, Any], filename: str) -> Optional[str]:
    files_entry = manifest_data.get("files")
    if isinstance(files_entry, dict):
        item = files_entry.get(filename)
        if isinstance(item, dict) and item.get("sha256"):
            return str(item["sha256"]).strip().lower()
        if isinstance(item, str) and item.strip():
            return item.strip().lower()
    elif isinstance(files_entry, list):
        for item in files_entry:
            if isinstance(item, dict) and (item.get("name") == filename or item.get("filename") == filename):
                if item.get("sha256"):
                    return str(item["sha256"]).strip().lower()
    return None


def _parse_gcs_uri(uri: str) -> Tuple[str, str]:
    s = uri.strip()
    if not s.startswith("gs://"):
        raise ValueError(f"Invalid GCS URI: {uri}")
    rest = s[5:].lstrip("/")
    bucket, _, prefix = rest.partition("/")
    return bucket, prefix.strip("/")


class ShadowV26Engine:
    """Lazy, checksum-verified CPU inference engine for SPECTRA-LHI v2.6.1."""

    def __init__(
        self,
        local_dir: Optional[Path | str] = None,
        gcs_uri: Optional[str] = None,
        cache_dir: Path | str = "/tmp/spectra_v2_6_1",
    ) -> None:
        self.local_dir = Path(local_dir) if local_dir else None
        self.gcs_uri = (gcs_uri or "").strip()
        self.cache_dir = Path(cache_dir)
        self._lock = threading.Lock()
        self._initialized = False
        self._disabled_reason: Optional[str] = None
        self._net: Optional[nn.Module] = None
        self._scales: Optional[np.ndarray] = None
        self._biases: Optional[np.ndarray] = None
        self._suppressed: Optional[np.ndarray] = None
        self._labels: Tuple[str, ...] = V26_DEFAULT_LABELS
        self._tb_threshold: float = 0.036
        self._ptx_banner_threshold: float = 0.899
        self._model_sha256_short: str = "unknown"

    @property
    def is_ready(self) -> bool:
        return self._initialized and self._disabled_reason is None and self._net is not None

    @property
    def disabled_reason(self) -> Optional[str]:
        return self._disabled_reason

    def _fail_safe_disable(self, reason: str) -> bool:
        self._disabled_reason = reason
        self._initialized = True
        self._net = None
        print(json.dumps({"event": "spectra_v26_shadow_disabled", "reason": reason}), flush=True)
        return False

    def _download_from_gcs(self, target_dir: Path) -> None:
        from google.cloud import storage

        bucket_name, prefix = _parse_gcs_uri(self.gcs_uri)
        client = storage.Client()
        bucket = client.bucket(bucket_name)
        target_dir.mkdir(parents=True, exist_ok=True)
        for fname in (MANIFEST_FILENAME,) + REQUIRED_BUNDLE_FILES:
            dest = target_dir / fname
            if dest.is_file() and dest.stat().st_size > 0:
                continue
            blob_name = f"{prefix}/{fname}" if prefix else fname
            blob = bucket.blob(blob_name)
            if not blob.exists():
                raise FileNotFoundError(f"Missing GCS object gs://{bucket_name}/{blob_name}")
            tmp_dest = target_dir / f".{fname}.tmp"
            blob.download_to_filename(str(tmp_dest))
            tmp_dest.replace(dest)

    def ensure_loaded(self) -> bool:
        """Lazy-load and SHA256-verify the v2.6.1 bundle once per process; never raises."""
        if self._initialized:
            return self.is_ready
        with self._lock:
            if self._initialized:
                return self.is_ready
            try:
                if self.local_dir is not None and self.local_dir.exists():
                    bundle_dir = self.local_dir
                elif self.gcs_uri:
                    bundle_dir = self.cache_dir
                    self._download_from_gcs(bundle_dir)
                else:
                    return self._fail_safe_disable("missing_bundle_location")

                manifest_p = bundle_dir / MANIFEST_FILENAME
                if not manifest_p.is_file():
                    return self._fail_safe_disable(f"missing_manifest:{MANIFEST_FILENAME}")
                manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

                for fname in REQUIRED_BUNDLE_FILES:
                    fp = bundle_dir / fname
                    if not fp.is_file():
                        return self._fail_safe_disable(f"missing_file:{fname}")
                    expected_sha = _extract_manifest_sha(manifest, fname)
                    if not expected_sha:
                        return self._fail_safe_disable(f"manifest_missing_sha:{fname}")
                    actual_sha = sha256_file(fp).lower()
                    if actual_sha != expected_sha:
                        return self._fail_safe_disable(f"sha256_mismatch:{fname}")
                    if fname == "best_v2_6_merged.pt":
                        self._model_sha256_short = actual_sha[:12]

                from transformers import Dinov2Config, Dinov2Model

                payload = torch.load(str(bundle_dir / "best_v2_6_merged.pt"), map_location="cpu", weights_only=False)
                if payload.get("format") != "spectra_raddino_v2_6_merged":
                    return self._fail_safe_disable(f"invalid_ckpt_format:{payload.get('format')}")
                cfg = Dinov2Config.from_dict(payload["backbone_config"])
                backbone = Dinov2Model(cfg)
                net = _SelfContainedMergedRadDinoNet(
                    backbone=backbone,
                    hidden_size=int(getattr(cfg, "hidden_size", 768)),
                    num_heads=int(payload["num_heads"]),
                    attn_dim=int(payload.get("attn_dim", 256)),
                    head_dropout=float(payload.get("head_dropout", 0.2)),
                )
                adapted_sd = _adapt_dinov2_attn_state_dict(payload["state_dict"], set(net.state_dict().keys()))
                net.load_state_dict(adapted_sd, strict=True)
                for p in net.parameters():
                    p.requires_grad_(False)
                net.eval()

                with np.load(bundle_dir / "calibrator_v2_6.npz", allow_pickle=False) as cal:
                    self._scales = np.asarray(cal["scales"], dtype=np.float64)
                    self._biases = np.asarray(cal["biases"], dtype=np.float64)
                    self._suppressed = np.asarray(cal["suppressed"], dtype=bool)
                    if "labels" in cal.files:
                        self._labels = tuple(str(x) for x in cal["labels"].tolist())

                th_data = _parse_thresholds_yaml(bundle_dir / "thresholds_v2.6.yaml")
                classes_map = th_data.get("classes") or {}
                tb_entry = classes_map.get("TB_ACT_INFILTRATE") or {}
                self._tb_threshold = float(tb_entry.get("threshold", 0.036))
                sb_map = th_data.get("safety_banners") or {}
                self._ptx_banner_threshold = max(0.08, float(sb_map.get("banner_threshold_pneumo", 0.899)))

                self._net = net
                self._disabled_reason = None
                self._initialized = True
                return True
            except Exception as exc:
                return self._fail_safe_disable(f"load_exception:{type(exc).__name__}:{exc}")

    def infer_shadow(self, gray_u8: np.ndarray) -> Dict[str, Any]:
        """Run CPU v2.6.1 forward pass + calibration + 37x37 outer-12% attention metric."""
        if not self.ensure_loaded():
            raise RuntimeError(f"Shadow v2.6.1 engine unavailable: {self._disabled_reason}")

        t0 = time.perf_counter()
        tensor = preprocess_gray_to_v26_tensor(gray_u8)
        with torch.inference_mode():
            out = self._net(tensor)  # type: ignore[misc]
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        logits = out["pathology_logits"][0].cpu().numpy().astype(np.float64)
        attn_map = out["patch_attention_map"][0].cpu().numpy().astype(np.float64)
        z_cal = np.clip(self._scales * logits + self._biases, -40.0, 40.0)  # type: ignore[operator]
        probs = 1.0 / (1.0 + np.exp(-z_cal))
        probs = np.where(self._suppressed, 0.0, probs)

        idx_map = {lbl: i for i, lbl in enumerate(self._labels)}
        tb_i = idx_map["TB_ACT_INFILTRATE"]
        ptx_i = idx_map["CRIT_PNEUMOTHORAX"]
        spn_i = idx_map["CA_SPN_NODULE"]

        tb_prob = float(probs[tb_i])
        ptx_sup = bool(self._suppressed[ptx_i]) if self._suppressed is not None else False
        ptx_prob = 0.0 if ptx_sup else float(probs[ptx_i])
        spn_prob = 0.0 if (self._suppressed is not None and bool(self._suppressed[spn_i])) else float(probs[spn_i])

        return {
            "probs": probs.tolist(),
            "logits": logits.tolist(),
            "labels": list(self._labels),
            "attn_map_shape": tuple(int(s) for s in attn_map.shape),
            "v261_tb_logit": round(float(logits[tb_i]), 5),
            "v261_tb_prob": round(tb_prob, 6),
            "v261_tb_flag": bool((not bool(self._suppressed[tb_i])) and (tb_prob >= self._tb_threshold)),
            "v261_ptx_prob": round(ptx_prob, 6),
            "v261_ptx_banner": bool((not ptx_sup) and (ptx_prob >= self._ptx_banner_threshold)),
            "v261_spn_prob": round(spn_prob, 6),
            "v261_outer12_attn_share": compute_outer12_attn_share(attn_map),
            "v261_latency_ms": latency_ms,
            "model_version": "v2.6.1",
            "model_sha256_short": self._model_sha256_short,
        }


class ShadowV26Runner:
    """Non-blocking bounded-queue async runner emitting Zero-PII shadow telemetry."""

    def __init__(
        self,
        engine: Optional[ShadowV26Engine] = None,
        queue_maxsize: Optional[int] = None,
        timeout_sec: Optional[float] = None,
        emitter: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self._engine = engine
        self._queue_maxsize = max(
            1, int(queue_maxsize if queue_maxsize is not None else os.getenv("SHADOW_V26_QUEUE_MAXSIZE", "4"))
        )
        self._timeout_sec = max(
            0.01, float(timeout_sec if timeout_sec is not None else os.getenv("SHADOW_V26_TIMEOUT_SEC", "15"))
        )
        self._emitter = emitter or _default_emit_telemetry
        self._sem = threading.BoundedSemaphore(value=self._queue_maxsize)
        self._infer_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="shadow-v26-infer")
        self._watch_exec = ThreadPoolExecutor(max_workers=2, thread_name_prefix="shadow-v26-watch")
        self._stats_lock = threading.Lock()
        self.stats: Dict[str, int] = {"submitted": 0, "dropped_full": 0, "completed": 0, "timeouts": 0, "errors": 0}

    def shutdown(self, wait: bool = True) -> None:
        self._watch_exec.shutdown(wait=wait)
        self._infer_exec.shutdown(wait=wait)

    def _get_engine(self) -> ShadowV26Engine:
        if self._engine is None:
            local_d = os.getenv("SHADOW_V26_LOCAL_DIR", "").strip() or None
            gcs_u = os.getenv("SHADOW_V26_GCS_URI", "").strip() or None
            cache_d = os.getenv("SHADOW_V26_CACHE_DIR", "/tmp/spectra_v2_6_1")
            self._engine = ShadowV26Engine(local_dir=local_d, gcs_uri=gcs_u, cache_dir=cache_d)
        return self._engine

    def submit(
        self,
        gray_u8: np.ndarray,
        ref_id: str,
        screening_type: str,
        age_years: Optional[float],
        gender: Any,
        v211_tb_prob: float,
        v211_ptx_banner: bool,
    ) -> bool:
        """Fire-and-forget shadow submission; returns immediately without touching caller flow."""
        if not is_shadow_v26_enabled():
            return False
        if not self._sem.acquire(blocking=False):
            with self._stats_lock:
                self.stats["dropped_full"] += 1
            return False

        try:
            with self._stats_lock:
                self.stats["submitted"] += 1
            img_copy = np.array(gray_u8, copy=True)
            meta = {
                "ref_id": str(ref_id or "UNKNOWN"),
                "screening_type": str(screening_type or "unknown")[:48],
                "age_bucket": bucket_age(age_years),
                "gender": normalize_gender_token(gender),
                "v211_tb_prob": round(float(v211_tb_prob), 5),
                "v211_ptx_banner": bool(v211_ptx_banner),
            }

            def _run_and_emit() -> None:
                try:
                    eng = self._get_engine()
                    if not eng.ensure_loaded():
                        return
                    fut = self._infer_exec.submit(eng.infer_shadow, img_copy)
                    res = fut.result(timeout=self._timeout_sec)
                    record = sanitize_shadow_telemetry(
                        {
                            "event": "spectra_v26_shadow_eval",
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                            **meta,
                            **res,
                        }
                    )
                    self._emitter(record)
                    with self._stats_lock:
                        self.stats["completed"] += 1
                except FuturesTimeoutError:
                    with self._stats_lock:
                        self.stats["timeouts"] += 1
                    print(
                        json.dumps({"event": "spectra_v26_shadow_timeout", "ref_id": meta["ref_id"], "timeout_sec": self._timeout_sec}),
                        flush=True,
                    )
                except Exception as exc:
                    with self._stats_lock:
                        self.stats["errors"] += 1
                    print(
                        json.dumps({"event": "spectra_v26_shadow_error", "ref_id": meta["ref_id"], "error": f"{type(exc).__name__}:{exc}"}),
                        flush=True,
                    )
                finally:
                    self._sem.release()

            self._watch_exec.submit(_run_and_emit)
            return True
        except Exception:
            try:
                self._sem.release()
            except ValueError:
                pass
            return False


def _default_emit_telemetry(record: Dict[str, Any]) -> None:
    clean = sanitize_shadow_telemetry(record)
    line = json.dumps(clean, separators=(",", ":"))
    print(line, flush=True)
    gcs_log_uri = os.getenv("SHADOW_V26_GCS_LOG_URI", "").strip()
    if gcs_log_uri.startswith("gs://"):
        try:
            from google.cloud import storage

            bucket_name, prefix = _parse_gcs_uri(gcs_log_uri)
            day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            ref_tok = str(clean.get("ref_id") or "ref").replace("/", "_")
            ts_ms = int(time.time() * 1000)
            blob_name = f"{prefix}/{day}/{ts_ms}_{ref_tok}.json" if prefix else f"{day}/{ts_ms}_{ref_tok}.json"
            client = storage.Client()
            client.bucket(bucket_name).blob(blob_name).upload_from_string(line + "\n", content_type="application/json")
        except Exception:
            pass


_GLOBAL_RUNNER_LOCK = threading.Lock()
_GLOBAL_RUNNER: Optional[ShadowV26Runner] = None


def _get_global_runner() -> ShadowV26Runner:
    global _GLOBAL_RUNNER
    if _GLOBAL_RUNNER is None:
        with _GLOBAL_RUNNER_LOCK:
            if _GLOBAL_RUNNER is None:
                _GLOBAL_RUNNER = ShadowV26Runner()
                atexit.register(_GLOBAL_RUNNER.shutdown, False)
    return _GLOBAL_RUNNER


def submit_shadow_v26_eval(
    gray_u8: np.ndarray,
    ref_id: str,
    screening_type: str,
    age_years: Optional[float],
    gender: Any,
    v211_tb_prob: float,
    v211_ptx_banner: bool,
) -> bool:
    """Module-level fire-and-forget entrypoint wired behind `server.py /analyze-image`."""
    try:
        if not is_shadow_v26_enabled():
            return False
        return _get_global_runner().submit(
            gray_u8=gray_u8,
            ref_id=ref_id,
            screening_type=screening_type,
            age_years=age_years,
            gender=gender,
            v211_tb_prob=v211_tb_prob,
            v211_ptx_banner=v211_ptx_banner,
        )
    except Exception:
        return False
