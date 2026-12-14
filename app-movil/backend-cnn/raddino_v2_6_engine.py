"""Primary CPU inference engine for SPECTRA-LHI v2.6.1 (RAD-DINO ViT-B/14 Merged).

Replaces v2.1.1 ConvNeXt-Tiny as the sole CXR engine when `CXR_ENGINE_VERSION=v2.6.1`:
- Loads ONLY `best_v2_6_merged.pt` + `calibrator_v2_6.npz` + `thresholds_v2.6.yaml`
  (zero PEFT, offline-safe under `HF_HUB_OFFLINE=1`), verifying exact SHA256 against
  `RELEASE_MANIFEST_v2.6.1.json` and remapping DINOv2 attention keys (`strict=True`).
- Performs deterministic `v2.6` preprocessing (`trim_dark_borders` + `lung_roi_crop`
  with 3% margin + `1%–99%` percentile clip + aspect-preserving bicubic `518x518` pad)
  while recording exact forward geometry so `37x37` patch attention maps invert back onto
  original `(H, W)` radiograph coordinates cleanly.
- Enforces `6` suppressed uncalibrated heads strictly at `0.0`, restores `CRIT_PNEUMOTHORAX`
  (`ECE 0.0174`, `89.9%` banner guard) and `CA_SPN_NODULE` (`ECE 0.0389`), and emits
  one Zero-PII structured telemetry event (`spectra_v26_eval`) per scan.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import cv2
import numpy as np
import torch

try:
    from shadow_v2_6_engine import (
        MANIFEST_FILENAME,
        V26_BACKBONE_IMAGE_SIZE,
        V26_DEFAULT_LABELS,
        V26_NORM_MEAN,
        V26_NORM_STD,
        _GatedPatchAttentionPool2d,
        _SelfContainedMergedRadDinoNet,
        _adapt_dinov2_attn_state_dict,
        _extract_manifest_sha,
        _parse_gcs_uri,
        _parse_thresholds_yaml,
        bucket_age,
        compute_outer12_attn_share,
        normalize_gender_token,
        sha256_file,
    )
except ImportError:  # pragma: no cover
    from .shadow_v2_6_engine import (
        MANIFEST_FILENAME,
        V26_BACKBONE_IMAGE_SIZE,
        V26_DEFAULT_LABELS,
        V26_NORM_MEAN,
        V26_NORM_STD,
        _GatedPatchAttentionPool2d,
        _SelfContainedMergedRadDinoNet,
        _adapt_dinov2_attn_state_dict,
        _extract_manifest_sha,
        _parse_gcs_uri,
        _parse_thresholds_yaml,
        bucket_age,
        compute_outer12_attn_share,
        normalize_gender_token,
        sha256_file,
    )

try:
    from anatomy_seg_v2_6_5 import AnatomySegV265
except ImportError:  # pragma: no cover
    try:
        from .anatomy_seg_v2_6_5 import AnatomySegV265
    except ImportError:
        AnatomySegV265 = None  # type: ignore[assignment]

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parents[1]
_DEFAULT_LOCAL_BUNDLE_DIR = _REPO_ROOT / "deep-learning" / "spectra-lhi-v2_6" / "local_release_v2_6_1"
_BAKED_ARTIFACTS_DIR = _REPO_ROOT / "deep-learning" / "spectra-lhi-v2_6" / "artifacts_v2_6_1"
_BAKED_THRESHOLDS_YAML = _REPO_ROOT / "config" / "thresholds_v2.6.yaml"

ALLOWED_PRIMARY_EVAL_KEYS: frozenset[str] = frozenset(
    {
        "event",
        "timestamp_utc",
        "ref_id",
        "screening_type",
        "age_bucket",
        "gender",
        "tb_logit",
        "tb_prob",
        "tb_flag",
        "ptx_prob",
        "ptx_banner",
        "spn_prob",
        "outer12_attn_share",
        "latency_ms",
        "model_version",
        "model_sha256_short",
    }
)

FORBIDDEN_PRIMARY_PII_KEYS: frozenset[str] = frozenset(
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

_LHI_SETTING_PROFILES: Tuple[Tuple[Tuple[str, ...], str, float, str], ...] = (
    (("workplace", "pekerjaan", "perkeso", "kerja", "industri"), "Saringan Pekerjaan (PERKESO / Tempat Kerja)", 0.015, "workplace_screening"),
    (("outreach", "komuniti", "mobile"), "Saringan Komuniti / Outreach Bergerak", 0.008, "community_outreach"),
    (("contact", "kontak"), "Pengesanan Kontak Tibi Rapat", 0.050, "contact_tracing"),
)


@dataclass(frozen=True)
class V26PreprocessGeometry:
    """Exact forward crop/pad transform metadata enabling lossless inverse heatmap mapping."""

    in_h: int
    in_w: int
    roi_y0: int
    roi_y1: int
    roi_x0: int
    roi_x1: int
    pad_top: int
    pad_left: int
    new_h: int
    new_w: int
    target_size: int = V26_BACKBONE_IMAGE_SIZE


def sanitize_primary_eval_telemetry(record: Mapping[str, Any]) -> Dict[str, Any]:
    """Keep ONLY strict Zero-PII primary telemetry allowlisted keys."""
    return {k: record[k] for k in ALLOWED_PRIMARY_EVAL_KEYS if k in record}


def validate_zero_pii_primary_telemetry(record: Mapping[str, Any]) -> bool:
    """Verify primary telemetry has zero forbidden PII keys and stays within allowlist."""
    keys = {str(k) for k in record.keys()}
    if {k.lower() for k in keys} & FORBIDDEN_PRIMARY_PII_KEYS:
        return False
    return keys.issubset(ALLOWED_PRIMARY_EVAL_KEYS)


def emit_v26_eval_telemetry(record: Mapping[str, Any]) -> Dict[str, Any]:
    """Emit one Zero-PII `spectra_v26_eval` JSON line to stdout and optional GCS log sink."""
    clean = sanitize_primary_eval_telemetry(record)
    line = json.dumps(clean, separators=(",", ":"))
    print(line, flush=True)
    gcs_log_uri = os.getenv("SPECTRA_V26_GCS_LOG_URI", "").strip()
    if gcs_log_uri.startswith("gs://"):
        try:
            from google.cloud import storage

            bucket_name, prefix = _parse_gcs_uri(gcs_log_uri)
            day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            ref_tok = str(clean.get("ref_id") or "ref").replace("/", "_")
            ts_ms = int(time.time() * 1000)
            blob_name = f"{prefix}/{day}/{ts_ms}_{ref_tok}.json" if prefix else f"{day}/{ts_ms}_{ref_tok}.json"
            storage.Client().bucket(bucket_name).blob(blob_name).upload_from_string(
                line + "\n", content_type="application/json"
            )
        except Exception:
            pass
    return clean


def _trim_dark_borders_with_coords(
    img: np.ndarray,
    dark_thresh: float = 0.03,
    max_trim_frac: float = 0.14,
    safety_margin_px: int = 4,
) -> Tuple[np.ndarray, int, int, int, int]:
    """Deterministic border trim returning `(trimmed, y0, x0, y1, x1)`."""
    work = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = work.shape[:2]
    if h < 16 or w < 16:
        return work.copy(), 0, 0, h, w
    wf = work.astype(np.float32)
    p99 = float(np.percentile(wf, 99.0))
    if p99 <= 1e-6:
        return work.copy(), 0, 0, h, w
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
        return work.copy(), 0, 0, h, w
    if top == 0 and bottom == h and left == 0 and right == w:
        return work.copy(), 0, 0, h, w
    return work[top:bottom, left:right].copy(), top, left, bottom, right


def _lung_roi_crop_with_geom(
    gray: np.ndarray,
    margin_frac: float = 0.03,
    min_keep_frac: float = 0.65,
) -> Tuple[np.ndarray, int, int, int, int]:
    """Strip dark/collimator outer borders and return `(roi, y0, x0, y1, x1)` in original coords."""
    work = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY) if gray.ndim == 3 else gray
    h, w = work.shape[:2]
    if h < 32 or w < 32:
        return work.copy(), 0, 0, h, w

    pre, pre_y0, pre_x0, pre_y1, pre_x1 = _trim_dark_borders_with_coords(
        work, dark_thresh=0.03, max_trim_frac=0.14, safety_margin_px=4
    )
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
        return pre, pre_y0, pre_x0, pre_y1, pre_x1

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
        return pre, pre_y0, pre_x0, pre_y1, pre_x1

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

    roi = pre[oy0:oy1, ox0:ox1].copy()
    return roi, pre_y0 + oy0, pre_x0 + ox0, pre_y0 + oy1, pre_x0 + ox1


def preprocess_gray_to_v26_tensor_with_geom(raw_gray: np.ndarray) -> Tuple[torch.Tensor, V26PreprocessGeometry]:
    """Deterministic `v2.6` RAD-DINO preprocessing paired with inverse crop/pad geometry."""
    if raw_gray is None or raw_gray.size == 0:
        raise ValueError("Empty radiograph passed to preprocess_gray_to_v26_tensor_with_geom")
    work = cv2.cvtColor(raw_gray, cv2.COLOR_RGB2GRAY) if raw_gray.ndim == 3 else raw_gray
    in_h, in_w = work.shape[:2]
    if work.dtype != np.uint8:
        lo, hi = np.percentile(work.astype(np.float32), [0.1, 99.9])
        denom = max(float(hi - lo), 1e-6)
        work = np.clip((work.astype(np.float32) - float(lo)) / denom * 255.0, 0, 255).astype(np.uint8)

    roi, roi_y0, roi_x0, roi_y1, roi_x1 = _lung_roi_crop_with_geom(work, margin_frac=0.03, min_keep_frac=0.65)
    p1, p99 = np.percentile(roi.astype(np.float32), [1.0, 99.0])
    denom_c = float(p99 - p1)
    if denom_c > 1e-6:
        roi = np.clip((roi.astype(np.float32) - float(p1)) / denom_c * 255.0, 0, 255).astype(np.uint8)

    rh, rw = roi.shape[:2]
    scale = float(V26_BACKBONE_IMAGE_SIZE) / float(max(rh, rw))
    new_h = max(1, int(round(rh * scale)))
    new_w = max(1, int(round(rw * scale)))
    resized = np.clip(cv2.resize(roi, (new_w, new_h), interpolation=cv2.INTER_CUBIC), 0, 255).astype(np.uint8)

    pad_top = (V26_BACKBONE_IMAGE_SIZE - new_h) // 2
    pad_bottom = V26_BACKBONE_IMAGE_SIZE - new_h - pad_top
    pad_left = (V26_BACKBONE_IMAGE_SIZE - new_w) // 2
    pad_right = V26_BACKBONE_IMAGE_SIZE - new_w - pad_left
    u8_518 = cv2.copyMakeBorder(
        resized, pad_top, pad_bottom, pad_left, pad_right, borderType=cv2.BORDER_CONSTANT, value=0
    )

    arr01 = np.clip(u8_518.astype(np.float32) / 255.0, 0.0, 1.0)
    norm = (arr01 - V26_NORM_MEAN) / V26_NORM_STD
    chw = np.repeat(norm[None, :, :], 3, axis=0).astype(np.float32)
    geom = V26PreprocessGeometry(
        in_h=int(in_h),
        in_w=int(in_w),
        roi_y0=int(roi_y0),
        roi_y1=int(roi_y1),
        roi_x0=int(roi_x0),
        roi_x1=int(roi_x1),
        pad_top=int(pad_top),
        pad_left=int(pad_left),
        new_h=int(new_h),
        new_w=int(new_w),
        target_size=V26_BACKBONE_IMAGE_SIZE,
    )
    return torch.from_numpy(chw).unsqueeze(0), geom


def project_attention_to_original_coords(attn_37x37: np.ndarray, geom: V26PreprocessGeometry) -> np.ndarray:
    """Inverse-project `[37, 37]` RAD-DINO patch attention map onto exact original `(in_h, in_w)` image coords."""
    attn = np.asarray(attn_37x37, dtype=np.float32)
    t_sz = int(geom.target_size)
    up_518 = cv2.resize(attn, (t_sz, t_sz), interpolation=cv2.INTER_CUBIC)
    y0_p = max(0, min(t_sz - 1, int(geom.pad_top)))
    x0_p = max(0, min(t_sz - 1, int(geom.pad_left)))
    y1_p = max(y0_p + 1, min(t_sz, y0_p + int(geom.new_h)))
    x1_p = max(x0_p + 1, min(t_sz, x0_p + int(geom.new_w)))
    unpadded = up_518[y0_p:y1_p, x0_p:x1_p]

    roi_h = max(1, int(geom.roi_y1) - int(geom.roi_y0))
    roi_w = max(1, int(geom.roi_x1) - int(geom.roi_x0))
    roi_heat = np.maximum(0.0, cv2.resize(unpadded, (roi_w, roi_h), interpolation=cv2.INTER_CUBIC)).astype(np.float32)

    canvas = np.zeros((int(geom.in_h), int(geom.in_w)), dtype=np.float32)
    cy0 = max(0, min(int(geom.in_h), int(geom.roi_y0)))
    cx0 = max(0, min(int(geom.in_w), int(geom.roi_x0)))
    cy1 = max(cy0, min(int(geom.in_h), cy0 + roi_h))
    cx1 = max(cx0, min(int(geom.in_w), cx0 + roi_w))
    canvas[cy0:cy1, cx0:cx1] = roi_heat[: cy1 - cy0, : cx1 - cx0]

    max_v = float(np.max(canvas))
    if max_v > 1e-8:
        canvas = canvas / max_v
    return np.clip(canvas, 0.0, 1.0).astype(np.float32)


def _bgr_to_png_data_url(bgr: np.ndarray) -> str:
    ok, enc = cv2.imencode(".png", bgr)
    if not ok:
        raise ValueError("Failed to encode annotated v2.6.1 PNG image")
    return "data:image/png;base64," + __import__("base64").b64encode(enc.tobytes()).decode("ascii")


def _resolve_lhi_profile(lhi_setting: str) -> Tuple[str, float, str]:
    s = (lhi_setting or "").lower()
    for keys, label, prev, key in _LHI_SETTING_PROFILES:
        if any(k in s for k in keys):
            return label, prev, key
    return "Klinik Kesihatan / Hospital (NHSI)", 0.080, "health_facility"


def detect_unilateral_whiteout_asymmetry(raw_img: np.ndarray) -> Dict[str, Any]:
    """Detect massive unilateral thoracic white-out on the uncropped chest field (JS-5 safety net)."""
    if raw_img is None or raw_img.size == 0:
        return {"detected": False, "side": "None", "asymmetry_pct": 0.0, "diff_med": 0.0}
    work = cv2.cvtColor(raw_img, cv2.COLOR_RGB2GRAY) if raw_img.ndim == 3 else raw_img
    if work.dtype != np.uint8:
        lo, hi = np.percentile(work.astype(np.float32), [0.1, 99.9])
        denom = max(float(hi - lo), 1e-6)
        work = np.clip((work.astype(np.float32) - float(lo)) / denom * 255.0, 0, 255).astype(np.uint8)

    trimmed, *_ = _trim_dark_borders_with_coords(work, dark_thresh=0.03, max_trim_frac=0.14, safety_margin_px=4)
    small = cv2.resize(trimmed, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    p1, p99 = np.percentile(small, [1.0, 99.0])
    denom_c = max(float(p99 - p1), 1e-6)
    norm = np.clip((small - float(p1)) / denom_c, 0.0, 1.0)

    r_roi = norm[46:210, 31:108]
    l_roi = norm[46:210, 148:225]
    r_med = float(np.median(r_roi))
    l_med = float(np.median(l_roi))
    diff_med = abs(r_med - l_med)
    hi_med = max(r_med, l_med)
    lo_med = min(r_med, l_med)

    hi_roi, lo_roi = (r_roi, l_roi) if r_med >= l_med else (l_roi, r_roi)
    h_third = hi_roi.shape[0] // 3
    hi_thirds = [
        float(np.median(hi_roi[:h_third, :])),
        float(np.median(hi_roi[h_third : 2 * h_third, :])),
        float(np.median(hi_roi[2 * h_third :, :])),
    ]
    lo_thirds = [
        float(np.median(lo_roi[:h_third, :])),
        float(np.median(lo_roi[h_third : 2 * h_third, :])),
        float(np.median(lo_roi[2 * h_third :, :])),
    ]
    hi_bright_frac = float(np.mean(hi_roi >= 0.65))
    lo_dark_frac = float(np.mean(lo_roi <= 0.48))

    detected = bool(
        diff_med >= 0.25
        and hi_med >= 0.62
        and lo_med <= 0.52
        and all(v >= 0.58 for v in hi_thirds)
        and (hi_thirds[0] - lo_thirds[0]) >= 0.20
        and (hi_thirds[1] - lo_thirds[1]) >= 0.22
        and (hi_thirds[2] - lo_thirds[2]) >= 0.16
        and hi_bright_frac >= 0.60
        and lo_dark_frac >= 0.45
    )
    asym_pct = round(min(99.0, max(0.0, diff_med * 140.0)), 1) if detected else round(min(30.0, max(0.0, diff_med * 60.0)), 1)
    side = ("Right (Kanan)" if r_med >= l_med else "Left (Kiri)") if detected else "None"
    return {
        "detected": detected,
        "side": side,
        "asymmetry_pct": asym_pct,
        "diff_med": round(float(diff_med), 4),
    }


def _extract_unique_zones(
    norm_cam: np.ndarray,
    lung_soft: np.ndarray,
    right_lung: np.ndarray,
    ch: int,
    cw: int,
    hot_thr: float,
    min_area: int,
) -> List[Tuple[float, int, int, int, int, int, str]]:
    """Extract deduplicated anatomical heatmap zones, retaining highest confidence per zone name."""
    hot_u8 = ((norm_cam >= hot_thr) & (lung_soft >= 0.25)).astype(np.uint8) * 255
    num_l, _, stats, _ = cv2.connectedComponentsWithStats(hot_u8)
    best_by_zone: Dict[str, Tuple[float, int, int, int, int, int, str]] = {}
    for i in range(1, num_l):
        x, y, w, h, area = [
            int(stats[i, k])
            for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT, cv2.CC_STAT_AREA)
        ]
        if area < min_area:
            continue
        cx, cy = x + w // 2, y + h // 2
        if right_lung[min(ch - 1, cy), min(cw - 1, cx)] or cx < cw * 0.5:
            side_txt = "Paru-paru Kanan"
        else:
            side_txt = "Paru-paru Kiri"
        vert_txt = "Zon Atas/Apikal" if cy < ch * 0.38 else ("Zon Tengah" if cy < ch * 0.68 else "Zon Bawah/Basal")
        zname = f"{side_txt} ({vert_txt})"
        conf = round(float(np.mean(norm_cam[y : y + h, x : x + w]) * 100.0), 1)
        cand = (conf, area, x, y, x + w, y + h, zname)
        prev = best_by_zone.get(zname)
        if prev is None or (cand[0], cand[1]) > (prev[0], prev[1]):
            best_by_zone[zname] = cand
    ranked = sorted(best_by_zone.values(), key=lambda t: (t[0], t[1]), reverse=True)
    return ranked[:3]


class RadDinoV26Engine:
    """Single-primary SPECTRA-LHI v2.6.1 CPU engine (`SpectraV2Engine`-compatible API)."""

    def __init__(
        self,
        local_dir: Optional[Path | str] = None,
        gcs_uri: Optional[str] = None,
        cache_dir: Path | str = "/tmp/spectra_v2_6_1",
        thresholds_yaml_path: Optional[Path | str] = None,
        manifest_path: Optional[Path | str] = None,
        anatomy_seg: Optional[Any] = None,
    ) -> None:
        env_local = os.getenv("SPECTRA_V26_LOCAL_DIR", "").strip()
        env_gcs = os.getenv("SPECTRA_V26_GCS_URI", "").strip()
        self.gcs_uri = str(gcs_uri if gcs_uri is not None else env_gcs).strip()
        self.cache_dir = Path(os.getenv("SPECTRA_V26_CACHE_DIR", str(cache_dir)))

        if local_dir is not None:
            self.bundle_dir = Path(local_dir)
        elif env_local:
            self.bundle_dir = Path(env_local)
        elif (_DEFAULT_LOCAL_BUNDLE_DIR / "best_v2_6_merged.pt").is_file():
            self.bundle_dir = _DEFAULT_LOCAL_BUNDLE_DIR
        elif self.gcs_uri:
            self.bundle_dir = self.cache_dir
            self._download_from_gcs(self.bundle_dir)
        else:
            self.bundle_dir = _DEFAULT_LOCAL_BUNDLE_DIR

        # Resolve manifest & thresholds YAML (prefer baked repo metadata, fallback to bundle_dir)
        manifest_candidates = [
            Path(manifest_path) if manifest_path else None,
            _BAKED_ARTIFACTS_DIR / MANIFEST_FILENAME,
            self.bundle_dir / MANIFEST_FILENAME,
        ]
        resolved_manifest = next((p for p in manifest_candidates if p and p.is_file()), None)
        if resolved_manifest is None:
            raise FileNotFoundError(f"Missing {MANIFEST_FILENAME} for v2.6.1 SHA256 verification")
        manifest_data = json.loads(resolved_manifest.read_text(encoding="utf-8"))

        for req_name in ("best_v2_6_merged.pt", "calibrator_v2_6.npz"):
            fp = self.bundle_dir / req_name
            if not fp.is_file():
                raise FileNotFoundError(f"Missing v2.6.1 release file: {fp}")
            expected_sha = _extract_manifest_sha(manifest_data, req_name)
            if not expected_sha:
                raise RuntimeError(f"Manifest {resolved_manifest} missing SHA256 entry for {req_name}")
            actual_sha = sha256_file(fp).lower()
            if actual_sha != expected_sha:
                raise RuntimeError(f"SHA256 mismatch on {req_name}: expected {expected_sha[:12]}, got {actual_sha[:12]}")
            if req_name == "best_v2_6_merged.pt":
                self.model_sha256_short = actual_sha[:12]

        from transformers import Dinov2Config, Dinov2Model

        ckpt_path = self.bundle_dir / "best_v2_6_merged.pt"
        payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if payload.get("format") != "spectra_raddino_v2_6_merged":
            raise ValueError(f"Unsupported checkpoint format: {payload.get('format')}")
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
        self.device = torch.device("cpu")
        self.model = net.to(self.device).eval()
        self._lock = threading.Lock()
        del payload, adapted_sd
        if self.gcs_uri and self.bundle_dir == self.cache_dir and (local_dir is None) and (not env_local):
            try:
                ckpt_path.unlink(missing_ok=True)
            except Exception:
                pass

        with np.load(self.bundle_dir / "calibrator_v2_6.npz", allow_pickle=False) as cal:
            self.scales = np.asarray(cal["scales"], dtype=np.float64)
            self.biases = np.asarray(cal["biases"], dtype=np.float64)
            self.suppressed_flags = np.asarray(cal["suppressed"], dtype=bool)
            self.labels: Tuple[str, ...] = (
                tuple(str(x) for x in cal["labels"].tolist()) if "labels" in cal.files else V26_DEFAULT_LABELS
            )
        if self.scales.shape != (len(self.labels),) or self.biases.shape != (len(self.labels),):
            raise ValueError("Calibrator shape mismatch against pathology label list")

        self.calibrated_classes: List[str] = [lbl for i, lbl in enumerate(self.labels) if not bool(self.suppressed_flags[i])]
        self.suppressed_classes: List[str] = [lbl for i, lbl in enumerate(self.labels) if bool(self.suppressed_flags[i])]

        yaml_candidates = [
            Path(thresholds_yaml_path) if thresholds_yaml_path else None,
            _BAKED_THRESHOLDS_YAML,
            _BAKED_ARTIFACTS_DIR / "thresholds_v2.6.yaml",
            self.bundle_dir / "thresholds_v2.6.yaml",
        ]
        resolved_yaml = next((p for p in yaml_candidates if p and p.is_file()), None)
        th_data = _parse_thresholds_yaml(resolved_yaml) if resolved_yaml else {}
        classes_map = th_data.get("classes") or {}
        tb_entry = classes_map.get("TB_ACT_INFILTRATE") or {}
        self.tb_threshold = float(tb_entry.get("threshold", 0.036))
        self.tb_threshold_pct = round(self.tb_threshold * 100.0, 1)
        sb_map = th_data.get("safety_banners") or {}
        self.banner_threshold_pneumo_pct = max(8.0, float(sb_map.get("banner_threshold_pneumo_pct", 89.9)))

        # Runtime contract attributes matching `SpectraV2Engine`
        self.app_version = "v2.6.5"
        self.weights_version = "v2.6.1"
        self.model_version = "v2_6_5"
        self.is_v2_1 = True
        self.is_v2_2 = True
        self.is_v2_6 = True
        self.schema_version = "spectra-v2.6.5"
        self.engine_id = "spectra-lhi-v2.6.5"
        self.backbone_name = "rad-dino-vitb14"
        self.input_size = V26_BACKBONE_IMAGE_SIZE
        self.model_display_name = "SPECTRA-LHI v2.6.5 (RAD-DINO ViT-B/14 518px)"
        self.anatomy_seg: Optional[Any] = anatomy_seg
        if self.anatomy_seg is None and AnatomySegV265 is not None:
            try:
                self.anatomy_seg = AnatomySegV265()
            except Exception as seg_init_err:
                print(f"[RadDinoV26Engine] AnatomySegV265 skipped cleanly: {seg_init_err}", flush=True)
                self.anatomy_seg = None
        self.val_tb_prevalence = round(163.0 / 2913.0, 5)
        self.benchmark_metrics: Dict[str, Any] = {
            "tier1_combined_auroc": 0.9500,
            "tier1_combined_sens": 0.8909,
            "tier1_combined_spec": 0.9163,
            "tier1_combined_ppv": 0.9117,
            "val_macro_auroc": 0.9398,
            "val_ptx_auroc": 0.9778,
            "val_spn_auroc": 0.8646,
            "val_ece10_tb": 0.01003,
            "anti_saturation_max_1dp_pct": 4.75,
            "model_sha256_short": self.model_sha256_short,
        }

    def _download_from_gcs(self, target_dir: Path) -> None:
        from google.cloud import storage

        bucket_name, prefix = _parse_gcs_uri(self.gcs_uri)
        client = storage.Client()
        bucket = client.bucket(bucket_name)
        target_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("best_v2_6_merged.pt", "calibrator_v2_6.npz", MANIFEST_FILENAME, "thresholds_v2.6.yaml"):
            dest = target_dir / fname
            if dest.is_file() and dest.stat().st_size > 0:
                continue
            blob_name = f"{prefix}/{fname}" if prefix else fname
            blob = bucket.blob(blob_name)
            if not blob.exists():
                if fname in (MANIFEST_FILENAME, "thresholds_v2.6.yaml") and (_BAKED_ARTIFACTS_DIR / fname).is_file():
                    continue
                if fname == "thresholds_v2.6.yaml" and _BAKED_THRESHOLDS_YAML.is_file():
                    continue
                raise FileNotFoundError(f"Missing GCS artifact gs://{bucket_name}/{blob_name}")
            tmp_dest = target_dir / f".{fname}.tmp"
            blob.download_to_filename(str(tmp_dest))
            tmp_dest.replace(dest)

    def compute_bayes_post_test(self, p_cal_tb: float, lhi_setting: str) -> Dict[str, Any]:
        """Bayes prior odds shift from internal val prevalence (5.6%) to clinical setting."""
        label, pi_deploy, setting_key = _resolve_lhi_profile(lhi_setting)
        p = float(np.clip(p_cal_tb, 1e-5, 1.0 - 1e-5))
        pi_v = self.val_tb_prevalence
        lr = (p / (1.0 - p)) * ((1.0 - pi_v) / pi_v)
        post_odds = lr * (pi_deploy / (1.0 - pi_deploy))
        post_p = post_odds / (1.0 + post_odds)
        return {
            "calibration_method": f"RAD-DINO Temperature Scaling (Parametric) + Bayes Prior Shift (val_prev={pi_v:.1%})",
            "setting_profile": label,
            "setting_key": setting_key,
            "assumed_prevalence_pct": round(pi_deploy * 100.0, 2),
            "platt_balanced_pct": round(p * 100.0, 1),
            "posterior_ppv_pct": round(post_p * 100.0, 1),
        }

    def infer_probabilities(
        self,
        clean_thorax_rgb: np.ndarray,
        clean_full_rgb: Optional[np.ndarray] = None,
        crop_did: bool = False,
        is_monitor_photo: bool = False,
        basal_eff_pct: float = 0.0,
        patient_age_years: Optional[float] = None,
        has_smoke_or_occ: bool = False,
        has_symptoms: bool = False,
    ) -> Dict[str, Any]:
        """Run deterministic v2.6.2 forward inference (frozen v2.6.1 weights) + JS-5 white-out safety net."""
        del crop_did, is_monitor_photo, basal_eff_pct
        wo_source = clean_full_rgb if clean_full_rgb is not None else clean_thorax_rgb
        wo_info = detect_unilateral_whiteout_asymmetry(wo_source)
        t0 = time.perf_counter()
        tensor, geom = preprocess_gray_to_v26_tensor_with_geom(clean_thorax_rgb)
        with self._lock, torch.inference_mode():
            out = self.model(tensor.to(self.device))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        logits = out["pathology_logits"][0].detach().cpu().numpy().astype(np.float64)
        attn_37x37 = out["patch_attention_map"][0].detach().cpu().numpy().astype(np.float32)
        heatmap_orig = project_attention_to_original_coords(attn_37x37, geom)
        outer12_share = compute_outer12_attn_share(attn_37x37)

        p_raw = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
        p_cal = 1.0 / (1.0 + np.exp(-np.clip(self.scales * logits + self.biases, -40.0, 40.0)))

        safe: Dict[str, float] = {}
        for idx, lbl in enumerate(self.labels):
            safe[lbl] = 0.0 if bool(self.suppressed_flags[idx]) else round(float(np.clip(p_cal[idx], 0.0, 1.0)), 6)

        idx_map = {lbl: i for i, lbl in enumerate(self.labels)}
        p_inf = safe["TB_ACT_INFILTRATE"]
        p_con = safe["TB_ACT_CONSOLIDATION"]
        eff_r_pct = round(safe["PLEURA_EFFUSION_RIGHT"] * 100.0, 1)
        eff_l_pct = round(safe["PLEURA_EFFUSION_LEFT"] * 100.0, 1)
        eff_pct = round(max(eff_r_pct, eff_l_pct), 1)
        eff_side = "None" if eff_pct < 20.0 else ("Right (Kanan)" if eff_r_pct >= eff_l_pct else "Left (Kiri)")

        neural_tb = float(p_inf)
        tb_flag = bool(p_inf >= self.tb_threshold)
        if eff_pct >= 35.0 and (eff_pct / 100.0) > neural_tb and neural_tb < 0.50:
            overall_prob = float(eff_pct / 100.0)
            primary_risk_driver = "non_tb_effusion"
        else:
            overall_prob = float(neural_tb)
            primary_risk_driver = "tb"

        tb_pct = round(p_inf * 100.0, 1)
        con_pct = round(p_con * 100.0, 1)
        fib_raw = round(safe["TB_INACT_FIBROSIS"] * 100.0, 1)
        spn_pct = round(safe["CA_SPN_NODULE"] * 100.0, 1)
        mass_pct = round(safe["CA_MASS"] * 100.0, 1)
        pneumo_pct = round(safe["CRIT_PNEUMOTHORAX"] * 100.0, 1)
        hyper_pct = round(safe["AIR_HYPERINFLATION"] * 100.0, 1)
        cardio_pct = round(safe["CARDIO_CARDIOMEGALY"] * 100.0, 1)
        ild_pct = round(safe["ILD_RETICULAR"] * 100.0, 1)
        fib_pct = round(max(fib_raw, ild_pct), 1)

        sup_set = set(self.suppressed_classes)
        ptx_banner_triggered = bool(("CRIT_PNEUMOTHORAX" not in sup_set) and (pneumo_pct >= self.banner_threshold_pneumo_pct))

        # Anatomical mass compartment heuristic from peak attention location in original space
        hm_h, hm_w = heatmap_orig.shape[:2]
        py_max, px_max = np.unravel_index(int(np.argmax(heatmap_orig)), heatmap_orig.shape)
        in_central_corridor = (0.38 * hm_w <= px_max <= 0.62 * hm_w) and (0.24 * hm_h <= py_max <= 0.60 * hm_h)
        mass_compartment = "MEDIASTINAL_HILAR" if (mass_pct >= 20.0 and in_central_corridor) else "PARENCHYMAL"

        cardiomegaly_flag = bool(neural_tb < 0.30 and cardio_pct >= 70.0)
        hyperinflation_flag = bool(hyper_pct >= 20.0 or (hyper_pct >= 15.0 and (has_smoke_or_occ or has_symptoms)))

        non_tb_safety_reasons: List[str] = []
        if fib_pct >= 35.0:
            non_tb_safety_reasons.append("TB_INACT_FIBROSIS")
        if mass_pct >= 20.0:
            non_tb_safety_reasons.append("CA_MASS")
        if (spn_pct >= 22.0 and (patient_age_years is None or patient_age_years >= 40.0 or has_smoke_or_occ)) or spn_pct >= 28.0:
            non_tb_safety_reasons.append("CA_SPN_NODULE")
        if ptx_banner_triggered:
            non_tb_safety_reasons.append("CRIT_PNEUMOTHORAX")
        elif pneumo_pct >= 40.0:
            non_tb_safety_reasons.append("CRIT_PNEUMOTHORAX_REVIEW")
        if ild_pct >= 30.0 or (ild_pct >= 20.0 and spn_pct >= 15.0):
            non_tb_safety_reasons.append("ILD_RETICULAR")
        if wo_info["detected"]:
            non_tb_safety_reasons.append("UNILATERAL_WHITEOUT")
        non_tb_safety_net = len(non_tb_safety_reasons) > 0

        detail_scores: Dict[str, Optional[float]] = {
            "consolidation": con_pct,
            "effusion": eff_pct,
            "right_effusion": eff_r_pct,
            "left_effusion": eff_l_pct,
            "cavitation": None,
            "fibrosis": fib_pct,
            "nodules": spn_pct,
            "miliary": None,
        }

        supported_classes_pct = {
            lbl: round(safe[lbl] * 100.0, 1)
            for lbl in self.labels
            if lbl not in sup_set
        }
        if "TB_INACT_FIBROSIS" in supported_classes_pct:
            supported_classes_pct["TB_INACT_FIBROSIS"] = fib_pct
        calibrated_scores_pct = {
            "TB_ACT_INFILTRATE": tb_pct,
            "TB_ACT_CONSOLIDATION": con_pct,
            "TB_INACT_FIBROSIS": fib_pct,
            "PLEURA_EFFUSION_RIGHT": eff_r_pct,
            "PLEURA_EFFUSION_LEFT": eff_l_pct,
            "PLEURA_EFFUSION": eff_pct,
            "CRIT_PNEUMOTHORAX": pneumo_pct,
            "CA_SPN_NODULE": spn_pct,
            "CA_MASS": mass_pct,
            "CARDIO_CARDIOMEGALY": cardio_pct,
            "AIR_HYPERINFLATION": hyper_pct,
        }
        raw_pathology_summary = {
            lbl: {
                "raw_logit": round(float(logits[i]), 4),
                "sigmoid": round(float(p_raw[i]), 4),
                "platt_prob": round(float(safe[lbl]), 4),
            }
            for i, lbl in enumerate(self.labels)
            if lbl not in sup_set
        }

        seg_res: Dict[str, Any] = {
            "ctr": None,
            "ctr_valid": False,
            "ctr_reason": "not_applicable_raddino",
            "seg_coverage": {"right_lung": 0.0, "left_lung": 0.0, "heart": 0.0},
            "seg_latency_ms": 0.0,
            "partial_view_detected": False,
            "partial_view_warning_en": "",
            "partial_view_warning_ms": "",
            "anatomy_masks": None,
        }
        if self.anatomy_seg is not None:
            try:
                seg_res = self.anatomy_seg.segment_and_measure(
                    clean_thorax_rgb,
                    wo_detected=bool(wo_info["detected"]),
                )
            except Exception as seg_err:
                print(f"[RadDinoV26Engine] Anatomy seg runtime fallback: {seg_err}", flush=True)

        return {
            "app_version": self.app_version,
            "weights_version": self.weights_version,
            "model_version": self.model_version,
            "schema_version": self.schema_version,
            "engine_id": self.engine_id,
            "banner_threshold_pneumo_pct": round(self.banner_threshold_pneumo_pct, 2),
            "calibrated_classes": list(self.calibrated_classes),
            "suppressed_uncalibrated_classes": list(self.suppressed_classes),
            "overall_prob": float(np.clip(overall_prob, 0.0, 1.0)),
            "neural_tb_prob": float(np.clip(neural_tb, 0.0, 1.0)),
            "tb_logit": round(float(logits[idx_map["TB_ACT_INFILTRATE"]]), 5),
            "tb_flag": tb_flag,
            "tb_threshold_pct": self.tb_threshold_pct,
            "ptx_banner": ptx_banner_triggered,
            "outer12_attn_share": outer12_share,
            "latency_ms": latency_ms,
            "seg_latency_ms": float(seg_res.get("seg_latency_ms") or 0.0),
            "model_sha256_short": self.model_sha256_short,
            "primary_risk_driver": primary_risk_driver,
            "non_tb_safety_net": non_tb_safety_net,
            "non_tb_safety_reasons": non_tb_safety_reasons,
            "hyperinflation_flag": hyperinflation_flag,
            "hyperinflation_pct": hyper_pct,
            "cardiomegaly_flag": cardiomegaly_flag,
            "cardiomegaly_pct": cardio_pct,
            "miliary_pct": None,
            "right_effusion_pct": eff_r_pct,
            "left_effusion_pct": eff_l_pct,
            "v2_effusion_pct": eff_pct,
            "v2_effusion_side": eff_side,
            "unilateral_whiteout_detected": bool(wo_info["detected"]),
            "unilateral_whiteout_side": str(wo_info["side"]),
            "unilateral_whiteout_pct": float(wo_info["asymmetry_pct"]),
            "hemithorax_asymmetry_detected": False,
            "hemithorax_asymmetry_pct": 0.0,
            "hemithorax_asymmetry_side": "None",
            "sym_ratio_clean": 1.0,
            "mass_anatomical_compartment": mass_compartment,
            "raw_infiltrate_prob": float(p_raw[idx_map["TB_ACT_INFILTRATE"]]),
            "safe_probs": safe,
            "raw_pathology_summary": raw_pathology_summary,
            "detail_scores": detail_scores,
            "calibrated_scores_pct": calibrated_scores_pct,
            "qa_scores": {},
            "portable_ap_low_insp_pct": None,
            "seg_probs": None,
            "cam_maps": None,
            "heatmap_orig": heatmap_orig,
            "attn_map_37x37": attn_37x37,
            "geom": geom,
            "ctr": seg_res.get("ctr"),
            "ctr_valid": bool(seg_res.get("ctr_valid", False)),
            "ctr_reason": str(seg_res.get("ctr_reason") or "not_applicable_raddino"),
            "seg_coverage": dict(seg_res.get("seg_coverage") or {"right_lung": 0.0, "left_lung": 0.0, "heart": 0.0}),
            "partial_view_detected": bool(seg_res.get("partial_view_detected", False)),
            "partial_view_warning_en": str(seg_res.get("partial_view_warning_en") or ""),
            "partial_view_warning_ms": str(seg_res.get("partial_view_warning_ms") or ""),
            "anatomy_masks": seg_res.get("anatomy_masks"),
            "supported_classes_pct": supported_classes_pct,
            "untrained_classes_excluded": sorted(sup_set),
        }

    def render_annotated_cxr(
        self,
        base_rgb: np.ndarray,
        v2_res: Dict[str, Any],
        quality_info: Dict[str, Any],
        basal_info: Dict[str, Any],
        fallback_seg_fn: Callable[[np.ndarray], Tuple[Any, ...]],
        draw_brackets_fn: Callable[..., None],
        lang: str = "ms",
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """Render inverse-aligned RAD-DINO 37x37 attention heatmap & ROI brackets on `base_rgb`."""
        del basal_info
        ch, cw = base_rgb.shape[:2]
        anat = v2_res.get("anatomy_masks") if isinstance(v2_res.get("anatomy_masks"), dict) else None
        draw_contours = bool(anat and anat.get("draw_contours"))
        heart_mask_draw = None
        right_lung_draw = None
        left_lung_draw = None

        if anat and anat.get("right_lung") is not None and anat.get("left_lung") is not None:
            right_lung = cv2.resize(
                np.asarray(anat["right_lung"], dtype=np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST
            ) > 0
            left_lung = cv2.resize(
                np.asarray(anat["left_lung"], dtype=np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST
            ) > 0
            right_lung_draw, left_lung_draw = right_lung, left_lung
            if anat.get("heart") is not None:
                heart_mask_draw = cv2.resize(
                    np.asarray(anat["heart"], dtype=np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST
                ) > 0
        else:
            right_lung, left_lung, *_ = fallback_seg_fn(base_rgb)

        parenchyma = right_lung | left_lung
        k_blur = max(13, int(min(ch, cw) * 0.04) | 1)
        lung_soft = cv2.GaussianBlur((parenchyma.astype(np.uint8) * 255), (k_blur, k_blur), 0).astype(np.float32) / 255.0

        raw_heat = v2_res.get("heatmap_orig")
        if raw_heat is None:
            raw_heat = np.zeros((ch, cw), dtype=np.float32)
        heat_up = cv2.resize(np.asarray(raw_heat, dtype=np.float32), (cw, ch), interpolation=cv2.INTER_CUBIC)
        heat_up = cv2.GaussianBlur(heat_up, (17, 17), 0)
        # Preserve apical pleural & basal costophrenic corners (relax floor from 0.25 -> 0.55 inside thoracic ROI)
        attn_weight = np.maximum(lung_soft, 0.55)
        heat_lung = heat_up * attn_weight
        h_max = float(np.percentile(heat_lung, 99.5)) if np.any(lung_soft > 0.2) else float(np.max(heat_up))
        norm_cam = np.clip(heat_lung / max(h_max, 1e-6), 0.0, 1.0)

        pct = round(float(v2_res.get("overall_prob", 0.0)) * 100.0, 1)
        tb_pct = round(float(v2_res.get("neural_tb_prob", v2_res.get("overall_prob", 0.0))) * 100.0, 1)
        sup_pct_map = v2_res.get("supported_classes_pct") or {}
        max_cal_pct = max((float(v) for v in sup_pct_map.values() if v is not None), default=0.0)
        safety_net_active = bool(v2_res.get("non_tb_safety_net", False))
        tb_flag = bool(v2_res.get("tb_flag", False))
        ptx_banner = bool(v2_res.get("ptx_banner", False))
        wo_detected = bool(v2_res.get("unilateral_whiteout_detected", False))
        show_cam = (pct > 30.0) or tb_flag or safety_net_active or (max_cal_pct >= 40.0) or wo_detected or ptx_banner
        eff_cam_pct = max(pct, max_cal_pct, 42.0) if (show_cam and pct <= 30.0) else pct

        canvas_bgr = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2BGR)
        if show_cam:
            pct_scale = max(0.18, min(1.0, eff_cam_pct / 28.0))
            strength = float(np.clip((0.24 + 0.48 * (eff_cam_pct / 100.0)) * pct_scale, 0.14, 0.72))
            heat_bgr = cv2.applyColorMap((norm_cam * 255.0).astype(np.uint8), cv2.COLORMAP_JET)
            alpha = np.where(norm_cam > 0.26, (norm_cam - 0.26) / 0.74 * strength * attn_weight, 0.0)[..., None]
            canvas_bgr = np.clip(
                canvas_bgr.astype(np.float32) * (1.0 - alpha) + heat_bgr.astype(np.float32) * alpha,
                0,
                255,
            ).astype(np.uint8)

        detected_zones: List[Dict[str, Any]] = []
        if show_cam:
            default_thr = 0.58 if eff_cam_pct < 45.0 else 0.48
            default_min_area = max(100, int(ch * cw * 0.0018))
            comps = _extract_unique_zones(norm_cam, lung_soft, right_lung, ch, cw, default_thr, default_min_area)
            if (not comps) and (max_cal_pct >= 50.0 or wo_detected):
                relaxed_min_area = max(36, int(ch * cw * 0.0005))
                for fallback_thr in (0.38, 0.28, 0.18):
                    comps = _extract_unique_zones(norm_cam, lung_soft, right_lung, ch, cw, fallback_thr, relaxed_min_area)
                    if comps:
                        break
                if not comps:
                    weighted = norm_cam * attn_weight
                    py, px = np.unravel_index(int(np.argmax(weighted)), norm_cam.shape)
                    half_w = max(18, int(cw * 0.06))
                    half_h = max(18, int(ch * 0.06))
                    x0_f = max(0, int(px) - half_w)
                    y0_f = max(0, int(py) - half_h)
                    x1_f = min(cw, int(px) + half_w)
                    y1_f = min(ch, int(py) + half_h)
                    side_txt = "Paru-paru Kanan" if (right_lung[min(ch - 1, int(py)), min(cw - 1, int(px))] or px < cw * 0.5) else "Paru-paru Kiri"
                    vert_txt = "Zon Atas/Apikal" if py < ch * 0.38 else ("Zon Tengah" if py < ch * 0.68 else "Zon Bawah/Basal")
                    conf_f = round(float(np.mean(norm_cam[y0_f:y1_f, x0_f:x1_f]) * 100.0), 1)
                    comps = [(conf_f, (x1_f - x0_f) * (y1_f - y0_f), x0_f, y0_f, x1_f, y1_f, f"{side_txt} ({vert_txt})")]

            box_color = (60, 75, 255) if (pct >= 55.0 or max_cal_pct >= 70.0 or tb_flag or wo_detected or ptx_banner) else (0, 215, 255)
            for conf, _, x0, y0, x1, y1, zname in comps[:3]:
                draw_brackets_fn(canvas_bgr, x0, y0, x1, y1, box_color, thickness=2, corner_len=16)
                detected_zones.append({"zone": zname, "confidence": conf, "compartment": "PARENCHYMAL"})

        if quality_info.get("has_artifact"):
            for ax0, ay0, ax1, ay1 in quality_info.get("boxes", [])[:2]:
                cv2.rectangle(canvas_bgr, (ax0, ay0), (ax1, ay1), (0, 165, 255), 1, cv2.LINE_AA)

        # Draw crisp per-image anatomical contours ONLY on validated bilateral CXRs (zero fake polygons)
        if draw_contours and right_lung_draw is not None and left_lung_draw is not None:
            contour_pairs = [(right_lung_draw, (120, 215, 145)), (left_lung_draw, (120, 215, 145))]
            if heart_mask_draw is not None:
                contour_pairs.append((heart_mask_draw, (235, 185, 110)))
            for m_bool, col in contour_pairs:
                if np.any(m_bool):
                    cnts, _ = cv2.findContours(m_bool.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                    smooth = [
                        cv2.approxPolyDP(c, 0.0015 * cv2.arcLength(c, True), True)
                        for c in cnts
                        if cv2.contourArea(c) >= 25.0
                    ]
                    if smooth:
                        cv2.drawContours(canvas_bgr, smooth, -1, col, 1, cv2.LINE_AA)

        # Stack dedicated 38px HUD header ABOVE radiograph so orientation markers ('L'/'R') are never occluded
        hud_bar = np.full((38, cw, 3), (22, 34, 52), dtype=np.uint8)
        is_en = str(lang or "ms").strip().lower().startswith("en")
        hud_left = "SPECTRA-LHI v2.6.5 | RAD-DINO 518px"
        if ptx_banner:
            hud_right = f"PTX: {round(float(sup_pct_map.get('CRIT_PNEUMOTHORAX', 0.0)), 1):.1f}%"
            pill_col = (60, 60, 235)
        elif max_cal_pct >= 40.0 and not tb_flag:
            hud_right = f"CXR: {max_cal_pct:.1f}%"
            pill_col = (60, 60, 235) if max_cal_pct >= 70.0 else (18, 156, 243)
        elif tb_flag:
            hud_right = f"TB: {tb_pct:.1f}%"
            pill_col = (76, 60, 231) if tb_pct > 70.0 else (18, 156, 243)
        elif safety_net_active or wo_detected:
            hud_right = "SAFETY REVIEW" if is_en else "SEMAKAN MO"
            pill_col = (18, 156, 243)
        else:
            hud_right = f"TB: {tb_pct:.1f}%"
            pill_col = (113, 204, 46)
        cv2.putText(hud_bar, hud_left, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 244, 255), 1, cv2.LINE_AA)
        cv2.putText(hud_bar, hud_right, (max(12, cw - 170), 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, pill_col, 2, cv2.LINE_AA)
        canvas_bgr = np.vstack([hud_bar, canvas_bgr])

        return _bgr_to_png_data_url(canvas_bgr), detected_zones
