"""Fast Zero-Retrain Domain-Shift & Shortcut Audit on SPECTRA-LHI v2.5 (Montgomery 138 + Shenzhen 662).

Single-pass evaluation over all 800 Tier-1 CXRs without refitting weights or thresholds:
1. Evaluates 4 deterministic preprocessing modes in one pass:
   - `baseline` (locked v2.5: trim_dark_borders_safe -> letterbox_1to1 -> 3ch)
   - `pct_clip_1_99` (per-image 1st-99th percentile clipping before v2.5 preprocessing)
   - `lung_roi_crop` (thoracic foreground bounding-box crop with 3% safety margin, stripping scanner borders)
   - `pct_clip_plus_roi` (lung_roi_crop followed by 1st-99th percentile clipping)
2. Quantifies raw logit vs Platt probability shifts, Spec@85%Sens / Spec@90%Sens, and read-only intercept offset.
3. Flags suspected inverted-polarity (MONOCHROME1) or extreme-contrast outliers.
4. Captures 64x64 TB spatial CAMs on baseline to compute outer 12% vs inner 76% border-attention ratios and
   renders compact contact sheets (`montgomery_top15_fp_gradcam.png`, `shenzhen_top15_fn_gradcam.png`,
   `lung_roi_sanity_grid_16.png`).
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_MOVIL_DIR = REPO_ROOT / "app-movil"
BACKEND_CNN_DIR = APP_MOVIL_DIR / "backend-cnn"
V2_2_DIR = Path(__file__).resolve().parent

for _p in (str(V2_2_DIR), str(BACKEND_CNN_DIR), str(APP_MOVIL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _bootstrap  # noqa: F401, E402
from dicom_windowing_and_cr_restore import (  # noqa: E402
    build_3ch_radiological_tensor,
    letterbox_1to1,
    trim_dark_borders_safe,
)
from evaluate_tier1_v2_2 import (  # noqa: F401, E402
    LockedV22Evaluator,
    TIER1_COHORT_SOURCES,
    _compute_binary_auc_ap,
    _compute_ece10,
    _download_with_fallback,
    _iter_cohort_from_dir,
    _iter_cohort_from_zip,
    _prepare_remote_zip_stream,
    _sigmoid_np,
    _threshold_confusion_metrics,
)
from ontology_v2 import PATHOLOGY_LABELS  # noqa: E402


MODES: Tuple[str, ...] = (
    "baseline",
    "pct_clip_1_99",
    "lung_roi_crop",
    "pct_clip_plus_roi",
)


def percentile_clip_1_99_u8(gray: np.ndarray) -> np.ndarray:
    """Apply per-image 1st-99th percentile clipping and rescale cleanly to uint8 [0, 255]."""
    arr = gray.astype(np.float32)
    p1, p99 = np.percentile(arr, [1.0, 99.0])
    denom = float(p99 - p1)
    if denom <= 1e-6:
        return np.clip(arr, 0, 255).astype(np.uint8)
    scaled = np.clip((arr - float(p1)) / denom, 0.0, 1.0)
    return np.clip(scaled * 255.0, 0, 255).astype(np.uint8)


def lung_roi_crop_safe(
    gray: np.ndarray,
    margin_frac: float = 0.03,
    min_keep_frac: float = 0.65,
) -> np.ndarray:
    """Strip scanner/collimator dark & saturated uniform frames around the thoracic cavity.

    Computes connected components on a fast proxy grid, keeps thoracic components intersecting
    the central lung region, adds a symmetric `margin_frac` safety buffer (default 3%), and guards
    against over-cropping via `min_keep_frac` (default 0.65 -> preserves apices and costophrenic angles).
    """
    if gray is None or gray.size == 0:
        raise ValueError("Empty image passed to lung_roi_crop_safe")
    work = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY) if gray.ndim == 3 else gray
    h, w = work.shape[:2]
    if h < 32 or w < 32:
        return work.copy()

    # Start by removing pure outer letterbox bands deterministically
    pre = trim_dark_borders_safe(work, dark_thresh=0.03, max_trim_frac=0.14, safety_margin_px=4)
    ph, pw = pre.shape[:2]
    max_side = 256
    scale = min(1.0, float(max_side) / float(max(ph, pw)))
    sw = max(32, int(round(pw * scale)))
    sh = max(32, int(round(ph * scale)))
    small = cv2.resize(pre, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)

    p1, p99 = np.percentile(small, [1.0, 99.0])
    denom = max(float(p99 - p1), 1e-6)
    norm = np.clip((small - float(p1)) / denom, 0.0, 1.0)

    # Local 5x5 std detects saturated white/black uniform collimator bands vs textured anatomy
    mu = cv2.blur(norm, (5, 5))
    mu2 = cv2.blur(norm * norm, (5, 5))
    local_std = np.sqrt(np.maximum(mu2 - mu * mu, 0.0))

    # Non-border pixels: not ultra-dark (<0.05) and not flat saturated bright (>=0.96 with near-zero texture)
    fg = (norm > 0.05) & (~((norm >= 0.96) & (local_std < 0.015)))
    # Also retain textured dark lung fields inside torso even if intensity <= 0.05
    fg = fg | (local_std >= 0.025)

    # Open slightly to disconnect thin perimeter tick marks/wires touching frame edges
    k_open = np.ones((3, 3), dtype=np.uint8)
    fg_u8 = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, k_open)
    num_lbl, lbl_map, stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)

    # Thoracic region always spans the central box [0.2*sh:0.8*sh, 0.2*sw:0.8*sw]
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

    # Map proxy coords back to `pre` and apply explicit safety margin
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

    # Hard anatomical safety floor: never crop below min_keep_frac along height or width
    if (oy1 - oy0) < int(round(min_keep_frac * ph)):
        oy0, oy1 = 0, ph
    if (ox1 - ox0) < int(round(min_keep_frac * pw)):
        ox0, ox1 = 0, pw

    return pre[oy0:oy1, ox0:ox1].copy()


def _preprocess_gray_mode(gray_u8: np.ndarray, mode: str, input_size: int) -> torch.Tensor:
    if mode == "baseline":
        work = trim_dark_borders_safe(gray_u8)
        lb = letterbox_1to1(work, target_size=input_size, pad_value=0)
        chw = build_3ch_radiological_tensor(lb.astype(np.float32), target_size=input_size, is_monitor_photo=False)
        return torch.from_numpy(chw)
    if mode == "pct_clip_1_99":
        clipped = percentile_clip_1_99_u8(gray_u8)
        work = trim_dark_borders_safe(clipped)
        lb = letterbox_1to1(work, target_size=input_size, pad_value=0)
        chw = build_3ch_radiological_tensor(lb.astype(np.float32), target_size=input_size, is_monitor_photo=False)
        return torch.from_numpy(chw)
    if mode == "lung_roi_crop":
        roi = lung_roi_crop_safe(gray_u8, margin_frac=0.03, min_keep_frac=0.65)
        lb = letterbox_1to1(roi, target_size=input_size, pad_value=0)
        chw = build_3ch_radiological_tensor(lb.astype(np.float32), target_size=input_size, is_monitor_photo=False)
        return torch.from_numpy(chw)
    if mode == "pct_clip_plus_roi":
        roi = lung_roi_crop_safe(gray_u8, margin_frac=0.03, min_keep_frac=0.65)
        clipped = percentile_clip_1_99_u8(roi)
        lb = letterbox_1to1(clipped, target_size=input_size, pad_value=0)
        chw = build_3ch_radiological_tensor(lb.astype(np.float32), target_size=input_size, is_monitor_photo=False)
        return torch.from_numpy(chw)
    raise ValueError(f"Unknown mode: {mode}")


def _image_intensity_stats(gray_u8: np.ndarray) -> Dict[str, Any]:
    arr = gray_u8.astype(np.float32) / 255.0
    h, w = arr.shape[:2]
    p01, p05, p50, p95, p99 = [float(x) for x in np.percentile(arr, [1, 5, 50, 95, 99])]

    bh = max(2, int(round(0.08 * h)))
    bw = max(2, int(round(0.08 * w)))
    border_vals = np.concatenate([
        arr[:bh, :].ravel(),
        arr[-bh:, :].ravel(),
        arr[:, :bw].ravel(),
        arr[:, -bw:].ravel(),
    ])
    border_mean = float(np.mean(border_vals))
    corner_vals = np.concatenate([
        arr[:bh, :bw].ravel(),
        arr[:bh, -bw:].ravel(),
        arr[-bh:, :bw].ravel(),
        arr[-bh:, -bw:].ravel(),
    ])
    corner_mean = float(np.mean(corner_vals))
    center_mean = float(np.mean(arr[int(0.25 * h) : int(0.75 * h), int(0.25 * w) : int(0.75 * w)]))

    suspected_inverted = bool(corner_mean > 0.65 and border_mean > (center_mean + 0.12) and p95 > 0.85)
    extreme_contrast = bool((p99 - p01) < 0.35 or p50 < 0.15 or p50 > 0.80)
    return {
        "h": int(h),
        "w": int(w),
        "p01": round(p01, 4),
        "p05": round(p05, 4),
        "p50": round(p50, 4),
        "p95": round(p95, 4),
        "p99": round(p99, 4),
        "border_mean": round(border_mean, 4),
        "corner_mean": round(corner_mean, 4),
        "center_mean": round(center_mean, 4),
        "suspected_inverted": suspected_inverted,
        "extreme_contrast_outlier": extreme_contrast,
    }


def _cam_border_attention_metrics(cam_64: np.ndarray, lse_r: float = 5.0) -> Dict[str, float]:
    """Compute outer 12% frame vs inner 76% thoracic attention share using exact LSE softmax weights."""
    hc, wc = cam_64.shape[-2:]
    ry = max(1, int(round(0.12 * hc)))
    rx = max(1, int(round(0.12 * wc)))
    inner_mask = np.zeros((hc, wc), dtype=bool)
    inner_mask[ry : hc - ry, rx : wc - rx] = True
    outer_mask = ~inner_mask

    scaled = lse_r * (cam_64.astype(np.float64) - float(np.max(cam_64)))
    w_map = np.exp(np.clip(scaled, -30.0, 0.0))
    w_sum = max(float(np.sum(w_map)), 1e-12)
    w_norm = w_map / w_sum

    outer_mass = float(np.sum(w_norm[outer_mask]))
    outer_mean = float(np.mean(w_norm[outer_mask]))
    inner_mean = max(float(np.mean(w_norm[inner_mask])), 1e-12)
    density_ratio = outer_mean / inner_mean

    relu = np.maximum(cam_64.astype(np.float64) - float(np.percentile(cam_64, 50.0)), 0.0)
    relu_sum = float(np.sum(relu))
    relu_outer_share = float(np.sum(relu[outer_mask]) / relu_sum) if relu_sum > 1e-9 else 0.0
    return {
        "outer_12pct_lse_mass_share": round(outer_mass, 4),
        "border_to_inner_density_ratio": round(density_ratio, 4),
        "outer_12pct_above_med_share": round(relu_outer_share, 4),
    }


def _distribution_stats(vals: np.ndarray) -> Dict[str, float]:
    if len(vals) == 0:
        return {"n": 0, "mean": float("nan"), "median": float("nan"), "iqr": float("nan"), "p25": float("nan"), "p75": float("nan")}
    p25, p50, p75 = np.percentile(vals, [25.0, 50.0, 75.0])
    return {
        "n": int(len(vals)),
        "mean": round(float(np.mean(vals)), 4),
        "median": round(float(p50), 4),
        "iqr": round(float(p75 - p25), 4),
        "p25": round(float(p25), 4),
        "p75": round(float(p75), 4),
    }


def _summarize_mode_cohort(
    y_tb: np.ndarray,
    logits: np.ndarray,
    probs: np.ndarray,
    locked_thr: float,
    platt_scale: float,
    platt_bias: float,
) -> Dict[str, Any]:
    from sklearn.metrics import roc_curve

    auroc, auprc = _compute_binary_auc_ap(y_tb, probs)
    ece10, brier = _compute_ece10(probs, y_tb)
    cm = _threshold_confusion_metrics(y_tb, probs, locked_thr)

    fpr, tpr, _ = roc_curve(y_tb, probs)
    spec = 1.0 - fpr
    spec_at_85sens = float(np.max(spec[tpr >= 0.85])) if np.any(tpr >= 0.85) else 0.0
    spec_at_90sens = float(np.max(spec[tpr >= 0.90])) if np.any(tpr >= 0.90) else 0.0
    sens_at_90spec = float(np.max(tpr[spec >= 0.90])) if np.any(spec >= 0.90) else 0.0
    sens_at_95spec = float(np.max(tpr[spec >= 0.95])) if np.any(spec >= 0.95) else 0.0

    pos_m = y_tb == 1
    neg_m = y_tb == 0

    # Read-only logit intercept shift diagnosis: how much do metrics improve with scalar logit shift alone?
    best_youden = -1.0
    best_delta = 0.0
    for d in np.linspace(-4.0, 4.0, 161):
        p_shift = _sigmoid_np((logits + float(d)) * platt_scale + platt_bias)
        c_shift = _threshold_confusion_metrics(y_tb, p_shift, locked_thr)
        yj = c_shift["sensitivity"] + c_shift["specificity"] - 1.0
        if yj > best_youden:
            best_youden = yj
            best_delta = float(d)
    p_best = _sigmoid_np((logits + best_delta) * platt_scale + platt_bias)
    cm_shift = _threshold_confusion_metrics(y_tb, p_best, locked_thr)
    ece_shift, _ = _compute_ece10(p_best, y_tb)

    return {
        "n_total": int(len(y_tb)),
        "n_pos": int(np.sum(pos_m)),
        "n_neg": int(np.sum(neg_m)),
        "auroc": round(auroc, 4),
        "auprc": round(auprc, 4),
        "ece10": round(ece10, 5),
        "brier": round(brier, 5),
        "locked_4_5pct": cm,
        "spec_at_85sens": round(spec_at_85sens, 4),
        "spec_at_90sens": round(spec_at_90sens, 4),
        "sens_at_90spec": round(sens_at_90spec, 4),
        "sens_at_95spec": round(sens_at_95spec, 4),
        "raw_logits": {
            "tb_pos": _distribution_stats(logits[pos_m]),
            "normal": _distribution_stats(logits[neg_m]),
            "pos_minus_neg_median_gap": round(float(np.median(logits[pos_m]) - np.median(logits[neg_m])), 4),
        },
        "platt_probs": {
            "tb_pos": _distribution_stats(probs[pos_m]),
            "normal": _distribution_stats(probs[neg_m]),
        },
        "readonly_intercept_shift_diagnostic": {
            "optimal_logit_delta": round(best_delta, 3),
            "youden_j": round(best_youden, 4),
            "sensitivity": cm_shift["sensitivity"],
            "specificity": cm_shift["specificity"],
            "ppv": cm_shift["ppv"],
            "ece10": round(ece_shift, 5),
        },
    }


def _render_gradcam_contact_sheet(
    cases: Sequence[Dict[str, Any]],
    title_header: str,
    out_path: Path,
    cols: int = 5,
    tile_sz: int = 224,
) -> None:
    if not cases:
        return
    rows = (len(cases) + cols - 1) // cols
    header_h = 34
    label_h = 44
    pad = 8
    canvas_w = cols * tile_sz + (cols + 1) * pad
    canvas_h = header_h + rows * (tile_sz + label_h + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 9), title_header, fill=(240, 244, 250))

    for i, item in enumerate(cases):
        r = i // cols
        c = i % cols
        x0 = pad + c * (tile_sz + pad)
        y0 = header_h + pad + r * (tile_sz + label_h + pad)

        lb = letterbox_1to1(trim_dark_borders_safe(item["gray"]), target_size=tile_sz, pad_value=0)
        base_bgr = cv2.cvtColor(lb, cv2.COLOR_GRAY2BGR)
        cam = item["cam_64"].astype(np.float32)
        c_lo, c_hi = float(np.percentile(cam, 50.0)), float(np.percentile(cam, 99.5))
        if c_hi - c_lo > 1e-6:
            cam_norm = np.clip((cam - c_lo) / (c_hi - c_lo), 0.0, 1.0)
        else:
            cam_norm = np.zeros_like(cam)
        cam_up = cv2.resize(cam_norm, (tile_sz, tile_sz), interpolation=cv2.INTER_CUBIC)
        heat_bgr = cv2.applyColorMap(np.clip(cam_up * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
        blend_bgr = cv2.addWeighted(base_bgr, 0.58, heat_bgr, 0.42, 0.0)
        # Draw inner 76% thoracic boundary box (outer 12% margin)
        rx = int(round(0.12 * tile_sz))
        cv2.rectangle(blend_bgr, (rx, rx), (tile_sz - rx, tile_sz - rx), (255, 255, 255), 1)
        blend_rgb = cv2.cvtColor(blend_bgr, cv2.COLOR_BGR2RGB)
        canvas.paste(Image.fromarray(blend_rgb), (x0, y0))

        txt1 = f"{item['fname']} p={item['prob']*100:.1f}% z={item['logit']:+.2f}"
        txt2 = f"b12_mass={item['cam_stats']['outer_12pct_lse_mass_share']*100:.1f}% dr={item['cam_stats']['border_to_inner_density_ratio']:.2f}x"
        draw.text((x0 + 2, y0 + tile_sz + 3), txt1[:34], fill=(230, 236, 245))
        draw.text((x0 + 2, y0 + tile_sz + 20), txt2[:34], fill=(255, 196, 120))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)


def _render_roi_sanity_grid(
    samples_16: Sequence[Dict[str, Any]],
    out_path: Path,
    tile_sz: int = 192,
) -> None:
    """Render 16 CXRs (8 Montgomery + 8 Shenzhen), showing raw letterbox vs pct_clip_plus_roi."""
    if not samples_16:
        return
    cols = 4  # 4 pairs/row * 2 tiles = 8 columns of tiles
    pair_w = tile_sz * 2 + 4
    pad = 8
    header_h = 34
    label_h = 26
    rows = (len(samples_16) + cols - 1) // cols
    canvas_w = cols * pair_w + (cols + 1) * pad
    canvas_h = header_h + rows * (tile_sz + label_h + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 9), "Lung-ROI + 1-99% Clip Sanity Grid (Left: Raw Baseline | Right: pct_clip_plus_roi)", fill=(240, 244, 250))

    for i, item in enumerate(samples_16):
        r = i // cols
        c = i % cols
        x0 = pad + c * (pair_w + pad)
        y0 = header_h + pad + r * (tile_sz + label_h + pad)

        raw_lb = letterbox_1to1(trim_dark_borders_safe(item["gray"]), target_size=tile_sz, pad_value=0)
        roi = lung_roi_crop_safe(item["gray"], margin_frac=0.03, min_keep_frac=0.65)
        roi_clip = percentile_clip_1_99_u8(roi)
        roi_lb = letterbox_1to1(roi_clip, target_size=tile_sz, pad_value=0)

        canvas.paste(Image.fromarray(cv2.cvtColor(raw_lb, cv2.COLOR_GRAY2RGB)), (x0, y0))
        canvas.paste(Image.fromarray(cv2.cvtColor(roi_lb, cv2.COLOR_GRAY2RGB)), (x0 + tile_sz + 4, y0))

        h0, w0 = item["gray"].shape[:2]
        hr, wr = roi.shape[:2]
        keep_pct = (hr * wr) / float(max(1, h0 * w0)) * 100.0
        lbl = f"{item['cohort'][:2]}:{item['fname']} y={item['y_tb']} keep={keep_pct:.0f}%"
        draw.text((x0 + 2, y0 + tile_sz + 5), lbl[:52], fill=(220, 232, 245))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)


def _iter_cohort_samples(
    cname: str,
    spec: Dict[str, Any],
    local_cache_dir: Optional[Path],
) -> Tuple[str, Iterable[Tuple[str, int, bytes]]]:
    if local_cache_dir is not None:
        cdir = local_cache_dir / cname.lower()
        if cdir.exists():
            local_samples = _iter_cohort_from_dir(cdir, spec["pattern"])
            if len(local_samples) == int(spec["expected_total"]):
                return f"local_cache:{cdir}", local_samples

    try:
        return _prepare_remote_zip_stream(
            spec["urls"],
            spec["pattern"],
            expected_total=int(spec["expected_total"]),
            expected_pos=int(spec["expected_pos"]),
            expected_neg=int(spec["expected_neg"]),
            max_workers=2,
        )
    except Exception as exc:
        if local_cache_dir is None:
            raise
        print(f"[WARN] Stream fallback for {cname} ({exc}); trying local cache download...", flush=True)
        zip_p = local_cache_dir / spec["zip_name"]
        src_used = _download_with_fallback(spec["urls"], zip_p)
        try:
            full_samples = _iter_cohort_from_zip(zip_p, spec["pattern"])
        finally:
            if zip_p.exists():
                zip_p.unlink()
        return src_used, full_samples


def _forward_batch_logits_and_cams(
    evaluator: LockedV22Evaluator,
    gray_images: Sequence[np.ndarray],
    mode: str,
    return_cams: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    tensors = torch.stack(
        [_preprocess_gray_mode(g, mode=mode, input_size=evaluator.input_size) for g in gray_images],
        dim=0,
    ).to(evaluator.device)
    tensors = (tensors - evaluator._mean) / evaluator._std
    with torch.inference_mode():
        path_logits, _, _, cam_maps = evaluator.model(tensors)
    tb_idx = PATHOLOGY_LABELS.index("TB_ACT_INFILTRATE")
    z_tb = path_logits[:, tb_idx].detach().cpu().numpy().astype(np.float64)
    cams_tb = cam_maps[:, tb_idx].detach().cpu().numpy().astype(np.float32) if return_cams else None
    return z_tb, cams_tb


def run_shift_audit(
    artifact_dir: Path,
    thresholds_yaml: Path,
    output_dir: Path,
    report_md: Path,
    batch_size: int = 16,
    local_cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    evaluator = LockedV22Evaluator(artifact_dir=artifact_dir, thresholds_yaml=thresholds_yaml)
    tb_idx = PATHOLOGY_LABELS.index("TB_ACT_INFILTRATE")
    platt_scale = float(evaluator.scales[tb_idx])
    platt_bias = float(evaluator.biases[tb_idx])
    locked_thr = float(evaluator.thresholds_cfg["classes"]["TB_ACT_INFILTRATE"]["threshold"])

    cohort_arrays: Dict[str, Dict[str, Any]] = {}
    intensity_outliers: Dict[str, Dict[str, Any]] = {}
    border_attn_summary: Dict[str, Dict[str, Any]] = {}
    top_mc_fp_pool: List[Dict[str, Any]] = []
    top_sz_fn_pool: List[Dict[str, Any]] = []
    sanity_16: List[Dict[str, Any]] = []
    sources_used: Dict[str, str] = {}

    t_global = time.monotonic()

    for cname in ("Montgomery", "Shenzhen"):
        spec = TIER1_COHORT_SOURCES[cname]
        expected_n = int(spec["expected_total"])
        sanity_indices = set(np.linspace(0, expected_n - 1, 8, dtype=int).tolist())
        src_used, samples_iter = _iter_cohort_samples(cname, spec, local_cache_dir=local_cache_dir)
        sources_used[cname] = src_used
        print(f"[AUDIT] Single-pass 4-mode evaluation on {cname} ({expected_n} CXRs via {src_used})...", flush=True)

        y_list: List[int] = []
        fnames_list: List[str] = []
        mode_logits: Dict[str, List[float]] = {m: [] for m in MODES}
        inverted_scans: List[Dict[str, Any]] = []
        contrast_outliers: List[Dict[str, Any]] = []
        cam_border_rows: List[Dict[str, float]] = []
        roi_keep_fracs: List[float] = []

        buf_imgs: List[np.ndarray] = []
        buf_meta: List[Tuple[int, str, int, Dict[str, Any]]] = []
        t_cohort = time.monotonic()

        def _flush_buf() -> None:
            if not buf_imgs:
                return
            batch_logits: Dict[str, np.ndarray] = {}
            base_cams: Optional[np.ndarray] = None
            for mode in MODES:
                z_b, cams_b = _forward_batch_logits_and_cams(
                    evaluator, buf_imgs, mode=mode, return_cams=(mode == "baseline")
                )
                batch_logits[mode] = z_b
                mode_logits[mode].extend(z_b.tolist())
                if mode == "baseline":
                    base_cams = cams_b

            assert base_cams is not None
            base_probs = _sigmoid_np(batch_logits["baseline"] * platt_scale + platt_bias)

            for bi, (idx0, fname, y_val, _) in enumerate(buf_meta):
                z0 = float(batch_logits["baseline"][bi])
                p0 = float(base_probs[bi])
                c64 = base_cams[bi]
                cam_st = _cam_border_attention_metrics(c64)
                cam_border_rows.append(cam_st)
                gray = buf_imgs[bi]

                if cname == "Montgomery" and y_val == 0:
                    top_mc_fp_pool.append(
                        {"fname": fname, "logit": z0, "prob": p0, "cam_64": c64.copy(), "cam_stats": cam_st, "gray": gray}
                    )
                    top_mc_fp_pool.sort(key=lambda d: d["prob"], reverse=True)
                    if len(top_mc_fp_pool) > 15:
                        # Drop gray reference cleanly after capping to top-15
                        del top_mc_fp_pool[15:]
                elif cname == "Shenzhen" and y_val == 1:
                    top_sz_fn_pool.append(
                        {"fname": fname, "logit": z0, "prob": p0, "cam_64": c64.copy(), "cam_stats": cam_st, "gray": gray}
                    )
                    top_sz_fn_pool.sort(key=lambda d: d["prob"])
                    if len(top_sz_fn_pool) > 15:
                        del top_sz_fn_pool[15:]

                if idx0 in sanity_indices:
                    sanity_16.append({"cohort": cname, "fname": fname, "y_tb": y_val, "gray": gray.copy()})

            buf_imgs.clear()
            buf_meta.clear()

        for idx0, (fname, lbl, raw_bytes) in enumerate(samples_iter):
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise RuntimeError(f"Failed to decode CXR bytes for {cname}/{fname}")

            st = _image_intensity_stats(gray)
            if st["suspected_inverted"]:
                inverted_scans.append({"fname": fname, "y_tb": int(lbl), **st})
            if st["extreme_contrast_outlier"]:
                contrast_outliers.append({"fname": fname, "y_tb": int(lbl), **st})

            roi = lung_roi_crop_safe(gray, margin_frac=0.03, min_keep_frac=0.65)
            roi_keep_fracs.append((roi.shape[0] * roi.shape[1]) / float(max(1, gray.shape[0] * gray.shape[1])))

            y_list.append(int(lbl))
            fnames_list.append(fname)
            buf_imgs.append(gray)
            buf_meta.append((idx0, fname, int(lbl), st))

            if len(buf_imgs) >= batch_size:
                _flush_buf()

            done = idx0 + 1
            if done % 25 == 0 or done == expected_n:
                dt = time.monotonic() - t_cohort
                print(f"  [{cname}] {done}/{expected_n} (4 modes) elapsed={dt:.1f}s", flush=True)

        _flush_buf()

        y_arr = np.asarray(y_list, dtype=np.int64)
        cohort_arrays[cname] = {"y_tb": y_arr, "logits": {}, "probs": {}}
        for mode in MODES:
            z_arr = np.asarray(mode_logits[mode], dtype=np.float64)
            p_arr = _sigmoid_np(z_arr * platt_scale + platt_bias)
            cohort_arrays[cname]["logits"][mode] = z_arr
            cohort_arrays[cname]["probs"][mode] = p_arr

        intensity_outliers[cname] = {
            "n_total": expected_n,
            "suspected_inverted_count": len(inverted_scans),
            "suspected_inverted_scans": inverted_scans[:20],
            "extreme_contrast_outlier_count": len(contrast_outliers),
            "extreme_contrast_outliers_sample": contrast_outliers[:15],
            "roi_area_keep_frac_p05_p50_p95": [round(float(x), 4) for x in np.percentile(roi_keep_fracs, [5, 50, 95])],
        }
        border_attn_summary[cname] = {
            "mean_outer_12pct_lse_mass_share": round(float(np.mean([r["outer_12pct_lse_mass_share"] for r in cam_border_rows])), 4),
            "median_outer_12pct_lse_mass_share": round(float(np.median([r["outer_12pct_lse_mass_share"] for r in cam_border_rows])), 4),
            "mean_border_to_inner_density_ratio": round(float(np.mean([r["border_to_inner_density_ratio"] for r in cam_border_rows])), 4),
            "median_border_to_inner_density_ratio": round(float(np.median([r["border_to_inner_density_ratio"] for r in cam_border_rows])), 4),
            "mean_outer_12pct_above_med_share": round(float(np.mean([r["outer_12pct_above_med_share"] for r in cam_border_rows])), 4),
        }

    # Summarize all 4 modes for Montgomery, Shenzhen, and Combined
    sweep_results: Dict[str, Dict[str, Any]] = {}
    y_comb = np.concatenate([cohort_arrays["Montgomery"]["y_tb"], cohort_arrays["Shenzhen"]["y_tb"]])
    for mode in MODES:
        z_comb = np.concatenate([cohort_arrays["Montgomery"]["logits"][mode], cohort_arrays["Shenzhen"]["logits"][mode]])
        p_comb = np.concatenate([cohort_arrays["Montgomery"]["probs"][mode], cohort_arrays["Shenzhen"]["probs"][mode]])
        sweep_results[mode] = {
            "Montgomery": _summarize_mode_cohort(
                cohort_arrays["Montgomery"]["y_tb"],
                cohort_arrays["Montgomery"]["logits"][mode],
                cohort_arrays["Montgomery"]["probs"][mode],
                locked_thr=locked_thr,
                platt_scale=platt_scale,
                platt_bias=platt_bias,
            ),
            "Shenzhen": _summarize_mode_cohort(
                cohort_arrays["Shenzhen"]["y_tb"],
                cohort_arrays["Shenzhen"]["logits"][mode],
                cohort_arrays["Shenzhen"]["probs"][mode],
                locked_thr=locked_thr,
                platt_scale=platt_scale,
                platt_bias=platt_bias,
            ),
            "Combined_Tier1_800": _summarize_mode_cohort(
                y_comb, z_comb, p_comb, locked_thr=locked_thr, platt_scale=platt_scale, platt_bias=platt_bias
            ),
        }

    # Render compact diagnostic images
    output_dir.mkdir(parents=True, exist_ok=True)
    mc_fp_png = output_dir / "montgomery_top15_fp_gradcam.png"
    sz_fn_png = output_dir / "shenzhen_top15_fn_gradcam.png"
    roi_grid_png = output_dir / "lung_roi_sanity_grid_16.png"

    _render_gradcam_contact_sheet(
        top_mc_fp_pool,
        title_header="Montgomery Top-15 False Positives (Baseline v2.5) | Inner Box = Inner 76%",
        out_path=mc_fp_png,
    )
    _render_gradcam_contact_sheet(
        top_sz_fn_pool,
        title_header="Shenzhen Top-15 False Negatives (Baseline v2.5) | Inner Box = Inner 76%",
        out_path=sz_fn_png,
    )
    _render_roi_sanity_grid(sanity_16, out_path=roi_grid_png)

    border_attn_summary["montgomery_top15_fp"] = {
        "n": len(top_mc_fp_pool),
        "mean_outer_12pct_lse_mass_share": round(float(np.mean([d["cam_stats"]["outer_12pct_lse_mass_share"] for d in top_mc_fp_pool])), 4) if top_mc_fp_pool else 0.0,
        "mean_border_to_inner_density_ratio": round(float(np.mean([d["cam_stats"]["border_to_inner_density_ratio"] for d in top_mc_fp_pool])), 4) if top_mc_fp_pool else 0.0,
        "mean_outer_12pct_above_med_share": round(float(np.mean([d["cam_stats"]["outer_12pct_above_med_share"] for d in top_mc_fp_pool])), 4) if top_mc_fp_pool else 0.0,
        "cases": [{"fname": d["fname"], "logit": round(d["logit"], 4), "prob": round(d["prob"], 4), **d["cam_stats"]} for d in top_mc_fp_pool],
    }
    border_attn_summary["shenzhen_top15_fn"] = {
        "n": len(top_sz_fn_pool),
        "mean_outer_12pct_lse_mass_share": round(float(np.mean([d["cam_stats"]["outer_12pct_lse_mass_share"] for d in top_sz_fn_pool])), 4) if top_sz_fn_pool else 0.0,
        "mean_border_to_inner_density_ratio": round(float(np.mean([d["cam_stats"]["border_to_inner_density_ratio"] for d in top_sz_fn_pool])), 4) if top_sz_fn_pool else 0.0,
        "mean_outer_12pct_above_med_share": round(float(np.mean([d["cam_stats"]["outer_12pct_above_med_share"] for d in top_sz_fn_pool])), 4) if top_sz_fn_pool else 0.0,
        "cases": [{"fname": d["fname"], "logit": round(d["logit"], 4), "prob": round(d["prob"], 4), **d["cam_stats"]} for d in top_sz_fn_pool],
    }

    # Pick winning deterministic preprocessing mode by Combined AUROC + ECE10 tie-break
    best_mode = max(
        MODES,
        key=lambda m: (
            sweep_results[m]["Combined_Tier1_800"]["auroc"],
            -sweep_results[m]["Combined_Tier1_800"]["ece10"],
        ),
    )

    payload: Dict[str, Any] = {
        "schema_version": "spectra-v2.5-tier1-shift-audit",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_sec": round(time.monotonic() - t_global, 2),
        "locked_v2_5_tb_threshold": locked_thr,
        "locked_v2_5_tb_platt": {"scale": round(platt_scale, 6), "bias": round(platt_bias, 6)},
        "sources_used": sources_used,
        "recommended_zero_retrain_mode": best_mode,
        "mode_sweep": sweep_results,
        "intensity_and_polarity_diagnostics": intensity_outliers,
        "border_attention_diagnostics": border_attn_summary,
        "contact_sheets": {
            "montgomery_top15_fp_gradcam": str(mc_fp_png),
            "shenzhen_top15_fn_gradcam": str(sz_fn_png),
            "lung_roi_sanity_grid_16": str(roi_grid_png),
        },
    }

    out_json = output_dir / "tier1_shift_audit_v2.5.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = _build_shift_markdown(payload)
    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_md.write_text(md, encoding="utf-8")
    return payload


def _build_shift_markdown(payload: Dict[str, Any]) -> str:
    sw = payload["mode_sweep"]
    ba = payload["border_attention_diagnostics"]
    pol = payload["intensity_and_polarity_diagnostics"]
    thr_pct = payload["locked_v2_5_tb_threshold"] * 100.0
    lines = [
        "# SPECTRA-LHI v2.5 — Zero-Retrain Tier-1 Domain-Shift & Shortcut Audit",
        "",
        f"- **Generated (UTC):** `{payload['generated_at_utc']}` (single-pass runtime `{payload['elapsed_sec']}s`)",
        f"- **Locked v2.5 `TB_ACT_INFILTRATE` Policy:** threshold `{thr_pct:.1f}%`, Platt `scale={payload['locked_v2_5_tb_platt']['scale']}`, `bias={payload['locked_v2_5_tb_platt']['bias']}` (zero refitting)",
        f"- **Highest-AUROC Zero-Retrain Mode:** `{payload['recommended_zero_retrain_mode']}`",
        "",
        "## 1. Zero-Retrain Preprocessing Sweep (`Montgomery 138` + `Shenzhen 662`)",
        "",
        "| Mode | Cohort | AUROC | AUPRC | Sens (`4.5%`) | Spec (`4.5%`) | Spec@85Se | Spec@90Se | ECE10 | Normal Logit Med (IQR) | TB+ Logit Med (IQR) | Read-Only Shift J / Sens / Spec |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mode in MODES:
        for cname in ("Montgomery", "Shenzhen", "Combined_Tier1_800"):
            m = sw[mode][cname]
            lk = m["locked_4_5pct"]
            nl = m["raw_logits"]["normal"]
            pl = m["raw_logits"]["tb_pos"]
            sh = m["readonly_intercept_shift_diagnostic"]
            lines.append(
                f"| `{mode}` | {cname} | `{m['auroc']:.4f}` | `{m['auprc']:.4f}` | "
                f"`{lk['sensitivity']:.4f}` | `{lk['specificity']:.4f}` | `{m['spec_at_85sens']:.4f}` | `{m['spec_at_90sens']:.4f}` | "
                f"`{m['ece10']:.5f}` | `{nl['median']:+.3f}` ({nl['iqr']:.3f}) | `{pl['median']:+.3f}` ({pl['iqr']:.3f}) | "
                f"`Δ={sh['optimal_logit_delta']:+.2f}`: {sh['sensitivity']:.3f}/{sh['specificity']:.3f} |"
            )

    lines.extend(
        [
            "",
            "## 2. Logit Shift vs. Discrimination & Polarity Outliers",
            "",
            f"- **Montgomery Polarity/Contrast:** `{pol['Montgomery']['suspected_inverted_count']}/138` suspected inverted (`MONOCHROME1`), `{pol['Montgomery']['extreme_contrast_outlier_count']}/138` extreme-contrast outliers; Lung-ROI kept area `[p05, p50, p95]` = `{pol['Montgomery']['roi_area_keep_frac_p05_p50_p95']}`.",
            f"- **Shenzhen Polarity/Contrast:** `{pol['Shenzhen']['suspected_inverted_count']}/662` suspected inverted (`MONOCHROME1`), `{pol['Shenzhen']['extreme_contrast_outlier_count']}/662` extreme-contrast outliers; Lung-ROI kept area `[p05, p50, p95]` = `{pol['Shenzhen']['roi_area_keep_frac_p05_p50_p95']}`.",
            "",
            "## 3. Baseline `v2.5` Border-Attention (`outer 12%` Frame vs. `inner 76%` Thorax)",
            "",
            "| Cohort / Failure Subset | Mean Outer-12% LSE Mass | Mean Border/Inner Density Ratio | Mean Outer-12% Above-Median CAM Share |",
            "| :--- | :---: | :---: | :---: |",
            f"| Montgomery All (`138`) | `{ba['Montgomery']['mean_outer_12pct_lse_mass_share']*100:.2f}%` | `{ba['Montgomery']['mean_border_to_inner_density_ratio']:.2f}x` | `{ba['Montgomery']['mean_outer_12pct_above_med_share']*100:.2f}%` |",
            f"| Shenzhen All (`662`) | `{ba['Shenzhen']['mean_outer_12pct_lse_mass_share']*100:.2f}%` | `{ba['Shenzhen']['mean_border_to_inner_density_ratio']:.2f}x` | `{ba['Shenzhen']['mean_outer_12pct_above_med_share']*100:.2f}%` |",
            f"| Montgomery Top-15 False Positives | `{ba['montgomery_top15_fp']['mean_outer_12pct_lse_mass_share']*100:.2f}%` | `{ba['montgomery_top15_fp']['mean_border_to_inner_density_ratio']:.2f}x` | `{ba['montgomery_top15_fp']['mean_outer_12pct_above_med_share']*100:.2f}%` |",
            f"| Shenzhen Top-15 False Negatives | `{ba['shenzhen_top15_fn']['mean_outer_12pct_lse_mass_share']*100:.2f}%` | `{ba['shenzhen_top15_fn']['mean_border_to_inner_density_ratio']:.2f}x` | `{ba['shenzhen_top15_fn']['mean_outer_12pct_above_med_share']*100:.2f}%` |",
            "",
            "## 4. Visual Diagnostic Contact Sheets",
            "",
            "- `artifacts_v2_5/diagnostics/montgomery_top15_fp_gradcam.png`",
            "- `artifacts_v2_5/diagnostics/shenzhen_top15_fn_gradcam.png`",
            "- `artifacts_v2_5/diagnostics/lung_roi_sanity_grid_16.png`",
            "",
        ]
    )
    return "\n".join(lines)


def _cli() -> None:
    p = argparse.ArgumentParser(description="Zero-retrain Tier-1 shift & shortcut audit for SPECTRA-LHI v2.5")
    p.add_argument("--artifact-dir", type=Path, default=V2_2_DIR / "artifacts_v2_5")
    p.add_argument("--thresholds-yaml", type=Path, default=REPO_ROOT / "config" / "thresholds_v2.5.yaml")
    p.add_argument("--output-dir", type=Path, default=V2_2_DIR / "artifacts_v2_5" / "diagnostics")
    p.add_argument("--report-md", type=Path, default=V2_2_DIR / "tier1_shift_audit_v2.5.md")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--local-cache-dir", type=Path, default=None)
    args = p.parse_args()

    res = run_shift_audit(
        artifact_dir=args.artifact_dir,
        thresholds_yaml=args.thresholds_yaml,
        output_dir=args.output_dir,
        report_md=args.report_md,
        batch_size=args.batch_size,
        local_cache_dir=args.local_cache_dir,
    )
    print(json.dumps({"recommended_zero_retrain_mode": res["recommended_zero_retrain_mode"], "elapsed_sec": res["elapsed_sec"]}, indent=2))


if __name__ == "__main__":
    _cli()
