"""Audit-informed CXR preprocessing and radiology-safe training augmentations for SPECTRA-LHI v2.6 (RAD-DINO).

Phase 1 (zero-retrain v2.5 Tier-1 audit) findings locked into defaults:
- `1st-99th` percentile clipping (`apply_pct_clip_1_99=True`) boosted Combined AUROC `0.8322 -> 0.8445`
  and Shenzhen AUROC `0.8415 -> 0.8559` without retraining.
- Safe thoracic Lung-ROI strip (`apply_lung_roi_crop=True`, `margin_frac=0.03`, `min_keep_frac=0.65`)
  stripped outer empty/collimator margins with zero apex or costophrenic angle clipping across 16 samples.
- Inverted polarity (`MONOCHROME1`) scans detected: `0/138` Montgomery and `0/662` Shenzhen, so
  `auto_fix_inverted_polarity` stays `False` by default (helper retained for opt-in use).
- Aspect-preserving symmetric zero-pad + bicubic resize to `518x518`, 3-channel replication, and
  official `microsoft/rad-dino` normalization (`mean=0.5307`, `std=0.2583`).
- Train augmentations: STRICTLY NO horizontal flip (`allow_horizontal_flip=False`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Optional, Tuple

import cv2
import numpy as np
import torch

V26_DIR = Path(__file__).resolve().parent
REPO_ROOT = V26_DIR.parents[1]
V2_2_DIR = REPO_ROOT / "deep-learning" / "spectra-lhi-v2_2"
APP_MOVIL_DIR = REPO_ROOT / "app-movil"
BACKEND_CNN_DIR = APP_MOVIL_DIR / "backend-cnn"
DL_ROOT = REPO_ROOT / "deep-learning"

for _p in (str(V26_DIR), str(DL_ROOT), str(V2_2_DIR), str(BACKEND_CNN_DIR), str(APP_MOVIL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _bootstrap_v2_6 as _v26_boot  # noqa: F401, E402
from spectra_lhi_v2.dicom_windowing_and_cr_restore import trim_dark_borders_safe  # noqa: E402
from . import V26_IMAGE_SIZE, V26_NORM_MEAN, V26_NORM_STD  # noqa: E402

RADDINO_MEAN_TENSOR = torch.tensor(V26_NORM_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
RADDINO_STD_TENSOR = torch.tensor(V26_NORM_STD, dtype=torch.float32).view(1, 3, 1, 1)


@dataclass(frozen=True)
class V26PreprocessConfig:
    """Deterministic preprocessing contract derived from Phase 1 Tier-1 shift audit."""

    target_size: int = V26_IMAGE_SIZE
    apply_lung_roi_crop: bool = True
    roi_margin_frac: float = 0.03
    roi_min_keep_frac: float = 0.65
    apply_pct_clip_1_99: bool = True
    auto_fix_inverted_polarity: bool = False  # Phase 1 confirmed 0/800 inverted scans in Tier-1
    norm_mean: Tuple[float, float, float] = V26_NORM_MEAN
    norm_std: Tuple[float, float, float] = V26_NORM_STD


def detect_and_fix_inverted_polarity(gray_u8: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Detect bright-corner/white-background inverted CXR polarity (`MONOCHROME1`) and invert if needed."""
    arr = gray_u8.astype(np.float32) / 255.0
    h, w = arr.shape[:2]
    bh = max(2, int(round(0.08 * h)))
    bw = max(2, int(round(0.08 * w)))
    border_vals = np.concatenate([arr[:bh, :].ravel(), arr[-bh:, :].ravel(), arr[:, :bw].ravel(), arr[:, -bw:].ravel()])
    corner_vals = np.concatenate([
        arr[:bh, :bw].ravel(),
        arr[:bh, -bw:].ravel(),
        arr[-bh:, :bw].ravel(),
        arr[-bh:, -bw:].ravel(),
    ])
    center_mean = float(np.mean(arr[int(0.25 * h) : int(0.75 * h), int(0.25 * w) : int(0.75 * w)]))
    p95 = float(np.percentile(arr, 95.0))
    if float(np.mean(corner_vals)) > 0.65 and float(np.mean(border_vals)) > (center_mean + 0.12) and p95 > 0.85:
        return (255 - gray_u8).astype(np.uint8), True
    return gray_u8, False


def percentile_clip_1_99_u8(gray: np.ndarray) -> np.ndarray:
    """Clip intensities to [1st, 99th] percentiles per scan and linearly rescale to uint8 [0, 255]."""
    arr = gray.astype(np.float32)
    p1, p99 = np.percentile(arr, [1.0, 99.0])
    denom = float(p99 - p1)
    if denom <= 1e-6:
        return np.clip(arr, 0, 255).astype(np.uint8)
    scaled = np.clip((arr - float(p1)) / denom, 0.0, 1.0)
    return np.clip(scaled * 255.0, 0, 255).astype(np.uint8)


def lung_roi_crop_safe_v26(
    gray: np.ndarray,
    margin_frac: float = 0.03,
    min_keep_frac: float = 0.65,
) -> np.ndarray:
    """Safely strip outer scanner/collimator dark or saturated-uniform borders with a 3% buffer."""
    if gray is None or gray.size == 0:
        raise ValueError("Empty image passed to lung_roi_crop_safe_v26")
    work = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY) if gray.ndim == 3 else gray
    h, w = work.shape[:2]
    if h < 32 or w < 32:
        return work.copy()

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

    mu = cv2.blur(norm, (5, 5))
    mu2 = cv2.blur(norm * norm, (5, 5))
    local_std = np.sqrt(np.maximum(mu2 - mu * mu, 0.0))

    fg = (norm > 0.05) & (~((norm >= 0.96) & (local_std < 0.015)))
    fg = fg | (local_std >= 0.025)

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


def letterbox_bicubic_v26(img: np.ndarray, target_size: int = V26_IMAGE_SIZE, pad_value: int = 0) -> np.ndarray:
    """Aspect-ratio-preserving bicubic resize + symmetric zero padding to `518x518`."""
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("Empty image passed to letterbox_bicubic_v26")
    scale = float(target_size) / float(max(h, w))
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    if img.ndim == 2 and resized.ndim == 2:
        resized_u8 = np.clip(resized, 0, 255).astype(np.uint8) if resized.dtype != np.uint8 else resized
    else:
        resized_u8 = resized

    top = (target_size - new_h) // 2
    bottom = target_size - new_h - top
    left = (target_size - new_w) // 2
    right = target_size - new_w - left
    return cv2.copyMakeBorder(
        resized_u8,
        top,
        bottom,
        left,
        right,
        borderType=cv2.BORDER_CONSTANT,
        value=int(pad_value),
    )


def prepare_raddino_uint8_518(
    raw_gray: np.ndarray,
    cfg: Optional[V26PreprocessConfig] = None,
) -> np.ndarray:
    """Prepare a deterministic single-channel uint8 `518x518` CXR before train aug or normalization."""
    eff = cfg or V26PreprocessConfig()
    work = cv2.cvtColor(raw_gray, cv2.COLOR_BGR2GRAY) if raw_gray.ndim == 3 else raw_gray
    if work.dtype != np.uint8:
        lo, hi = np.percentile(work.astype(np.float32), [0.1, 99.9])
        denom = max(float(hi - lo), 1e-6)
        work = np.clip((work.astype(np.float32) - float(lo)) / denom * 255.0, 0, 255).astype(np.uint8)

    if eff.auto_fix_inverted_polarity:
        work, _ = detect_and_fix_inverted_polarity(work)
    if eff.apply_lung_roi_crop:
        work = lung_roi_crop_safe_v26(work, margin_frac=eff.roi_margin_frac, min_keep_frac=eff.roi_min_keep_frac)
    else:
        work = trim_dark_borders_safe(work)
    if eff.apply_pct_clip_1_99:
        work = percentile_clip_1_99_u8(work)
    return letterbox_bicubic_v26(work, target_size=eff.target_size, pad_value=0)


def gray_u8_to_raddino_tensor(
    gray_u8_518: np.ndarray,
    cfg: Optional[V26PreprocessConfig] = None,
) -> torch.Tensor:
    """Convert `518x518` uint8 CXR -> 3-channel replicated float32 tensor normalized with RAD-DINO stats."""
    eff = cfg or V26PreprocessConfig()
    if gray_u8_518.ndim == 3:
        gray_u8_518 = cv2.cvtColor(gray_u8_518, cv2.COLOR_BGR2GRAY)
    arr01 = np.clip(gray_u8_518.astype(np.float32) / 255.0, 0.0, 1.0)
    mean_v = float(eff.norm_mean[0])
    std_v = float(eff.norm_std[0])
    norm = (arr01 - mean_v) / std_v
    chw = np.repeat(norm[None, :, :], 3, axis=0).astype(np.float32)
    return torch.from_numpy(chw)


def preprocess_gray_to_raddino_tensor(
    raw_gray: np.ndarray,
    cfg: Optional[V26PreprocessConfig] = None,
) -> torch.Tensor:
    """Full deterministic eval inference preprocessing (`raw -> 518x518 normalized [3, 518, 518]`)."""
    u8_518 = prepare_raddino_uint8_518(raw_gray, cfg=cfg)
    return gray_u8_to_raddino_tensor(u8_518, cfg=cfg)


class RadDinoTrainAugmentorV26:
    """Domain-randomization augmentor for RAD-DINO `v2.6` training.

    STRICT SAFETY INVARIANT: `allow_horizontal_flip` is permanently `False` to preserve
    cardiac situs and left/right pleural effusion laterality.
    """

    allow_horizontal_flip: bool = False

    def __init__(
        self,
        max_rotate_deg: float = 7.0,
        max_shift_frac: float = 0.05,
        scale_range: Tuple[float, float] = (0.92, 1.08),
        gamma_range: Tuple[float, float] = (0.7, 1.4),
        brightness_range: Tuple[float, float] = (-0.08, 0.08),
        contrast_range: Tuple[float, float] = (0.85, 1.15),
        blur_or_sharpen_prob: float = 0.30,
        downscale_sim_prob: float = 0.35,
        downscale_min_px: int = 256,
        corner_cutout_prob: float = 0.50,
        corner_cutout_frac_range: Tuple[float, float] = (0.10, 0.14),
        corner_cutout_max_corners: int = 2,
        seed: int = 42,
    ) -> None:
        self.max_rotate_deg = float(max_rotate_deg)
        self.max_shift_frac = float(max_shift_frac)
        self.scale_range = (float(scale_range[0]), float(scale_range[1]))
        self.gamma_range = (float(gamma_range[0]), float(gamma_range[1]))
        self.brightness_range = (float(brightness_range[0]), float(brightness_range[1]))
        self.contrast_range = (float(contrast_range[0]), float(contrast_range[1]))
        self.blur_or_sharpen_prob = float(blur_or_sharpen_prob)
        self.downscale_sim_prob = float(downscale_sim_prob)
        self.downscale_min_px = int(downscale_min_px)
        self.corner_cutout_prob = float(corner_cutout_prob)
        self.corner_cutout_frac_range = (float(corner_cutout_frac_range[0]), float(corner_cutout_frac_range[1]))
        self.corner_cutout_max_corners = max(1, min(4, int(corner_cutout_max_corners)))
        self.rng = np.random.default_rng(seed)

    def __call__(self, gray_u8_518: np.ndarray) -> np.ndarray:
        """Apply radiology-safe geometric + radiometric + resolution augmentations (never hflip)."""
        work = gray_u8_518.copy()
        h, w = work.shape[:2]

        # 1. Mild affine (+/- 7 deg rotation, +/- 5% shift, 0.92-1.08 scale), zero hflip
        if self.rng.random() < 0.80:
            angle = float(self.rng.uniform(-self.max_rotate_deg, self.max_rotate_deg))
            scale = float(self.rng.uniform(self.scale_range[0], self.scale_range[1]))
            tx = float(self.rng.uniform(-self.max_shift_frac, self.max_shift_frac)) * w
            ty = float(self.rng.uniform(-self.max_shift_frac, self.max_shift_frac)) * h
            mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
            mat[0, 2] += tx
            mat[1, 2] += ty
            work = cv2.warpAffine(
                work,
                mat,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )

        # 2. Downscale-upscale simulation (256..518 -> 518) breaking native resolution shortcuts
        if self.rng.random() < self.downscale_sim_prob:
            lo_px = max(64, min(self.downscale_min_px, w - 1))
            sim_px = int(self.rng.integers(lo_px, max(lo_px + 1, w)))
            if sim_px < w:
                down = cv2.resize(work, (sim_px, sim_px), interpolation=cv2.INTER_AREA)
                work = cv2.resize(down, (w, h), interpolation=cv2.INTER_CUBIC)

        # 3. Gaussian blur or subtle unsharp-mask sharpening
        if self.rng.random() < self.blur_or_sharpen_prob:
            if self.rng.random() < 0.5:
                k = 3 if self.rng.random() < 0.7 else 5
                work = cv2.GaussianBlur(work, (k, k), 0.0)
            else:
                blur = cv2.GaussianBlur(work.astype(np.float32), (5, 5), 1.0)
                sharp = 1.35 * work.astype(np.float32) - 0.35 * blur
                work = np.clip(sharp, 0, 255).astype(np.uint8)

        # 4. Random gamma (0.7-1.4) + brightness/contrast jitter
        f01 = np.clip(work.astype(np.float32) / 255.0, 0.0, 1.0)
        if self.rng.random() < 0.75:
            gamma = float(self.rng.uniform(self.gamma_range[0], self.gamma_range[1]))
            f01 = np.power(f01, gamma)
        if self.rng.random() < 0.75:
            c_mult = float(self.rng.uniform(self.contrast_range[0], self.contrast_range[1]))
            b_add = float(self.rng.uniform(self.brightness_range[0], self.brightness_range[1]))
            f01 = np.clip((f01 - 0.5) * c_mult + 0.5 + b_add, 0.0, 1.0)

        out_u8 = np.clip(f01 * 255.0, 0, 255).astype(np.uint8)

        # 5. Train-only Random Corner Cutout (1-2 corners, 10%-14% W/H) disrupting PA ERECT / L-R stamps
        if self.rng.random() < self.corner_cutout_prob:
            n_corners = int(self.rng.integers(1, self.corner_cutout_max_corners + 1))
            chosen_corners = self.rng.choice(4, size=n_corners, replace=False)
            fill_val = 0 if self.rng.random() < 0.5 else int(round(float(np.median(out_u8))))
            lo_f, hi_f = self.corner_cutout_frac_range
            for corner_id in chosen_corners:
                ch = max(4, int(round(float(self.rng.uniform(lo_f, hi_f)) * h)))
                cw = max(4, int(round(float(self.rng.uniform(lo_f, hi_f)) * w)))
                if int(corner_id) == 0:  # top-left
                    out_u8[:ch, :cw] = fill_val
                elif int(corner_id) == 1:  # top-right
                    out_u8[:ch, w - cw :] = fill_val
                elif int(corner_id) == 2:  # bottom-left
                    out_u8[h - ch :, :cw] = fill_val
                else:  # bottom-right
                    out_u8[h - ch :, w - cw :] = fill_val

        return out_u8
