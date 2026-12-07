"""SPECTRA-LHI v2 12/16-bit DICOM Windowing, CR Monitor Moire Restoration & Safe Augmentations."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


def load_cxr_array(path: Path | str) -> np.ndarray:
    """Load 12/16-bit DICOM via `apply_voi_lut` + `MONOCHROME1` handling, or standard image."""
    p = Path(path)
    if p.suffix.lower() == ".dcm":
        import pydicom
        from pydicom.pixel_data_handlers.util import apply_voi_lut

        ds = pydicom.dcmread(str(p))
        arr = ds.pixel_array.astype(np.float32)

        slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
        intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
        arr = arr * slope + intercept

        try:
            arr = apply_voi_lut(arr, ds).astype(np.float32)
        except Exception:
            pass

        photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).upper()
        if photometric == "MONOCHROME1":
            arr = float(np.max(arr)) - arr
        return arr

    # Preserve native 16-bit PNG if available
    raw = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"Unable to read image at {p}")
    if raw.ndim == 3:
        raw = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    return raw.astype(np.float32)


def trim_dark_borders_safe(
    img: np.ndarray,
    dark_thresh: float = 0.03,
    max_trim_frac: float = 0.12,
    safety_margin_px: int = 2,
) -> np.ndarray:
    """Deterministically trim contiguous dark outer scanner/letterbox margins without cropping lung fields."""
    if img is None or img.size == 0:
        raise ValueError("Empty image passed to trim_dark_borders_safe")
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


def letterbox_1to1(img: np.ndarray, target_size: int = 384, pad_value: float = 0.0) -> np.ndarray:
    """Aspect-preserving resize + symmetric zero padding so CTR geometry is never warped."""
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("Empty image passed to letterbox_1to1")

    scale = float(target_size) / float(max(h, w))
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (new_w, new_h), interpolation=interp)

    top = (target_size - new_h) // 2
    bottom = target_size - new_h - top
    left = (target_size - new_w) // 2
    right = target_size - new_w - left

    return cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        borderType=cv2.BORDER_CONSTANT,
        value=pad_value,
    )


def _percentile_norm(arr: np.ndarray, low_pct: float, high_pct: float) -> np.ndarray:
    lo, hi = np.percentile(arr, [low_pct, high_pct])
    denom = max(float(hi - lo), 1e-6)
    return np.clip((arr.astype(np.float32) - float(lo)) / denom, 0.0, 1.0)


def restore_cr_monitor_capture(img_bgr_or_gray: np.ndarray, target_size: int = 384) -> np.ndarray:
    """Restore smartphone photos of CR/PACS monitors via CIE L* leveling & 2D FFT notch moire filtering."""
    if img_bgr_or_gray.ndim == 3:
        lab = cv2.cvtColor(img_bgr_or_gray, cv2.COLOR_BGR2LAB)
        l_chan = lab[:, :, 0].astype(np.float32)
    else:
        l_chan = img_bgr_or_gray.astype(np.float32)

    scale_div = 255.0 if float(np.max(l_chan)) > 1.5 else 1.0
    l_01 = np.clip(l_chan / scale_div, 0.0, 1.0)

    # 1. Remove uneven screen backlight vignette without distorting true local contrast
    bg_blur = cv2.GaussianBlur(l_01, (0, 0), sigmaX=max(15.0, min(l_01.shape) * 0.12))
    leveled_float = np.clip(l_01 - 0.35 * (bg_blur - float(np.mean(bg_blur))), 0.0, 1.0)

    # 2. 2D FFT adaptive high-frequency notch filter against periodic LCD subpixel grid moire
    f = np.fft.fft2(leveled_float)
    fshift = np.fft.fftshift(f)
    mag = np.log1p(np.abs(fshift))
    rows, cols = leveled_float.shape
    cy, cx = rows // 2, cols // 2
    yy, xx = np.ogrid[:rows, :cols]
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

    # Suppress narrow spectral spikes in mid-to-high radial band (moire carrier waves)
    band_mask = (radius > max(8.0, 0.06 * min(rows, cols))) & (radius < 0.45 * min(rows, cols))
    if np.any(band_mask):
        band_vals = mag[band_mask]
        med = float(np.median(band_vals))
        mad = float(np.median(np.abs(band_vals - med))) + 1e-6
        spike_mask = band_mask & (mag > med + 6.0 * mad)
        if np.any(spike_mask):
            spike_dilated = cv2.dilate(spike_mask.astype(np.float32), np.ones((3, 3), np.float32))
            spike_blur = cv2.GaussianBlur(spike_dilated, (5, 5), 1.0)
            peak_val = float(np.max(spike_blur))
            if peak_val > 1e-6:
                spike_blur = spike_blur / peak_val
            notch = np.clip(1.0 - 0.96 * spike_blur, 0.04, 1.0).astype(np.float32)
            fshift = fshift * notch

    restored = np.clip(np.real(np.fft.ifft2(np.fft.ifftshift(fshift))), 0.0, 1.0)
    return letterbox_1to1(restored.astype(np.float32), target_size=target_size, pad_value=0.0)


def build_3ch_radiological_tensor(
    raw_arr: np.ndarray,
    target_size: int = 384,
    is_monitor_photo: bool = False,
    trim_dark_borders: bool = False,
) -> np.ndarray:
    """Build 3-channel physical input (Lung/CLAHE1.5, Mediastinal/CLAHE3.0, Full P0.1-P99.9)."""
    if is_monitor_photo:
        gray01 = restore_cr_monitor_capture(raw_arr, target_size=target_size)
        raw_work = gray01
    else:
        raw_2d = cv2.cvtColor(raw_arr, cv2.COLOR_BGR2GRAY) if raw_arr.ndim == 3 else raw_arr
        if trim_dark_borders:
            raw_2d = trim_dark_borders_safe(raw_2d)
        raw_norm = _percentile_norm(raw_2d.astype(np.float32), 0.1, 99.9)
        raw_work = letterbox_1to1(raw_norm, target_size=target_size, pad_value=0.0)

    u8 = np.clip(raw_work * 255.0, 0, 255).astype(np.uint8)

    # Channel 0: Lung Window (CLAHE 1.5 focusing pulmonary parenchyma)
    lung_clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(u8).astype(np.float32) / 255.0

    # Channel 1: Mediastinal / Retrocardiac Window (stronger contrast + gamma emphasis on dense tissue)
    med_gamma = np.power(np.clip(raw_work, 0.0, 1.0), 1.35)
    med_u8 = np.clip(med_gamma * 255.0, 0, 255).astype(np.uint8)
    med_clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(med_u8).astype(np.float32) / 255.0

    # Channel 2: Full dynamic range preserving physical relative opacity (P0.1 - P99.9)
    full_ch = np.clip(raw_work, 0.0, 1.0).astype(np.float32)

    chw = np.stack([lung_clahe, med_clahe, full_ch], axis=0).astype(np.float32)
    return chw


class SafeCXRAugmentor:
    """Clinically safe CXR augmentor.

    STRICT SAFETY INVARIANT: Horizontal flip (`flip_lr`) is PERMANENTLY DISABLED to preserve
    right/left anatomical laterality (dextrocardia, right vs left effusion, R/L marker).
    """

    allow_horizontal_flip: bool = False

    def __init__(
        self,
        max_rotate_deg: float = 7.0,
        max_shift_frac: float = 0.05,
        max_scale_delta: float = 0.06,
        ecg_lead_prob: float = 0.25,
        moire_prob: float = 0.20,
        seed: int = 42,
    ) -> None:
        self.max_rotate_deg = max_rotate_deg
        self.max_shift_frac = max_shift_frac
        self.max_scale_delta = max_scale_delta
        self.ecg_lead_prob = ecg_lead_prob
        self.moire_prob = moire_prob
        self.rng = np.random.default_rng(seed)

    def _sample_ecg_specs(self, h: int, w: int) -> list[tuple[int, int, int, float, np.ndarray]]:
        """Sample shared geometric ECG electrode & lead coordinates once per image."""
        specs = []
        for _ in range(int(self.rng.integers(2, 4))):
            x0 = int(self.rng.integers(int(0.2 * w), int(0.8 * w)))
            y0 = int(self.rng.integers(int(0.2 * h), int(0.75 * h)))
            r = int(self.rng.integers(4, 9))
            intensity = float(self.rng.uniform(0.80, 0.96))
            pts = np.array(
                [
                    [x0, y0],
                    [int(x0 + self.rng.integers(-35, 35)), min(h - 1, y0 + int(self.rng.integers(30, 80)))],
                    [int(self.rng.integers(0, w)), h - 1],
                ],
                dtype=np.int32,
            )
            specs.append((x0, y0, r, intensity, pts))
        return specs

    def _inject_synthetic_ecg_leads(self, img: np.ndarray, specs: list[tuple[int, int, int, float, np.ndarray]]) -> np.ndarray:
        """Render shared radiopaque ECG wire/electrode artifacts across channels."""
        out = img.copy()
        for x0, y0, r, intensity, pts in specs:
            cv2.circle(out, (x0, y0), r, color=intensity, thickness=-1)
            cv2.polylines(out, [pts], isClosed=False, color=min(0.95, intensity), thickness=2)
        return out

    def _sample_moire_grid(self, h: int, w: int) -> np.ndarray:
        """Sample periodic LCD monitor grid banding once per image."""
        freq = float(self.rng.uniform(0.18, 0.42))
        amp = float(self.rng.uniform(0.02, 0.055))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        return amp * np.sin(2.0 * np.pi * freq * xx) * np.cos(2.0 * np.pi * (freq * 0.85) * yy)

    def __call__(
        self,
        chw_tensor: np.ndarray,
        masks: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Augment `(3, H, W)` image tensor and optional `(K, H_m, W_m)` spatial masks identically."""
        if chw_tensor.ndim != 3:
            raise ValueError(f"Expected CHW tensor (3, H, W), got {chw_tensor.shape}")

        _, h, w = chw_tensor.shape
        angle = float(self.rng.uniform(-self.max_rotate_deg, self.max_rotate_deg))
        scale = float(self.rng.uniform(1.0 - self.max_scale_delta, 1.0 + self.max_scale_delta))
        tx = float(self.rng.uniform(-self.max_shift_frac, self.max_shift_frac) * w)
        ty = float(self.rng.uniform(-self.max_shift_frac, self.max_shift_frac) * h)

        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
        mat[0, 2] += tx
        mat[1, 2] += ty

        hwc = np.transpose(chw_tensor, (1, 2, 0))
        warped_hwc = cv2.warpAffine(hwc, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

        # Gamma + slight contrast jitter across channels consistently
        gamma = float(self.rng.uniform(0.88, 1.14))
        warped_hwc = np.power(np.clip(warped_hwc, 0.0, 1.0), gamma)

        # Apply identically positioned ECG hardware / LCD moire across all 3 physical windows
        ecg_specs = self._sample_ecg_specs(h, w) if float(self.rng.random()) < self.ecg_lead_prob else None
        moire_grid = self._sample_moire_grid(h, w) if float(self.rng.random()) < self.moire_prob else None
        for c in range(warped_hwc.shape[2]):
            if ecg_specs is not None:
                warped_hwc[:, :, c] = self._inject_synthetic_ecg_leads(warped_hwc[:, :, c], ecg_specs)
            if moire_grid is not None:
                warped_hwc[:, :, c] = np.clip(warped_hwc[:, :, c] + moire_grid, 0.0, 1.0)

        aug_chw = np.transpose(np.clip(warped_hwc, 0.0, 1.0), (2, 0, 1)).astype(np.float32)

        aug_masks: Optional[np.ndarray] = None
        if masks is not None:
            k, mh, mw = masks.shape
            m_mat = cv2.getRotationMatrix2D((mw * 0.5, mh * 0.5), angle, scale)
            m_mat[0, 2] += tx * (mw / float(w))
            m_mat[1, 2] += ty * (mh / float(h))
            warped_m = []
            for idx in range(k):
                wm = cv2.warpAffine(
                    masks[idx].astype(np.float32),
                    m_mat,
                    (mw, mh),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0.0,
                )
                warped_m.append(wm)
            aug_masks = np.stack(warped_m, axis=0).astype(np.float32)

        return aug_chw, aug_masks
