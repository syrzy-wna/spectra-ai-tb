"""SPECTRA-LHI v2.2 Radiology-Safe Augmentation: Lateral-Flip L/R Effusion Swap, +/-7deg Rotation, CLAHE, Crop<=15% Guard."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from spectra_lhi_v2.ontology_v2 import PATHOLOGY_LABELS, SEG_ANATOMICAL_MASKS


class RadiologyAugmentorV22:
    """CXR augmentor tailored for v2.2 generalization without erasing miliary or small SPN lesions.

    Key invariants:
    1. Horizontal flip (`hflip_prob=0.5`) atomically swaps `PLEURA_EFFUSION_RIGHT` <-> `PLEURA_EFFUSION_LEFT`
       in both `pathology_targets` and spatial `box_masks`, plus lung/costophrenic channels in `seg_masks`.
    2. Aggressive random crops `> 15%` (`max_crop_frac > 0.15`) are strictly forbidden.
    3. Rotation `±7°`, brightness/contrast jitter, and random CLAHE contrast normalization.
    """

    MAX_ALLOWED_CROP_FRAC = 0.15

    def __init__(
        self,
        hflip_prob: float = 0.5,
        max_rotate_deg: float = 7.0,
        max_crop_frac: float = 0.10,
        clahe_prob: float = 0.45,
        brightness_delta: float = 0.15,
        contrast_range: Tuple[float, float] = (0.80, 1.22),
        gamma_range: Tuple[float, float] = (0.75, 1.35),
        gamma_prob: float = 0.60,
        noise_std_range: Tuple[float, float] = (0.005, 0.025),
        noise_prob: float = 0.40,
        compression_prob: float = 0.0,
        cutout_prob: float = 0.0,
        cutout_max_patches: int = 4,
        seed: int = 42,
    ) -> None:
        if float(max_crop_frac) > self.MAX_ALLOWED_CROP_FRAC:
            raise ValueError(
                f"Aggressive crop max_crop_frac={max_crop_frac} > 0.15 is forbidden in v2.2 "
                f"(risks cropping out peripheral pneumothorax, miliary apices, or small SPNs)."
            )
        self.hflip_prob = float(hflip_prob)
        self.max_rotate_deg = float(max_rotate_deg)
        self.max_crop_frac = float(max_crop_frac)
        self.clahe_prob = float(clahe_prob)
        self.brightness_delta = float(brightness_delta)
        self.contrast_range = (float(contrast_range[0]), float(contrast_range[1]))
        self.gamma_range = (float(gamma_range[0]), float(gamma_range[1]))
        self.gamma_prob = float(gamma_prob)
        self.noise_std_range = (float(noise_std_range[0]), float(noise_std_range[1]))
        self.noise_prob = float(noise_prob)
        self.compression_prob = float(compression_prob)
        self.cutout_prob = float(cutout_prob)
        self.cutout_max_patches = max(1, int(cutout_max_patches))
        self.rng = np.random.default_rng(seed)

        self.idx_eff_r = PATHOLOGY_LABELS.index("PLEURA_EFFUSION_RIGHT")
        self.idx_eff_l = PATHOLOGY_LABELS.index("PLEURA_EFFUSION_LEFT")
        self.seg_swap_pairs = (
            (SEG_ANATOMICAL_MASKS.index("right_lung"), SEG_ANATOMICAL_MASKS.index("left_lung")),
            (SEG_ANATOMICAL_MASKS.index("right_costophrenic"), SEG_ANATOMICAL_MASKS.index("left_costophrenic")),
        )

    @classmethod
    def for_v2_5(cls, seed: int = 42) -> "RadiologyAugmentorV22":
        """v2.5 domain-invariant profile: cardiac-situs safe (no hflip), JPEG/downscale sim, margin Cutout."""
        return cls(
            hflip_prob=0.0,
            max_rotate_deg=7.0,
            max_crop_frac=0.10,
            clahe_prob=0.50,
            brightness_delta=0.16,
            contrast_range=(0.78, 1.25),
            gamma_range=(0.75, 1.35),
            gamma_prob=0.70,
            noise_std_range=(0.005, 0.025),
            noise_prob=0.40,
            compression_prob=0.50,
            cutout_prob=0.60,
            cutout_max_patches=4,
            seed=seed,
        )

    def __call__(
        self,
        chw_tensor: np.ndarray,
        pathology_targets: np.ndarray,
        seg_masks: Optional[np.ndarray] = None,
        box_masks: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], bool]:
        """Augment `(3, H, W)` image + targets + optional masks. Swaps R/L effusion labels on horizontal flip."""
        if chw_tensor.ndim != 3:
            raise ValueError(f"Expected (3, H, W) tensor, got {chw_tensor.shape}")

        out_chw = chw_tensor.copy()
        out_y = np.asarray(pathology_targets, dtype=np.int64).copy()
        out_seg = seg_masks.copy() if seg_masks is not None else None
        out_box = box_masks.copy() if box_masks is not None else None
        _, h, w = out_chw.shape

        # 1. Optional horizontal flip with atomic L/R label & mask swap
        flipped = bool(float(self.rng.random()) < self.hflip_prob)
        if flipped:
            out_chw = out_chw[:, :, ::-1].copy()
            r_val = int(out_y[self.idx_eff_r])
            l_val = int(out_y[self.idx_eff_l])
            out_y[self.idx_eff_r] = l_val
            out_y[self.idx_eff_l] = r_val

            if out_seg is not None:
                out_seg = out_seg[:, :, ::-1].copy()
                for c_r, c_l in self.seg_swap_pairs:
                    tmp = out_seg[c_r].copy()
                    out_seg[c_r] = out_seg[c_l]
                    out_seg[c_l] = tmp
            if out_box is not None:
                out_box = out_box[:, :, ::-1].copy()
                tmp_b = out_box[self.idx_eff_r].copy()
                out_box[self.idx_eff_r] = out_box[self.idx_eff_l]
                out_box[self.idx_eff_l] = tmp_b

        # 2. Gentle crop <= 15% (never cuts > 15% of field) + resize back to (H, W)
        hwc = np.transpose(out_chw, (1, 2, 0))
        if self.max_crop_frac > 0.0:
            frac = float(self.rng.uniform(0.0, self.max_crop_frac))
            if frac > 0.01:
                dx = int(round(frac * 0.5 * w))
                dy = int(round(frac * 0.5 * h))
                x0 = int(self.rng.integers(0, max(1, dx + 1)))
                y0 = int(self.rng.integers(0, max(1, dy + 1)))
                x1 = max(x0 + 16, w - (dx - x0))
                y1 = max(y0 + 16, h - (dy - y0))
                crop = hwc[y0:y1, x0:x1]
                hwc = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)
                if out_seg is not None:
                    sh, sw = out_seg.shape[1], out_seg.shape[2]
                    sy0, sy1 = int(round(y0 * sh / h)), int(round(y1 * sh / h))
                    sx0, sx1 = int(round(x0 * sw / w)), int(round(x1 * sw / w))
                    sy1 = max(sy0 + 4, min(sh, sy1))
                    sx1 = max(sx0 + 4, min(sw, sx1))
                    out_seg = np.stack(
                        [cv2.resize(out_seg[k, sy0:sy1, sx0:sx1], (sw, sh), interpolation=cv2.INTER_NEAREST) for k in range(out_seg.shape[0])],
                        axis=0,
                    )

        # 3. Rotation ±7 deg
        angle = float(self.rng.uniform(-self.max_rotate_deg, self.max_rotate_deg))
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
        hwc = cv2.warpAffine(hwc, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        if out_seg is not None:
            sh, sw = out_seg.shape[1], out_seg.shape[2]
            m_seg = cv2.getRotationMatrix2D((sw * 0.5, sh * 0.5), angle, 1.0)
            out_seg = np.stack(
                [cv2.resize(cv2.warpAffine(out_seg[k], m_seg, (sw, sh), flags=cv2.INTER_NEAREST), (sw, sh)) for k in range(out_seg.shape[0])],
                axis=0,
            )

        # 4. Random CLAHE + Gamma + Brightness/Contrast + Sensor Noise (scanner-domain randomization)
        if float(self.rng.random()) < self.clahe_prob:
            clahe = cv2.createCLAHE(clipLimit=float(self.rng.uniform(1.2, 2.5)), tileGridSize=(8, 8))
            g_u8 = np.clip(hwc[:, :, 0] * 255.0, 0, 255).astype(np.uint8)
            eq_f = clahe.apply(g_u8).astype(np.float32) / 255.0
            for ch in range(hwc.shape[2]):
                hwc[:, :, ch] = np.clip(0.55 * hwc[:, :, ch] + 0.45 * eq_f, 0.0, 1.0)

        if float(self.rng.random()) < self.gamma_prob:
            gamma = float(self.rng.uniform(self.gamma_range[0], self.gamma_range[1]))
            hwc = np.power(np.clip(hwc, 1e-6, 1.0), gamma).astype(np.float32)

        alpha = float(self.rng.uniform(self.contrast_range[0], self.contrast_range[1]))
        beta = float(self.rng.uniform(-self.brightness_delta, self.brightness_delta))
        hwc = np.clip(hwc * alpha + beta, 0.0, 1.0)

        if float(self.rng.random()) < self.noise_prob:
            noise_std = float(self.rng.uniform(self.noise_std_range[0], self.noise_std_range[1]))
            hwc = np.clip(hwc + self.rng.normal(0.0, noise_std, size=hwc.shape).astype(np.float32), 0.0, 1.0)

        # 5. Resolution / JPEG compression neutralization (destroys scanner compression fingerprints)
        if float(self.rng.random()) < self.compression_prob:
            scale_f = float(self.rng.uniform(0.55, 0.90))
            dw = max(16, int(round(w * scale_f)))
            dh = max(16, int(round(h * scale_f)))
            down = cv2.resize(hwc, (dw, dh), interpolation=cv2.INTER_AREA)
            jpg_q = int(self.rng.integers(45, 91))
            u8_enc = np.clip(down * 255.0, 0, 255).astype(np.uint8)
            ok, buf = cv2.imencode(".jpg", u8_enc[:, :, 0], [int(cv2.IMWRITE_JPEG_QUALITY), jpg_q])
            if ok:
                dec = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
                if dec is not None:
                    dec_up = cv2.resize(dec.astype(np.float32) / 255.0, (w, h), interpolation=cv2.INTER_LINEAR)
                    # Blend edge-preserving compression residual equally across channels to keep channel parity
                    diff = dec_up - cv2.resize(down[:, :, 0], (w, h), interpolation=cv2.INTER_LINEAR)
                    hwc = np.clip(cv2.resize(down, (w, h), interpolation=cv2.INTER_LINEAR) + diff[:, :, None], 0.0, 1.0)
                else:
                    hwc = cv2.resize(down, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                hwc = cv2.resize(down, (w, h), interpolation=cv2.INTER_LINEAR)

        # 6. CoarseDropout / Cutout biased 70% toward outer 18% margins/corners to mask hospital L/R/text tags
        if float(self.rng.random()) < self.cutout_prob:
            n_patches = int(self.rng.integers(1, self.cutout_max_patches + 1))
            for _ in range(n_patches):
                ph = max(2, int(round(float(self.rng.uniform(0.04, 0.12)) * h)))
                pw = max(2, int(round(float(self.rng.uniform(0.04, 0.12)) * w)))
                if float(self.rng.random()) < 0.70:
                    edge = int(self.rng.integers(0, 4))
                    band_h = max(1, int(round(0.18 * h)) - ph)
                    band_w = max(1, int(round(0.18 * w)) - pw)
                    if edge == 0:  # top margin
                        py = int(self.rng.integers(0, band_h + 1))
                        px = int(self.rng.integers(0, max(1, w - pw + 1)))
                    elif edge == 1:  # bottom margin
                        py = int(self.rng.integers(max(0, h - ph - band_h), max(1, h - ph + 1)))
                        px = int(self.rng.integers(0, max(1, w - pw + 1)))
                    elif edge == 2:  # left margin
                        py = int(self.rng.integers(0, max(1, h - ph + 1)))
                        px = int(self.rng.integers(0, band_w + 1))
                    else:  # right margin
                        py = int(self.rng.integers(0, max(1, h - ph + 1)))
                        px = int(self.rng.integers(max(0, w - pw - band_w), max(1, w - pw + 1)))
                else:
                    py = int(self.rng.integers(0, max(1, h - ph + 1)))
                    px = int(self.rng.integers(0, max(1, w - pw + 1)))
                fill_v = float(self.rng.uniform(0.0, 0.12))
                hwc[py : py + ph, px : px + pw, :] = fill_v

        aug_chw = np.transpose(np.clip(hwc, 0.0, 1.0), (2, 0, 1)).astype(np.float32)
        return aug_chw, out_y, out_seg, out_box, flipped
