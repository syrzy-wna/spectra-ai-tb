"""SPECTRA-LHI v2.1 Domain-Robust Radiology-Safe Augmentation Pipeline (No Horizontal Flip)."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np


class DomainRobustCXRAugmentor:
    """Clinical CXR augmentor with strict lateral preservation and multi-hospital domain shift simulation.

    STRICT SAFETY INVARIANT: Horizontal flip (`allow_horizontal_flip=False`) is permanently disabled
    to protect cardiac laterality, R/L marker geometry, and unilateral pleural effusion labels.
    """

    allow_horizontal_flip: bool = False

    def __init__(
        self,
        max_rotate_deg: float = 8.0,
        max_shift_frac: float = 0.05,
        max_scale_delta: float = 0.07,
        ecg_lead_prob: float = 0.15,
        moire_prob: float = 0.15,
        noise_prob: float = 0.35,
        ap_contrast_prob: float = 0.25,
        seed: int = 42,
    ) -> None:
        self.max_rotate_deg = float(max_rotate_deg)
        self.max_shift_frac = float(max_shift_frac)
        self.max_scale_delta = float(max_scale_delta)
        self.ecg_lead_prob = float(ecg_lead_prob)
        self.moire_prob = float(moire_prob)
        self.noise_prob = float(noise_prob)
        self.ap_contrast_prob = float(ap_contrast_prob)
        self.rng = np.random.default_rng(seed)

    def _sample_ecg_specs(self, h: int, w: int) -> list[tuple[int, int, int, float, np.ndarray]]:
        specs = []
        for _ in range(int(self.rng.integers(2, 4))):
            x0 = int(self.rng.integers(int(0.18 * w), int(0.82 * w)))
            y0 = int(self.rng.integers(int(0.22 * h), int(0.76 * h)))
            r = int(self.rng.integers(max(3, h // 96), max(6, h // 48)))
            intensity = float(self.rng.uniform(0.80, 0.96))
            pts = np.array(
                [
                    [x0, y0],
                    [int(x0 + self.rng.integers(-int(0.08 * w), int(0.08 * w) + 1)), min(h - 1, y0 + int(self.rng.integers(int(0.08 * h), int(0.22 * h))))],
                    [int(self.rng.integers(0, w)), h - 1],
                ],
                dtype=np.int32,
            )
            specs.append((x0, y0, r, intensity, pts))
        return specs

    def _inject_ecg(self, img: np.ndarray, specs: list[tuple[int, int, int, float, np.ndarray]]) -> np.ndarray:
        out = img.copy()
        thick = max(1, out.shape[0] // 192)
        for x0, y0, r, intensity, pts in specs:
            cv2.circle(out, (x0, y0), r, color=intensity, thickness=-1)
            cv2.polylines(out, [pts], isClosed=False, color=min(0.96, intensity), thickness=thick)
        return out

    def _sample_moire_grid(self, h: int, w: int) -> np.ndarray:
        freq = float(self.rng.uniform(0.16, 0.42))
        amp = float(self.rng.uniform(0.02, 0.055))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        return amp * np.sin(2.0 * np.pi * freq * xx) * np.cos(2.0 * np.pi * (freq * 0.85) * yy)

    def __call__(
        self,
        chw_tensor: np.ndarray,
        masks: Optional[np.ndarray] = None,
        inject_ecg: Optional[bool] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], bool]:
        """Augment `(3, H, W)` image + optional `(K, H_m, W_m)` masks, returning `(aug_chw, aug_masks, did_ecg)`."""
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

        # Hospital exposure & gamma simulation (handles Radiopaedia / digital CR / over-soft films)
        gamma = float(self.rng.uniform(0.75, 1.32))
        alpha = float(self.rng.uniform(0.85, 1.18))
        beta = float(self.rng.uniform(-0.06, 0.06))
        warped_hwc = np.power(np.clip(warped_hwc, 0.0, 1.0), gamma)
        warped_hwc = np.clip(warped_hwc * alpha + beta, 0.0, 1.0)

        # Simulated portable AP soft-tissue veil / contrast compression
        if float(self.rng.random()) < self.ap_contrast_prob:
            blur_veil = cv2.GaussianBlur(warped_hwc, (0, 0), sigmaX=max(5.0, min(h, w) * 0.04))
            veil_w = float(self.rng.uniform(0.08, 0.22))
            warped_hwc = np.clip((1.0 - veil_w) * warped_hwc + veil_w * blur_veil, 0.0, 1.0)

        # Mild sensor readout noise (hospital detector variation)
        if float(self.rng.random()) < self.noise_prob:
            sigma = float(self.rng.uniform(0.005, 0.02))
            noise = self.rng.normal(0.0, sigma, size=(h, w, 1)).astype(np.float32)
            warped_hwc = np.clip(warped_hwc + noise, 0.0, 1.0)

        do_ecg = bool(float(self.rng.random()) < self.ecg_lead_prob) if inject_ecg is None else bool(inject_ecg)
        ecg_specs = self._sample_ecg_specs(h, w) if do_ecg else None
        moire_grid = self._sample_moire_grid(h, w) if float(self.rng.random()) < self.moire_prob else None

        for c in range(warped_hwc.shape[2]):
            if ecg_specs is not None:
                warped_hwc[:, :, c] = self._inject_ecg(warped_hwc[:, :, c], ecg_specs)
            if moire_grid is not None:
                warped_hwc[:, :, c] = np.clip(warped_hwc[:, :, c] + moire_grid, 0.0, 1.0)

        aug_chw = np.transpose(np.clip(warped_hwc, 0.0, 1.0), (2, 0, 1)).astype(np.float32)

        aug_masks: Optional[np.ndarray] = None
        if masks is not None:
            k, mh, mw = masks.shape
            m_mat = cv2.getRotationMatrix2D((mw * 0.5, mh * 0.5), angle, scale)
            m_mat[0, 2] += tx * (mw / float(w))
            m_mat[1, 2] += ty * (mh / float(h))
            warped_m = [
                cv2.warpAffine(
                    masks[idx].astype(np.float32),
                    m_mat,
                    (mw, mh),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0.0,
                )
                for idx in range(k)
            ]
            aug_masks = np.stack(warped_m, axis=0).astype(np.float32)

        return aug_chw, aug_masks, do_ecg
