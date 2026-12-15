"""Lightweight 6-mask anatomical segmentation & CTR validator for SPECTRA-LHI v2.6.5.

Provides real per-image Right Lung, Left Lung, and Cardiac Silhouette masks + validated
Cardiothoracic Ratio (CTR) alongside a strict Partial/Non-Standard CXR view detector so:
- Case A (`valid`): Valid bilateral frontal CXRs receive real smoothed lung (green) & heart
  (cyan) contours plus real measured CTR (0.30..0.80).
- Case B (`partial_view`): Single-hemithorax, shoulder, or severely truncated CXRs emit an
  explicit Partial View QA warning, set `CTR: Not Measurable (Partial / Non-Standard View)`,
  and draw ZERO fake contours.
- Case C (`obscured_silhouette`): Massive unilateral white-out or obscured cardiac borders
  defer CTR (`Not Measurable (Cardiac Silhouette Obscured — MO Review)`) to clinical MO review.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes
import torch

try:
    from shadow_v2_6_engine import _parse_gcs_uri, sha256_file
except ImportError:  # pragma: no cover
    from .shadow_v2_6_engine import _parse_gcs_uri, sha256_file

try:
    from spectra_lhi_v2_runtime import _split_anatomical_lungs, clean_organ_mask
except ImportError:  # pragma: no cover
    try:
        from .spectra_lhi_v2_runtime import _split_anatomical_lungs, clean_organ_mask
    except ImportError:
        def clean_organ_mask(prob_2d: np.ndarray, thr: float = 0.50, fill_holes: bool = True) -> np.ndarray:
            bw = (prob_2d >= thr).astype(np.uint8)
            num_l, labels, stats, _ = cv2.connectedComponentsWithStats(bw)
            if num_l <= 1:
                return np.zeros_like(bw, dtype=bool)
            best_id = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            mask = labels == best_id
            if fill_holes:
                mask = binary_fill_holes(mask)
            return mask.astype(bool)

        def _split_anatomical_lungs(m0: np.ndarray, m1: np.ndarray, width: int) -> Tuple[np.ndarray, np.ndarray]:
            cx0 = float(np.where(m0)[1].mean()) if np.any(m0) else float(width)
            cx1 = float(np.where(m1)[1].mean()) if np.any(m1) else 0.0
            return (m0, m1) if cx0 <= cx1 else (m1, m0)


_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parents[1]
_DEFAULT_SEG_LOCAL_DIR = _REPO_ROOT / "deep-learning" / "spectra-lhi-v2_6" / "local_release_v2_6_5"
_BAKED_SEG_MANIFEST = _REPO_ROOT / "deep-learning" / "spectra-lhi-v2_6" / "artifacts_v2_6_5" / "SEG_MANIFEST_v2.6.5.json"

SEG_FILENAME = "spectra_anatomy_seg_v2_6_5.ts"
SEG_MANIFEST_FILENAME = "SEG_MANIFEST_v2.6.5.json"
SEG_INPUT_SIZE = 384
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

PARTIAL_VIEW_WARNING_EN = "Partial / Non-Standard CXR View Detected — Limited Thoracic Coverage"
PARTIAL_VIEW_WARNING_MS = "Pandangan CXR Separa / Tidak Piawai Dikesan — Liputan Toraks Terhad"


def _empty_fallback(reason: str = "not_applicable_raddino") -> Dict[str, Any]:
    return {
        "ctr": None,
        "ctr_valid": False,
        "ctr_reason": reason,
        "seg_coverage": {"right_lung": 0.0, "left_lung": 0.0, "heart": 0.0},
        "seg_latency_ms": 0.0,
        "partial_view_detected": False,
        "partial_view_warning_en": "",
        "partial_view_warning_ms": "",
        "anatomy_masks": {
            "right_lung": None,
            "left_lung": None,
            "heart": None,
            "thorax_mask_full": None,
            "draw_contours": False,
        },
    }


def _extract_seg_manifest_sha(manifest_data: Dict[str, Any], filename: str) -> str:
    files = manifest_data.get("files") or {}
    entry = files.get(filename)
    if isinstance(entry, dict):
        return str(entry.get("sha256") or "").strip().lower()
    if isinstance(entry, str):
        return entry.strip().lower()
    return ""


class AnatomySegV265:
    """Thread-safe ConvNeXt-Tiny + FPN 6-mask CXR lung/heart segmenter for v2.6.5."""

    def __init__(
        self,
        local_dir: Optional[Path | str] = None,
        gcs_uri: Optional[str] = None,
        cache_dir: Path | str = "/tmp/spectra_seg_v2_6_5",
        manifest_path: Optional[Path | str] = None,
        strict_load: bool = False,
    ) -> None:
        self.available = False
        self.model: Optional[torch.jit.ScriptModule] = None
        self.model_sha256_short = ""
        self._lock = threading.Lock()
        self.input_size = SEG_INPUT_SIZE

        if os.getenv("SPECTRA_DISABLE_ANATOMY_SEG", "0").strip() == "1":
            return

        env_local = os.getenv("SPECTRA_SEG_LOCAL_DIR", "").strip()
        env_gcs = os.getenv(
            "SPECTRA_SEG_GCS_URI",
            "gs://spectrapkdkn-dev-archive/models/spectra-lhi-v2.6.5",
        ).strip()
        self.gcs_uri = str(gcs_uri if gcs_uri is not None else env_gcs).strip()
        self.cache_dir = Path(os.getenv("SPECTRA_SEG_CACHE_DIR", str(cache_dir)))

        try:
            if local_dir is not None:
                self.bundle_dir = Path(local_dir)
            elif env_local:
                self.bundle_dir = Path(env_local)
            elif (_DEFAULT_SEG_LOCAL_DIR / SEG_FILENAME).is_file():
                self.bundle_dir = _DEFAULT_SEG_LOCAL_DIR
            elif self.gcs_uri.startswith("gs://"):
                self.bundle_dir = self.cache_dir
                self._download_from_gcs(self.bundle_dir)
            else:
                self.bundle_dir = _DEFAULT_SEG_LOCAL_DIR

            weight_path = self.bundle_dir / SEG_FILENAME
            if not weight_path.is_file():
                raise FileNotFoundError(f"Missing segmentation weights: {weight_path}")

            manifest_candidates = [
                Path(manifest_path) if manifest_path else None,
                _BAKED_SEG_MANIFEST,
                self.bundle_dir / SEG_MANIFEST_FILENAME,
            ]
            resolved_manifest = next((p for p in manifest_candidates if p and p.is_file()), None)
            if resolved_manifest is None:
                raise FileNotFoundError(f"Missing {SEG_MANIFEST_FILENAME} for segmentation SHA256 verification")
            manifest_data = json.loads(resolved_manifest.read_text(encoding="utf-8"))
            expected_sha = _extract_seg_manifest_sha(manifest_data, SEG_FILENAME)
            if not expected_sha:
                raise RuntimeError(f"Manifest {resolved_manifest} missing SHA256 for {SEG_FILENAME}")
            actual_sha = sha256_file(weight_path).lower()
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"SHA256 mismatch on {SEG_FILENAME}: expected {expected_sha[:12]}, got {actual_sha[:12]}"
                )
            self.model_sha256_short = actual_sha[:12]

            self.model = torch.jit.load(str(weight_path), map_location="cpu").eval()
            self.available = True

            # Clean temp downloaded artifact from /tmp once mapped into RAM on Cloud Run
            if self.gcs_uri and self.bundle_dir == self.cache_dir and (local_dir is None) and (not env_local):
                try:
                    weight_path.unlink(missing_ok=True)
                except Exception:
                    pass
        except Exception as exc:
            if strict_load:
                raise
            print(f"[AnatomySegV265] Disabled cleanly (fail-safe fallback): {exc}", flush=True)
            self.available = False
            self.model = None

    def _download_from_gcs(self, target_dir: Path) -> None:
        from google.cloud import storage

        bucket_name, prefix = _parse_gcs_uri(self.gcs_uri)
        client = storage.Client()
        bucket = client.bucket(bucket_name)
        target_dir.mkdir(parents=True, exist_ok=True)
        for fname in (SEG_FILENAME, SEG_MANIFEST_FILENAME):
            dest = target_dir / fname
            if dest.is_file() and dest.stat().st_size > 0:
                continue
            blob_name = f"{prefix}/{fname}" if prefix else fname
            blob = bucket.blob(blob_name)
            if not blob.exists():
                if fname == SEG_MANIFEST_FILENAME and _BAKED_SEG_MANIFEST.is_file():
                    continue
                raise FileNotFoundError(f"Missing GCS seg artifact gs://{bucket_name}/{blob_name}")
            tmp_dest = target_dir / f".{fname}.tmp"
            blob.download_to_filename(str(tmp_dest))
            tmp_dest.replace(dest)

    def segment_and_measure(self, rgb: np.ndarray, wo_detected: bool = False) -> Dict[str, Any]:
        """Run lightweight 384px segmentation and apply the 3-case anatomical CTR/partial-view gate."""
        if not self.available or self.model is None or rgb is None or rgb.size == 0:
            return _empty_fallback("not_applicable_raddino")

        t0 = time.perf_counter()
        try:
            in_h, in_w = rgb.shape[:2]
            if rgb.ndim == 2:
                rgb_3 = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
            else:
                rgb_3 = rgb

            # Trim opaque dark PACS letterbox borders so 384px lung/heart segmentation keeps full resolution
            gray_full = cv2.cvtColor(rgb_3, cv2.COLOR_RGB2GRAY)
            row_mask = gray_full.mean(axis=1) > 12.0
            col_mask = gray_full.mean(axis=0) > 12.0
            y0, y1 = 0, in_h
            x0, x1 = 0, in_w
            if np.any(row_mask) and np.any(col_mask):
                ys = np.where(row_mask)[0]
                xs = np.where(col_mask)[0]
                cy0, cy1 = int(ys[0]), int(ys[-1]) + 1
                cx0, cx1 = int(xs[0]), int(xs[-1]) + 1
                if (cy1 - cy0) >= int(0.55 * in_h) and (cx1 - cx0) >= int(0.55 * in_w) and (cy0 > 0 or cy1 < in_h or cx0 > 0 or cx1 < in_w):
                    y0, y1, x0, x1 = cy0, cy1, cx0, cx1
            work_rgb = rgb_3[y0:y1, x0:x1]
            wh, ww = work_rgb.shape[:2]

            sz = self.input_size
            scale = float(sz) / float(max(1, wh, ww))
            new_h = max(1, int(round(wh * scale)))
            new_w = max(1, int(round(ww * scale)))
            resized = cv2.resize(work_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
            pad_top = (sz - new_h) // 2
            pad_bottom = sz - new_h - pad_top
            pad_left = (sz - new_w) // 2
            pad_right = sz - new_w - pad_left
            sq = cv2.copyMakeBorder(
                resized, pad_top, pad_bottom, pad_left, pad_right, borderType=cv2.BORDER_CONSTANT, value=(0, 0, 0)
            )
            arr01 = np.clip(sq.astype(np.float32) / 255.0, 0.0, 1.0)
            x_np = (arr01.transpose(2, 0, 1)[None, :, :, :] - _IMAGENET_MEAN) / _IMAGENET_STD
            x_t = torch.from_numpy(x_np.astype(np.float32))

            with self._lock, torch.inference_mode():
                seg_logits = self.model(x_t)
                seg_probs_sq = torch.sigmoid(seg_logits)[0, :3].cpu().numpy().astype(np.float32)

            # Resize 96x96 seg probabilities back to 384x384, strip letterbox padding, then scale to trimmed (ww, wh)
            unpadded_ch = []
            for ch_idx in range(3):
                p_sq = cv2.resize(seg_probs_sq[ch_idx], (sz, sz), interpolation=cv2.INTER_LINEAR)
                p_unpad = p_sq[pad_top : pad_top + new_h, pad_left : pad_left + new_w]
                p_orig = cv2.resize(p_unpad, (ww, wh), interpolation=cv2.INTER_LINEAR)
                unpadded_ch.append(p_orig)
            seg_crop = np.stack(unpadded_ch, axis=0)
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        except Exception as exc:
            print(f"[AnatomySegV265] Inference fallback: {exc}", flush=True)
            return _empty_fallback("not_applicable_raddino")

        res = evaluate_anatomical_masks(seg_crop, wo_detected=wo_detected, latency_ms=dt_ms)
        if y0 > 0 or y1 < in_h or x0 > 0 or x1 < in_w:
            masks_dict = res.get("anatomy_masks") or {}
            for m_key in ("right_lung", "left_lung", "heart", "thorax_mask_full"):
                sub_m = masks_dict.get(m_key)
                if sub_m is not None:
                    full_m = np.zeros((in_h, in_w), dtype=bool)
                    full_m[y0:y1, x0:x1] = np.asarray(sub_m, dtype=bool)
                    masks_dict[m_key] = full_m
        return res


def evaluate_anatomical_masks(
    seg_probs_3ch: np.ndarray,
    wo_detected: bool = False,
    latency_ms: float = 0.0,
    thr: float = 0.50,
) -> Dict[str, Any]:
    """Classify unpadded 3-channel [right_lung, left_lung, heart] probs into valid / partial_view / obscured."""
    _, h_s, w_s = seg_probs_3ch.shape
    m0 = clean_organ_mask(seg_probs_3ch[0], thr=thr)
    m1 = clean_organ_mask(seg_probs_3ch[1], thr=thr)
    hm = clean_organ_mask(seg_probs_3ch[2], thr=thr)
    pat_r, pat_l = _split_anatomical_lungs(m0, m1, w_s)

    total_px = float(max(1, h_s * w_s))
    r_area = int(np.sum(pat_r))
    l_area = int(np.sum(pat_l))
    h_area = int(np.sum(hm))
    cov_r = r_area / total_px
    cov_l = l_area / total_px
    cov_h = h_area / total_px
    cov = {
        "right_lung": round(cov_r, 4),
        "left_lung": round(cov_l, 4),
        "heart": round(cov_h, 4),
    }

    sym_ratio = min(r_area, l_area) / float(max(r_area, l_area, 1))
    thorax_union = pat_r | pat_l
    tx = np.where(thorax_union)[1]
    hx = np.where(hm)[1]
    w_thorax = (int(tx.max()) - int(tx.min()) + 1) if tx.size > 0 else 0
    w_heart = (int(hx.max()) - int(hx.min()) + 1) if hx.size > 0 else 0
    ctr_raw = float(w_heart) / float(max(1, w_thorax)) if w_thorax > 0 else 0.0

    # Case B: Partial / Non-Standard / Shoulder view (non-whiteout incomplete thoracic coverage)
    one_lung_only = (cov_r < 0.035) != (cov_l < 0.035)
    is_partial = (not wo_detected) and (
        one_lung_only
        or (sym_ratio < 0.35)
        or ((cov_r + cov_l) < 0.08)
        or (w_thorax < int(round(0.38 * w_s)))
        or (cov_h < 0.015 and (cov_r < 0.06 or cov_l < 0.06))
    )
    if is_partial:
        return {
            "ctr": None,
            "ctr_valid": False,
            "ctr_reason": "partial_view",
            "seg_coverage": cov,
            "seg_latency_ms": latency_ms,
            "partial_view_detected": True,
            "partial_view_warning_en": PARTIAL_VIEW_WARNING_EN,
            "partial_view_warning_ms": PARTIAL_VIEW_WARNING_MS,
            "anatomy_masks": {
                "right_lung": None,
                "left_lung": None,
                "heart": None,
                "thorax_mask_full": None,
                "draw_contours": False,
            },
        }

    # Case C: Obscured Cardiac Silhouette (massive effusion whiteout or unmeasurable borders)
    r_cx = float(np.mean(np.where(pat_r)[1])) if np.any(pat_r) else 0.0
    l_cx = float(np.mean(np.where(pat_l)[1])) if np.any(pat_l) else float(w_s)
    h_cx = float(np.mean(hx)) if hx.size > 0 else 0.0
    is_obscured = (
        wo_detected
        or cov_h < 0.02
        or cov_r < 0.04
        or cov_l < 0.04
        or hx.size == 0
        or tx.size == 0
        or (l_cx - r_cx) < (w_s * 0.12)
        or h_cx < r_cx
        or h_cx > (l_cx + w_s * 0.06)
        or not (0.30 <= ctr_raw <= 0.80)
    )
    if is_obscured:
        return {
            "ctr": None,
            "ctr_valid": False,
            "ctr_reason": "obscured_silhouette",
            "seg_coverage": cov,
            "seg_latency_ms": latency_ms,
            "partial_view_detected": False,
            "partial_view_warning_en": "",
            "partial_view_warning_ms": "",
            "anatomy_masks": {
                "right_lung": pat_r,
                "left_lung": pat_l,
                "heart": hm,
                "thorax_mask_full": (pat_r | pat_l | hm),
                "draw_contours": False,
            },
        }

    # Case A: Clean Bilateral Frontal CXR
    return {
        "ctr": round(ctr_raw, 3),
        "ctr_valid": True,
        "ctr_reason": "valid",
        "seg_coverage": cov,
        "seg_latency_ms": latency_ms,
        "partial_view_detected": False,
        "partial_view_warning_en": "",
        "partial_view_warning_ms": "",
        "anatomy_masks": {
            "right_lung": pat_r,
            "left_lung": pat_l,
            "heart": hm,
            "thorax_mask_full": (pat_r | pat_l | hm),
            "draw_contours": True,
        },
    }
