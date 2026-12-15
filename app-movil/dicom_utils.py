"""Shared hospital DICOM & raster image helpers for SPECTRA backends."""

from io import BytesIO
import re
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import pydicom
from pydicom.pixel_data_handlers.util import apply_modality_lut, apply_voi_lut, apply_windowing

_RASTER_MAGICS = (
    b"\x89PNG\r\n\x1a\n",  # PNG
    b"\xff\xd8\xff",         # JPEG
    b"GIF87a",               # GIF
    b"GIF89a",               # GIF
    b"BM",                   # BMP
    b"II*\x00",              # TIFF LE
    b"MM\x00*",              # TIFF BE
)


def is_raster_bytes(buf: bytes) -> bool:
    """Fast-path check to skip pydicom fallback on standard PNG/JPEG/BMP/TIFF/GIF/WebP bytes."""
    if not buf or len(buf) < 4:
        return False
    for magic in _RASTER_MAGICS:
        if buf.startswith(magic):
            return True
    if len(buf) >= 12 and buf[:4] == b"RIFF" and buf[8:12] == b"WEBP":
        return True
    return False


def is_dicom_bytes(buf: bytes) -> bool:
    """Detect DICOM format via Part-10 DICM magic or header probe (skipping known rasters)."""
    if not buf:
        return False
    if len(buf) > 132 and buf[128:132] == b"DICM":
        return True
    if is_raster_bytes(buf):
        return False
    try:
        ds = pydicom.dcmread(BytesIO(buf), stop_before_pixels=True, force=True)
        return bool(ds.file_meta) or ("SOPClassUID" in ds and hasattr(ds, "Rows"))
    except Exception:
        return False


_CHEST_TOKEN_RE = re.compile(r"\b(?:CHEST|THORAX|CXR|LUNG|PULMON|DADA|CHES)\b", re.IGNORECASE)
_NON_CHEST_MODALITIES = {"CT", "MR", "MRI", "US", "PT", "NM", "MG"}
_NON_CHEST_BODY_RE = re.compile(
    r"\b(?:COCCYX|SACRUM|PELVIS|ABDOMEN|SKULL|HEAD|BRAIN|C-?SPINE|CERVICAL|"
    r"L-?SPINE|LUMBAR|KNEE|ANKLE|FOOT|HAND|WRIST|ELBOW|FOREARM|FEMUR|TIBIA|"
    r"FIBULA|HIP|EXTREMITY|BREAST|MAMMO|DENTAL|JAW|SINUS|NECK)\b",
    re.IGNORECASE,
)


def extract_dicom_chest_metadata(buf: bytes) -> Dict[str, str]:
    """Return uppercase Modality / BodyPart / Photometric / View metadata for DICOM gate checks."""
    if not is_dicom_bytes(buf):
        return {}
    try:
        ds = pydicom.dcmread(BytesIO(buf), stop_before_pixels=True, force=True)
        modality = str(getattr(ds, "Modality", "") or "").strip().upper()
        body_part = str(getattr(ds, "BodyPartExamined", "") or "").strip().upper()
        study_desc = str(getattr(ds, "StudyDescription", "") or "").strip().upper()
        series_desc = str(getattr(ds, "SeriesDescription", "") or "").strip().upper()
        photometric = str(getattr(ds, "PhotometricInterpretation", "") or "").strip().upper()
        view_position = str(getattr(ds, "ViewPosition", "") or "").strip().upper()
        return {
            "modality": modality,
            "body_part": body_part,
            "study_desc": study_desc,
            "series_desc": series_desc,
            "photometric": photometric,
            "view_position": view_position,
        }
    except Exception:
        return {}


def is_non_chest_dicom_metadata(meta: Dict[str, str]) -> bool:
    """Return True when DICOM header explicitly specifies a non-chest modality or body part."""
    if not meta:
        return False
    mod = str(meta.get("modality", "") or "").strip().upper()
    if mod in _NON_CHEST_MODALITIES:
        return True
    body_part = str(meta.get("body_part", "") or "").strip().upper()
    if body_part and _NON_CHEST_BODY_RE.search(body_part) and not _CHEST_TOKEN_RE.search(body_part):
        return True
    return False


def is_chest_dicom_metadata(meta: Dict[str, str]) -> bool:
    """Check whether DICOM header explicitly identifies a Chest/Thorax radiograph."""
    if not meta or is_non_chest_dicom_metadata(meta):
        return False
    mod = str(meta.get("modality", "") or "").strip().upper()
    if mod not in {"CR", "DX", "RG", "DR"}:
        return False
    combined = " ".join(
        [meta.get("body_part", ""), meta.get("study_desc", ""), meta.get("series_desc", "")]
    )
    if _CHEST_TOKEN_RE.search(combined):
        return True
    return any(tok in combined for tok in ("CHEST", "THORAX", "CXR", "LUNG", "PULMON", "DADA"))


def _normalize_to_u8_percentile(arr: np.ndarray) -> np.ndarray:
    f = arr.astype(np.float32)
    # Use robust [0.5, 99.5] clipping so hospital white/black burned-in borders don't crush lung window
    p_lo, p_hi = float(np.percentile(f, 0.5)), float(np.percentile(f, 99.5))
    if p_hi > p_lo + 1e-6:
        f = np.clip(f, p_lo, p_hi)
        vmin, vmax = p_lo, p_hi
    else:
        vmin, vmax = float(np.min(f)), float(np.max(f))
    if vmax > vmin + 1e-6:
        f = (f - vmin) / (vmax - vmin)
        return (f * 255.0).clip(0, 255).astype(np.uint8)
    return np.zeros_like(f, dtype=np.uint8)


def _apply_dicom_luts(arr: np.ndarray, ds: pydicom.Dataset) -> np.ndarray:
    """Apply Modality LUT and VOI LUT / Windowing safely without pydicom float-LUT warnings."""
    has_mod_seq = hasattr(ds, "ModalityLUTSequence")
    try:
        slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
    except Exception:
        slope = 1.0
    try:
        intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
    except Exception:
        intercept = 0.0
    if has_mod_seq or abs(slope - 1.0) > 1e-6 or abs(intercept) > 1e-6:
        try:
            arr = apply_modality_lut(arr, ds)
        except Exception:
            pass

    if hasattr(ds, "VOILUTSequence"):
        try:
            arr_int = np.rint(arr).astype(np.int32) if np.issubdtype(np.asarray(arr).dtype, np.floating) else arr
            arr = apply_voi_lut(arr_int, ds)
        except Exception:
            pass
    elif hasattr(ds, "WindowCenter") and hasattr(ds, "WindowWidth"):
        try:
            arr = apply_windowing(arr, ds)
        except Exception:
            pass
    return arr


def decode_dicom_to_gray_u8(buf: bytes) -> Tuple[np.ndarray, bool]:
    """
    Decode DICOM bytes safely into 2D uint8 grayscale [H, W] plus `is_rgb_color_capture`.
    Handles multi-frame (selects frame 0 consistently), 3-channel RGB/YBR, Modality LUT,
    VOI LUT, MONOCHROME1 inversion, and percentile-protected 12/16-bit normalization.
    """
    ds = pydicom.dcmread(BytesIO(buf), force=True)
    try:
        arr = ds.pixel_array
    except Exception as exc:
        raise ValueError(f"Fail DICOM tidak dapat dinyahkod piksel ({exc}).") from exc

    arr = np.asarray(arr)
    samples_per_px = int(getattr(ds, "SamplesPerPixel", 1) or 1)
    photometric = str(getattr(ds, "PhotometricInterpretation", "") or "").upper()
    is_color = False

    # Select frame 0 if 4D (N, H, W, C) or multi-frame 3D (N, H, W)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 3:
        if samples_per_px >= 3 and arr.shape[-1] in (3, 4):
            # 3-channel RGB / YBR_FULL secondary capture — convert to luminance instead of slicing row 0!
            is_color = True
            rgb_u8 = _normalize_to_u8_percentile(arr[..., :3]) if arr.dtype != np.uint8 else arr[..., :3]
            if "YBR" in photometric:
                rgb_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_YCrCb2RGB)
            gray_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
            if photometric == "MONOCHROME1":
                gray_u8 = (255 - gray_u8).astype(np.uint8)
            return gray_u8, is_color
        if arr.shape[-1] in (3, 4) and arr.shape[0] > 16 and arr.shape[1] > 16:
            is_color = True
            rgb_u8 = _normalize_to_u8_percentile(arr[..., :3]) if arr.dtype != np.uint8 else arr[..., :3]
            gray_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
            return gray_u8, is_color
        # Otherwise multi-frame monochrome (N, H, W) -> always select frame 0 consistently
        arr = arr[0]

    # Single-frame monochrome: apply Modality LUT and VOI LUT / Windowing cleanly
    arr = _apply_dicom_luts(arr, ds)

    arr = np.asarray(arr, dtype=np.float32)
    if photometric == "MONOCHROME1":
        arr = float(np.max(arr)) - arr

    return _normalize_to_u8_percentile(arr), is_color


def decode_dicom_to_rgb_u8(buf: bytes) -> np.ndarray:
    """Decode DICOM bytes into RGB uint8 [H, W, 3] for CNN/CLIP inference and preview."""
    gray_u8, _ = decode_dicom_to_gray_u8(buf)
    return np.repeat(gray_u8[..., None], 3, axis=2)
