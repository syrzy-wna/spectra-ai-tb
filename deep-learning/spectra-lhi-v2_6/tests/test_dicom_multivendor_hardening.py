"""Regression tests for multi-vendor DICOM LUT handling and non-chest DICOM gate hardening."""

from __future__ import annotations

import base64
import importlib.util
from io import BytesIO
from pathlib import Path
import sys
import types
import unittest
import warnings

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

REPO_ROOT = Path(__file__).resolve().parents[3]
APP_MOVIL = REPO_ROOT / "app-movil"
VAL_SERVER_PATH = APP_MOVIL / "backend-validate-xrays" / "server.py"

if str(APP_MOVIL) not in sys.path:
    sys.path.insert(0, str(APP_MOVIL))

from dicom_utils import (  # noqa: E402
    decode_dicom_to_rgb_u8,
    extract_dicom_chest_metadata,
    is_chest_dicom_metadata,
    is_non_chest_dicom_metadata,
)


def _make_synthetic_dicom_bytes(
    *,
    modality: str = "CR",
    body_part: str = "CHEST",
    study_desc: str = "",
    photometric: str = "MONOCHROME2",
    bits_stored: int = 12,
    rescale_slope: float | None = 1.0,
    rescale_intercept: float | None = 0.0,
    window_center: float | None = 2048.0,
    window_width: float | None = 4096.0,
) -> bytes:
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset("synthetic.dcm", {}, file_meta=file_meta, preamble=b"\x00" * 128)
    ds.SOPClassUID = SecondaryCaptureImageStorage
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.Modality = modality
    if body_part:
        ds.BodyPartExamined = body_part
    if study_desc:
        ds.StudyDescription = study_desc
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = photometric
    ds.Rows = 64
    ds.Columns = 64
    ds.BitsAllocated = 16
    ds.BitsStored = bits_stored
    ds.HighBit = bits_stored - 1
    ds.PixelRepresentation = 0
    if rescale_slope is not None:
        ds.RescaleSlope = rescale_slope
    if rescale_intercept is not None:
        ds.RescaleIntercept = rescale_intercept
    if window_center is not None:
        ds.WindowCenter = window_center
    if window_width is not None:
        ds.WindowWidth = window_width

    max_val = (1 << bits_stored) - 1
    grad = np.linspace(0, max_val, 64 * 64, dtype=np.uint16).reshape(64, 64)
    ds.PixelData = grad.tobytes()

    buf = BytesIO()
    pydicom.dcmwrite(buf, ds, write_like_original=False)
    return buf.getvalue()


def _load_validate_server_with_stub_clip(score_fn):
    """Load backend-validate-xrays/server.py cleanly with a deterministic lightweight CLIP stub."""
    import torch

    fake_clip = types.ModuleType("clip")

    class _FakeModel:
        logit_scale = torch.tensor(np.log(100.0), dtype=torch.float32)

        def eval(self):
            return self

        def encode_text(self, tokens):
            return torch.ones((tokens.shape[0], 4), dtype=torch.float32)

        def encode_image(self, x):
            return torch.ones((x.shape[0], 4), dtype=torch.float32)

    fake_clip.load = lambda *a, **kw: (_FakeModel(), lambda im: torch.zeros((3, 224, 224)))
    fake_clip.tokenize = lambda txts: torch.zeros((len(txts), 77), dtype=torch.long)

    old_clip = sys.modules.get("clip")
    sys.modules["clip"] = fake_clip
    try:
        spec = importlib.util.spec_from_file_location("val_server_hardening_test", str(VAL_SERVER_PATH))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if old_clip is None:
            sys.modules.pop("clip", None)
        else:
            sys.modules["clip"] = old_clip

    mod._score_clip_cxr = score_fn
    return mod


class TestDicomMultiVendorHardening(unittest.TestCase):
    def test_non_chest_metadata_blocks_non_thoracic_parts_and_modalities(self) -> None:
        for body_part in ("COCCYX", "PELVIS", "ABDOMEN", "KNEE", "C-SPINE"):
            self.assertTrue(
                is_non_chest_dicom_metadata({"modality": "CR", "body_part": body_part}),
                f"Expected non-chest rejection for {body_part}",
            )
            # Even if StudyDescription mentions chest, explicit non-chest BodyPartExamined must block fast-path
            self.assertFalse(
                is_chest_dicom_metadata(
                    {"modality": "CR", "body_part": body_part, "study_desc": "CHEST PA"}
                )
            )
        for non_xray_mod in ("CT", "MR", "MRI", "US", "MG"):
            self.assertTrue(is_non_chest_dicom_metadata({"modality": non_xray_mod, "body_part": "CHEST"}))

        for valid_bp in ("CHEST", "AP PORTABLE CHES", "THORAX"):
            meta = {"modality": "CR", "body_part": valid_bp}
            self.assertFalse(is_non_chest_dicom_metadata(meta))
            self.assertTrue(is_chest_dicom_metadata(meta))

        # Secondary capture / empty metadata should not trigger metadata block
        self.assertFalse(is_non_chest_dicom_metadata({"modality": "SC", "body_part": ""}))
        self.assertFalse(is_non_chest_dicom_metadata({}))

    def test_decode_dicom_15bit_mono2_and_12bit_mono1_emit_zero_warnings(self) -> None:
        dcm_15_m2 = _make_synthetic_dicom_bytes(
            photometric="MONOCHROME2",
            bits_stored=15,
            rescale_slope=1.0,
            rescale_intercept=0.0,
            window_center=16383.0,
            window_width=32767.0,
        )
        dcm_12_m1 = _make_synthetic_dicom_bytes(
            photometric="MONOCHROME1",
            bits_stored=12,
            rescale_slope=1.0,
            rescale_intercept=0.0,
            window_center=2048.0,
            window_width=4096.0,
        )

        with warnings.catch_warnings(record=True) as rec_warn:
            warnings.simplefilter("always")
            rgb_m2 = decode_dicom_to_rgb_u8(dcm_15_m2)
            rgb_m1 = decode_dicom_to_rgb_u8(dcm_12_m1)

        user_warnings = [w for w in rec_warn if issubclass(w.category, UserWarning)]
        self.assertEqual(user_warnings, [], f"Unexpected pydicom UserWarning: {[str(w.message) for w in user_warnings]}")
        self.assertEqual(rgb_m2.dtype, np.uint8)
        self.assertEqual(rgb_m2.shape, (64, 64, 3))
        self.assertEqual(rgb_m1.dtype, np.uint8)
        self.assertEqual(rgb_m1.shape, (64, 64, 3))
        # MONOCHROME1 gradient should be inverted relative to MONOCHROME2
        self.assertGreater(float(rgb_m1[0, 0, 0]), float(rgb_m1[-1, -1, 0]))
        self.assertLess(float(rgb_m2[0, 0, 0]), float(rgb_m2[-1, -1, 0]))

    def test_validate_xray_rejects_coccyx_and_skips_invert_on_monochrome2(self) -> None:
        calls: list[float] = []

        def _fake_clip(img_pil):
            mean_px = float(np.asarray(img_pil).mean())
            calls.append(mean_px)
            # Simulate inverted image falsely scoring high while native scores low (< 0.50)
            if len(calls) > 1:
                probs = np.array([0.1, 0.7, 0.1, 0.05, 0.02, 0.02, 0.01], dtype=np.float32)
                return 0.80, probs
            probs = np.array([0.2, 0.15, 0.50, 0.10, 0.03, 0.01, 0.01], dtype=np.float32)
            return 0.35, probs

        mod = _load_validate_server_with_stub_clip(_fake_clip)
        client = mod.app.test_client()

        # 1. Explicit COCCYX must be blocked upfront with is_xray=False
        coccyx_dcm = _make_synthetic_dicom_bytes(modality="CR", body_part="COCCYX", photometric="MONOCHROME2")
        r1 = client.post("/validate-xray", json={"image": base64.b64encode(coccyx_dcm).decode("ascii")})
        self.assertEqual(r1.status_code, 200)
        j1 = r1.get_json()
        self.assertFalse(j1["is_xray"])
        self.assertEqual(j1["score"], 0.0)
        self.assertIn("COCCYX", j1["top_label"])
        self.assertEqual(len(calls), 0)

        # 2. Unknown BodyPart MONOCHROME2 DICOM must NOT invoke ImageOps.invert when score_orig < 0.72
        unk_m2_dcm = _make_synthetic_dicom_bytes(modality="CR", body_part="", photometric="MONOCHROME2")
        meta = extract_dicom_chest_metadata(unk_m2_dcm)
        self.assertEqual(meta["photometric"], "MONOCHROME2")
        r2 = client.post("/validate-xray", json={"image": base64.b64encode(unk_m2_dcm).decode("ascii")})
        self.assertEqual(r2.status_code, 200)
        j2 = r2.get_json()
        self.assertEqual(len(calls), 1, "ImageOps.invert must NOT run on MONOCHROME2 DICOMs")
        self.assertFalse(j2["is_xray"])
        self.assertAlmostEqual(j2["score"], 0.35, places=3)


if __name__ == "__main__":
    unittest.main()
