"""Regression tests for JKN Terengganu 45-case local readiness hardening fixes."""

from __future__ import annotations

import hashlib
import importlib.util
from io import BytesIO
import os
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
APP_MOVIL = REPO_ROOT / "app-movil"
BACKEND_CNN = APP_MOVIL / "backend-cnn"
SEG_LOCAL_DIR = REPO_ROOT / "deep-learning" / "spectra-lhi-v2_6" / "local_release_v2_6_5"

for p in (str(APP_MOVIL), str(BACKEND_CNN)):
    if p not in sys.path:
        sys.path.insert(0, p)

from anatomy_seg_v2_6_5 import AnatomySegV265  # noqa: E402
from gcs_archive import _redact_burned_in_corner_phi_png  # noqa: E402
from report_generator import evaluate_clinical_safety_rules, generate_tb_report  # noqa: E402


def _load_cnn_server():
    os.environ.setdefault("SPECTRA_AUTH_ENFORCE_ANALYZE", "0")
    os.environ.setdefault("CXR_ENGINE_VERSION", "v2.6.1")
    os.environ.setdefault("SPECTRA_DISABLE_TFLITE_FALLBACK", "1")
    os.environ.setdefault(
        "SPECTRA_V26_LOCAL_DIR",
        str(REPO_ROOT / "deep-learning" / "spectra-lhi-v2_6" / "local_release_v2_6_1"),
    )
    os.environ.setdefault("SPECTRA_SEG_LOCAL_DIR", str(SEG_LOCAL_DIR))
    spec = importlib.util.spec_from_file_location("cnn_srv_kkn_test", str(BACKEND_CNN / "server.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestLocalKknHardening(unittest.TestCase):
    def test_01_anatomy_seg_trims_dark_letterbox_and_remaps_masks(self) -> None:
        seg = AnatomySegV265(local_dir=SEG_LOCAL_DIR)
        if not seg.available:
            self.skipTest("Local AnatomySeg weights not present")

        # Synthesize bilateral lung+heart geometry centered inside dark letterbox top/bottom bands (10% each)
        h, w = 320, 320
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[36:284, 16:304] = 95
        # Darker aerated bilateral lungs + bright central cardiac silhouette
        img[65:245, 50:135] = 35
        img[65:245, 185:270] = 35
        img[135:235, 125:195] = 175

        res = seg.segment_and_measure(img)
        masks = res.get("anatomy_masks") or {}
        for key in ("right_lung", "left_lung", "heart", "thorax_mask_full"):
            m = masks.get(key)
            if m is not None:
                self.assertEqual(m.shape, (h, w), f"Remapped mask {key} shape mismatch")

    def test_02_cad_color_overlay_detection_and_qa_localization(self) -> None:
        cnn = _load_cnn_server()
        # Grayscale CXR (zero chroma) must NOT trigger CAD overlay alert
        gray = np.full((256, 256, 3), 120, dtype=np.uint8)
        self.assertFalse(cnn._detect_cad_color_overlay(gray))

        # Colored CAD heatmap patch (>1.5% colored pixels) MUST trigger alert
        cad = gray.copy()
        cad[80:150, 80:150, 0] = 30
        cad[80:150, 80:150, 1] = 200
        cad[80:150, 80:150, 2] = 160
        self.assertTrue(cnn._detect_cad_color_overlay(cad))

        merged = cnn._merge_cad_overlay_qa({"has_artifact": False, "wire_score": 0, "boxes": []}, True)
        self.assertTrue(merged["has_artifact"])
        self.assertTrue(merged["cad_overlay"])
        qa_en, _ = cnn._localize_quality_info(merged, "en")
        qa_ms, _ = cnn._localize_quality_info(merged, "ms")
        self.assertIn("Annotated CAD", qa_en["warning_title"])
        self.assertIn("Imej Beranotasi", qa_ms["warning_title"])

    def test_03_js4_ctr_rounding_parity_and_dual_report_sha256(self) -> None:
        h1 = hashlib.sha256((APP_MOVIL / "report_generator.py").read_bytes()).hexdigest()
        h2 = hashlib.sha256((BACKEND_CNN / "report_generator.py").read_bytes()).hexdigest()
        self.assertEqual(h1, h2)

        # 0.503 rounds to 0.50 visually and must NOT contradictorily trigger JS-4 against adult limit 0.50
        sv2 = {
            "is_v2_6": True,
            "model_version": "v2_6_1",
            "ctr": 0.503,
            "ctr_valid": True,
            "ctr_reason": "valid",
            "supported_classes_pct": {"TB_ACT_INFILTRATE": 0.5},
            "suppressed_uncalibrated_classes": [],
        }
        eval_503 = evaluate_clinical_safety_rules(
            tb_prediction_percentage=0.5,
            detail_scores={"effusion": 0.0},
            ctr_value=0.503,
            patient_age="55",
            spectra_v2=sv2,
        )
        self.assertNotIn("JS-4", eval_503["triggered_rules"])

        # 0.506 rounds to 0.51 > 0.50 and MUST trigger JS-4
        sv2_high = dict(sv2, ctr=0.506)
        eval_506 = evaluate_clinical_safety_rules(
            tb_prediction_percentage=0.5,
            detail_scores={"effusion": 0.0},
            ctr_value=0.506,
            patient_age="55",
            spectra_v2=sv2_high,
        )
        self.assertIn("JS-4", eval_506["triggered_rules"])

        html_503 = generate_tb_report(
            patient_name="Anonymous",
            patient_age="55",
            patient_gender="M",
            patient_category="Walk-in",
            validation_result="Valid",
            tb_prediction_percentage=0.5,
            xray_image_b64="",
            original_xray_b64="",
            detail_scores={"effusion": 0.0},
            ctr_value=0.503,
            spectra_v2=sv2,
            lang="en",
            safety_eval=eval_503,
        )
        self.assertNotIn("Cardiomegaly (> 0.50)", html_503)

    def test_04_gcs_archive_redacts_burned_in_corner_phi(self) -> None:
        arr = np.full((300, 300, 3), 40, dtype=np.uint8)
        # Simulate white burned-in PACS PHI text in top-left corner
        arr[4:16, 4:90] = 255
        buf = BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
        out_bytes, redacted = _redact_burned_in_corner_phi_png(buf.getvalue())
        self.assertTrue(redacted)
        arr_after = np.asarray(Image.open(BytesIO(out_bytes)), dtype=np.uint8)
        self.assertEqual(int(arr_after[:20, :110].max()), 0)
        # Non-corner center lung area remains untouched
        self.assertEqual(int(arr_after[150, 150, 0]), 40)


if __name__ == "__main__":
    unittest.main()
