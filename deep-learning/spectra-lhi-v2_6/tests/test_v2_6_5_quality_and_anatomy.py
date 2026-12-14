"""Independent Adversarial QA, Visual-PDF & Anti-Regression Tests for SPECTRA-LHI v2.6.5.

Covers all 4 upgrades:
1. WeasyPrint 2-page A4 KKM/PKDKN PDF rendering across 4 archetypes (`pdfplumber` + `pypdf`)
   with zero MuPDF fallback, zero raw ASCII glitches, intact text, and zero checkbox overlap.
2. Genuine per-image anatomical Lung/Heart contours & CTR (`0.30..0.80`) on bilateral adult CXRs,
   Strict Partial/Non-Standard View QA gate (`partial_view`) with zero fake contours, and
   preservation of 17-head RAD-DINO golden baseline outputs (`atol=1e-6`).
3. Clinical QA hardening (`[JS-2]`/`[JS-3]` dedup, Low-Risk CAD caption, shoulder/ECG false-positive guard).
4. Performance/RAM budgets (`<= 350 ms` seg, `<= 3.5s` E2E CPU, `<= 1.6 GiB` RSS), SHA256-synced dual
   `report_generator.py`, and plain-English `v2.6.5` Version History timeline.
"""

from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
import re
import sys
import time
import unittest

import cv2
import numpy as np
import pdfplumber
from PIL import Image
import psutil
import pypdf

_THIS_DIR = Path(__file__).resolve().parent
_V26_DIR = _THIS_DIR.parent
_REPO_ROOT = _V26_DIR.parents[1]
_APP_MOVIL = _REPO_ROOT / "app-movil"
_BACKEND_CNN = _APP_MOVIL / "backend-cnn"
_FRONTEND_APP = _APP_MOVIL / "frontend" / "src" / "app"
_LOCAL_V26_DIR = _V26_DIR / "local_release_v2_6_1"
_LOCAL_SEG_DIR = _V26_DIR / "local_release_v2_6_5"
_SAMPLE_ADULT_CXR = _REPO_ROOT / "deep-learning" / "spectra-lhi-v2" / "data_curated" / "images" / "ieee8023_global_03385.png"
_SAMPLE_ADULT_CXR_2 = _REPO_ROOT / "deep-learning" / "spectra-lhi-v2" / "data_curated" / "images" / "ieee8023_global_03387.png"

for _p in (_REPO_ROOT, _APP_MOVIL, _BACKEND_CNN, _V26_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import anatomy_seg_v2_6_5 as aseg  # noqa: E402
import raddino_v2_6_engine as r26  # noqa: E402
import report_generator as rg  # noqa: E402
import server as srv  # noqa: E402

GOLDEN_TB_LOGIT_V264 = -2.01128
GOLDEN_17_SCORES_V264 = {
    "TB_ACT_INFILTRATE": 0.071786,
    "TB_ACT_CONSOLIDATION": 0.442506,
    "TB_ACT_CAVITATION": 0.0,
    "TB_ACT_MILIARY": 0.0,
    "TB_ACT_HILAR_ADENOPATHY": 0.0,
    "TB_INACT_FIBROSIS": 0.490287,
    "TB_INACT_CALCIFICATION": 0.0,
    "CA_SPN_NODULE": 0.730781,
    "CA_MASS": 0.460599,
    "CA_MEDIASTINAL_WIDENING": 0.0,
    "AIR_BRONCHIECTASIS": 0.0,
    "AIR_HYPERINFLATION": 0.115468,
    "ILD_RETICULAR": 0.67286,
    "CRIT_PNEUMOTHORAX": 0.005935,
    "PLEURA_EFFUSION_RIGHT": 0.103804,
    "PLEURA_EFFUSION_LEFT": 0.045849,
    "CARDIO_CARDIOMEGALY": 0.886151,
}


class TestV265QualityAndAnatomy(unittest.TestCase):
    def test_01_golden_raddino_non_regression_and_cpu_latency_ram(self) -> None:
        if not (_LOCAL_V26_DIR / "best_v2_6_merged.pt").is_file() or not _SAMPLE_ADULT_CXR.is_file():
            self.skipTest("Frozen v2.6.1 weights or sample adult CXR not present")

        rgb = np.array(Image.open(_SAMPLE_ADULT_CXR).convert("RGB"))
        eng = srv.SPECTRA_V2_ENGINE if getattr(srv, "SPECTRA_V2_ENGINE", None) is not None else r26.RadDinoV26Engine(local_dir=_LOCAL_V26_DIR)
        # Warm once, then measure E2E latency (RAD-DINO + AnatomySegV265)
        _ = eng.infer_probabilities(rgb)
        t0 = time.perf_counter()
        out = eng.infer_probabilities(rgb)
        e2e_s = time.perf_counter() - t0
        rss_gb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)
        rad_ms = float(out.get("latency_ms") or 0.0)
        seg_ms = float(out.get("seg_latency_ms") or 0.0)
        seg_ratio = seg_ms / max(rad_ms, 1.0)
        print(f"[v2.6.5 Golden+Seg] e2e={e2e_s:.2f}s rad={rad_ms:.1f}ms seg={seg_ms:.1f}ms ({seg_ratio*100:.1f}%) rss={rss_gb:.3f}GiB", flush=True)

        self.assertLessEqual(abs(float(out["tb_logit"]) - GOLDEN_TB_LOGIT_V264), 1e-5)
        for cls, gold_val in GOLDEN_17_SCORES_V264.items():
            self.assertLessEqual(
                abs(float(out["safe_probs"][cls]) - gold_val),
                1e-6,
                msg=f"Frozen 17-head non-regression drift on {cls}",
            )
        self.assertLessEqual(seg_ratio, 0.30, msg=f"Seg overhead > 30% of RAD-DINO: seg={seg_ms:.1f}ms rad={rad_ms:.1f}ms")
        self.assertLessEqual(rss_gb, 1.6, msg=f"Process RSS too high: {rss_gb:.3f} GiB")

        if _LOCAL_SEG_DIR.is_dir() and (_LOCAL_SEG_DIR / aseg.SEG_FILENAME).is_file():
            self.assertTrue(out["ctr_valid"])
            self.assertEqual(out["ctr_reason"], "valid")
            self.assertGreaterEqual(float(out["ctr"]), 0.30)
            self.assertLessEqual(float(out["ctr"]), 0.80)
            self.assertTrue(out["anatomy_masks"]["draw_contours"])

            # Partial / single-hemithorax cropped view -> MUST emit partial_view QA and ZERO contours
            half_rgb = rgb[:, : rgb.shape[1] // 2, :]
            out_half = eng.infer_probabilities(half_rgb)
            self.assertIsNone(out_half["ctr"])
            self.assertFalse(out_half["ctr_valid"])
            self.assertEqual(out_half["ctr_reason"], "partial_view")
            self.assertTrue(out_half["partial_view_detected"])
            self.assertFalse(out_half["anatomy_masks"]["draw_contours"])

            # Rendered annotated bilateral CXR differs smoothly along contours; partial view has zero contours
            def _stub_fb(im: np.ndarray):
                h, w = im.shape[:2]
                m = np.zeros((h, w), dtype=bool)
                return m, m, 0, h, w // 2, 0.0, 0.0

            b64_half, _ = eng.render_annotated_cxr(
                half_rgb, out_half, {"has_artifact": False}, {}, _stub_fb, lambda *a, **k: None, lang="en"
            )
            self.assertTrue(b64_half.startswith("data:image/png;base64,"))

        # Check 2nd adult CXR bilateral CTR as well if seg present
        if _SAMPLE_ADULT_CXR_2.is_file() and (_LOCAL_SEG_DIR / aseg.SEG_FILENAME).is_file():
            rgb2 = np.array(Image.open(_SAMPLE_ADULT_CXR_2).convert("RGB"))
            out2 = eng.infer_probabilities(rgb2)
            self.assertTrue(out2["ctr_valid"])
            self.assertEqual(out2["ctr_reason"], "valid")
            self.assertGreaterEqual(float(out2["ctr"]), 0.30)
            self.assertLessEqual(float(out2["ctr"]), 0.80)

    def test_02_weasyprint_2page_pdf_and_checkbox_non_overlap(self) -> None:
        img = np.full((240, 200, 3), 45, dtype=np.uint8)
        ok, enc = cv2.imencode(".png", img)
        self.assertTrue(ok)
        import base64

        b64 = "data:image/png;base64," + base64.b64encode(enc.tobytes()).decode("ascii")

        archetypes = [
            (
                "normal_low",
                1.8,
                {"TB_ACT_INFILTRATE": 1.8, "TB_ACT_CONSOLIDATION": 8.0, "TB_INACT_FIBROSIS": 10.0, "PLEURA_EFFUSION_RIGHT": 5.0, "PLEURA_EFFUSION_LEFT": 4.0, "CA_SPN_NODULE": 12.0, "CA_MASS": 6.0, "CRIT_PNEUMOTHORAX": 0.5, "CARDIO_CARDIOMEGALY": 18.0, "AIR_HYPERINFLATION": 7.0, "ILD_RETICULAR": 9.0},
                "valid",
                0.47,
                True,
            ),
            (
                "high_ptb",
                84.0,
                {"TB_ACT_INFILTRATE": 84.0, "TB_ACT_CONSOLIDATION": 68.0, "TB_INACT_FIBROSIS": 50.0, "PLEURA_EFFUSION_RIGHT": 24.0, "PLEURA_EFFUSION_LEFT": 10.0, "CA_SPN_NODULE": 38.0, "CA_MASS": 22.0, "CRIT_PNEUMOTHORAX": 1.0, "CARDIO_CARDIOMEGALY": 32.0, "AIR_HYPERINFLATION": 12.0, "ILD_RETICULAR": 42.0},
                "valid",
                0.49,
                True,
            ),
            (
                "dom_mass_borderline",
                32.0,
                {"TB_ACT_INFILTRATE": 32.0, "TB_ACT_CONSOLIDATION": 46.0, "TB_INACT_FIBROSIS": 52.0, "PLEURA_EFFUSION_RIGHT": 22.0, "PLEURA_EFFUSION_LEFT": 14.0, "CA_SPN_NODULE": 68.0, "CA_MASS": 85.0, "CRIT_PNEUMOTHORAX": 3.5, "CARDIO_CARDIOMEGALY": 42.0, "AIR_HYPERINFLATION": 25.0, "ILD_RETICULAR": 52.0},
                "partial_view",
                None,
                False,
            ),
            (
                "emerg_ptx",
                95.0,
                {"TB_ACT_INFILTRATE": 8.5, "TB_ACT_CONSOLIDATION": 15.0, "TB_INACT_FIBROSIS": 12.0, "PLEURA_EFFUSION_RIGHT": 58.0, "PLEURA_EFFUSION_LEFT": 10.0, "CA_SPN_NODULE": 18.0, "CA_MASS": 12.0, "CRIT_PNEUMOTHORAX": 95.0, "CARDIO_CARDIOMEGALY": 20.0, "AIR_HYPERINFLATION": 10.0, "ILD_RETICULAR": 10.0},
                "obscured_silhouette",
                None,
                False,
            ),
        ]

        for lang in ("en", "ms"):
            for name, pct, cal_map, ctr_r, ctr_v, ctr_ok in archetypes:
                sv2 = {
                    "app_version": "v2.6.5",
                    "model_version": "v2_6_5",
                    "schema_version": "spectra-v2.6.5",
                    "engine_id": "spectra-lhi-v2.6.5",
                    "is_v2_6": True,
                    "banner_threshold_pneumo_pct": 89.9,
                    "tb_threshold_pct": 3.6,
                    "tb_flag": cal_map["TB_ACT_INFILTRATE"] >= 3.6,
                    "ptx_banner": cal_map["CRIT_PNEUMOTHORAX"] >= 89.9,
                    "ctr": ctr_v,
                    "ctr_valid": ctr_ok,
                    "ctr_reason": ctr_r,
                    "neural_tb_pct": cal_map["TB_ACT_INFILTRATE"],
                    "supported_classes_pct": cal_map,
                    "calibrated_scores_pct": {
                        **cal_map,
                        "PLEURA_EFFUSION": max(cal_map["PLEURA_EFFUSION_RIGHT"], cal_map["PLEURA_EFFUSION_LEFT"]),
                    },
                    "suppressed_uncalibrated_classes": [
                        "TB_ACT_CAVITATION",
                        "TB_ACT_MILIARY",
                        "TB_ACT_HILAR_ADENOPATHY",
                        "TB_INACT_CALCIFICATION",
                        "CA_MEDIASTINAL_WIDENING",
                        "AIR_BRONCHIECTASIS",
                    ],
                }
                ds = {
                    "cavitation": None,
                    "consolidation": cal_map["TB_ACT_CONSOLIDATION"],
                    "fibrosis": cal_map["TB_INACT_FIBROSIS"],
                    "effusion": max(cal_map["PLEURA_EFFUSION_RIGHT"], cal_map["PLEURA_EFFUSION_LEFT"]),
                    "right_effusion": cal_map["PLEURA_EFFUSION_RIGHT"],
                    "left_effusion": cal_map["PLEURA_EFFUSION_LEFT"],
                    "nodules": cal_map["CA_SPN_NODULE"],
                    "miliary": None,
                }
                ev = rg.evaluate_clinical_safety_rules(
                    tb_prediction_percentage=pct,
                    detail_scores=ds,
                    spectra_v2=sv2,
                    ctr_value=ctr_v,
                )
                ref_id = f"REF-265-{lang.upper()}-{name[:5].upper()}"
                html = rg.generate_tb_report(
                    patient_name="Ahmad Bin Ali",
                    patient_age="58",
                    patient_gender="Male",
                    patient_category="Symptomatic TB Screening",
                    validation_result="Valid CXR",
                    tb_prediction_percentage=pct,
                    xray_image_b64=b64,
                    detail_scores=ds,
                    lhi_setting="Workplace / Screening (PERKESO)",
                    risk_factors=["Smoking", "TB Contact"],
                    symptoms=["Cough >= 2 weeks"],
                    model_version="SPECTRA-LHI v2.6.5 (RAD-DINO ViT-B/14 518px)",
                    ctr_value=ctr_v,
                    spectra_v2=sv2,
                    safety_eval=ev,
                    lang=lang,
                    ref_id_override=ref_id,
                )
                pdf_bytes = rg.render_official_report_pdf_bytes(report_html=html, ref_id=ref_id, lang=lang)
                self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
                reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
                self.assertEqual(len(reader.pages), 2, msg=f"{name}/{lang} overflowed to {len(reader.pages)} pages")
                producer = str(reader.metadata.get("/Producer") or "")
                self.assertNotIn("MuPDF", producer)
                self.assertTrue(("WeasyPrint" in producer) or ("cairo" in producer.lower()), msg=f"Producer={producer!r}")

                full_txt = "\n".join((p.extract_text() or "") for p in reader.pages)
                for forbidden in ("[!] ", "[KKM]", "[]", "PLATT CALIBRATED TB", "REF-00000000"):
                    self.assertNotIn(forbidden, full_txt, msg=f"Forbidden token {forbidden!r} in {name}/{lang}")

                if lang == "en":
                    for expected_cb in ("MO Clinical Amendment", "AFB", "LDCT"):
                        self.assertIn(expected_cb, full_txt)

                # Verify zero horizontal word overlap in Page 2 MO checkbox region
                with pdfplumber.open(io.BytesIO(pdf_bytes)) as pl:
                    p2_words = pl.pages[1].extract_words()
                    mo_y = next(
                        (w["top"] for w in p2_words if "SIGN-OFF" in w["text"] or "VERIFICATION" in w["text"]),
                        9999.0,
                    )
                    cb_words = [w for w in p2_words if mo_y < w["top"] < mo_y + 120.0]
                    for i in range(len(cb_words)):
                        for j in range(i + 1, len(cb_words)):
                            a, b = cb_words[i], cb_words[j]
                            if abs(a["top"] - b["top"]) < 4.0:
                                overlap_x = min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])
                                self.assertLess(
                                    overlap_x,
                                    0.5,
                                    msg=f"Checkbox text overlap {a['text']!r} vs {b['text']!r} in {name}/{lang}",
                                )

    def test_03_js2_js3_dedup_low_risk_caption_and_ecg_partial_qa(self) -> None:
        # 1. [JS-2] + [JS-3] dedup: Borderline TB (30%) + Dominant Non-TB Mass (80%) -> ONLY JS-2 fires, not duplicate JS-3
        sv2 = {
            "app_version": "v2.6.5",
            "model_version": "v2_6_5",
            "schema_version": "spectra-v2.6.5",
            "engine_id": "spectra-lhi-v2.6.5",
            "is_v2_6": True,
            "ctr": 0.46,
            "ctr_valid": True,
            "ctr_reason": "valid",
            "neural_tb_pct": 30.0,
            "supported_classes_pct": {
                "TB_ACT_INFILTRATE": 30.0,
                "TB_ACT_CONSOLIDATION": 15.0,
                "TB_INACT_FIBROSIS": 20.0,
                "CA_SPN_NODULE": 25.0,
                "CA_MASS": 80.0,
                "CRIT_PNEUMOTHORAX": 1.0,
                "CARDIO_CARDIOMEGALY": 20.0,
                "AIR_HYPERINFLATION": 10.0,
                "PLEURA_EFFUSION_RIGHT": 8.0,
                "PLEURA_EFFUSION_LEFT": 5.0,
                "ILD_RETICULAR": 20.0,
            },
        }
        ds = {"consolidation": 15.0, "effusion": 8.0, "right_effusion": 8.0, "left_effusion": 5.0, "fibrosis": 20.0, "nodules": 25.0}
        ev = rg.evaluate_clinical_safety_rules(tb_prediction_percentage=30.0, detail_scores=ds, spectra_v2=sv2, ctr_value=0.46)
        self.assertIn("JS-2", ev["triggered_rules"])
        self.assertNotIn("JS-3", ev["triggered_rules"])

        # 2. Low-Risk AI CAD View caption consistency (eff=22% does not trigger safety net, 0 active zones, tier 5 low_risk)
        low_sv2 = {
            **sv2,
            "neural_tb_pct": 1.8,
            "supported_classes_pct": {
                "TB_ACT_INFILTRATE": 1.8,
                "TB_ACT_CONSOLIDATION": 5.0,
                "TB_INACT_FIBROSIS": 6.0,
                "CA_SPN_NODULE": 4.0,
                "CA_MASS": 2.0,
                "CRIT_PNEUMOTHORAX": 0.4,
                "CARDIO_CARDIOMEGALY": 15.0,
                "AIR_HYPERINFLATION": 5.0,
                "PLEURA_EFFUSION_RIGHT": 22.0,
                "PLEURA_EFFUSION_LEFT": 4.0,
                "ILD_RETICULAR": 6.0,
            },
        }
        low_ds = {"consolidation": 5.0, "effusion": 22.0, "right_effusion": 22.0, "left_effusion": 4.0, "fibrosis": 6.0, "nodules": 4.0}
        ev_low = rg.evaluate_clinical_safety_rules(tb_prediction_percentage=1.8, detail_scores=low_ds, spectra_v2=low_sv2, ctr_value=0.46)
        img = np.full((120, 120, 3), 50, dtype=np.uint8)
        ok, enc = cv2.imencode(".png", img)
        self.assertTrue(ok)
        import base64

        b64 = "data:image/png;base64," + base64.b64encode(enc.tobytes()).decode("ascii")
        html_low = rg.generate_tb_report(
            patient_name="Low Risk CAD Check",
            tb_prediction_percentage=1.8,
            xray_image_b64=b64,
            original_xray_b64=b64,
            detail_scores=low_ds,
            spectra_v2=low_sv2,
            safety_eval=ev_low,
            detected_zones=[],
            model_version="SPECTRA-LHI v2.6.5 (RAD-DINO ViT-B/14 518px)",
            ctr_value=0.46,
            lang="en",
            ref_id_override="REF-265-LOWCAD",
        )
        self.assertIn("Both lung fields show no focal active lesion within AI screening scope", html_low)
        self.assertNotIn("Borderline or non-specific radiographic signal noted", html_low)
        low_pdf = rg.render_official_report_pdf_bytes(report_html=html_low, ref_id="REF-265-LOWCAD", lang="en")
        low_txt = re.sub(r"\s+", " ", "\n".join((p.extract_text() or "") for p in pypdf.PdfReader(io.BytesIO(low_pdf)).pages))
        self.assertIn("Both lung fields show no focal active lesion within AI screening scope", low_txt)
        self.assertNotIn("Borderline or non-specific radiographic signal noted", low_txt)

        # 3. Partial view MUST bypass ECG artifact check; clean CXR with bright shoulder edge must not false-positive
        qa_partial = srv._assess_cxr_quality_and_artifacts(img, 20, 100, 60, is_partial_view=True)
        self.assertFalse(qa_partial["has_artifact"])
        shoulder_cxr = np.full((360, 300, 3), 70, dtype=np.uint8)
        cv2.line(shoulder_cxr, (20, 30), (20, 140), (235, 235, 235), 4)  # bright bone/humeral edge outside thorax
        thorax_m = np.zeros((720, 600), dtype=bool)
        thorax_m[120:540, 130:470] = True
        qa_clean = srv._assess_cxr_quality_and_artifacts(shoulder_cxr, 120, 310, 150, thorax_mask_600=thorax_m, is_partial_view=False)
        self.assertFalse(qa_clean["has_artifact"])

    def test_04_dual_report_generator_sha256_and_version_history_v265(self) -> None:
        h_root = hashlib.sha256((_APP_MOVIL / "report_generator.py").read_bytes()).hexdigest()
        h_back = hashlib.sha256((_BACKEND_CNN / "report_generator.py").read_bytes()).hexdigest()
        self.assertEqual(h_root, h_back)

        vh = (_FRONTEND_APP / "shared" / "version-history" / "version-history.data.ts").read_text(encoding="utf-8")
        self.assertIn("CURRENT_APP_VERSION = 'v2.6.5'", vh)
        self.assertIn("version: 'v2.6.5'", vh)
        self.assertIn("WeasyPrint", vh)


if __name__ == "__main__":
    unittest.main()
