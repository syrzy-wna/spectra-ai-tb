"""Adversarial real-PDF & end-to-end clinical integrity tests for SPECTRA-LHI v2.6.4."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys
import unittest

import numpy as np
import pymupdf

REPO_ROOT = Path(__file__).resolve().parents[3]
DL_ROOT = REPO_ROOT / "deep-learning"
V2_6_DIR = DL_ROOT / "spectra-lhi-v2_6"
APP_MOVIL = REPO_ROOT / "app-movil"
BACKEND_CNN = APP_MOVIL / "backend-cnn"
FRONTEND_APP = APP_MOVIL / "frontend" / "src" / "app"
LOCAL_BUNDLE_DIR = V2_6_DIR / "local_release_v2_6_1"

for _p in (str(V2_6_DIR), str(DL_ROOT), str(APP_MOVIL), str(BACKEND_CNN)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _bootstrap_v2_6 as _v26_boot  # noqa: F401, E402
import raddino_v2_6_engine as r26  # noqa: E402
import report_generator as rg  # noqa: E402


def _make_v264_case(
    *,
    ref_id: str,
    ptb: float = 0.3,
    con: float = 1.0,
    fib: float = 2.0,
    ild: float = 1.5,
    spn: float = 1.0,
    mass: float = 1.0,
    cardio: float = 3.0,
    ptx: float = 0.5,
    hyper: float = 1.0,
    eff_r: float = 1.0,
    eff_l: float = 0.8,
    saliency: float = 25.0,
    wo_detected: bool = False,
    lang: str = "en",
) -> tuple[str, bytes, list[str], dict]:
    eff = max(eff_r, eff_l)
    supported = {
        "TB_ACT_INFILTRATE": ptb,
        "TB_ACT_CONSOLIDATION": con,
        "TB_INACT_FIBROSIS": fib,
        "CA_SPN_NODULE": spn,
        "CA_MASS": mass,
        "CARDIO_CARDIOMEGALY": cardio,
        "CRIT_PNEUMOTHORAX": ptx,
        "AIR_HYPERINFLATION": hyper,
        "ILD_RETICULAR": ild,
        "PLEURA_EFFUSION_RIGHT": eff_r,
        "PLEURA_EFFUSION_LEFT": eff_l,
    }
    sv2 = {
        "app_version": "v2.6.4",
        "model_version": "v2_6_4",
        "schema_version": "spectra-v2.6.4",
        "engine_id": "spectra-lhi-v2.6.4",
        "is_v2_6": True,
        "ctr": None,
        "ctr_valid": False,
        "ctr_reason": "not_applicable_raddino",
        "neural_tb_pct": ptb,
        "tb_flag": ptb >= 3.6,
        "ptx_banner": ptx >= 89.9,
        "tb_threshold_pct": 3.6,
        "banner_threshold_pneumo_pct": 89.9,
        "right_effusion_pct": eff_r,
        "left_effusion_pct": eff_l,
        "v2_effusion_side": "None" if eff < 20.0 else ("Right (Kanan)" if eff_r >= eff_l else "Left (Kiri)"),
        "unilateral_whiteout_detected": wo_detected,
        "unilateral_whiteout_side": "Left (Kiri)" if wo_detected else "None",
        "unilateral_whiteout_pct": 78.0 if wo_detected else 0.0,
        "supported_classes_pct": supported,
        "untrained_classes_excluded": sorted(rg.get_v2_6_uncalibrated_classes()),
    }
    ds = {
        "effusion": eff,
        "right_effusion": eff_r,
        "left_effusion": eff_l,
        "consolidation": con,
        "cavitation": None,
        "fibrosis": fib,
        "nodules": spn,
        "miliary": None,
    }
    zones = [{"zone": "Paru-paru Kanan (Zon Atas/Apikal)", "confidence": saliency}] if saliency >= 40.0 else []
    overall_pct = eff if (eff >= 35.0 and eff > ptb and ptb < 50.0) else ptb
    ev = rg.evaluate_clinical_safety_rules(
        tb_prediction_percentage=overall_pct,
        detail_scores=ds,
        spectra_v2=sv2,
        detected_zones=zones,
    )
    sv2["safety_banners"] = list(ev.get("safety_banners") or [])
    sv2["triggered_rules"] = list(ev.get("triggered_rules") or [])
    hl = rg.resolve_v2_6_headline(sv2, ds, ev, overall_pct)
    html = rg.generate_tb_report(
        patient_name="Clinical QA Test",
        patient_age="58 Tahun",
        patient_gender="Lelaki",
        patient_category="Symptomatic Screening",
        validation_result="Valid CXR",
        tb_prediction_percentage=overall_pct,
        detail_scores=ds,
        spectra_v2=sv2,
        model_version="SPECTRA-LHI v2.6.4 (RAD-DINO ViT-B/14 518px)",
        ctr_value=None,
        bayes_info={
            "calibration_method": "RAD-DINO Temperature Scaling (Parametric) + Bayes Prior Shift (val_prev=5.6%)",
            "setting_profile": "Health Facility",
            "assumed_prevalence_pct": 8.0,
            "platt_balanced_pct": ptb,
            "posterior_ppv_pct": round(min(99.0, ptb * 1.4), 1),
        },
        detected_zones=zones,
        safety_eval=ev,
        lang=lang,
        ref_id_override=ref_id,
    )
    pdf_bytes = rg.render_official_report_pdf_bytes(report_html=html, ref_id=ref_id, lang=lang)
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    pages_txt = [page.get_text("text") for page in doc]
    doc.close()
    return html, pdf_bytes, pages_txt, {"ev": ev, "hl": hl, "sv2": sv2}


class TestV264ClinicalIntegrity(unittest.TestCase):
    def _assert_universal_pdf_invariants(self, pdf_bytes: bytes, pages_txt: list[str], ref_id: str) -> str:
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        self.assertEqual(len(pages_txt), 2, msg="Official report PDF must remain strictly 2 pages")
        full_txt = "\n".join(pages_txt)
        self.assertIn(ref_id, pages_txt[0])
        self.assertIn(ref_id, pages_txt[1])
        self.assertNotIn("REF-00000000", full_txt)
        self.assertNotIn("Report content unavailable", full_txt)
        self.assertNotIn("PLATT", full_txt.upper())
        self.assertIn("CALIBRATED TB (TEMP)", full_txt.upper())
        self.assertNotIn("[FS-1]", full_txt)
        self.assertNotIn("Not Computed - Not Computed", full_txt)
        self.assertNotIn("Not Computed (Not Computed)", full_txt)
        self.assertIn("v2.6.4", full_txt)
        self.assertNotIn("[ ] Concur", full_txt)
        self.assertNotIn("[ ] Setuju", full_txt)
        return full_txt

    def test_01_six_archetypes_real_pdf_text_extraction_and_invariants(self) -> None:
        # Archetype 1: Normal Clean CXR (TB 0.3%, all < 17%)
        _, pdf1, p1, meta1 = _make_v264_case(
            ref_id="REF-26400001", ptb=0.3, con=2.1, fib=4.5, ild=4.5, spn=3.2, mass=1.5, cardio=12.0, ptx=0.4, hyper=5.0, eff_r=1.2, eff_l=0.8, saliency=72.0
        )
        t1 = self._assert_universal_pdf_invariants(pdf1, p1, "REF-26400001")
        self.assertIn("Low Risk / No Active PTB Detected", t1)
        self.assertNotIn("[JS-1]", t1)
        self.assertNotIn("[BS-1]", t1)
        self.assertNotIn("JS-1", meta1["ev"]["triggered_rules"])

        # Archetype 2: High-Risk Active PTB (TB 86.0%)
        _, pdf2, p2, meta2 = _make_v264_case(
            ref_id="REF-26400002", ptb=86.0, con=45.0, fib=22.0, ild=18.0, spn=14.0, eff_r=18.0
        )
        t2 = self._assert_universal_pdf_invariants(pdf2, p2, "REF-26400002")
        self.assertEqual(meta2["hl"]["priority_tier"], 2)
        self.assertIn("High-Risk Active Pulmonary TB Suspected", t2)

        # Archetype 3: Apical Lung Cancer / Pancoast (TB 8.9%, SPN 39.0%, Mass 20.0%, conflicting raw Fibrosis 5.9% vs ILD 19.4%)
        _, pdf3, p3, meta3 = _make_v264_case(
            ref_id="REF-24709204", ptb=8.9, spn=39.0, mass=20.0, fib=5.9, ild=19.4, con=6.0, eff_r=2.0, saliency=75.0
        )
        t3 = self._assert_universal_pdf_invariants(pdf3, p3, "REF-24709204")
        self.assertEqual(meta3["hl"]["priority_tier"], 3)
        self.assertIn("Nodule / Mass", t3)
        self.assertNotIn("Active Pulmonary TB Screening Positive", t3)
        self.assertIn("Borderline TB Signal (8.9%", t3)
        self.assertIn("Low-Dose CT (LDCT)", t3)

        # Exact cross-section Fibrosis % parity check (5.9% vs 19.4% unified -> 19.4% on Page 1 & 2, 5.9% absent!)
        m_tile = re.search(r"FIBROSIS\s+(\d+\.\d+%)", p3[0])
        self.assertIsNotNone(m_tile, msg=f"Missing FIBROSIS tile in Page 1: {p3[0]}")
        self.assertEqual(m_tile.group(1), "19.4%")
        m_chip = re.search(r"Fibrosis / Reticular Scarring:\s*(\d+\.\d+%)", p3[0])
        self.assertIsNotNone(m_chip, msg="Missing Fibrosis / Reticular Scarring 8-class row in Page 1")
        self.assertEqual(m_chip.group(1), "19.4%")
        self.assertNotIn("5.9%", t3)

        # Archetype 4: Pneumonia / Consolidation (TB 9.4%, Consolidation 34.9%, SPN 35.3%, Fibrosis 29.7%, ILD 25.8%)
        _, pdf4, p4, meta4 = _make_v264_case(
            ref_id="REF-13342543", ptb=9.4, con=34.9, spn=35.3, fib=29.7, ild=25.8, saliency=68.0
        )
        t4 = self._assert_universal_pdf_invariants(pdf4, p4, "REF-13342543")
        self.assertEqual(meta4["hl"]["priority_tier"], 3)
        self.assertIn("Nodule / Mass", t4)
        self.assertNotIn("Active Pulmonary TB Screening Positive", t4)
        self.assertIn("Borderline TB Signal (9.4%", t4)
        self.assertIn("29.7%", p4[0])
        self.assertIn("29.7%", p4[1])
        self.assertNotIn("25.8%", t4)

        # Archetype 5: Isolated Borderline TB (TB 7.5%, all non-TB < 15%)
        _, pdf5, p5, meta5 = _make_v264_case(
            ref_id="REF-26400005", ptb=7.5, con=11.0, fib=8.0, ild=6.0, spn=9.0, eff_r=4.0
        )
        t5 = self._assert_universal_pdf_invariants(pdf5, p5, "REF-26400005")
        self.assertEqual(meta5["hl"]["priority_tier"], 4)
        self.assertIn("Indeterminate / Borderline TB Triage", t5)
        self.assertNotIn("Active Pulmonary TB Screening Positive", t5)

        # Archetype 6: Emergency Pneumothorax (PTX 99.1%, Effusion 53.3%, TB 0.6%)
        _, pdf6, p6, meta6 = _make_v264_case(
            ref_id="REF-26400006", ptb=0.6, ptx=99.1, eff_r=53.3, eff_l=10.0, saliency=80.0
        )
        t6 = self._assert_universal_pdf_invariants(pdf6, p6, "REF-26400006")
        self.assertEqual(meta6["hl"]["priority_tier"], 1)
        self.assertIn("BS-1", meta6["ev"]["triggered_rules"])
        self.assertNotIn("JS-1", meta6["ev"]["triggered_rules"])
        self.assertIn("EMERGENCY: Suspected Pneumothorax", t6)

        # Extra JS-1 suppression check on JS-5 white-out (with 42% Consolidation + 75% saliency)
        _, pdf_wo, p_wo, meta_wo = _make_v264_case(
            ref_id="REF-26400007", ptb=1.0, con=42.0, eff_l=15.0, saliency=75.0, wo_detected=True
        )
        self._assert_universal_pdf_invariants(pdf_wo, p_wo, "REF-26400007")
        self.assertIn("JS-5", meta_wo["ev"]["triggered_rules"])
        self.assertNotIn("JS-1", meta_wo["ev"]["triggered_rules"])

    def test_02_dual_report_generator_sha256_and_frontend_v264_parity(self) -> None:
        h_root = hashlib.sha256((APP_MOVIL / "report_generator.py").read_bytes()).hexdigest()
        h_back = hashlib.sha256((BACKEND_CNN / "report_generator.py").read_bytes()).hexdigest()
        self.assertEqual(h_root, h_back)

        vh_data = (FRONTEND_APP / "shared" / "version-history" / "version-history.data.ts").read_text(encoding="utf-8")
        home_ts = (FRONTEND_APP / "home" / "home.page.ts").read_text(encoding="utf-8")
        home_html = (FRONTEND_APP / "home" / "home.page.html").read_text(encoding="utf-8")
        self.assertIn("CURRENT_APP_VERSION = 'v2.6.4'", vh_data)
        self.assertNotIn("[FS-1]", home_ts)
        self.assertNotIn("[FS-1]", home_html)
        self.assertNotIn("Calibrated TB (Platt)", home_ts)
        self.assertIn("getPrimarySubnote()", home_html)

    def test_03_frozen_v261_weights_cpu_forward_pass_unchanged(self) -> None:
        weights_file = LOCAL_BUNDLE_DIR / "best_v2_6_merged.pt"
        if not weights_file.is_file():
            self.skipTest("local_release_v2_6_1/best_v2_6_merged.pt not present")
        eng = r26.RadDinoV26Engine(local_dir=LOCAL_BUNDLE_DIR)
        self.assertTrue(eng.model_sha256_short.startswith("649ad18ca6f9"))
        self.assertEqual(eng.app_version, "v2.6.4")
        img = np.full((512, 512, 3), 110, dtype=np.uint8)
        out = eng.infer_probabilities(img)
        self.assertEqual(len(out["safe_probs"]), 17)
        self.assertEqual(out["attn_map_37x37"].shape, (37, 37))
        self.assertIn("calibrated_scores_pct", out)
        self.assertEqual(
            out["calibrated_scores_pct"]["TB_INACT_FIBROSIS"],
            out["detail_scores"]["fibrosis"],
        )


if __name__ == "__main__":
    unittest.main()
