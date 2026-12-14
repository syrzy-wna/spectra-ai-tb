"""Adversarial QA regression suite for SPECTRA-LHI v2.6.2 clinical safety & UI audit fixes (P0-1..P1-8)."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import pymupdf

REPO_ROOT = Path(__file__).resolve().parents[3]
DL_ROOT = REPO_ROOT / "deep-learning"
V2_6_DIR = DL_ROOT / "spectra-lhi-v2_6"
BACKEND_CNN = REPO_ROOT / "app-movil" / "backend-cnn"
FRONTEND_APP = REPO_ROOT / "app-movil" / "frontend" / "src" / "app"
LOCAL_BUNDLE_DIR = V2_6_DIR / "local_release_v2_6_1"

for _p in (str(V2_6_DIR), str(DL_ROOT), str(BACKEND_CNN), str(REPO_ROOT / "app-movil")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _bootstrap_v2_6 as _v26_boot  # noqa: F401, E402
import raddino_v2_6_engine as r26  # noqa: E402
import report_generator as rg  # noqa: E402
from shadow_v2_6_engine import ShadowV26Engine  # noqa: E402


def _make_v26_payload(
    *,
    ptb: float = 0.8,
    ptx: float = 1.0,
    eff_r: float = 1.0,
    eff_l: float = 0.5,
    mass: float = 1.5,
    fib: float = 3.0,
    spn: float = 2.0,
    con: float = 2.0,
    cardio: float = 5.0,
    hyper: float = 2.0,
    ild: float = 2.0,
    tb_flag: bool = False,
    wo_detected: bool = False,
    wo_side: str = "None",
    wo_pct: float = 0.0,
) -> tuple[dict, dict, float]:
    eff_max = max(eff_r, eff_l)
    overall = eff_max if (eff_max >= 35.0 and eff_max > ptb and ptb < 50.0) else ptb
    sup = {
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
        "app_version": "v2.6.2",
        "model_version": "v2_6_2",
        "schema_version": "spectra-v2.6.2",
        "engine_id": "spectra-lhi-v2.6.2",
        "is_v2_6": True,
        "banner_threshold_pneumo_pct": 89.9,
        "tb_threshold_pct": 3.6,
        "tb_flag": tb_flag or (ptb >= 3.6),
        "ptx_banner": ptx >= 89.9,
        "ctr": None,
        "ctr_valid": False,
        "ctr_reason": "not_applicable_raddino",
        "neural_tb_pct": ptb,
        "primary_risk_driver": "non_tb_effusion" if overall != ptb else "tb",
        "right_effusion_pct": eff_r,
        "left_effusion_pct": eff_l,
        "unilateral_whiteout_detected": wo_detected,
        "unilateral_whiteout_side": wo_side,
        "unilateral_whiteout_pct": wo_pct,
        "supported_classes_pct": sup,
    }
    ds = {
        "consolidation": con,
        "effusion": eff_max,
        "right_effusion": eff_r,
        "left_effusion": eff_l,
        "fibrosis": fib,
        "nodules": spn,
    }
    return sv2, ds, overall


def _make_synthetic_cxr(whiteout_side: str | None = None) -> np.ndarray:
    """Create 512x512 thoracic image; optionally white-out one full hemithorax."""
    img = np.zeros((512, 512, 3), dtype=np.uint8)
    # Symmetrical dark aerated lungs (intensity ~70) separated by bright spine/mediastinum (~195)
    img[56:456, 48:464, :] = 120
    img[72:430, 62:222, :] = 70   # right lung field
    img[72:430, 290:450, :] = 70  # left lung field
    img[65:445, 222:290, :] = 195 # mediastinum / spine
    # Subtle heart shadow in left lower zone for normal scan realism
    cv2.ellipse(img, (295, 345), (42, 48), 0, 0, 360, (135, 135, 135), -1)
    if whiteout_side == "right":
        img[72:430, 62:222, :] = 225
    elif whiteout_side == "left":
        img[72:430, 290:450, :] = 225
    return img


class TestSpectraV262AuditFixes(unittest.TestCase):
    def test_01_p02_bs1_bound_strictly_to_89_9(self) -> None:
        # PTX 48.5% (V26-21) & 87.9% (V26-13) MUST NOT fire BS-1; MUST escalate via JS-3
        for ptx_val in (48.5, 87.9):
            sv2, ds, overall = _make_v26_payload(ptb=0.9, ptx=ptx_val)
            # Even if caller omits banner_threshold_pneumo_pct, locked v2.6 YAML 89.9% MUST enforce!
            del sv2["banner_threshold_pneumo_pct"]
            ev = rg.evaluate_clinical_safety_rules(
                tb_prediction_percentage=overall,
                detail_scores=ds,
                spectra_v2=sv2,
            )
            self.assertNotIn("BS-1", ev["triggered_rules"], msg=f"BS-1 falsely fired at PTX={ptx_val}%")
            self.assertIn("JS-3", ev["triggered_rules"], msg=f"JS-3 missed at PTX={ptx_val}%")
            self.assertFalse(ev["has_emergency_banner"])

        # PTX >= 89.9% MUST fire BS-1
        for ptx_hi in (89.9, 99.7):
            sv2, ds, overall = _make_v26_payload(ptb=1.2, ptx=ptx_hi)
            ev = rg.evaluate_clinical_safety_rules(
                tb_prediction_percentage=overall,
                detail_scores=ds,
                spectra_v2=sv2,
            )
            self.assertIn("BS-1", ev["triggered_rules"], msg=f"BS-1 failed at PTX={ptx_hi}%")
            self.assertTrue(ev["has_emergency_banner"])

    def test_02_p03_deterministic_five_tier_headline_priority(self) -> None:
        # Tier 1: PTX 99.7% vs Effusion 53.3% -> Emergency PTX headline
        sv2, ds, overall = _make_v26_payload(ptb=40.0, ptx=99.7, eff_r=53.3, tb_flag=True)
        ev = rg.evaluate_clinical_safety_rules(overall, ds, sv2)
        hl1 = rg.resolve_v2_6_headline(sv2, ds, ev, overall)
        self.assertEqual(hl1["priority_tier"], 1)
        self.assertIn("Pneumothorax", hl1["headline_en"])
        self.assertIn("99.7%", hl1["headline_en"])

        # Tier 2: High-Risk Active PTB >= 50.0% (55.0%) beats non-TB class (Effusion 50.0%)
        sv2, ds, overall = _make_v26_payload(ptb=55.0, eff_r=50.0, tb_flag=True)
        ev = rg.evaluate_clinical_safety_rules(overall, ds, sv2)
        hl2 = rg.resolve_v2_6_headline(sv2, ds, ev, overall)
        self.assertEqual(hl2["priority_tier"], 2)
        self.assertIn("Active Pulmonary TB", hl2["headline_en"])

        # Tier 3: Borderline TB (12.0%) WITH Higher Non-TB Effusion 50.0% -> Effusion primary headline + Borderline TB Signal subnote
        sv2, ds, overall = _make_v26_payload(ptb=12.0, eff_r=50.0, tb_flag=True)
        ev = rg.evaluate_clinical_safety_rules(overall, ds, sv2)
        hl2b = rg.resolve_v2_6_headline(sv2, ds, ev, overall)
        self.assertEqual(hl2b["priority_tier"], 3)
        self.assertIn("Pleural Effusion", hl2b["headline_en"])
        self.assertIn("Borderline TB Signal (12.0%", hl2b["sub_note_en"])

        # Tier 5a (Non-TB High >= 40%, Low TB < 3.6%): Mass 92.3% vs Effusion 41.5% -> Mass 92.3% wins
        sv2, ds, overall = _make_v26_payload(ptb=1.1, mass=92.3, eff_r=41.5)
        ev = rg.evaluate_clinical_safety_rules(overall, ds, sv2)
        hl3 = rg.resolve_v2_6_headline(sv2, ds, ev, overall)
        self.assertEqual(hl3["priority_tier"], 5)
        self.assertEqual(hl3["priority_subtier"], "nontb_high")
        self.assertIn("Mass", hl3["headline_en"])
        self.assertIn("92.3%", hl3["headline_en"])

        # Tier 5a (Non-TB High >= 40%, Low TB < 3.6%): Fibrosis 95.3% vs Effusion 70.1% -> Fibrosis 95.3% wins
        sv2, ds, overall = _make_v26_payload(ptb=1.5, fib=95.3, eff_r=70.1)
        ev = rg.evaluate_clinical_safety_rules(overall, ds, sv2)
        hl3b = rg.resolve_v2_6_headline(sv2, ds, ev, overall)
        self.assertEqual(hl3b["priority_tier"], 5)
        self.assertEqual(hl3b["priority_subtier"], "nontb_high")
        self.assertIn("Fibrosis", hl3b["headline_en"])
        self.assertIn("95.3%", hl3b["headline_en"])

        # Tier 5b: Safety-net JS-5 white-out with all scores < 40% & PTB < 3.6%
        sv2, ds, overall = _make_v26_payload(ptb=0.7, wo_detected=True, wo_side="Left (Kiri)", wo_pct=78.4)
        ev = rg.evaluate_clinical_safety_rules(overall, ds, sv2)
        hl4 = rg.resolve_v2_6_headline(sv2, ds, ev, overall)
        self.assertEqual(hl4["priority_tier"], 5)
        self.assertEqual(hl4["priority_subtier"], "safety_net")
        self.assertIn("Clinical Safety Review Required", hl4["headline_en"])

        # Tier 5c: Clean low-risk -> Low Risk / No Active PTB Detected (AI Scope)
        sv2, ds, overall = _make_v26_payload(ptb=0.8)
        ev = rg.evaluate_clinical_safety_rules(overall, ds, sv2)
        hl5 = rg.resolve_v2_6_headline(sv2, ds, ev, overall)
        self.assertEqual(hl5["priority_tier"], 5)
        self.assertEqual(hl5["priority_subtier"], "low_risk")
        self.assertEqual(hl5["headline_en"], "Low Risk / No Active PTB Detected (AI Scope)")

    def test_03_p04_js3_consistent_and_zero_anonymous_banners(self) -> None:
        # Even when overall_prob > 30% (e.g., Effusion 53.3%), Mass 92.3% >= 40% MUST still fire JS-3
        for cls_kwargs in (
            {"con": 45.0},
            {"fib": 62.0},
            {"spn": 44.0},
            {"mass": 92.3, "eff_r": 53.3},
            {"cardio": 51.0},
            {"hyper": 43.0},
            {"ptx": 87.9},
        ):
            sv2, ds, overall = _make_v26_payload(ptb=1.2, **cls_kwargs)
            ev = rg.evaluate_clinical_safety_rules(overall, ds, sv2)
            self.assertIn("JS-3", ev["triggered_rules"], msg=f"JS-3 missing for {cls_kwargs}")
            for b in ev["safety_banners"]:
                self.assertTrue(str(b.get("rule_id") or "").strip(), msg="Anonymous banner emitted!")

    def test_04_p01_js5_whiteout_detector_on_uncropped_thorax(self) -> None:
        normal_cxr = _make_synthetic_cxr(whiteout_side=None)
        wo_right = _make_synthetic_cxr(whiteout_side="right")
        wo_left = _make_synthetic_cxr(whiteout_side="left")

        res_norm = r26.detect_unilateral_whiteout_asymmetry(normal_cxr)
        res_r = r26.detect_unilateral_whiteout_asymmetry(wo_right)
        res_l = r26.detect_unilateral_whiteout_asymmetry(wo_left)

        self.assertFalse(res_norm["detected"])
        self.assertTrue(res_r["detected"])
        self.assertEqual(res_r["side"], "Right (Kanan)")
        self.assertTrue(res_l["detected"])
        self.assertEqual(res_l["side"], "Left (Kiri)")

    def test_05_p05_heatmap_zone_dedup_and_non_empty_peak_fallback(self) -> None:
        # Two blobs in the exact same anatomical quadrant -> MUST deduplicate to 1 keeping higher confidence
        ch, cw = 512, 512
        norm_cam = np.zeros((ch, cw), dtype=np.float32)
        norm_cam[80:130, 80:130] = 0.72
        norm_cam[140:180, 140:185] = 0.94  # both inside Right Upper Zone (y < 0.38*512=194, x < 256)
        lung_mask = np.ones((ch, cw), dtype=bool)
        lung_mask[:, 256:] = False
        zones = r26._extract_unique_zones(norm_cam, np.ones((ch, cw), dtype=np.float32), lung_mask, ch, cw, 0.48, 100)
        names = [z[6] for z in zones]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(names, ["Paru-paru Kanan (Zon Atas/Apikal)"])
        self.assertGreaterEqual(zones[0][0], 90.0)

        # Render full annotated CXR when max_cal >= 50% with weak peak (< 0.48 threshold): MUST still emit >= 1 zone!
        eng = r26.RadDinoV26Engine.__new__(r26.RadDinoV26Engine)
        base_rgb = _make_synthetic_cxr(None)
        weak_heat = np.full((ch, cw), 0.05, dtype=np.float32)
        weak_heat[260:275, 110:125] = 0.35
        v2_res = {
            "overall_prob": 0.01,
            "tb_flag": False,
            "non_tb_safety_net": True,
            "unilateral_whiteout_detected": False,
            "supported_classes_pct": {"CA_MASS": 68.0, "TB_ACT_INFILTRATE": 1.0},
            "heatmap_orig": weak_heat,
        }

        def _fake_seg(rgb_in):
            hh, ww = rgb_in.shape[:2]
            r_m = np.zeros((hh, ww), dtype=bool)
            l_m = np.zeros((hh, ww), dtype=bool)
            r_m[60:440, 60:220] = True
            l_m[60:440, 290:450] = True
            return r_m, l_m, 60, 440, ww // 2, 0, 0

        _, out_zones = eng.render_annotated_cxr(
            base_rgb,
            v2_res,
            {"has_artifact": False},
            {},
            _fake_seg,
            lambda *a, **k: None,
            lang="en",
        )
        self.assertGreaterEqual(len(out_zones), 1)

    def test_06_p16_p17_p18_real_cpu_parity_pdf_bytes_and_frontend_contract(self) -> None:
        # Check SHA256 identical dual report_generator.py
        h_root = hashlib.sha256((REPO_ROOT / "app-movil" / "report_generator.py").read_bytes()).hexdigest()
        h_back = hashlib.sha256((BACKEND_CNN / "report_generator.py").read_bytes()).hexdigest()
        self.assertEqual(h_root, h_back)

        # Check Frontend Audit Items (P0-2, P0-3, P1-6, P1-7, P1-8)
        vh_data = (FRONTEND_APP / "shared" / "version-history" / "version-history.data.ts").read_text(encoding="utf-8")
        self.assertIn("CURRENT_APP_VERSION = 'v2.6.5'", vh_data)
        self.assertIn("Official Pilot Scope: PTB Triage + Emergency Pneumothorax (100% MO Review Required; secondary classes advisory).", vh_data)
        self.assertIn("Max 1-d.p. score bin clustering reduced to 4.75% (<= 5% target)", vh_data)
        self.assertNotIn("99.6% raw", vh_data)

        home_ts = (FRONTEND_APP / "home" / "home.page.ts").read_text(encoding="utf-8")
        home_html = (FRONTEND_APP / "home" / "home.page.html").read_text(encoding="utf-8")
        self.assertIn("not_applicable_raddino", home_ts)
        self.assertIn("SPECTRA_Report_", home_ts)
        self.assertIn("getPrimaryHeadline(): string", home_ts)
        self.assertIn("getPrimaryHeadline()", home_html)
        self.assertIn("hasValidSegCoverage(): boolean", home_ts)
        self.assertIn("hasValidSegCoverage()", home_html)
        self.assertIn("code === 'ILD_RETICULAR'", home_ts)

        if not (LOCAL_BUNDLE_DIR / "best_v2_6_merged.pt").is_file():
            self.skipTest("local_release_v2_6_1/best_v2_6_merged.pt not present")

        # Real 1-image CPU parity: frozen v2.6.1 PTB/PTX/SPN outputs MUST match ShadowV26Engine identically
        syn = _make_synthetic_cxr(None)
        gray_u8 = cv2.cvtColor(syn, cv2.COLOR_RGB2GRAY)

        shadow_eng = ShadowV26Engine(local_dir=LOCAL_BUNDLE_DIR)
        self.assertTrue(shadow_eng.ensure_loaded())
        shadow_out = shadow_eng.infer_shadow(gray_u8)

        with patch.dict(
            os.environ,
            {
                "CXR_ENGINE_VERSION": "v2.6.1",
                "SPECTRA_V26_LOCAL_DIR": str(LOCAL_BUNDLE_DIR),
                "SPECTRA_USE_TFLITE": "0",
                "SPECTRA_DISABLE_TFLITE_FALLBACK": "1",
            },
            clear=False,
        ):
            spec = importlib.util.spec_from_file_location("spectra_cnn_v262_qa", str(BACKEND_CNN / "server.py"))
            assert spec is not None and spec.loader is not None
            srv = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(srv)

        v262_res = srv.SPECTRA_V2_ENGINE.infer_probabilities(syn, clean_full_rgb=syn)
        self.assertAlmostEqual(v262_res["safe_probs"]["TB_ACT_INFILTRATE"], shadow_out["v261_tb_prob"], places=5)
        self.assertAlmostEqual(v262_res["safe_probs"]["CRIT_PNEUMOTHORAX"], shadow_out["v261_ptx_prob"], places=5)
        self.assertAlmostEqual(v262_res["safe_probs"]["CA_SPN_NODULE"], shadow_out["v261_spn_prob"], places=5)

        # Full /analyze-image + /report-pdf E2E test -> valid %PDF- bytes, unique REF-, no "Not Computed - Not Computed"
        ok, enc = cv2.imencode(".png", syn)
        self.assertTrue(ok)
        img_b64 = "data:image/png;base64," + base64.b64encode(enc.tobytes()).decode("ascii")
        client = srv.app.test_client()
        with patch.object(srv, "get_authenticated_user", return_value={"user_id": "qa_mo", "email": "mo@moh.gov.my"}):
            with patch.object(srv, "emit_v26_eval_telemetry", return_value={}):
                r1 = client.post("/analyze-image", json={"image": img_b64, "patient_name": "QA-1", "lang": "en"})
                r2 = client.post("/analyze-image", json={"image": img_b64, "patient_name": "QA-2", "lang": "en"})
                self.assertEqual(r1.status_code, 200)
                self.assertEqual(r2.status_code, 200)
                j1, j2 = r1.get_json(), r2.get_json()
                self.assertNotEqual(j1["ref_id"], j2["ref_id"])
                self.assertNotIn("Not Computed - Not Computed", j1["report"])
                self.assertNotIn("Not Computed — Not Computed", j1["report"])
                self.assertNotIn("Not Computed (Not Computed", j1["report"])
                self.assertIn("Official Pilot Scope:", j1["report"])

                r_pdf = client.post(
                    "/report-pdf",
                    json={"ref_id": j1["ref_id"], "report_html": j1["report"], "lang": "en"},
                )
                self.assertEqual(r_pdf.status_code, 200)
                self.assertEqual(r_pdf.mimetype, "application/pdf")
                self.assertIn(f"SPECTRA_Report_{j1['ref_id']}.pdf", r_pdf.headers.get("Content-Disposition", ""))
                pdf_bytes = r_pdf.data
                self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
                doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
                pdf_txt = "\n".join(pg.get_text("text") for pg in doc)
                doc.close()
                self.assertIn(j1["ref_id"], pdf_txt)
                self.assertNotIn("Not Computed - Not Computed", pdf_txt)
                self.assertNotIn("Not Computed — Not Computed", pdf_txt)


if __name__ == "__main__":
    unittest.main()
