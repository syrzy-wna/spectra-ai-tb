"""Automated CI & Clinical Safety Rule Engine Regression Suite for SPECTRA-LHI v2.1.1 (Round 1)."""

from __future__ import annotations

import hashlib
import os
import re
import sys
import unittest
import warnings

import pymupdf
from playwright.sync_api import sync_playwright

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
APP_MOVIL_DIR = os.path.join(REPO_ROOT, "app-movil")
BACKEND_DIR = os.path.join(APP_MOVIL_DIR, "backend-cnn")

for _p in (BACKEND_DIR, APP_MOVIL_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import report_generator as rg  # noqa: E402

FORBIDDEN_TERMS_RE = re.compile(r"\b(diagnosis|disahkan|confirmed|ruled\s+out)\b", re.IGNORECASE)


def _render_html_to_pdf_bytes(html: str) -> bytes:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            page.set_content(html, wait_until="load")
            return page.pdf(prefer_css_page_size=True, print_background=True)
        finally:
            browser.close()


def _extract_pdf_pages_text(pdf_bytes: bytes) -> list[str]:
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        return [pg.get_text("text") for pg in doc]
    finally:
        doc.close()


def _golden_rm16_inputs() -> dict:
    """Mock payload mirroring RM-16: tension pneumothorax asymmetry with all 9 classes < 7%."""
    return {
        "patient_name": "GOLDEN-RM16",
        "tb_prediction_percentage": 1.5,
        "ctr_value": None,
        "detail_scores": {
            "consolidation": 1.2,
            "effusion": 0.3,
            "right_effusion": 0.3,
            "left_effusion": 0.0,
            "cavitation": 0.5,
            "fibrosis": 2.1,
            "nodules": 1.8,
            "miliary": 0.0,
        },
        "spectra_v2": {
            "primary_risk_driver": "tb",
            "neural_tb_pct": 1.5,
            "ctr_valid": False,
            "ctr_reason": "obscured_silhouette",
            "right_effusion_pct": 0.3,
            "left_effusion_pct": 0.0,
            "hemithorax_asymmetry_detected": True,
            "hemithorax_asymmetry_pct": 86.2,
            "sym_ratio_clean": 0.25,
            "seg_coverage": {"right_lung": 0.04, "left_lung": 0.22, "heart": 0.08},
            "supported_classes_pct": {
                "TB_ACT_INFILTRATE": 1.5,
                "TB_ACT_CONSOLIDATION": 1.2,
                "TB_INACT_FIBROSIS": 2.1,
                "CA_SPN_NODULE": 1.8,
                "CA_MASS": 1.4,
                "CARDIO_CARDIOMEGALY": 1.1,
                "CRIT_PNEUMOTHORAX": 0.7,
                "AIR_HYPERINFLATION": 3.2,
                "PLEURA_EFFUSION_RIGHT": 0.3,
                "PLEURA_EFFUSION_LEFT": 0.0,
            },
        },
    }


def _golden_ref1337_mediastinal_mass_inputs() -> dict:
    """Mock payload mirroring REF-1337: mediastinal/hilar bulge localized centrally."""
    return {
        "patient_name": "GOLDEN-REF1337",
        "tb_prediction_percentage": 14.4,
        "ctr_value": 0.41,
        "detected_zones": [
            {"zone": "Mediastinum / Hilum Kiri (Zon Tengah)", "confidence": 69.4, "compartment": "MEDIASTINAL_HILAR"}
        ],
        "detail_scores": {
            "consolidation": 3.0,
            "effusion": 0.4,
            "right_effusion": 0.4,
            "left_effusion": 0.1,
            "cavitation": 1.1,
            "fibrosis": 12.0,
            "nodules": 9.0,
            "miliary": 0.0,
        },
        "spectra_v2": {
            "primary_risk_driver": "tb",
            "neural_tb_pct": 14.4,
            "ctr_valid": True,
            "right_effusion_pct": 0.4,
            "left_effusion_pct": 0.1,
            "mass_anatomical_compartment": "MEDIASTINAL_HILAR",
            "supported_classes_pct": {
                "TB_ACT_INFILTRATE": 12.3,
                "TB_ACT_CONSOLIDATION": 3.0,
                "TB_INACT_FIBROSIS": 12.0,
                "CA_SPN_NODULE": 9.0,
                "CA_MASS": 28.7,
                "CARDIO_CARDIOMEGALY": 2.5,
                "CRIT_PNEUMOTHORAX": 1.2,
                "AIR_HYPERINFLATION": 4.0,
                "TB_ACT_HILAR_ADENOPATHY": 32.0,
                "PLEURA_EFFUSION_RIGHT": 0.4,
                "PLEURA_EFFUSION_LEFT": 0.1,
            },
        },
    }


def _golden_miliary_escalation_inputs() -> dict:
    """Mock payload: miliary TB pattern with borderline PTB 24% and ILD/reticular 48% + high CAM."""
    return {
        "patient_name": "GOLDEN-MILIARY",
        "tb_prediction_percentage": 24.0,
        "ctr_value": 0.45,
        "detected_zones": [{"zone": "Paru-paru Kanan (Zon Tengah)", "confidence": 71.0}],
        "detail_scores": {
            "consolidation": 18.0,
            "effusion": 4.0,
            "right_effusion": 4.0,
            "left_effusion": 2.0,
            "cavitation": 2.0,
            "fibrosis": 22.0,
            "nodules": 19.0,
            "miliary": 46.0,
        },
        "spectra_v2": {
            "primary_risk_driver": "tb",
            "neural_tb_pct": 24.0,
            "ctr_valid": True,
            "right_effusion_pct": 4.0,
            "left_effusion_pct": 2.0,
            "miliary_pct": 46.0,
            "supported_classes_pct": {
                "TB_ACT_INFILTRATE": 24.0,
                "TB_ACT_CONSOLIDATION": 18.0,
                "TB_INACT_FIBROSIS": 22.0,
                "CA_SPN_NODULE": 19.0,
                "CA_MASS": 4.0,
                "CARDIO_CARDIOMEGALY": 8.0,
                "CRIT_PNEUMOTHORAX": 1.0,
                "AIR_HYPERINFLATION": 10.0,
                "ILD_RETICULAR": 48.0,
                "TB_ACT_MILIARY": 46.0,
                "PLEURA_EFFUSION_RIGHT": 4.0,
                "PLEURA_EFFUSION_LEFT": 2.0,
            },
        },
    }


def _golden_retrocardiac_spn_inputs() -> dict:
    """Mock payload: retrocardial SPN low score (experimental warning must remain permanently visible)."""
    return {
        "patient_name": "GOLDEN-SPN",
        "tb_prediction_percentage": 11.2,
        "ctr_value": 0.44,
        "detail_scores": {
            "consolidation": 2.0,
            "effusion": 1.0,
            "right_effusion": 1.0,
            "left_effusion": 0.5,
            "cavitation": 0.5,
            "fibrosis": 8.0,
            "nodules": 26.0,
            "miliary": 0.0,
        },
        "spectra_v2": {
            "primary_risk_driver": "tb",
            "neural_tb_pct": 11.2,
            "ctr_valid": True,
            "right_effusion_pct": 1.0,
            "left_effusion_pct": 0.5,
            "supported_classes_pct": {
                "TB_ACT_INFILTRATE": 10.5,
                "TB_ACT_CONSOLIDATION": 2.0,
                "TB_INACT_FIBROSIS": 8.0,
                "CA_SPN_NODULE": 26.0,
                "CA_MASS": 5.0,
                "CARDIO_CARDIOMEGALY": 4.0,
                "CRIT_PNEUMOTHORAX": 2.0,
                "AIR_HYPERINFLATION": 5.0,
                "PLEURA_EFFUSION_RIGHT": 1.0,
                "PLEURA_EFFUSION_LEFT": 0.5,
            },
        },
    }


class TestSpectraV211SafetyAndCI(unittest.TestCase):
    def test_1_effusion_single_source_of_truth_and_kl1_contradiction_block(self) -> None:
        # RM-16 contradiction pattern (86.2 vs 0.3 / 0.0) MUST raise EffusionConsistencyError and block report
        with self.assertLogs("spectra.safety", level="ERROR"):
            with self.assertRaises(rg.EffusionConsistencyError):
                rg.generate_tb_report(
                    patient_name="RM16-CONTRADICTION",
                    tb_prediction_percentage=86.2,
                    detail_scores={
                        "consolidation": 2.0,
                        "effusion": 86.2,
                        "right_effusion": 0.3,
                        "left_effusion": 0.0,
                        "cavitation": 1.0,
                        "fibrosis": 3.0,
                        "nodules": 1.5,
                    },
                    spectra_v2={
                        "right_effusion_pct": 0.3,
                        "left_effusion_pct": 0.0,
                        "supported_classes_pct": {
                            "TB_ACT_INFILTRATE": 1.5,
                            "TB_ACT_CONSOLIDATION": 2.0,
                            "TB_INACT_FIBROSIS": 3.0,
                            "CA_SPN_NODULE": 1.5,
                            "CA_MASS": 1.0,
                            "CARDIO_CARDIOMEGALY": 2.0,
                            "CRIT_PNEUMOTHORAX": 0.7,
                            "AIR_HYPERINFLATION": 2.0,
                            "PLEURA_EFFUSION_RIGHT": 0.3,
                            "PLEURA_EFFUSION_LEFT": 0.0,
                        },
                    },
                )

        # BS-2a explicitly emitted by rule engine on contradiction
        eval_contra = rg.evaluate_clinical_safety_rules(
            tb_prediction_percentage=86.2,
            detail_scores={"consolidation": 2.0, "effusion": 86.2, "cavitation": 1.0, "fibrosis": 3.0, "nodules": 1.5},
            spectra_v2={
                "right_effusion_pct": 0.3,
                "left_effusion_pct": 0.0,
                "supported_classes_pct": {
                    "TB_ACT_INFILTRATE": 1.5,
                    "CA_MASS": 1.0,
                    "CARDIO_CARDIOMEGALY": 2.0,
                    "CRIT_PNEUMOTHORAX": 0.7,
                    "AIR_HYPERINFLATION": 2.0,
                    "PLEURA_EFFUSION_RIGHT": 0.3,
                    "PLEURA_EFFUSION_LEFT": 0.0,
                },
            },
        )
        self.assertTrue(eval_contra["report_blocked"])
        self.assertIn("KL-1", eval_contra["triggered_rules"])
        self.assertIn("BS-2a", eval_contra["triggered_rules"])

        # KL-2 narrative consistency: when effusion >= 20%, forbid "tiada efusi" / "no significant effusion"
        html_eff24 = rg.generate_tb_report(
            patient_name="KL2-EFF24",
            tb_prediction_percentage=12.0,
            ctr_value=0.45,
            detail_scores={
                "consolidation": 5.0,
                "effusion": 24.0,
                "right_effusion": 24.0,
                "left_effusion": 2.0,
                "cavitation": 1.0,
                "fibrosis": 5.0,
                "nodules": 4.0,
            },
            spectra_v2={
                "ctr_valid": True,
                "right_effusion_pct": 24.0,
                "left_effusion_pct": 2.0,
                "supported_classes_pct": {
                    "TB_ACT_INFILTRATE": 12.0,
                    "PLEURA_EFFUSION_RIGHT": 24.0,
                    "PLEURA_EFFUSION_LEFT": 2.0,
                },
            },
        )
        low_html = html_eff24.lower()
        self.assertNotIn("tiada efusi signifikan", low_html)
        self.assertNotIn("no significant effusion", low_html)
        self.assertNotIn("no significant basal pleural effusion detected", low_html)

    def test_2_screen_pdf_banner_parity_bs3(self) -> None:
        cases = [
            _golden_rm16_inputs(),
            _golden_ref1337_mediastinal_mass_inputs(),
            _golden_miliary_escalation_inputs(),
        ]
        for case_args in cases:
            eval_res = rg.evaluate_clinical_safety_rules(
                tb_prediction_percentage=case_args["tb_prediction_percentage"],
                detail_scores=case_args["detail_scores"],
                spectra_v2=case_args["spectra_v2"],
                ctr_value=case_args["ctr_value"],
                detected_zones=case_args.get("detected_zones"),
            )
            html = rg.generate_tb_report(**case_args, safety_eval=eval_res)
            pdf_bytes = _render_html_to_pdf_bytes(html)
            pages = _extract_pdf_pages_text(pdf_bytes)
            full_norm = " ".join("\n".join(pages).split())
            self.assertGreater(len(eval_res["safety_banners"]), 0)
            for banner in eval_res["safety_banners"]:
                self.assertIn(f"[{banner['rule_id']}]", full_norm)
                self.assertIn(banner["text_ms"], full_norm)

    def test_3_unique_ref_ids_100_consecutive_kl4(self) -> None:
        refs = []
        for idx in range(100):
            html = rg.generate_tb_report(
                patient_name=f"BATCH-{idx:03d}",
                tb_prediction_percentage=5.0,
                ctr_value=0.42,
                detail_scores={"consolidation": 1.0, "effusion": 0.5, "cavitation": 0.5, "fibrosis": 1.0, "nodules": 1.0},
                spectra_v2={"ctr_valid": True, "right_effusion_pct": 0.5, "left_effusion_pct": 0.2},
            )
            m = re.search(r"\b(REF-\d+)\b", html)
            self.assertIsNotNone(m)
            refs.append(m.group(1))
        self.assertEqual(len(set(refs)), 100, "100 consecutive reports must yield 100 unique REF IDs")

    def test_4_saturation_monitor_warns_above_10_percent(self) -> None:
        scores = [12.0] * 8 + [88.0, 99.0]  # 2/10 = 20% > 10%
        with warnings.catch_warnings(record=True) as w_list:
            warnings.simplefilter("always")
            res = rg.check_batch_score_saturation(scores, threshold_frac=0.10)
        self.assertTrue(res["saturated"])
        self.assertGreater(len(w_list), 0)
        self.assertIn("SATURATION WARNING", res["warning"])

        ok_res = rg.check_batch_score_saturation([10.0] * 19 + [88.0], threshold_frac=0.10)
        self.assertFalse(ok_res["saturated"])

    def test_5_determinism_identical_scores_rules_banners(self) -> None:
        case_args = _golden_rm16_inputs()
        e1 = rg.evaluate_clinical_safety_rules(
            tb_prediction_percentage=case_args["tb_prediction_percentage"],
            detail_scores=case_args["detail_scores"],
            spectra_v2=case_args["spectra_v2"],
            ctr_value=case_args["ctr_value"],
        )
        e2 = rg.evaluate_clinical_safety_rules(
            tb_prediction_percentage=case_args["tb_prediction_percentage"],
            detail_scores=case_args["detail_scores"],
            spectra_v2=case_args["spectra_v2"],
            ctr_value=case_args["ctr_value"],
        )
        self.assertEqual(e1["triggered_rules"], e2["triggered_rules"])
        self.assertEqual(e1["safety_banners"], e2["safety_banners"])
        self.assertEqual(e1["mass_anatomical_compartment"], e2["mass_anatomical_compartment"])

    def test_6_golden_cases_rule_engine_and_pdf(self) -> None:
        # 6a. RM-16 pattern: Effusion stays 0.3%, BS-2b EMERGENCY triggers (no silent LOW RISK)
        rm16 = _golden_rm16_inputs()
        e_rm16 = rg.evaluate_clinical_safety_rules(
            tb_prediction_percentage=rm16["tb_prediction_percentage"],
            detail_scores=rm16["detail_scores"],
            spectra_v2=rm16["spectra_v2"],
            ctr_value=rm16["ctr_value"],
        )
        self.assertIn("BS-2b", e_rm16["triggered_rules"])
        self.assertTrue(e_rm16["has_emergency_banner"])
        html_rm16 = rg.generate_tb_report(**rm16, safety_eval=e_rm16)
        self.assertIn("AMARAN KECEMASAN", html_rm16)
        self.assertIn("BS-2b", html_rm16)
        self.assertIn("0.3%", html_rm16)
        self.assertNotIn("LOW RISK / TIADA TANDA AKTIF", html_rm16)

        # 6b. BS-1 interim 20% + BS-2 tension effusion+pneumothorax
        e_bs2 = rg.evaluate_clinical_safety_rules(
            tb_prediction_percentage=55.0,
            detail_scores={"consolidation": 10.0, "effusion": 58.0, "cavitation": 1.0, "fibrosis": 5.0, "nodules": 4.0},
            spectra_v2={
                "right_effusion_pct": 58.0,
                "left_effusion_pct": 1.0,
                "hemithorax_asymmetry_pct": 65.0,
                "supported_classes_pct": {"CRIT_PNEUMOTHORAX": 21.0, "PLEURA_EFFUSION_RIGHT": 58.0, "PLEURA_EFFUSION_LEFT": 1.0},
            },
        )
        self.assertIn("BS-1", e_bs2["triggered_rules"])
        self.assertIn("BS-2", e_bs2["triggered_rules"])
        self.assertTrue(any("Sahkan pneumothorax dahulu sebelum rawatan efusi." in b["text_ms"] for b in e_bs2["safety_banners"]))

        # 6c. Miliary low PTB + high CAM / ILD -> JS-1 & JS-2 escalation + JS-3 & BS-4
        mil = _golden_miliary_escalation_inputs()
        e_mil = rg.evaluate_clinical_safety_rules(
            tb_prediction_percentage=mil["tb_prediction_percentage"],
            detail_scores=mil["detail_scores"],
            spectra_v2=mil["spectra_v2"],
            ctr_value=mil["ctr_value"],
            detected_zones=mil["detected_zones"],
        )
        self.assertIn("JS-1", e_mil["triggered_rules"])
        self.assertIn("JS-2", e_mil["triggered_rules"])
        self.assertIn("JS-3", e_mil["triggered_rules"])
        self.assertIn("BS-4", e_mil["triggered_rules"])

        # 6d. Retrocardial SPN experimental warning (BM & EN)
        spn = _golden_retrocardiac_spn_inputs()
        html_spn = rg.generate_tb_report(**spn)
        self.assertIn(rg.EXPERIMENTAL_WARNING_MS, html_spn)
        self.assertIn(rg.EXPERIMENTAL_WARNING_EN, html_spn)
        self.assertIn(rg.CDSS_DISCLAIMER_MS, html_spn)

        # 6e. REF-1337 mediastinal mass -> Mediastinum / Hilar label, NEVER "Pulmonary Mass"
        med = _golden_ref1337_mediastinal_mass_inputs()
        html_med = rg.generate_tb_report(**med)
        self.assertIn("Massa Mediastinum / Hilar", html_med)
        self.assertIn("Mediastinal / Hilar Mass", html_med)
        self.assertNotIn("Pulmonary Mass", html_med)

    def test_7_report_history_retrieval_by_ref(self) -> None:
        ref_id = "REF-77889900"
        html = rg.generate_tb_report(
            patient_name="HISTORY-PATIENT",
            tb_prediction_percentage=8.0,
            ctr_value=0.42,
            detail_scores={"consolidation": 1.0, "effusion": 0.4, "cavitation": 0.5, "fibrosis": 2.0, "nodules": 1.0},
            spectra_v2={"ctr_valid": True, "right_effusion_pct": 0.4, "left_effusion_pct": 0.1},
            ref_id_override=ref_id,
        )
        rec = rg.get_report_by_ref(ref_id)
        self.assertIsNotNone(rec)
        self.assertEqual(rec["ref_id"], ref_id)
        self.assertEqual(rec["report_html"], html)

        # Also test Flask /api/reports/<ref_id> route when backend server loads
        import importlib.util  # noqa: E402
        from unittest.mock import patch  # noqa: E402

        cnn_server = sys.modules.get("spectra_cnn_server")
        if cnn_server is None:
            spec = importlib.util.spec_from_file_location("spectra_cnn_server", os.path.join(BACKEND_DIR, "server.py"))
            cnn_server = importlib.util.module_from_spec(spec)
            sys.modules["spectra_cnn_server"] = cnn_server
            spec.loader.exec_module(cnn_server)

        client = cnn_server.app.test_client()
        r_unauth = client.get(f"/api/reports/{ref_id}")
        self.assertEqual(r_unauth.status_code, 401)
        with patch.object(cnn_server, "get_authenticated_user", return_value={"user_id": "usr_ci", "email": "ci@moh.gov.my"}):
            r = client.get(f"/api/reports/{ref_id}")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["ref_id"], ref_id)

    def test_8_pdf_strict_2_pages_sync_guard_version_and_no_forbidden_words(self) -> None:
        # SHA-256 byte-for-byte sync between dual report_generator.py files
        root_rg = os.path.join(APP_MOVIL_DIR, "report_generator.py")
        back_rg = os.path.join(BACKEND_DIR, "report_generator.py")
        with open(root_rg, "rb") as f1:
            h1 = hashlib.sha256(f1.read()).hexdigest()
        with open(back_rg, "rb") as f2:
            h2 = hashlib.sha256(f2.read()).hexdigest()
        self.assertEqual(h1, h2, "app-movil/report_generator.py and app-movil/backend-cnn/report_generator.py out of sync")

        # Strict 2-page check across golden cases + heavy high-PTB case
        heavy_case = {
            "patient_name": "HEAVY-CASE07",
            "tb_prediction_percentage": 98.8,
            "ctr_value": 0.51,
            "detail_scores": {
                "consolidation": 92.9,
                "effusion": 22.0,
                "right_effusion": 22.0,
                "left_effusion": 4.0,
                "cavitation": 69.8,
                "fibrosis": 59.3,
                "nodules": 30.1,
                "miliary": 12.0,
            },
            "spectra_v2": {
                "primary_risk_driver": "tb",
                "neural_tb_pct": 98.8,
                "ctr_valid": True,
                "right_effusion_pct": 22.0,
                "left_effusion_pct": 4.0,
                "supported_classes_pct": {
                    "TB_ACT_INFILTRATE": 96.9,
                    "TB_ACT_CONSOLIDATION": 92.9,
                    "TB_ACT_CAVITATION": 69.8,
                    "TB_INACT_FIBROSIS": 59.3,
                    "CA_SPN_NODULE": 30.1,
                    "CA_MASS": 22.5,
                    "CRIT_PNEUMOTHORAX": 53.7,
                    "AIR_HYPERINFLATION": 50.4,
                    "PLEURA_EFFUSION_RIGHT": 22.0,
                    "PLEURA_EFFUSION_LEFT": 4.0,
                },
            },
        }
        all_cases = [
            _golden_rm16_inputs(),
            _golden_ref1337_mediastinal_mass_inputs(),
            _golden_miliary_escalation_inputs(),
            _golden_retrocardiac_spn_inputs(),
            heavy_case,
        ]
        for idx, cargs in enumerate(all_cases):
            html = rg.generate_tb_report(**cargs)
            pdf_bytes = _render_html_to_pdf_bytes(html)
            pages = _extract_pdf_pages_text(pdf_bytes)
            self.assertEqual(len(pages), 2, f"Case {idx} overflowed to {len(pages)} pages")
            p1_norm = " ".join(pages[0].split())
            full_norm = " ".join("\n".join(pages).split())
            self.assertIn("v2.1.1", p1_norm)
            self.assertIn(rg.CDSS_DISCLAIMER_MS, p1_norm)
            self.assertIn(rg.EXPERIMENTAL_WARNING_MS, p1_norm)
            self.assertIsNone(
                FORBIDDEN_TERMS_RE.search(full_norm),
                f"Forbidden clinical wording found in generated PDF {idx}: {FORBIDDEN_TERMS_RE.findall(full_norm)}",
            )


if __name__ == "__main__":
    unittest.main()
