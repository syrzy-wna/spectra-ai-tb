"""End-to-end tests for SPECTRA-LHI v2.6.1 single-engine cutover, inverse heatmap alignment & Version History UI."""

from __future__ import annotations

import base64
import csv
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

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
from spectra_lhi_v2_6.evaluate_local_blind_audit_v2_6 import run_site_calibration  # noqa: E402


def _get_process_rss_mb() -> float:
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), ctypes.c_ulong]
        handle = k32.GetCurrentProcess()
        if k32.K32GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return round(float(pmc.WorkingSetSize) / (1024 * 1024), 1)
    return 0.0


class TestSpectraV261PrimaryCutover(unittest.TestCase):
    def test_01_inverse_heatmap_projection_recovers_original_coords(self) -> None:
        # Non-square radiograph (420x560) with wide dark top/bottom borders
        img = np.zeros((420, 560), dtype=np.uint8)
        img[70:350, 90:470] = 115
        cv2.circle(img, (280, 210), 85, 170, -1)

        ten, geom = r26.preprocess_gray_to_v26_tensor_with_geom(img)
        self.assertEqual(tuple(ten.shape), (1, 3, 518, 518))
        self.assertEqual((geom.in_h, geom.in_w), (420, 560))

        # Place synthetic hotspot inside upper-right ROI of 37x37 patch grid
        attn = np.full((37, 37), 0.01, dtype=np.float32)
        attn[10:14, 11:15] = 1.0
        heat_orig = r26.project_attention_to_original_coords(attn, geom)
        self.assertEqual(heat_orig.shape, (420, 560))
        self.assertAlmostEqual(float(np.max(heat_orig)), 1.0, places=4)
        # Stripped outer top/bottom border must stay near 0 outside ROI
        self.assertEqual(float(np.max(heat_orig[:30, :])), 0.0)
        self.assertEqual(float(np.max(heat_orig[-30:, :])), 0.0)
        py, px = np.unravel_index(int(np.argmax(heat_orig)), heat_orig.shape)
        self.assertTrue(geom.roi_y0 <= py < geom.roi_y1)
        self.assertTrue(geom.roi_x0 <= px < geom.roi_x1)

    def test_02_server_primary_v2_6_1_skips_v2_1_1_preserves_contract_and_zero_pii(self) -> None:
        if not (LOCAL_BUNDLE_DIR / "best_v2_6_merged.pt").is_file():
            self.skipTest("local_release_v2_6_1/best_v2_6_merged.pt not present")

        env_patch = {
            "CXR_ENGINE_VERSION": "v2.6.1",
            "SPECTRA_V26_LOCAL_DIR": str(LOCAL_BUNDLE_DIR),
            "SPECTRA_USE_TFLITE": "0",
            "SPECTRA_DISABLE_TFLITE_FALLBACK": "1",
        }
        # Load an isolated server module verifying SpectraV2Engine (v2.1.1 ConvNeXt) is NEVER called
        with patch.dict(os.environ, env_patch, clear=False):
            with patch("spectra_lhi_v2_runtime.SpectraV2Engine", side_effect=AssertionError("v2.1.1 must not load!")):
                spec = importlib.util.spec_from_file_location("spectra_cnn_v261_e2e", str(BACKEND_CNN / "server.py"))
                assert spec is not None and spec.loader is not None
                srv = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(srv)

        self.assertIsNone(srv.interpreter)
        self.assertTrue(srv.MODEL_AVAILABLE)
        self.assertIsNotNone(srv.SPECTRA_V2_ENGINE)
        self.assertTrue(getattr(srv.SPECTRA_V2_ENGINE, "is_v2_6", False))

        client = srv.app.test_client()
        r_ping = client.get("/ping")
        self.assertEqual(r_ping.status_code, 200)
        ping_j = r_ping.get_json()
        self.assertEqual(ping_j["engine"], "spectra-lhi-v2.6.5")
        self.assertEqual(ping_j["schema_version"], "spectra-v2.6.5")
        self.assertEqual(ping_j["app_version"], "v2.6.5")
        self.assertEqual(ping_j["input_size"], 518)

        # Build realistic non-square synthetic radiograph
        cxr = np.zeros((480, 560, 3), dtype=np.uint8)
        cxr[40:440, 60:500, :] = 105
        cv2.circle(cxr, (200, 220), 65, (65, 65, 65), -1)
        cv2.circle(cxr, (360, 220), 65, (65, 65, 65), -1)
        ok, enc = cv2.imencode(".png", cxr)
        self.assertTrue(ok)
        img_b64 = "data:image/png;base64," + base64.b64encode(enc.tobytes()).decode("ascii")

        captured_telemetry: list[dict] = []

        def _capture_telem(rec: dict) -> dict:
            clean = r26.sanitize_primary_eval_telemetry(rec)
            captured_telemetry.append(clean)
            return clean

        t0 = time.perf_counter()
        with patch.object(srv, "get_authenticated_user", return_value={"user_id": "usr_v26", "email": "mo@moh.gov.my"}):
            with patch.object(srv, "emit_v26_eval_telemetry", side_effect=_capture_telem):
                r_an = client.post(
                    "/analyze-image",
                    json={
                        "image": img_b64,
                        "patient_name": "PII TEST SHOULD NOT LEAK 910101-11-9999",
                        "patient_age": "45",
                        "patient_gender": "Male",
                        "patient_category": "Contact Tracing",
                        "lang": "ms",
                    },
                )
        e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        rss_mb = _get_process_rss_mb()

        self.assertEqual(r_an.status_code, 200, msg=str(r_an.get_data(as_text=True)))
        res = r_an.get_json()
        for req_key in (
            "schema_version",
            "lang",
            "model_version",
            "ref_id",
            "probability",
            "raw_probability",
            "diagnosis",
            "annotated_image",
            "original_image",
            "detected_zones",
            "detail_scores",
            "calibration_bayes",
            "quality_assessment",
            "lhi_triage",
            "triggered_rules",
            "safety_banners",
            "experimental_warnings",
            "cdss_disclaimer",
            "report",
            "spectra_v2",
        ):
            self.assertIn(req_key, res)

        self.assertEqual(res["schema_version"], "spectra-v2.6.5")
        self.assertEqual(res["app_version"], "v2.6.5")
        self.assertIn("v2.6.5", res["model_version"])
        self.assertEqual(res["experimental_warnings"], {})
        self.assertNotIn("JS-4", res["triggered_rules"])
        self.assertIn("<html", str(res["report"]).lower())

        sv2 = res["spectra_v2"]
        sup = sv2["supported_classes_pct"]
        self.assertIn("CRIT_PNEUMOTHORAX", sup)
        self.assertIn("CA_SPN_NODULE", sup)
        for suppressed_cls in (
            "TB_ACT_CAVITATION",
            "TB_ACT_MILIARY",
            "TB_ACT_HILAR_ADENOPATHY",
            "TB_INACT_CALCIFICATION",
            "CA_MEDIASTINAL_WIDENING",
            "AIR_BRONCHIECTASIS",
        ):
            self.assertNotIn(suppressed_cls, sup)

        self.assertEqual(len(captured_telemetry), 1)
        t_rec = captured_telemetry[0]
        self.assertTrue(r26.validate_zero_pii_primary_telemetry(t_rec))
        self.assertEqual(t_rec["event"], "spectra_v26_eval")
        self.assertEqual(t_rec["model_version"], "v2.6.5")
        self.assertEqual(t_rec["age_bucket"], "40-59")
        self.assertEqual(t_rec["gender"], "M")
        self.assertNotIn("PII", json.dumps(t_rec))

        print(f"[v2.6.1 Primary E2E] sha={t_rec['model_sha256_short']} e2e_ms={e2e_ms} model_ms={t_rec['latency_ms']} rss_mb={rss_mb}")

    def test_03_site_calibrate_accepts_primary_eval_events(self) -> None:
        rng = np.random.default_rng(2026)
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            jsonl_p = td / "primary.jsonl"
            csv_p = td / "mo.csv"
            y = np.array([0] * 55 + [1] * 55, dtype=np.int64)
            logits = np.where(y == 1, rng.normal(0.7, 0.8, 110), rng.normal(-2.2, 0.8, 110))
            probs = 1.0 / (1.0 + np.exp(-(logits - 2.5)))
            with open(jsonl_p, "w", encoding="utf-8") as jf, open(csv_p, "w", encoding="utf-8", newline="") as cf:
                w = csv.writer(cf)
                w.writerow(["ref_id", "tb_label"])
                for i in range(110):
                    rid = f"REF-P-{i:04d}"
                    jf.write(json.dumps({"event": "spectra_v26_eval", "ref_id": rid, "tb_logit": float(logits[i]), "tb_prob": float(probs[i])}) + "\n")
                    w.writerow([rid, int(y[i])])
            out = run_site_calibration(jsonl_p, csv_p, td / "cal.json", td / "cal.md", min_samples=100)
            self.assertIsNone(out["sample_warning"])
            self.assertGreaterEqual(float(out["scalar_adjustment"]["T_local"]), 1.0)

    def test_04_frontend_version_history_data_and_modal_contract(self) -> None:
        data_ts = (FRONTEND_APP / "shared" / "version-history" / "version-history.data.ts").read_text(encoding="utf-8")
        modal_ts = (FRONTEND_APP / "shared" / "version-history" / "version-history-modal.component.ts").read_text(encoding="utf-8")
        home_ts = (FRONTEND_APP / "home" / "home.page.ts").read_text(encoding="utf-8")
        home_html = (FRONTEND_APP / "home" / "home.page.html").read_text(encoding="utf-8")

        self.assertIn("CURRENT_APP_VERSION = 'v2.6.5'", data_ts)
        self.assertIn("VERSION_SEEN_STORAGE_KEY = 'spectra_seen_changelog_version'", data_ts)
        versions = re.findall(r"version:\s*'([^']+)'", data_ts)
        self.assertEqual(versions, ["v2.6.5", "v2.6.4", "v2.6.3", "v2.6.2", "v2.6.1", "v2.5", "v2.4", "v2.3", "v2.2", "v2.1.1", "v2.1", "v2.0", "v1.x"])
        # Version History UI must be plain KKM Clinical English only
        for forbidden_bm in ("Apa Yang Baharu", "Sejarah Versi", "Faham & Teruskan", "LanguageService"):
            self.assertNotIn(forbidden_bm, data_ts)
            self.assertNotIn(forbidden_bm, modal_ts)
        self.assertIn("badge: 'LATEST'", data_ts)

        for req in ('role="dialog"', 'aria-modal="true"', "document:keydown.escape", "What's New in SPECTRA-LHI", "Got It &amp; Continue"):
            self.assertIn(req, modal_ts)

        self.assertIn("maybeAutoOpenVersionHistory", home_ts)
        self.assertIn("openVersionHistoryModal", home_html)
        self.assertIn("v2.6.5 · Version History", home_html.replace("{{ currentAppVersion }}", "v2.6.5"))
        self.assertIn("v2.6.5 · What's New", home_html.replace("{{ currentAppVersion }}", "v2.6.5"))

    def test_05_v2_6_1_pdf_report_ctr_js1_js2_and_no_experimental(self) -> None:
        import hashlib
        import report_generator as rg

        h_root = hashlib.sha256((REPO_ROOT / "app-movil" / "report_generator.py").read_bytes()).hexdigest()
        h_back = hashlib.sha256((BACKEND_CNN / "report_generator.py").read_bytes()).hexdigest()
        self.assertEqual(h_root, h_back)

        # 1. Clean low-risk scan with high saliency (82%): JS-1 MUST NOT fire when all classes < 35%, CTR not obscured
        low_risk_sv2 = {
            "model_version": "v2_6_1",
            "schema_version": "spectra-v2.6.1",
            "engine_id": "spectra-lhi-v2.6.1",
            "ctr": None,
            "ctr_valid": False,
            "ctr_reason": "not_applicable_raddino",
            "neural_tb_pct": 1.2,
            "right_effusion_pct": 1.0,
            "left_effusion_pct": 0.5,
            "supported_classes_pct": {
                "TB_ACT_INFILTRATE": 1.2,
                "TB_ACT_CONSOLIDATION": 2.1,
                "TB_INACT_FIBROSIS": 4.0,
                "CA_SPN_NODULE": 3.5,
                "CA_MASS": 1.8,
                "CARDIO_CARDIOMEGALY": 5.0,
                "CRIT_PNEUMOTHORAX": 0.9,
                "AIR_HYPERINFLATION": 2.0,
                "PLEURA_EFFUSION_RIGHT": 1.0,
                "PLEURA_EFFUSION_LEFT": 0.5,
            },
        }
        ev_low = rg.evaluate_clinical_safety_rules(
            tb_prediction_percentage=1.2,
            detail_scores={"consolidation": 2.1, "effusion": 1.0, "right_effusion": 1.0, "left_effusion": 0.5, "fibrosis": 4.0, "nodules": 3.5},
            spectra_v2=low_risk_sv2,
            detected_zones=[{"zone": "Paru-paru Kanan (Zon Atas)", "confidence": 82.0}],
        )
        self.assertNotIn("JS-1", ev_low["triggered_rules"])
        self.assertNotIn("JS-4", ev_low["triggered_rules"])
        self.assertEqual(ev_low["experimental_warnings"], {})

        # 2. Borderline/moderately elevated (42% Consolidation, 82% saliency, 25% PTB): JS-1 uses RAD-DINO Spatial Attention & JS-2 names Pleural Effusion/Consolidation
        mod_sv2 = dict(low_risk_sv2)
        mod_sv2["neural_tb_pct"] = 25.0
        mod_sv2["right_effusion_pct"] = 44.0
        mod_sv2["supported_classes_pct"] = {
            **low_risk_sv2["supported_classes_pct"],
            "TB_ACT_INFILTRATE": 25.0,
            "PLEURA_EFFUSION_RIGHT": 44.0,
            "CRIT_PNEUMOTHORAX": 2.0,
            "CA_SPN_NODULE": 24.0,
        }
        ds_mod = {"consolidation": 20.0, "effusion": 44.0, "right_effusion": 44.0, "left_effusion": 0.5, "fibrosis": 4.0, "nodules": 24.0}
        ev_mod = rg.evaluate_clinical_safety_rules(
            tb_prediction_percentage=25.0,
            detail_scores=ds_mod,
            spectra_v2=mod_sv2,
            detected_zones=[{"zone": "Paru-paru Kanan (Zon Bawah)", "confidence": 82.0}],
        )
        self.assertIn("JS-1", ev_mod["triggered_rules"])
        self.assertIn("JS-2", ev_mod["triggered_rules"])
        b_js1 = next(b for b in ev_mod["safety_banners"] if b["rule_id"] == "JS-1")
        b_js2 = next(b for b in ev_mod["safety_banners"] if b["rule_id"] == "JS-2")
        self.assertIn("RAD-DINO Spatial Attention", b_js1["text_en"])
        self.assertNotIn("Grad-CAM", b_js1["text_en"])
        self.assertIn("Pleural Effusion", b_js2["text_en"])
        self.assertNotIn("reticular/miliary/hilar pattern", b_js2["text_en"])

        html = rg.generate_tb_report(
            patient_name="V261-TEST",
            tb_prediction_percentage=25.0,
            detail_scores=ds_mod,
            spectra_v2=mod_sv2,
            model_version="SPECTRA-LHI v2.6.1 (RAD-DINO ViT-B/14 518px)",
            ctr_value=None,
            detected_zones=[{"zone": "Paru-paru Kanan (Zon Bawah)", "confidence": 82.0}],
            safety_eval=ev_mod,
            lang="en",
        )
        self.assertIn("SPECTRA-LHI v2.6", html)
        self.assertIn("CALIBRATED TB (TEMP)", html)
        self.assertIn("Not Computed (RAD-DINO Mode", html)
        self.assertNotIn("Cardiac Silhouette Obscured", html)
        self.assertNotIn("obscured by hemithorax opacity", html)
        self.assertNotIn("sensitivity unproven", html)
        self.assertNotIn("CALIBRATED TB (PLATT)", html)
        self.assertNotIn("Grad-CAM", html)


if __name__ == "__main__":
    unittest.main()
