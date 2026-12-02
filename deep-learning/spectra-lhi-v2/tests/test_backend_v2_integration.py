"""Integration tests verifying SPECTRA-LHI v2 integration inside app-movil/backend-cnn/server.py."""

from __future__ import annotations

import base64
import io
import os
import sys
import unittest

import numpy as np
from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
BACKEND_DIR = os.path.join(REPO_ROOT, "app-movil", "backend-cnn")
V2_ARTIFACT_TS = os.path.join(
    REPO_ROOT, "deep-learning", "spectra-lhi-v2", "artifacts_v2_384_convnext_tiny", "spectra_lhi_v2.ts"
)
V2_1_ARTIFACT_TS = os.path.join(
    REPO_ROOT, "deep-learning", "spectra-lhi-v2", "artifacts_v2_1_512_convnext_tiny", "spectra_lhi_v2_1.ts"
)


def _encode_rgb_b64(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb.astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_synthetic_effusion_cxr(h: int = 384, w: int = 384) -> np.ndarray:
    """Right-basal pleural effusion radiograph built on a real normal CXR when available."""
    norm_dir = os.path.join(REPO_ROOT, "dataset", "test", "normal")
    if os.path.isdir(norm_dir) and os.listdir(norm_dir):
        norm_path = os.path.join(norm_dir, sorted(os.listdir(norm_dir))[0])
        rgb = np.asarray(Image.open(norm_path).convert("RGB"), dtype=np.uint8).copy()
        rh, rw = rgb.shape[:2]
        yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
        eff_zone = (xx >= rw * 0.14) & (xx <= rw * 0.43) & (yy >= rh * 0.58) & (yy <= rh * 0.85)
        for c in range(3):
            rgb[:, :, c][eff_zone] = np.maximum(rgb[:, :, c][eff_zone], 225)
        return rgb

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.full((h, w), 28.0, dtype=np.float32)
    r_lung = (((xx - w * 0.30) / (w * 0.16)) ** 2 + ((yy - h * 0.45) / (h * 0.32)) ** 2) <= 1.0
    l_lung = (((xx - w * 0.70) / (w * 0.16)) ** 2 + ((yy - h * 0.45) / (h * 0.32)) ** 2) <= 1.0
    img[r_lung] = 65.0
    img[l_lung] = 62.0
    eff_zone = r_lung & (yy >= h * 0.56)
    img[eff_zone] = 215.0
    u8 = np.clip(img, 0, 255).astype(np.uint8)
    return np.stack([u8, u8, u8], axis=-1)


@unittest.skipUnless(
    os.path.isfile(V2_1_ARTIFACT_TS) or os.path.isfile(V2_ARTIFACT_TS),
    "Colab v2/v2.1 TorchScript artifact not present",
)
class TestBackendV2Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import importlib.util
        import tempfile
        app_movil_dir = os.path.abspath(os.path.join(BACKEND_DIR, ".."))
        for p in (app_movil_dir, BACKEND_DIR):
            if p not in sys.path:
                sys.path.insert(0, p)

        cls._auth_tmp = tempfile.TemporaryDirectory()
        os.environ["SPECTRA_LOCAL_AUTH_DIR"] = cls._auth_tmp.name
        os.environ["SPECTRA_AUTH_STORAGE"] = "local"
        os.environ.setdefault("SPECTRA_AUTH_SECRET", "test-secret-backend-v2-integration-2026")

        from auth_store import get_user_store, reset_user_store  # noqa: E402
        from auth_service import issue_session_token  # noqa: E402

        cnn_server = sys.modules.get("spectra_cnn_server")
        if cnn_server is None:
            spec = importlib.util.spec_from_file_location("spectra_cnn_server", os.path.join(BACKEND_DIR, "server.py"))
            cnn_server = importlib.util.module_from_spec(spec)
            sys.modules["spectra_cnn_server"] = cnn_server
            spec.loader.exec_module(cnn_server)

        reset_user_store()
        store = get_user_store()
        test_email = "ci.verifier@moh.gov.my"
        existing = store.get_user_by_email(test_email)
        if not existing:
            existing = store.create_user({
                "user_id": "usr_ci_test_001",
                "email": test_email,
                "email_normalized": test_email,
                "full_name": "CI Test Verifier",
                "auth_provider": "google",
                "auth_methods": ["google"],
                "is_active": True,
                "email_verified": True,
                "token_version": 1,
            })
        cls.auth_headers = {"Authorization": f"Bearer {issue_session_token(existing)}"}
        cls.srv = cnn_server
        cls.client = cnn_server.app.test_client()

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_auth_tmp"):
            cls._auth_tmp.cleanup()

    def test_ping_reports_spectra_lhi_v2(self) -> None:
        resp = self.client.get("/ping")
        self.assertEqual(resp.status_code, 200)
        # /analyze-image without Authorization must reject with 401 while /ping remains public
        unauth = self.client.post("/analyze-image", json={"image": ""})
        self.assertEqual(unauth.status_code, 401)
        data = resp.get_json()
        self.assertIn(data.get("engine"), ("spectra-lhi-v2.1.1", "spectra-lhi-v2.1", "spectra-lhi-v2"))
        self.assertTrue(data.get("model_available"))
        eng = self.srv.SPECTRA_V2_ENGINE
        self.assertIsNotNone(eng)
        if eng.is_v2_1:
            self.assertEqual(data.get("engine"), "spectra-lhi-v2.1.1")
            self.assertIn("v2.1.1", data.get("model_version", ""))
            self.assertEqual(data.get("input_size"), 512)
        else:
            self.assertEqual(data.get("engine"), "spectra-lhi-v2")
            self.assertEqual(data.get("input_size"), 384)

    def test_real_tb_then_normal_no_state_leak(self) -> None:
        tb_dir = os.path.join(REPO_ROOT, "dataset", "test", "tb")
        norm_dir = os.path.join(REPO_ROOT, "dataset", "test", "normal")
        if not (os.path.isdir(tb_dir) and os.path.isdir(norm_dir)):
            self.skipTest("Local dataset/test directories unavailable")

        tb_path = os.path.join(tb_dir, sorted(os.listdir(tb_dir))[0])
        norm_path = os.path.join(norm_dir, sorted(os.listdir(norm_dir))[0])
        with open(tb_path, "rb") as f:
            tb_b64 = base64.b64encode(f.read()).decode("ascii")
        with open(norm_path, "rb") as f:
            norm_b64 = base64.b64encode(f.read()).decode("ascii")

        expected_schema = self.srv.SPECTRA_V2_ENGINE.schema_version
        r_tb = self.client.post("/analyze-image", json={"image": tb_b64, "patient_name": "Patient_TB"}, headers=self.auth_headers)
        self.assertEqual(r_tb.status_code, 200)
        d_tb = r_tb.get_json()
        self.assertEqual(d_tb["schema_version"], expected_schema)
        self.assertGreater(d_tb["probability"], 70.0)
        self.assertIn("spectra_v2", d_tb)
        self.assertIn(d_tb["spectra_v2"]["ctr_reason"], ("valid", "obscured_silhouette"))
        self.assertEqual(d_tb["spectra_v2"]["ctr"] is not None, bool(d_tb["spectra_v2"]["ctr_valid"]))

        r_norm = self.client.post("/analyze-image", json={"image": norm_b64, "patient_name": "Patient_Norm"}, headers=self.auth_headers)
        self.assertEqual(r_norm.status_code, 200)
        d_norm = r_norm.get_json()
        self.assertLess(d_norm["probability"], 15.0)
        self.assertLess(d_norm["detail_scores"]["cavitation"], 25.0)
        self.assertTrue(d_norm["spectra_v2"]["ctr_valid"])
        self.assertIsNotNone(d_norm["spectra_v2"]["ctr"])
        self.assertIn("LOW RISK", d_norm["report"])

    def test_basal_effusion_failsafe_blocks_normal_hallucination(self) -> None:
        eff_rgb = _make_synthetic_effusion_cxr()
        r_eff = self.client.post("/analyze-image", json={"image": _encode_rgb_b64(eff_rgb), "patient_name": "Patient_Eff"}, headers=self.auth_headers)
        self.assertEqual(r_eff.status_code, 200)
        d = r_eff.get_json()
        for key in ("consolidation", "effusion", "cavitation", "fibrosis", "nodules"):
            self.assertIn(key, d["detail_scores"])
        # Task 1 (KL-1) keeps effusion strictly max(Right, Left); synthetic white-out triggers either neural effusion or BS-2b asymmetry alert
        sv2 = d.get("spectra_v2", {})
        self.assertLessEqual(
            abs(d["detail_scores"]["effusion"] - max(sv2.get("right_effusion_pct", 0.0), sv2.get("left_effusion_pct", 0.0))),
            2.0,
        )
        has_eff_or_asym_alert = (d["detail_scores"]["effusion"] >= 35.0) or ("BS-2b" in d.get("triggered_rules", []))
        self.assertTrue(has_eff_or_asym_alert, f"Expected effusion or BS-2b asymmetry banner, got: {d.get('triggered_rules')}")
        self.assertNotIn("LOW RISK / TIADA TANDA AKTIF", d["report"])

    def test_clinical_audit_report_fixes_1_to_7(self) -> None:
        from report_generator import generate_tb_report

        # Fix 1: High TB (93.8%) with Effusion (57.7%) must stay RISIKO TINGGI PTB (never Non-TB Effusion)
        html_tb_eff = generate_tb_report(
            patient_name="AUDIT-CASE10",
            tb_prediction_percentage=93.8,
            detail_scores={"consolidation": 8.7, "effusion": 57.7, "cavitation": 0.6, "fibrosis": 75.1, "nodules": 11.9, "miliary": 0.0},
            ctr_value=0.495,
            bayes_info={"posterior_ppv_pct": 82.0, "platt_balanced_pct": 93.8, "assumed_prevalence_pct": 8.0},
            spectra_v2={
                "primary_risk_driver": "tb",
                "neural_tb_pct": 93.8,
                "v2_effusion_side": "Right (Kanan)",
                "ctr_valid": True,
                "supported_classes_pct": {
                    "TB_ACT_INFILTRATE": 93.4,
                    "TB_ACT_CONSOLIDATION": 8.7,
                    "TB_INACT_FIBROSIS": 75.1,
                    "CA_SPN_NODULE": 11.9,
                    "CA_MASS": 2.8,
                    "CARDIO_CARDIOMEGALY": 4.3,
                    "CRIT_PNEUMOTHORAX": 5.9,
                    "AIR_HYPERINFLATION": 27.4,
                    "PLEURA_EFFUSION_RIGHT": 57.7,
                    "PLEURA_EFFUSION_LEFT": 0.2,
                },
            },
        )
        self.assertIn("RISIKO TINGGI TIBI PARU-PARU (PTB)", html_tb_eff)
        self.assertNotIn("SKOR KEABNORMALAN CXR (BUKAN-TB)", html_tb_eff)
        self.assertIn("Kanan", html_tb_eff)
        self.assertIn("ANGGARAN POSITIF SEBENAR TB (PPV TB)", html_tb_eff)

        # Fix 2a: Cardiomegaly LHI branch (TB < 30%, CTR >= 0.55, CARDIO >= 70%)
        html_cardio = generate_tb_report(
            patient_name="AUDIT-CASE13",
            tb_prediction_percentage=5.0,
            detail_scores={"consolidation": 0.3, "effusion": 3.1, "cavitation": 1.0, "fibrosis": 8.1, "nodules": 4.2},
            ctr_value=0.641,
            spectra_v2={
                "cardiomegaly_flag": True,
                "cardiomegaly_pct": 99.0,
                "ctr_valid": True,
                "supported_classes_pct": {
                    "TB_ACT_INFILTRATE": 4.5,
                    "CA_MEDIASTINAL_WIDENING": 90.0,
                    "CARDIO_CARDIOMEGALY": 99.0,
                    "AIR_HYPERINFLATION": 19.0,
                },
            },
        )
        # JS-3 / JS-4 / BS-4: Cardiomegaly (99%) + CTR 0.641 triggers safety escalation (never LOW RISK)
        self.assertIn("TANDA KARDIOMEGALI KETARA", html_cardio)
        self.assertIn("SEMAKAN MO", html_cardio)
        self.assertNotIn("LOW RISK / TIADA TANDA AKTIF PTB", html_cardio)
        self.assertNotIn("pemantauan mengikut protokol saringan kesihatan rutin", html_cardio)
        self.assertIn("ECG", html_cardio)

        # Fix 2b: Safety warning escalates Page 1 away from green LOW RISK & forbids routine follow-up
        html_sw = generate_tb_report(
            patient_name="AUDIT-CASE15",
            tb_prediction_percentage=22.9,
            detail_scores={"consolidation": 4.3, "effusion": 48.4, "cavitation": 2.1, "fibrosis": 14.7, "nodules": 8.4},
            ctr_value=0.595,
            safety_warning="Terdapat percanggahan antara skor risiko TB (22.9%) dan Efusi (48.4%). Wajib disemak oleh Pegawai Perubatan (MO).",
            spectra_v2={
                "cardiomegaly_flag": True,
                "cardiomegaly_pct": 92.9,
                "ctr_valid": True,
                "supported_classes_pct": {
                    "TB_ACT_INFILTRATE": 20.5,
                    "TB_ACT_HILAR_ADENOPATHY": 71.1,
                    "CARDIO_CARDIOMEGALY": 92.9,
                },
            },
        )
        self.assertIn("INDETERMINATE", html_sw)
        self.assertNotIn("LOW RISK / TIADA TANDA AKTIF PTB", html_sw)
        self.assertNotIn("pemantauan mengikut protokol saringan kesihatan rutin", html_sw)

        # Fix 3: Hidden v2.1 classes + no "paru-paru kelihatan bersih" at TB=29.3% / ILD=40.6% / MED=93.8%
        html_hidden = generate_tb_report(
            patient_name="AUDIT-CASE05",
            tb_prediction_percentage=29.3,
            detail_scores={"consolidation": 3.7, "effusion": 0.7, "cavitation": 0.8, "fibrosis": 15.5, "nodules": 3.5},
            ctr_value=0.517,
            spectra_v2={
                "ctr_valid": True,
                "supported_classes_pct": {
                    "TB_ACT_INFILTRATE": 27.6,
                    "CA_MEDIASTINAL_WIDENING": 93.8,
                    "ILD_RETICULAR": 40.6,
                    "CARDIO_CARDIOMEGALY": 31.6,
                },
            },
        )
        self.assertIn("INDETERMINATE", html_hidden)
        self.assertIn("Pelebaran Mediastinum", html_hidden)
        self.assertIn("Retikular / Interstisial", html_hidden)
        self.assertNotIn("Kedua-dua belah paru-paru kelihatan bersih", html_hidden)

        # Fix 4: CTR suppressed when PLEURA_EFFUSION_RIGHT/LEFT >= 50%
        html_ctr_guard = generate_tb_report(
            patient_name="AUDIT-CASE27",
            tb_prediction_percentage=88.0,
            detail_scores={"consolidation": 6.2, "effusion": 88.0, "cavitation": 2.0, "fibrosis": 1.5, "nodules": 1.0, "miliary": 0.0},
            ctr_value=0.532,
            spectra_v2={
                "primary_risk_driver": "non_tb_effusion",
                "neural_tb_pct": 21.4,
                "v2_effusion_side": "Left (Kiri)",
                "ctr_valid": True,
                "supported_classes_pct": {
                    "TB_ACT_INFILTRATE": 18.0,
                    "PLEURA_EFFUSION_RIGHT": 88.0,
                    "PLEURA_EFFUSION_LEFT": 74.1,
                    "TB_ACT_MILIARY": 0.0,
                },
            },
        )
        self.assertIn("Tidak Dapat Diukur", html_ctr_guard)
        self.assertIn("bintik nodul tibi miliar (0.0%)", html_ctr_guard)
        self.assertNotIn("bintik nodul tibi miliar (1.0%)", html_ctr_guard)

        # Fix 5: Hyperinflation branch must NEVER show false "Kualiti imej terjejas oleh artifak"
        html_hyp = generate_tb_report(
            patient_name="AUDIT-CASE11",
            tb_prediction_percentage=11.0,
            detail_scores={"consolidation": 0.5, "effusion": 0.7, "cavitation": 0.5, "fibrosis": 20.8, "nodules": 6.0},
            ctr_value=0.442,
            spectra_v2={
                "hyperinflation_flag": True,
                "hyperinflation_pct": 26.4,
                "ctr_valid": True,
                "supported_classes_pct": {
                    "TB_ACT_INFILTRATE": 10.6,
                    "AIR_HYPERINFLATION": 26.4,
                },
            },
        )
        self.assertIn("HIPERINFLASI", html_hyp)
        self.assertNotIn("Kualiti imej terjejas oleh artifak", html_hyp)
        self.assertIn("Spirometri", html_hyp)

        # Fix 6 / BS-1 (interim v2.1.1): Pneumothorax 44.2% >= 20% triggers BS-1 EMERGENCY alert
        html_pneu = generate_tb_report(
            patient_name="AUDIT-CASE07",
            tb_prediction_percentage=99.5,
            detail_scores={"consolidation": 98.8, "effusion": 6.7, "cavitation": 95.2, "fibrosis": 62.5, "nodules": 33.8},
            ctr_value=0.508,
            spectra_v2={
                "ctr_valid": True,
                "supported_classes_pct": {
                    "TB_ACT_INFILTRATE": 98.6,
                    "CRIT_PNEUMOTHORAX": 44.2,
                },
            },
        )
        self.assertIn("AMARAN KECEMASAN", html_pneu)
        self.assertIn("[BS-1]", html_pneu)

        # Fix 7: INDETERMINATE drops untriggered single-digit scores from summary list
        html_indet = generate_tb_report(
            patient_name="AUDIT-CASE24",
            tb_prediction_percentage=22.9,
            detail_scores={"consolidation": 1.7, "effusion": 0.4, "cavitation": 1.2, "fibrosis": 51.2, "nodules": 25.3},
            ctr_value=0.392,
            spectra_v2={
                "non_tb_safety_net": True,
                "ctr_valid": True,
                "supported_classes_pct": {
                    "TB_ACT_INFILTRATE": 21.8,
                    "TB_INACT_FIBROSIS": 51.2,
                    "CA_SPN_NODULE": 25.3,
                    "CA_MASS": 8.5,
                    "CRIT_PNEUMOTHORAX": 3.5,
                },
            },
        )
        self.assertIn("Fibrosis: 51.2%, Nodul: 25.3%", html_indet)
        self.assertNotIn("Massa: 8.5%", html_indet)
        self.assertNotIn("Pneumotoraks: 3.5%", html_indet)
        self.assertIn("Pegawai Perubatan (MO).", html_indet)

        # Mixed TB + Effusion header consistency & ASCII >= glyph safety
        html_mixed = generate_tb_report(
            patient_name="AUDIT-CASE28",
            tb_prediction_percentage=85.8,
            detail_scores={"consolidation": 15.0, "effusion": 85.8, "cavitation": 2.0, "fibrosis": 12.0, "nodules": 4.0},
            ctr_value=None,
            spectra_v2={
                "primary_risk_driver": "tb",
                "neural_tb_pct": 60.8,
                "v2_effusion_side": "Right (Kanan)",
                "ctr_valid": False,
                "supported_classes_pct": {
                    "TB_ACT_INFILTRATE": 58.0,
                    "PLEURA_EFFUSION_RIGHT": 85.8,
                    "PLEURA_EFFUSION_LEFT": 1.2,
                },
            },
        )
        self.assertIn("SKOR RISIKO GABUNGAN (PTB + EFUSI)", html_mixed)
        self.assertNotIn("&ge;", html_mixed)
        self.assertNotIn("&ge;", html_indet)
        self.assertIn("&gt;=", html_indet)


if __name__ == "__main__":
    unittest.main()
