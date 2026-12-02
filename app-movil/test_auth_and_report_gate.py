"""
Ujian unit & integrasi untuk Gerbang Akaun Pengguna (E-mel + Google),
Penebusan Laporan Terlindung, Panel Pembangun (`zero4eleven@gmail.com`),
dan Pengawal Keselamatan Data (`auth_store`, `auth_service`, `cloud_run_server`).
"""

import base64
import glob
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

APP_MOVIL_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(APP_MOVIL_DIR, ".."))
if APP_MOVIL_DIR not in sys.path:
    sys.path.insert(0, APP_MOVIL_DIR)

from auth_store import reset_user_store  # noqa: E402
import cloud_run_server  # noqa: E402


def _load_sample_xray_data_url() -> str:
    matches = sorted(
        glob.glob(os.path.join(REPO_ROOT, "deep-learning", "spectra-lhi-v2", "data_curated", "images", "*.png"))
    )
    with open(matches[0], "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")


class TestAuthAndReportGate(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._env_backup = {
            k: os.environ.get(k)
            for k in (
                "SPECTRA_LOCAL_AUTH_DIR",
                "SPECTRA_AUTH_STORAGE",
                "GCS_ARCHIVE_BUCKET",
                "SPECTRA_ARCHIVE_BUCKET",
                "SPECTRA_AUTH_SECRET",
                "SPECTRA_ADMIN_EMAILS",
                "SPECTRA_AUTH_ENFORCE_REPORT",
            )
        }
        os.environ["SPECTRA_LOCAL_AUTH_DIR"] = self._tmp.name
        os.environ["SPECTRA_AUTH_STORAGE"] = "local"
        os.environ["GCS_ARCHIVE_BUCKET"] = ""
        os.environ["SPECTRA_ARCHIVE_BUCKET"] = ""
        os.environ["SPECTRA_AUTH_SECRET"] = "test-secret-spectra-pkdkn-2026-auth-gate"
        os.environ["SPECTRA_ADMIN_EMAILS"] = "zero4eleven@gmail.com"
        os.environ["SPECTRA_AUTH_ENFORCE_REPORT"] = "1"
        reset_user_store()
        self.client = cloud_run_server.app.test_client()

    def tearDown(self) -> None:
        reset_user_store()
        for k, v in self._env_backup.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmp.cleanup()

    def test_01_email_register_login_duplicate_and_invalid(self):
        r = self.client.post("/api/auth/register", json={
            "email": "dr.ali@moh.gov.my",
            "password": "Password123",
            "full_name": "=CMD|Dr. Ali",
            "facility": "KK Kuala Nerus",
        })
        self.assertEqual(r.status_code, 201)
        data = r.get_json()
        self.assertTrue(data["ok"])
        self.assertIn("token", data)
        self.assertNotIn("password_hash", data["user"])
        self.assertFalse(data["user"]["is_admin"])

        # Daftar semula e-mel sama -> 409
        r_dup = self.client.post("/api/auth/register", json={
            "email": "DR.ALI@moh.gov.my",
            "password": "Password123",
        })
        self.assertEqual(r_dup.status_code, 409)

        # Kata laluan salah -> 401
        r_bad = self.client.post("/api/auth/login", json={
            "email": "dr.ali@moh.gov.my",
            "password": "WrongPassword1",
        })
        self.assertEqual(r_bad.status_code, 401)

        # Log masuk sah -> 200
        r_ok = self.client.post("/api/auth/login", json={
            "email": "dr.ali@moh.gov.my",
            "password": "Password123",
        })
        self.assertEqual(r_ok.status_code, 200)
        self.assertEqual(r_ok.get_json()["user"]["login_count"], 2)

    def test_02_admin_takeover_blocked_and_google_admin_panel(self):
        # Halang daftar awam kata laluan menggunakan e-mel pembangun
        r_takeover = self.client.post("/api/auth/register", json={
            "email": "zero4eleven@gmail.com",
            "password": "AttackerPassword1",
        })
        self.assertEqual(r_takeover.status_code, 403)

        # Pengguna biasa tidak boleh buka /api/admin/users -> 403
        r_user = self.client.post("/api/auth/register", json={
            "email": "jururawat@moh.gov.my",
            "password": "Password123",
            "full_name": "=1+1",
        })
        user_tok = r_user.get_json()["token"]
        r_forbidden = self.client.get(
            "/api/admin/users",
            headers={"Authorization": f"Bearer {user_tok}"},
        )
        self.assertEqual(r_forbidden.status_code, 403)

        # Pembangun log masuk melalui Google Sign-In -> 200 pada /api/admin/users & CSV
        fake_claims = {
            "email": "zero4eleven@gmail.com",
            "email_verified": True,
            "sub": "google-uid-dev-001",
            "name": "Pembangun SPECTRA",
            "picture": "https://example.com/dev.png",
        }
        with patch("auth_service._verify_google_or_firebase_token", return_value=fake_claims):
            r_g = self.client.post("/api/auth/google", json={"id_token": "mock-firebase-jwt"})
        self.assertEqual(r_g.status_code, 200)
        g_data = r_g.get_json()
        self.assertTrue(g_data["user"]["is_admin"])
        dev_tok = g_data["token"]

        r_adm = self.client.get(
            "/api/admin/users",
            headers={"Authorization": f"Bearer {dev_tok}"},
        )
        self.assertEqual(r_adm.status_code, 200)
        adm_json = r_adm.get_json()
        self.assertEqual(adm_json["summary"]["total_users"], 2)

        r_csv = self.client.get(
            "/api/admin/users/export.csv",
            headers={"Authorization": f"Bearer {dev_tok}"},
        )
        self.assertEqual(r_csv.status_code, 200)
        csv_text = r_csv.data.decode("utf-8-sig")
        self.assertIn("'=1+1", csv_text)  # Peneutralan CSV formula injection

    def test_03_analyze_gate_requires_google_and_writes_audit(self):
        img_url = _load_sample_xray_data_url()

        # 1. Endpoint kesihatan kekal awam tanpa log masuk -> 200
        for ep in ("/ping", "/api/ping", "/api/cnn/ping"):
            r_h = self.client.get(ep)
            self.assertEqual(r_h.status_code, 200, f"{ep} should stay unauthenticated")

        # 2. Imbasan tanpa log masuk disekat dengan 401 AUTH_REQUIRED
        r_unauth = self.client.post("/api/cnn/analyze-image", json={
            "image": img_url,
            "lang": "ms",
        })
        self.assertEqual(r_unauth.status_code, 401)
        d_unauth = r_unauth.get_json()
        self.assertEqual(d_unauth["code"], "AUTH_REQUIRED")
        self.assertIn("Google", d_unauth["error"])

        # 3. Log masuk melalui Google Sign-In -> 200 di /api/cnn/analyze-image berserta laporan penuh & audit ref_id
        fake_claims = {
            "email": "dr.siti@moh.gov.my",
            "email_verified": True,
            "sub": "google-uid-clinical-007",
            "name": "Dr. Siti",
        }
        with patch("auth_service._verify_google_or_firebase_token", return_value=fake_claims):
            r_g = self.client.post("/api/auth/google", json={"id_token": "mock-firebase-jwt"})
        self.assertEqual(r_g.status_code, 200)
        tok = r_g.get_json()["token"]
        uid = r_g.get_json()["user"]["user_id"]

        r_scan = self.client.post(
            "/api/cnn/analyze-image",
            json={"image": img_url, "patient_name": "Ahmad 900101-11-1234", "lang": "ms"},
            headers={"Authorization": f"Bearer {tok}"},
        )
        self.assertEqual(r_scan.status_code, 200)
        d_scan = r_scan.get_json()
        self.assertFalse(d_scan["report_locked"])
        self.assertIsNone(d_scan["report_token"])
        self.assertIn("<html", d_scan["report"].lower())
        self.assertTrue(d_scan.get("ref_id"))

        # 4. Token Bearer Firebase ID langsung juga disokong pada /api/cnn/analyze-image
        with patch("auth_service._verify_google_or_firebase_token", return_value=fake_claims):
            r_direct = self.client.post(
                "/api/cnn/analyze-image",
                json={"image": img_url, "lang": "en"},
                headers={"Authorization": "Bearer header.payload.signature"},
            )
        self.assertEqual(r_direct.status_code, 200)

        # 5. Semak audit trail merekod uid/email/ref_id tanpa No. IC penuh
        audit_dir = os.path.join(self._tmp.name, "audit")
        audit_files = [os.path.join(dp, fn) for dp, _, fns in os.walk(audit_dir) for fn in fns if fn.endswith(".json")]
        audit_blobs = []
        for p in audit_files:
            with open(p, encoding="utf-8") as af:
                audit_blobs.append(af.read())
        self.assertTrue(any(uid in b and "dr.siti@moh.gov.my" in b and d_scan["ref_id"] in b for b in audit_blobs))
        self.assertFalse(any("900101-11-1234" in b for b in audit_blobs))

        # 6. Tuntutan laporan legasi tanpa log masuk masih kekal 401 (guna klien baharu tanpa kuki sesi)
        fresh_client = cloud_run_server.app.test_client()
        r_claim_unauth = fresh_client.post("/api/reports/claim", json={"report_token": "x", "action": "view"})
        self.assertEqual(r_claim_unauth.status_code, 401)


if __name__ == "__main__":
    unittest.main()
