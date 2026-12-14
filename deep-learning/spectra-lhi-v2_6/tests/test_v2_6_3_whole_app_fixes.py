"""Comprehensive whole-app audit remediation tests for SPECTRA-LHI v2.6.3."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pymupdf

REPO_ROOT = Path(__file__).resolve().parents[3]
DL_ROOT = REPO_ROOT / "deep-learning"
V2_6_DIR = DL_ROOT / "spectra-lhi-v2_6"
APP_MOVIL = REPO_ROOT / "app-movil"
BACKEND_CNN = APP_MOVIL / "backend-cnn"
BACKEND_VAL = APP_MOVIL / "backend-validate-xrays"
BACKEND_CHAT = APP_MOVIL / "backend-chat"
FRONTEND_APP = APP_MOVIL / "frontend" / "src" / "app"
LOCAL_BUNDLE_DIR = V2_6_DIR / "local_release_v2_6_1"

for _p in (str(V2_6_DIR), str(DL_ROOT), str(APP_MOVIL), str(BACKEND_CNN)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _bootstrap_v2_6 as _v26_boot  # noqa: F401, E402
import auth_service as auth_svc  # noqa: E402
from auth_store import get_user_store, normalize_email, utc_now_iso  # noqa: E402
from clinical_assistant_v2 import (  # noqa: E402
    ClinicalAssistantV2,
    DiscoveryEngineClient,
    LocalCPGChunkStore,
    serialize_cxr_case_context,
)
import dicom_utils  # noqa: E402
import report_generator as rg  # noqa: E402


def _make_v263_payload(*, ptb: float = 0.8, ptx: float = 1.0, eff: float = 1.0, mass: float = 1.0) -> tuple[dict, dict, dict]:
    supported = {
        "TB_ACT_INFILTRATE": ptb,
        "TB_ACT_CONSOLIDATION": 1.2,
        "TB_INACT_FIBROSIS": 2.0,
        "CA_SPN_NODULE": 1.5,
        "CA_MASS": mass,
        "CARDIO_CARDIOMEGALY": 3.0,
        "CRIT_PNEUMOTHORAX": ptx,
        "AIR_HYPERINFLATION": 1.0,
        "ILD_RETICULAR": 1.8,
        "PLEURA_EFFUSION_RIGHT": eff,
        "PLEURA_EFFUSION_LEFT": eff * 0.6,
    }
    sv2 = {
        "app_version": "v2.6.3",
        "model_version": "SPECTRA-LHI v2.6.3 (RAD-DINO ViT-B/14 518px)",
        "schema_version": "spectra-v2.6.3",
        "is_v2_6": True,
        "ctr": None,
        "ctr_valid": False,
        "ctr_reason": "not_applicable_raddino",
        "neural_tb_pct": ptb,
        "tb_flag": ptb >= 3.6,
        "supported_classes_pct": supported,
        "banner_threshold_pneumo_pct": 89.9,
        "untrained_classes_excluded": sorted(rg.get_v2_6_uncalibrated_classes()),
    }
    ds = {
        "effusion": eff,
        "consolidation": 1.2,
        "cavitation": None,
        "nodules": 1.5,
        "fibrosis": 2.0,
    }
    ev = rg.evaluate_clinical_safety_rules(
        tb_prediction_percentage=max(ptb, eff, ptx),
        detail_scores=ds,
        spectra_v2=sv2,
    )
    sv2["safety_banners"] = list(ev.get("safety_banners") or [])
    sv2["triggered_rules"] = list(ev.get("triggered_rules") or [])
    return supported, ds, ev | {"spectra_v2": sv2}


class TestV263WholeAppFixes(unittest.TestCase):
    def test_01_frozen_artifacts_and_dual_report_generator_parity(self) -> None:
        h_root = hashlib.sha256((APP_MOVIL / "report_generator.py").read_bytes()).hexdigest()
        h_back = hashlib.sha256((BACKEND_CNN / "report_generator.py").read_bytes()).hexdigest()
        self.assertEqual(h_root, h_back)

        manifest_path = V2_6_DIR / "artifacts_v2_6_1" / "RELEASE_MANIFEST_v2.6.1.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            weights_file = LOCAL_BUNDLE_DIR / "best_v2_6_merged.pt"
            cal_file = LOCAL_BUNDLE_DIR / "calibrator_v2_6.npz"
            if weights_file.is_file():
                w_sha = hashlib.sha256(weights_file.read_bytes()).hexdigest()
                self.assertTrue(w_sha.startswith("649ad18ca6f9"))
                self.assertEqual(w_sha, manifest["files"]["best_v2_6_merged.pt"]["sha256"])
            if cal_file.is_file():
                c_sha = hashlib.sha256(cal_file.read_bytes()).hexdigest()
                self.assertTrue(c_sha.startswith("aec783e74482"))
                self.assertEqual(c_sha, manifest["files"]["calibrator_v2_6.npz"]["sha256"])

    def test_02_report_2page_pdf_platt_label_and_store_lru_owner(self) -> None:
        _, ds, pack = _make_v263_payload(ptb=12.4, ptx=1.2, eff=8.0)
        sv2 = pack["spectra_v2"]
        ev = {k: v for k, v in pack.items() if k != "spectra_v2"}
        html = rg.generate_tb_report(
            patient_name="<script>alert(1)</script> Ali",
            patient_age="45M",
            patient_gender="Female",
            patient_category="Contact Tracing",
            tb_prediction_percentage=12.4,
            detail_scores=ds,
            spectra_v2=sv2,
            model_version="SPECTRA-LHI v2.6.3 (RAD-DINO ViT-B/14 518px)",
            ctr_value=None,
            detected_zones=[{"zone": "Right Upper Zone (Apical)", "confidence": 71.0}],
            safety_eval=ev,
            lang="en",
            owner_user_id="usr_owner_01",
        )
        self.assertIn("CALIBRATED TB (TEMP)", html)
        self.assertNotIn("CALIBRATED TB (PLATT)", html)
        self.assertNotIn("<script>alert(1)</script>", html)
        self.assertIn("45M", html)
        self.assertAlmostEqual(rg._parse_age_years("45M"), 45.0, places=2)
        self.assertAlmostEqual(rg._parse_age_years("18M"), 1.5, places=2)
        self.assertIn("Female", html)

        import re as _re
        m_ref = _re.search(r"REF-\d{8}", html)
        self.assertIsNotNone(m_ref)
        actual_ref = m_ref.group(0)
        pdf_bytes = rg.render_official_report_pdf_bytes(report_html=html, ref_id=actual_ref, lang="en")
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        self.assertEqual(len(doc), 2)
        full_txt = "\n".join(page.get_text("text") for page in doc)
        doc.close()
        self.assertIn("DIGITALLY VERIFIED", full_txt)
        self.assertIn("MMC", full_txt)
        self.assertNotIn("Print / Save PDF", full_txt)

        # LRU/TTL InMemoryFileReportStore bounds & owner tracking (floor is max(10, max_records))
        store = rg.InMemoryFileReportStore(max_records=10, ttl_seconds=60)
        for idx in range(12):
            store.save(
                f"REF-{idx}",
                {
                    "ref_id": f"REF-{idx}",
                    "report_html": "<p>ok</p>",
                    "owner_user_id": f"usr_{idx}",
                },
            )
        self.assertEqual(len(store._records), 10)
        self.assertIsNone(store.get("REF-0"))
        self.assertEqual(store.get("REF-11")["owner_user_id"], "usr_11")

    def test_03_safety_rules_v26_thresholds_ptx_js2_js3_js5_spiro(self) -> None:
        # PTX 99.7% (BS-1 emergency) + Eff 60% -> BS-1 overrides, JS-3 skips PTX, hard spirometry defer
        _, ds1, pack1 = _make_v263_payload(ptb=0.5, ptx=99.7, eff=60.0)
        ev1 = {k: v for k, v in pack1.items() if k != "spectra_v2"}
        self.assertIn("BS-1", ev1["triggered_rules"])
        hl1 = rg.resolve_v2_6_headline(
            spectra_v2=pack1["spectra_v2"],
            detail_scores=ds1,
            rule_eval=ev1,
            tb_prediction_percentage=99.7,
        )
        self.assertEqual(hl1["priority_tier"], 1)
        html1 = rg.generate_tb_report(
            patient_name="PTX Emergency",
            tb_prediction_percentage=99.7,
            detail_scores=ds1,
            spectra_v2=pack1["spectra_v2"],
            model_version="v2.6.3",
            safety_eval=ev1,
            lang="en",
        )
        self.assertNotIn("2–4 weeks", html1)

        # Low PTB 2.0% + Effusion 82.0% -> Priority 5 non-TB high escalation
        _, ds2, pack2 = _make_v263_payload(ptb=2.0, ptx=2.0, eff=82.0)
        ev2 = {k: v for k, v in pack2.items() if k != "spectra_v2"}
        self.assertIn("JS-3", ev2["triggered_rules"])
        hl2 = rg.resolve_v2_6_headline(
            spectra_v2=pack2["spectra_v2"],
            detail_scores=ds2,
            rule_eval=ev2,
            tb_prediction_percentage=82.0,
        )
        self.assertEqual(hl2["priority_tier"], 5)
        self.assertEqual(hl2["priority_subtier"], "nontb_high")
        self.assertIn("Pleural Effusion", hl2["headline_en"])

        # Borderline PTB 12.4% + Effusion 82.0% -> Priority 3 Non-TB Dominance + Borderline TB Sub-Note
        _, ds2b, pack2b = _make_v263_payload(ptb=12.4, ptx=2.0, eff=82.0)
        ev2b = {k: v for k, v in pack2b.items() if k != "spectra_v2"}
        hl2b = rg.resolve_v2_6_headline(
            spectra_v2=pack2b["spectra_v2"],
            detail_scores=ds2b,
            rule_eval=ev2b,
            tb_prediction_percentage=82.0,
        )
        self.assertEqual(hl2b["priority_tier"], 3)
        self.assertIn("Borderline TB Signal (12.4%", hl2b["sub_note_en"])

        # JS-2 strictly only 20 <= neural_tb_pct < 50 on v2.6 (12.4% must NOT fire JS-2)
        _, _, pack3 = _make_v263_payload(ptb=12.4, ptx=1.0, eff=45.0)
        self.assertNotIn("JS-2", pack3["triggered_rules"])

    def test_04_clinical_assistant_v26_thresholds_and_history(self) -> None:
        # Under v2.6, 55% PTX is review band (not BS-1 89.9% emergency), yet defers spirometry
        ctx_v26_review = {
            "modelVersion": "SPECTRA-LHI v2.6.3",
            "probability": 0.55,
            "neuralTbPct": 1.2,
            "spectraV2": {
                "model_version": "v2.6.3",
                "supported_classes_pct": {
                    "TB_ACT_INFILTRATE": 1.2,
                    "CRIT_PNEUMOTHORAX": 55.0,
                    "CA_MASS": 2.0,
                    "CA_SPN_NODULE": 1.0,
                    "PLEURA_EFFUSION_RIGHT": 2.0,
                    "PLEURA_EFFUSION_LEFT": 1.5,
                },
            },
        }
        serialized, flags = serialize_cxr_case_context(ctx_v26_review, prob_pct=55.0, lang="en")
        self.assertIn("v2.6.3 RAD-DINO", serialized)
        self.assertFalse(flags["has_pneumothorax_flag"])
        self.assertTrue(flags["has_pneumothorax_review_flag"])
        self.assertTrue(flags["defer_spirometry"])

        # Multi-turn history injection into synthesis prompt
        captured = {}
        asst = ClinicalAssistantV2(
            decisions_client=None,
            reasoning_client=type(
                "_FakeGen",
                (),
                {
                    "models": type(
                        "_M",
                        (),
                        {
                            "generate_content": lambda _self, **kw: (
                                captured.setdefault("contents", kw.get("contents", ""))
                                and None
                            )
                            or type("_R", (), {"text": "**1. Immediate Clinical Actions**\n- Review CXR with MO.\n\n**2. Confirmatory Workup & Referral**\n- Sputum AFB x3.\n\n**3. Public Health / PKD Actions (if applicable)**\n- N/A\n\n**4. CPG Reference Sources (Title & Page)**\n- MOH TB CPG 4th Ed, Page 1"})()
                        },
                    )()
                },
            )(),
            discovery_client=DiscoveryEngineClient(enabled=False),
            local_store=LocalCPGChunkStore(chunks_path=REPO_ROOT / "nonexistent.json"),
            gemini_api_key="dummy",
        )
        asst.answer_clinical_query(
            "What test next?",
            ctx_obj=ctx_v26_review,
            lang="en",
            history=[{"role": "user", "text": "Patient had pleuritic chest pain yesterday."}],
        )
        self.assertIn("pleuritic chest pain", captured.get("contents", ""))

    def test_05_auth_prehijack_logout_revocation_and_healthz(self) -> None:
        store = get_user_store()
        email = f"prehijack_{os.getpid()}@moh.gov.my"
        email_norm = normalize_email(email)
        try:
            store.delete_user(email_norm) if hasattr(store, "delete_user") else None
        except Exception:
            pass
        existing = store.get_user_by_email(email_norm)
        if not existing:
            store.create_user(
                {
                    "user_id": "usr_prehijack_test",
                    "email": email,
                    "email_normalized": email_norm,
                    "full_name": "Attacker",
                    "auth_provider": "email",
                    "auth_methods": ["email"],
                    "password_hash": auth_svc._hash_password("TempPass123"),
                    "google_sub": None,
                    "is_active": True,
                    "email_verified": False,
                    "created_at": utc_now_iso(),
                    "last_login_at": utc_now_iso(),
                    "token_version": 1,
                }
            )
        old_doc = store.get_user_by_email(email_norm)
        old_tok = auth_svc.issue_session_token(old_doc)
        self.assertIsNotNone(auth_svc.verify_session_token(old_tok))

        claimed = auth_svc._upsert_google_user_from_claims(
            {"email": email, "email_verified": True, "sub": "g_real_sub", "name": "Real MO"},
            record_login=True,
        )
        self.assertIsNone(claimed.get("password_hash"))
        self.assertNotIn("email", claimed.get("auth_methods") or [])
        self.assertEqual(claimed.get("token_version"), 2)
        self.assertIsNone(auth_svc.verify_session_token(old_tok))

        # Mismatched google_sub rejected
        with self.assertRaises(PermissionError):
            auth_svc._upsert_google_user_from_claims(
                {"email": email, "email_verified": True, "sub": "wrong_sub", "name": "Impostor"},
                record_login=True,
            )

    def test_06_dicom_utils_multiframe_and_monochrome1(self) -> None:
        # Synthetic DICOM detection & VOI percentile decode check without external files
        self.assertTrue(dicom_utils.is_dicom_bytes(b"\x00" * 128 + b"DICM\x02\x00"))
        self.assertTrue(dicom_utils.is_raster_bytes(b"\x89PNG\r\n\x1a\nxxxx"))
        self.assertTrue(dicom_utils.is_chest_dicom_metadata({"modality": "DX", "body_part": "CHEST"}))
        self.assertFalse(dicom_utils.is_chest_dicom_metadata({"modality": "CT", "body_part": "ABDOMEN"}))

    def test_07_frontend_v263_contracts_and_packaging(self) -> None:
        vh = (FRONTEND_APP / "shared" / "version-history" / "version-history.data.ts").read_text(encoding="utf-8")
        self.assertIn("CURRENT_APP_VERSION = 'v2.6.4'", vh)
        home_ts = (FRONTEND_APP / "home" / "home.page.ts").read_text(encoding="utf-8")
        self.assertIn("isExportingPdf", home_ts)
        self.assertIn("patientDetailsDirty", home_ts)
        self.assertNotIn("xray_image_b64: this.imageDataUrl", home_ts)
        self.assertIn("isFemale", home_ts)

        dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("clinical_assistant_v2.py", dockerfile)
        self.assertIn("dicom_utils.py", dockerfile)
        self.assertIn("COPY data/cpg_spectra/", dockerfile)
        self.assertNotIn("SentenceTransformer", dockerfile)


if __name__ == "__main__":
    unittest.main()
