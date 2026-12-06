"""Unit & integration tests for SPECTRA 3-Engine Clinical AI CPG Assistant (`feat/clinical-ai-cpg`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import requests

APP_MOVIL_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_MOVIL_DIR.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
for p in (str(APP_MOVIL_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from clinical_assistant_v2 import (  # noqa: E402
    CALIBRATED_FINDING_THRESHOLDS,
    ClinicalAssistantV2,
    DEFAULT_MANIFEST_PATH,
    DiscoveryEngineClient,
    LocalCPGChunkStore,
    VerifiedQACache,
    resolve_clinical_model,
    serialize_cxr_case_context,
)
from fetch_spectra_cpg_corpus import (  # noqa: E402
    download_corpus_item,
    extract_pdf_links_from_html,
    has_pdf_magic_bytes,
    is_valid_pdf_bytes,
)


class _FakeDecisionClient:
    """Mock of `genai.Client(http_options={'api_version': 'v1beta'})` exposing `decisions.create`."""

    def __init__(self, handler) -> None:
        self.calls = []
        self.decisions = SimpleNamespace(create=self._create)
        self._handler = handler

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        answers = self._handler(kwargs)
        wrapped = {k: SimpleNamespace(**v) for k, v in answers.items()}
        return SimpleNamespace(answers=wrapped)


class _FakeReasoningClient:
    """Mock of `genai.Client` exposing `models.generate_content` & `models.generate_content_stream`."""

    def __init__(self, text_response: str = "Grounded KKM clinical synthesis.") -> None:
        self.calls = []
        self.text_response = text_response
        self.models = SimpleNamespace(
            generate_content=self._generate_content,
            generate_content_stream=self._generate_content_stream,
        )

    def _generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(text=self.text_response)

    def _generate_content_stream(self, **kwargs):
        self.calls.append(kwargs)
        for part in [self.text_response[:20], self.text_response[20:]]:
            if part:
                yield SimpleNamespace(text=part)


class _FakeHTTPResp:
    def __init__(self, status_code: int, json_body=None, content: bytes = b"", text: str = "", headers=None, url: str = "") -> None:
        self.status_code = status_code
        self._json = json_body
        self.content = content
        self.text = text
        self.headers = headers or {}
        self.url = url

    def json(self):
        return self._json


class TestClinicalAssistantCPG(unittest.TestCase):
    def test_01_corpus_manifest_14_pdfs_and_magic_bytes_verifier(self) -> None:
        self.assertTrue(DEFAULT_MANIFEST_PATH.is_file())
        manifest = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
        docs = manifest.get("documents", [])
        self.assertEqual(len(docs), 14)

        covered_findings = set()
        covered_domains = set()
        for doc in docs:
            self.assertTrue(doc["id"])
            self.assertTrue(doc["url"].startswith("https://"))
            covered_findings.update(doc.get("spectra_findings", []))
            covered_domains.update(doc.get("clinical_domains", []))

        self.assertEqual(set(CALIBRATED_FINDING_THRESHOLDS.keys()), covered_findings)
        self.assertTrue({"tb_active_workup", "pkd_contact_ltbi", "lhi_nodule_cancer", "pleural_pneumothorax", "cap_copd_ild_hf"} <= covered_domains)

        # Magic-byte verification: valid PDF vs HTML challenge page
        valid_pdf = b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog >>\nendobj\n" + (b"0" * 1200)
        html_fake = b"<!DOCTYPE html><html><body>Access Denied / Cloudflare</body></html>" + (b" " * 1200)
        self.assertTrue(has_pdf_magic_bytes(valid_pdf))
        self.assertTrue(is_valid_pdf_bytes(valid_pdf))
        self.assertFalse(has_pdf_magic_bytes(html_fake))
        self.assertFalse(is_valid_pdf_bytes(html_fake))

        # HTML landing-page fallback parser ("Muat Turun" link on moh.gov.my)
        sample_html = (
            '<html><body><a href="/about">Utama</a>'
            '<a href="/files/nsptb_2021.pdf">Muat Turun Garis Panduan PDF</a></body></html>'
        )
        extracted = extract_pdf_links_from_html(sample_html, "https://www.moh.gov.my/pelan/nsptb")
        self.assertEqual(extracted[0], "https://www.moh.gov.my/files/nsptb_2021.pdf")

        # Download item landing fallback + 403 manual drop-in handling
        class _FakeSession(requests.Session):
            def get(self, url, **kwargs):
                if url == "https://example.org/direct.pdf":
                    return _FakeHTTPResp(200, content=html_fake, headers={"Content-Type": "text/html"})
                if url == "https://example.org/landing":
                    return _FakeHTTPResp(200, text=sample_html, url="https://www.moh.gov.my/pelan/nsptb")
                if url == "https://www.moh.gov.my/files/nsptb_2021.pdf":
                    return _FakeHTTPResp(200, content=valid_pdf, headers={"Content-Type": "application/pdf"})
                return _FakeHTTPResp(403, content=b"Forbidden")

        with tempfile.TemporaryDirectory() as td:
            pdf_dir = Path(td)
            res_ok = download_corpus_item(
                {"id": "kkm_test", "title": "Test Doc", "url": "https://example.org/direct.pdf", "landing_url": "https://example.org/landing"},
                pdf_dir=pdf_dir,
                session=_FakeSession(),
            )
            self.assertEqual(res_ok["status"], "DOWNLOADED")
            self.assertTrue((pdf_dir / "kkm_test.pdf").is_file())

            res_403 = download_corpus_item(
                {"id": "blocked_doc", "title": "Blocked Doc", "url": "https://example.org/403.pdf"},
                pdf_dir=pdf_dir,
                session=_FakeSession(),
            )
            self.assertEqual(res_403["status"], "MANUAL_DROP_IN_REQUIRED")
            self.assertFalse((pdf_dir / "blocked_doc.pdf").exists())

    def test_02_decisions_api_v1beta_routing_emergency_oos_cache_and_fallback(self) -> None:
        # 1) Emergency + 5-question triage + CDSS safety call via gemini-decision-1
        def _triage_or_safety(kwargs):
            qs = kwargs["questions"]
            if "is_acute_emergency" in qs:
                return {
                    "is_acute_emergency": {"type": "noul", "noul": 0.91, "confidence": 0.95},
                    "clinical_domain": {"type": "choice", "choice": "pleural_pneumothorax", "confidence": 0.94},
                    "thinking_effort": {"type": "choice", "choice": "HIGH", "confidence": 0.92},
                    "asks_drug_dosage": {"type": "noul", "noul": 0.05, "confidence": 0.90},
                    "eligible_for_verified_cache": {"type": "noul", "noul": 0.05, "confidence": 0.90},
                }
            return {
                "claims_standalone_diagnosis": {"type": "noul", "noul": 0.04, "confidence": 0.96},
                "fabricates_ungrounded_prescription": {"type": "noul", "noul": 0.02, "confidence": 0.97},
            }

        dec = _FakeDecisionClient(_triage_or_safety)
        reason = _FakeReasoningClient(
            text_response="**1. Immediate Clinical Actions**\n- Perform urgent Medical Officer pleural decompression assessment for Pneumothorax.\n\n**2. Confirmatory Workup & Referral**\n- Bedside clinical exam.\n\n**3. Public Health / PKD Actions (if applicable)**\n- N/A\n\n**4. CPG Reference Sources (Title & Page)**\n- BTS Pleural Disease Guideline 2023 (p.1)"
        )
        assistant = ClinicalAssistantV2(
            decisions_client=dec,
            reasoning_client=reason,
            discovery_client=DiscoveryEngineClient(enabled=False),
            local_store=LocalCPGChunkStore(chunks_path=Path("/nonexistent_chunks.json")),
            gemini_api_key="dummy-key",
        )
        out = assistant.answer_clinical_query(
            "Tension pneumothorax with SpO2 84%",
            ctx_obj={"probability": 0.15, "spectraV2": {"supported_classes_pct": {"CRIT_PNEUMOTHORAX": 48.0}}},
            lang="en",
        )
        self.assertTrue(out["ok"])
        self.assertTrue(out["metadata"]["emergency_banner"])
        self.assertEqual(out["metadata"]["clinical_domain"], "pleural_pneumothorax")
        self.assertEqual(out["metadata"]["thinking_effort"], "HIGH")
        self.assertEqual(dec.calls[0]["model"], "gemini-decision-1")

        # 2) Out-of-scope immediate short-circuit (0 calls to gemini-4-hydrogen)
        dec_oos = _FakeDecisionClient(
            lambda kwargs: {
                "is_acute_emergency": {"type": "noul", "noul": 0.01, "confidence": 0.99},
                "clinical_domain": {"type": "choice", "choice": "out_of_scope", "confidence": 0.97},
                "thinking_effort": {"type": "choice", "choice": "LOW", "confidence": 0.95},
                "asks_drug_dosage": {"type": "noul", "noul": 0.01, "confidence": 0.99},
                "eligible_for_verified_cache": {"type": "noul", "noul": 0.01, "confidence": 0.99},
            }
        )
        reason_oos = _FakeReasoningClient()
        assistant_oos = ClinicalAssistantV2(
            decisions_client=dec_oos,
            reasoning_client=reason_oos,
            discovery_client=DiscoveryEngineClient(enabled=False),
            gemini_api_key="dummy-key",
        )
        oos_out = assistant_oos.answer_clinical_query("What is the best nasi lemak recipe?", ctx_obj={}, lang="ms")
        self.assertEqual(oos_out["metadata"]["clinical_domain"], "out_of_scope")
        self.assertEqual(len(reason_oos.calls), 0)

        # 3) Verified Q&A cache hit (<200ms) bypasses LLM when eligible_for_verified_cache >= 0.70
        with tempfile.TemporaryDirectory() as td:
            qa_file = Path(td) / "qa.json"
            qa_file.write_text(
                json.dumps(
                    {
                        "items": [
                            {
                                "id": "qa_1",
                                "clinical_domain": "tb_active_workup",
                                "lang": "ms",
                                "question": "Apakah regimen standard PTB dewasa?",
                                "answer": "**1. Tindakan Klinikal Segera**\n- Regimen standard ialah 2HRZE/4HR mengikut CPG MaHTAS TB Edisi ke-4.",
                                "grounding_score": 0.94,
                                "citations": [{"title": "CPG TB MaHTAS 4th Ed", "page": 32}],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            dec_cache = _FakeDecisionClient(
                lambda kwargs: {
                    "is_acute_emergency": {"type": "noul", "noul": 0.01, "confidence": 0.99},
                    "clinical_domain": {"type": "choice", "choice": "tb_active_workup", "confidence": 0.93},
                    "thinking_effort": {"type": "choice", "choice": "LOW", "confidence": 0.91},
                    "asks_drug_dosage": {"type": "noul", "noul": 0.10, "confidence": 0.90},
                    "eligible_for_verified_cache": {"type": "noul", "noul": 0.92, "confidence": 0.94},
                }
            )
            reason_cache = _FakeReasoningClient()
            assistant_cache = ClinicalAssistantV2(
                decisions_client=dec_cache,
                reasoning_client=reason_cache,
                discovery_client=DiscoveryEngineClient(enabled=False),
                qa_cache=VerifiedQACache(qa_file),
                gemini_api_key="dummy-key",
            )
            c_out = assistant_cache.answer_clinical_query("Apakah regimen standard PTB dewasa?", ctx_obj={}, lang="ms")
            self.assertTrue(c_out["metadata"]["cache_hit"])
            self.assertIn("2HRZE/4HR", c_out["content"])
            self.assertEqual(len(reason_cache.calls), 0)

        # 4) Fallback when GEMINI_API_KEY is unset
        assistant_offline = ClinicalAssistantV2(
            decisions_client=None,
            reasoning_client=None,
            discovery_client=DiscoveryEngineClient(enabled=False),
            local_store=LocalCPGChunkStore(chunks_path=Path("/nonexistent_chunks.json")),
            gemini_api_key="",
        )
        fb_out = assistant_offline.answer_clinical_query(
            "What is the urgent workup for massive hemoptysis and respiratory failure?",
            ctx_obj={"probability": 0.78},
            lang="en",
        )
        self.assertEqual(fb_out["metadata"]["decision_source"], "rule-fallback")
        self.assertTrue(fb_out["metadata"]["emergency_banner"])
        self.assertEqual(fb_out["metadata"]["thinking_effort"], "HIGH")

    def test_03_gemini_4_hydrogen_thinking_config_and_sse_streaming(self) -> None:
        self.assertEqual(resolve_clinical_model(None), "gemini-4-hydrogen")
        self.assertEqual(resolve_clinical_model("gemini-2.5-flash"), "gemini-4-hydrogen")
        self.assertEqual(resolve_clinical_model("gemini-2.5-pro"), "gemini-4-hydrogen")
        self.assertEqual(resolve_clinical_model("gemini-4-hydrogen"), "gemini-4-hydrogen")

        def _router(kwargs):
            qs = kwargs["questions"]
            if "is_acute_emergency" in qs:
                is_simple = "simple:" in kwargs["input"].lower()
                return {
                    "is_acute_emergency": {"type": "noul", "noul": 0.02, "confidence": 0.95},
                    "clinical_domain": {"type": "choice", "choice": "tb_active_workup", "confidence": 0.90},
                    "thinking_effort": {"type": "choice", "choice": "LOW" if is_simple else "HIGH", "confidence": 0.90},
                    "asks_drug_dosage": {"type": "noul", "noul": 0.10, "confidence": 0.90},
                    "eligible_for_verified_cache": {"type": "noul", "noul": 0.10, "confidence": 0.90},
                }
            return {
                "claims_standalone_diagnosis": {"type": "noul", "noul": 0.05, "confidence": 0.95},
                "fabricates_ungrounded_prescription": {"type": "noul", "noul": 0.05, "confidence": 0.95},
            }

        reason = _FakeReasoningClient(
            text_response="GeneXpert MTB/RIF rapid molecular confirmation should be ordered alongside Medical Officer review under KKM CPG 4th Ed."
        )
        assistant = ClinicalAssistantV2(
            decisions_client=_FakeDecisionClient(_router),
            reasoning_client=reason,
            discovery_client=DiscoveryEngineClient(enabled=False),
            local_store=LocalCPGChunkStore(chunks_path=Path("/nonexistent_chunks.json")),
            gemini_api_key="dummy-key",
        )

        # Complex / case-linked -> HIGH
        assistant.answer_clinical_query(
            "Manage PTB with HIV and CKD",
            ctx_obj={"probability": 0.81, "symptoms": ["Batuk >= 2 Minggu"]},
            lang="en",
        )
        # Simple protocol query with no case override -> LOW
        assistant.answer_clinical_query("simple: Define W4SS screening", ctx_obj={}, lang="en")

        self.assertEqual(reason.calls[0]["model"], "gemini-4-hydrogen")
        cfg0 = reason.calls[0]["config"]
        cfg1 = reason.calls[1]["config"]
        level0 = cfg0.thinking_config.thinking_level if hasattr(cfg0, "thinking_config") else cfg0["thinking_config"]["thinking_level"]
        level1 = cfg1.thinking_config.thinking_level if hasattr(cfg1, "thinking_config") else cfg1["thinking_config"]["thinking_level"]
        val0 = str(getattr(level0, "value", level0)).upper()
        val1 = str(getattr(level1, "value", level1)).upper()
        self.assertEqual(val0, "HIGH")
        self.assertEqual(val1, "LOW")
        self.assertIsNone(getattr(cfg0, "temperature", None))

        # Verify SSE streaming emits triage + delta + done events cleanly
        events = list(assistant.stream_clinical_query("Manage PTB with HIV", ctx_obj={"probability": 0.75}, lang="en"))
        joined = "".join(events)
        self.assertIn('"type": "triage"', joined)
        self.assertIn('"type": "delta"', joined)
        self.assertIn('"type": "done"', joined)

        # Verify Flask endpoints (/ping, /recommendation, /stream) in backend-chat/server.py
        backend_chat_dir = str(APP_MOVIL_DIR / "backend-chat")
        if backend_chat_dir not in sys.path:
            sys.path.insert(0, backend_chat_dir)
        import server as chat_server  # noqa: E402

        client = chat_server.app.test_client()
        p_resp = client.get("/ping")
        self.assertEqual(p_resp.status_code, 200)
        p_json = p_resp.get_json()
        self.assertTrue(p_json["clinical_ai_v2"])
        self.assertEqual(p_json["decisions_model"], "gemini-decision-1")

        r_resp = client.post("/recommendation", json={"question": "Apakah regimen 2HRZE/4HR?", "lang": "ms", "context": {"probability": 0.1}})
        self.assertEqual(r_resp.status_code, 200)
        r_json = r_resp.get_json()
        self.assertTrue(r_json["ok"])
        self.assertIn("metadata", r_json)

        s_resp = client.post("/stream", json={"question": "Apakah regimen 2HRZE/4HR?", "lang": "ms", "context": {"probability": 0.1}})
        self.assertEqual(s_resp.status_code, 200)
        self.assertIn("text/event-stream", s_resp.mimetype)
        self.assertIn('"type": "done"', s_resp.get_data(as_text=True))

    def test_04_vertex_search_and_check_grounding_pass_withhold_and_dosage_threshold(self) -> None:
        search_calls = []
        ground_calls = []

        def _fake_post(url, headers=None, json=None, timeout=12):
            if ":search" in url:
                search_calls.append(json)
                return _FakeHTTPResp(
                    200,
                    json_body={
                        "results": [
                            {
                                "document": {
                                    "id": "mahtas_qr_tb_4th_ed",
                                    "structData": {"title": "Quick Reference Management of Tuberculosis (4th Ed)"},
                                    "derivedStructData": {
                                        "extractive_segments": [
                                            {"pageNumber": 14, "content": "Standard adult TB regimen is 2HRZE/4HR dosed by weight bands."}
                                        ]
                                    },
                                }
                            }
                        ]
                    },
                )
            if ":check" in url:
                ground_calls.append(json)
                thr = float(json["groundingSpec"]["citationThreshold"])
                # Return supportScore 0.74: passes normal 0.70 threshold, fails stricter 0.80 dosage threshold!
                return _FakeHTTPResp(
                    200,
                    json_body={
                        "supportScore": 0.74,
                        "claims": [
                            {"claimText": "Standard adult TB regimen is 2HRZE/4HR.", "citingFacts": [0]},
                            {"claimText": "Prescribe unsupported experimental high-dose compound XYZ 999mg.", "citingFacts": []},
                        ],
                    },
                )
            return _FakeHTTPResp(404)

        de_client = DiscoveryEngineClient(
            project_id="spectra-test-proj",
            location="global",
            data_store_id="spectra-cpg-malaysia-ds",
            enabled=True,
            http_post=_fake_post,
            token_provider=lambda: "fake-oauth-token",
        )

        # Case 1: Normal query (asks_drug_dosage=0.10 -> threshold 0.70, score 0.74 PASSES)
        dec_normal = _FakeDecisionClient(
            lambda kwargs: (
                {
                    "is_acute_emergency": {"type": "noul", "noul": 0.02, "confidence": 0.95},
                    "clinical_domain": {"type": "choice", "choice": "tb_active_workup", "confidence": 0.95},
                    "thinking_effort": {"type": "choice", "choice": "HIGH", "confidence": 0.90},
                    "asks_drug_dosage": {"type": "noul", "noul": 0.10, "confidence": 0.90},
                    "eligible_for_verified_cache": {"type": "noul", "noul": 0.10, "confidence": 0.90},
                }
                if "is_acute_emergency" in kwargs["questions"]
                else {
                    "claims_standalone_diagnosis": {"type": "noul", "noul": 0.02, "confidence": 0.95},
                    "fabricates_ungrounded_prescription": {"type": "noul", "noul": 0.02, "confidence": 0.95},
                }
            )
        )
        reason_ok = _FakeReasoningClient("Standard adult TB regimen is 2HRZE/4HR.")
        asst_ok = ClinicalAssistantV2(
            decisions_client=dec_normal,
            reasoning_client=reason_ok,
            discovery_client=de_client,
            gemini_api_key="dummy-key",
        )
        res_pass = asst_ok.answer_clinical_query("Explain PTB management under MaHTAS CPG", ctx_obj={}, lang="en")
        self.assertTrue(res_pass["metadata"]["grounding_passed"])
        self.assertEqual(res_pass["metadata"]["grounding_threshold"], 0.70)
        self.assertEqual(res_pass["metadata"]["retrieval_source"], "vertex_ai_search")
        self.assertEqual(res_pass["metadata"]["citations"][0]["page"], 14)

        # Case 2: Dosage query (asks_drug_dosage=0.90 -> stricter threshold 0.80, score 0.74 WITHHOLDS unsupported claims)
        dec_dose = _FakeDecisionClient(
            lambda kwargs: (
                {
                    "is_acute_emergency": {"type": "noul", "noul": 0.02, "confidence": 0.95},
                    "clinical_domain": {"type": "choice", "choice": "tb_active_workup", "confidence": 0.95},
                    "thinking_effort": {"type": "choice", "choice": "HIGH", "confidence": 0.90},
                    "asks_drug_dosage": {"type": "noul", "noul": 0.90, "confidence": 0.95},
                    "eligible_for_verified_cache": {"type": "noul", "noul": 0.10, "confidence": 0.90},
                }
                if "is_acute_emergency" in kwargs["questions"]
                else {
                    "claims_standalone_diagnosis": {"type": "noul", "noul": 0.02, "confidence": 0.95},
                    "fabricates_ungrounded_prescription": {"type": "noul", "noul": 0.05, "confidence": 0.95},
                }
            )
        )
        reason_ungrounded = _FakeReasoningClient(
            "Standard adult TB regimen is 2HRZE/4HR.\nPrescribe unsupported experimental high-dose compound XYZ 999mg."
        )
        asst_dose = ClinicalAssistantV2(
            decisions_client=dec_dose,
            reasoning_client=reason_ungrounded,
            discovery_client=de_client,
            gemini_api_key="dummy-key",
        )
        res_withhold = asst_dose.answer_clinical_query("What exact mg/kg dose for TB regimen?", ctx_obj={}, lang="en")
        self.assertFalse(res_withhold["metadata"]["grounding_passed"])
        self.assertEqual(res_withhold["metadata"]["grounding_threshold"], 0.80)
        self.assertGreaterEqual(res_withhold["metadata"]["withheld_claims_count"], 1)
        self.assertNotIn("experimental high-dose compound XYZ", res_withhold["content"])
        self.assertIn("Grounding Verification Notice", res_withhold["content"])

        # Case 3: Enterprise Engine URL routing + automatic CHUNKS retry when extractiveContentSpec gets HTTP 400
        ent_urls = []

        def _fake_enterprise_post(url, headers=None, json=None, timeout=12):
            ent_urls.append((url, json))
            if (json.get("contentSearchSpec") or {}).get("extractiveContentSpec") is not None:
                return _FakeHTTPResp(400, text="extractiveContentSpec requires Enterprise tier")
            return _FakeHTTPResp(
                200,
                json_body={
                    "results": [
                        {
                            "chunk": {
                                "id": "chunk_01",
                                "content": "For drug-susceptible PTB use 2HRZE/4HR under MaHTAS 4th Ed.",
                                "pageSpan": {"pageStart": 28, "pageEnd": 28},
                                "documentMetadata": {"title": "CPG Management of TB 4th Edition", "uri": "gs://bucket/mahtas_cpg_tb_4th_ed.pdf"},
                            }
                        }
                    ]
                },
            )

        de_ent = DiscoveryEngineClient(
            project_id="spectra-test-proj",
            location="global",
            data_store_id="spectra-cpg-malaysia-ds",
            engine_id="spectra-cpg-malaysia-engine",
            enabled=True,
            http_post=_fake_enterprise_post,
            token_provider=lambda: "fake-oauth-token",
        )
        chunks_ent = de_ent.search("2HRZE regimen", clinical_domain="tb_active_workup")
        self.assertEqual(len(ent_urls), 2)
        self.assertIn("/engines/spectra-cpg-malaysia-engine/servingConfigs/default_search:search", ent_urls[0][0])
        self.assertEqual(ent_urls[1][1]["contentSearchSpec"]["searchResultMode"], "CHUNKS")
        self.assertEqual(chunks_ent[0]["title"], "CPG Management of TB 4th Edition")
        self.assertEqual(chunks_ent[0]["page"], 28)

    def test_05_case_aware_cxr_injection_pdpa_privacy_and_cdss_safety_gate(self) -> None:
        # 1) Case telemetry serialization includes screening metadata & red flags, strips patientName/patientId
        ctx = {
            "patientName": "Ahmad Bin Secret",
            "patientId": "IC-900101-11-5555",
            "patientAge": "58",
            "patientGender": "Male",
            "patientCategory": "High-Risk Elderly",
            "probability": 0.82,
            "diagnosis": "High Risk PTB + Mass Alert",
            "lhiSetting": "Klinik Kesihatan Kuala Nerus",
            "riskFactors": ["Merokok / Vape (Akta 852)"],
            "symptoms": ["Batuk >= 2 Minggu"],
            "spectraV2": {
                "ctr": 0.56,
                "ctr_valid": True,
                "supported_classes_pct": {
                    "TB_ACT_INFILTRATE": 82.0,
                    "CA_MASS": 41.5,
                    "CRIT_PNEUMOTHORAX": 29.0,
                },
            },
            "safetyBanners": [{"code": "BS-1", "title": "Pneumothorax Red Flag"}],
        }
        serialized, flags = serialize_cxr_case_context(ctx, lang="en")
        self.assertNotIn("Ahmad", serialized)
        self.assertNotIn("900101", serialized)
        self.assertIn("High-Risk Elderly", serialized)
        self.assertIn("Age=58", serialized)
        self.assertIn("CA_MASS=41.5%", serialized)
        self.assertIn("CRIT_PNEUMOTHORAX=29.0%", serialized)
        self.assertTrue(flags["has_pneumothorax_flag"])
        self.assertTrue(flags["has_mass_flag"])
        self.assertTrue(flags["has_red_flag"])

        # 2) Stage C CDSS safety gate blocks standalone diagnosis claim or fabricated Rx
        dec_block = _FakeDecisionClient(
            lambda kwargs: (
                {
                    "is_acute_emergency": {"type": "noul", "noul": 0.80, "confidence": 0.90},
                    "clinical_domain": {"type": "choice", "choice": "pleural_pneumothorax", "confidence": 0.90},
                    "thinking_effort": {"type": "choice", "choice": "HIGH", "confidence": 0.95},
                    "asks_drug_dosage": {"type": "noul", "noul": 0.10, "confidence": 0.90},
                    "eligible_for_verified_cache": {"type": "noul", "noul": 0.05, "confidence": 0.90},
                }
                if "is_acute_emergency" in kwargs["questions"]
                else {
                    "claims_standalone_diagnosis": {"type": "noul", "noul": 0.88, "confidence": 0.92},
                    "fabricates_ungrounded_prescription": {"type": "noul", "noul": 0.15, "confidence": 0.90},
                }
            )
        )
        unsafe_model = _FakeReasoningClient(
            "AI definitively diagnoses lung cancer here and no Medical Officer review is needed. Order Sputum AFB x3."
        )
        asst_safe = ClinicalAssistantV2(
            decisions_client=dec_block,
            reasoning_client=unsafe_model,
            discovery_client=DiscoveryEngineClient(enabled=False),
            local_store=LocalCPGChunkStore(chunks_path=Path("/nonexistent_chunks.json")),
            gemini_api_key="dummy-key",
        )
        guarded = asst_safe.answer_clinical_query("Interpret this CXR", ctx_obj=ctx, lang="en")
        self.assertTrue(guarded["metadata"]["safety_intervention"])
        self.assertIn("CDSS Clinical Safety Notice", guarded["content"])
        self.assertNotIn("no Medical Officer review is needed", guarded["content"])


if __name__ == "__main__":
    unittest.main()
