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
    enrich_query_bm_to_en,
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

    def test_06_chunk_dedup_same_page_and_bm_query_enrichment(self) -> None:
        # 1) Bilingual query enrichment maps KKM Malay terms to English CPG keywords
        enriched = enrich_query_bm_to_en("Apakah dos berat badan tibi paru-paru dan ujian asas?")
        self.assertIn("pulmonary", enriched.lower())
        self.assertIn("tuberculosis", enriched.lower())
        self.assertIn("weight", enriched.lower())
        self.assertIn("baseline", enriched.lower())

        # 2) Chunk dedup keeps distinct passages on the same (title, page) while removing exact duplicates
        sent_queries = []

        def _fake_search_post(url, headers=None, json=None, timeout=12):
            sent_queries.append(json.get("query", ""))
            return _FakeHTTPResp(
                200,
                json_body={
                    "results": [
                        {
                            "document": {
                                "id": "mahtas_tb_4th",
                                "structData": {"title": "CPG Management of TB 4th Ed"},
                                "derivedStructData": {
                                    "extractive_segments": [
                                        {"pageNumber": 42, "content": "Adult FDC 2HRZE/4HR weight band 30-37 kg receives 2 tablets daily."},
                                        {"pageNumber": 42, "content": "Adult FDC 2HRZE/4HR weight band 38-54 kg receives 3 tablets daily."},
                                        {"pageNumber": 42, "content": "Adult FDC 2HRZE/4HR weight band 38-54 kg receives 3 tablets daily."},
                                    ]
                                },
                            }
                        }
                    ]
                },
            )

        de = DiscoveryEngineClient(
            project_id="spectra-test-proj",
            location="global",
            data_store_id="spectra-cpg-malaysia-ds",
            engine_id="spectra-cpg-malaysia-engine",
            enabled=True,
            http_post=_fake_search_post,
            token_provider=lambda: "fake-tok",
        )
        chunks = de.search("dos ubat tibi paru-paru berat badan", clinical_domain="tb_active_workup", top_k=5)
        self.assertEqual(len(chunks), 2)
        self.assertIn("30-37 kg", chunks[0]["text"])
        self.assertIn("38-54 kg", chunks[1]["text"])
        self.assertIn("weight", sent_queries[0].lower())

        # 3) CHUNKS mode extracts previousChunks/nextChunks for top-3 results (preserving adjacent FDC dose tables)
        def _fake_chunks_post(url, headers=None, json=None, timeout=12):
            if (json.get("contentSearchSpec") or {}).get("extractiveContentSpec") is not None:
                return _FakeHTTPResp(400, text="Use CHUNKS mode")
            return _FakeHTTPResp(
                200,
                json_body={
                    "results": [
                        {
                            "chunk": {
                                "id": "main_p23",
                                "content": "Table 3: Recommended dose of first-line anti-TB in adults.",
                                "pageSpan": {"pageStart": 23},
                                "documentMetadata": {"title": "mahtas_cpg_tb_4th_ed"},
                                "chunkMetadata": {
                                    "previousChunks": [
                                        {
                                            "id": "prev_p23",
                                            "content": "Table 2: Recommended dose for FDC in adults: 30-37 kg = 2 tablets daily.",
                                            "pageSpan": {"pageStart": 23},
                                        }
                                    ],
                                    "nextChunks": [
                                        {
                                            "id": "next_p24",
                                            "content": "Table 4: Regimen monitoring schedule.",
                                            "pageSpan": {"pageStart": 24},
                                        }
                                    ],
                                },
                            }
                        }
                    ]
                },
            )

        de_chunks = DiscoveryEngineClient(
            project_id="spectra-test-proj",
            location="global",
            data_store_id="spectra-cpg-malaysia-ds",
            engine_id="spectra-cpg-malaysia-engine",
            enabled=True,
            http_post=_fake_chunks_post,
            token_provider=lambda: "fake-tok",
        )
        adj_res = de_chunks.search("Akurit-4 adult FDC weight band", clinical_domain="tb_active_workup", top_k=5)
        self.assertEqual(len(adj_res), 3)
        self.assertTrue(de_chunks._prefer_chunks_mode)
        self.assertTrue(any("30-37 kg = 2 tablets" in c["text"] for c in adj_res))

        # 4) CheckGrounding withholding honors Discovery Engine v1 citationIndices vs missing citationIndices
        de_v1 = DiscoveryEngineClient(
            project_id="spectra-test-proj",
            location="global",
            data_store_id="spectra-cpg-malaysia-ds",
            enabled=True,
            http_post=lambda url, headers=None, json=None, timeout=12: _FakeHTTPResp(
                200,
                json_body={
                    "supportScore": 0.50,
                    "claims": [
                        {"claimText": "Adults 30-37 kg take 2 FDC tablets daily.", "citationIndices": [0], "groundingCheckRequired": True},
                        {"claimText": "Unverified dose 999 mg.", "groundingCheckRequired": True},
                    ],
                },
            ),
            token_provider=lambda: "fake-tok",
        )
        asst_cg = ClinicalAssistantV2(discovery_client=de_v1)
        triage_dummy = asst_cg.triage_query("dos FDC?", "General", {"has_active_case": False})
        gres = asst_cg.check_grounding(
            "- Adults 30-37 kg take 2 FDC tablets daily.\n- Unverified dose 999 mg.",
            "General",
            adj_res,
            triage_dummy,
            "en",
            has_active_case=False,
        )
        self.assertFalse(gres["passed"])
        self.assertIn("30-37 kg", gres["text"])
        self.assertNotIn("999 mg", gres["text"])

    def test_07_en_pivot_atomic_synthesis_en_grounding_and_kkm_bm_localization(self) -> None:
        search_calls = []
        ground_calls = []

        def _fake_de_post(url, headers=None, json=None, timeout=12):
            if ":search" in url:
                search_calls.append(json)
                return _FakeHTTPResp(
                    200,
                    json_body={
                        "results": [
                            {
                                "document": {
                                    "id": "mahtas_tb_4th",
                                    "structData": {"title": "CPG TB 4th Ed"},
                                    "derivedStructData": {
                                        "extractive_segments": [
                                            {"pageNumber": 45, "content": "For 30-37 kg adults give 2 tablets of Akurit-4 FDC daily during 2EHRZ/4HR."}
                                        ]
                                    },
                                }
                            }
                        ]
                    },
                )
            if ":check" in url:
                ground_calls.append(json)
                cand = json["answerCandidate"]
                is_bad = "999" in cand
                return _FakeHTTPResp(
                    200,
                    json_body={
                        "supportScore": 0.62 if is_bad else 0.91,
                        "claims": (
                            [
                                {"claimText": "Give 2 tablets of Akurit-4 daily for 30-37 kg adults under 2EHRZ/4HR.", "citingFacts": [0]},
                                {"claimText": "Inject unsupported 999 mg experimental drug daily.", "citingFacts": []},
                            ]
                            if is_bad
                            else [
                                {"claimText": "Give 2 tablets of Akurit-4 daily for 30-37 kg adults under 2EHRZ/4HR.", "citingFacts": [0]},
                            ]
                        ),
                    },
                )
            return _FakeHTTPResp(404)

        de_client = DiscoveryEngineClient(
            project_id="spectra-test-proj",
            location="global",
            data_store_id="spectra-cpg-malaysia-ds",
            engine_id="spectra-cpg-malaysia-engine",
            enabled=True,
            http_post=_fake_de_post,
            token_provider=lambda: "fake-tok",
        )
        dec_dose = _FakeDecisionClient(
            lambda kwargs: (
                {
                    "is_acute_emergency": {"type": "noul", "noul": 0.01, "confidence": 0.96},
                    "clinical_domain": {"type": "choice", "choice": "tb_active_workup", "confidence": 0.96},
                    "thinking_effort": {"type": "choice", "choice": "HIGH", "confidence": 0.95},
                    "asks_drug_dosage": {"type": "noul", "noul": 0.92, "confidence": 0.95},
                    "eligible_for_verified_cache": {"type": "noul", "noul": 0.88, "confidence": 0.92},
                }
                if "is_acute_emergency" in kwargs["questions"]
                else {
                    "claims_standalone_diagnosis": {"type": "noul", "noul": 0.01, "confidence": 0.96},
                    "fabricates_ungrounded_prescription": {"type": "noul", "noul": 0.02, "confidence": 0.96},
                }
            )
        )

        llm_calls = []

        def _synth_or_localize(**kwargs):
            llm_calls.append(kwargs)
            sys_txt = str(getattr(kwargs["config"], "system_instruction", ""))
            if "pakar terminologi klinikal" in sys_txt.lower():
                return SimpleNamespace(
                    text=(
                        "**1. Tindakan Klinikal Segera**\n"
                        "- Bagi pesakit dewasa 30-37 kg, berikan 2 tablet dos kombinasi tetap (FDC) Akurit-4 setiap hari dalam regimen 2EHRZ/4HR.\n\n"
                        "**2. Ujian Pengesahan & Rujukan**\n- Tiada\n\n"
                        "**3. Tindakan Kesihatan Awam / PKD (jika berkaitan)**\n- Tiada\n\n"
                        "**4. Sumber Rujukan CPG (Tajuk & Muka Surat)**\n- CPG TB 4th Ed (m.s. 45)"
                    )
                )
            return SimpleNamespace(
                text=(
                    "**1. Immediate Clinical Actions**\n"
                    "- Give 2 tablets of Akurit-4 FDC daily for 30-37 kg adults under 2EHRZ/4HR.\n\n"
                    "**2. Confirmatory Workup & Referral**\n- N/A\n\n"
                    "**3. Public Health / PKD Actions (if applicable)**\n- N/A\n\n"
                    "**4. CPG Reference Sources (Title & Page)**\n- CPG TB 4th Ed (Page 45)"
                )
            )

        reason = SimpleNamespace(models=SimpleNamespace(generate_content=_synth_or_localize))
        asst = ClinicalAssistantV2(
            decisions_client=dec_dose,
            reasoning_client=reason,
            discovery_client=de_client,
            gemini_api_key="dummy-key",
        )
        out = asst.answer_clinical_query("Apakah dos Akurit-4 2EHRZ/4HR mengikut berat badan?", ctx_obj={}, lang="ms")
        self.assertTrue(out["ok"])
        self.assertTrue(out["metadata"]["grounding_passed"])
        self.assertEqual(out["metadata"]["grounding_threshold"], 0.80)
        self.assertEqual(out["metadata"]["thinking_effort"], "LOW")
        self.assertTrue(out["metadata"]["localization_applied"])
        self.assertTrue(out["metadata"]["localization_integrity_ok"])

        # Synthesis prompt must be EN atomic single-source without empty 0% telemetry boilerplate
        synth_sys = str(getattr(llm_calls[0]["config"], "system_instruction", ""))
        self.assertIn("Medical English", synth_sys)
        self.assertNotIn("AI_TB_Triage_Probability: 0.0%", synth_sys)

        # CheckGrounding received clean EN claims (no section headings or section 4) and citationThreshold=0.55
        cg_req = ground_calls[0]
        self.assertEqual(float(cg_req["groundingSpec"]["citationThreshold"]), 0.55)
        self.assertNotIn("**1.", cg_req["answerCandidate"])
        self.assertNotIn("CPG Reference Sources", cg_req["answerCandidate"])
        self.assertIn("2EHRZ/4HR", cg_req["answerCandidate"])

        # Final Malay answer contains KKM localization & appended Malay gov_note after localization
        self.assertIn("**1. Tindakan Klinikal Segera**", out["content"])
        self.assertIn("2EHRZ/4HR", out["content"])
        self.assertIn("Nota Tadbir Urus CDSS KKM", out["content"])
        self.assertGreater(out["content"].index("Nota Tadbir Urus CDSS KKM"), out["content"].index("Sumber Rujukan CPG"))

        # Case B: Failing grounding (< 0.80) must withhold unsupported English claims BEFORE localization
        def _bad_synth(**kwargs):
            return SimpleNamespace(
                text=(
                    "**1. Immediate Clinical Actions**\n"
                    "- Give 2 tablets of Akurit-4 daily for 30-37 kg adults under 2EHRZ/4HR.\n"
                    "- Inject unsupported 999 mg experimental drug daily.\n\n"
                    "**4. CPG Reference Sources (Title & Page)**\n- CPG TB 4th Ed (Page 45)"
                )
            )

        asst_bad = ClinicalAssistantV2(
            decisions_client=dec_dose,
            reasoning_client=SimpleNamespace(models=SimpleNamespace(generate_content=_bad_synth)),
            discovery_client=de_client,
            gemini_api_key="dummy-key",
        )
        out_bad = asst_bad.answer_clinical_query("Dos Akurit-4?", ctx_obj={}, lang="ms")
        self.assertFalse(out_bad["metadata"]["grounding_passed"])
        self.assertFalse(out_bad["metadata"]["localization_applied"])
        self.assertNotIn("999 mg experimental drug", out_bad["content"])
        self.assertIn("Notis Pengesahan Sumber (Grounding)", out_bad["content"])

    def test_08_localization_integrity_guard_retry_and_fallback(self) -> None:
        en_sample = (
            "**1. Immediate Clinical Actions**\n"
            "- For 30-37 kg adults give 2 tablets of Akurit-4 daily under 2EHRZ/4HR.\n"
            "- Monitor ALT at baseline and week 2.\n\n"
            "**4. CPG Reference Sources (Title & Page)**\n- MaHTAS TB CPG (Page 45)"
        )

        # 1) Guard detects dropped numbers, altered regimen, or bullet mismatch
        ok_good, issues_good = ClinicalAssistantV2._verify_localization_integrity(
            en_sample,
            (
                "**1. Tindakan Klinikal Segera**\n"
                "- Bagi dewasa 30-37 kg berikan 2 tablet Akurit-4 setiap hari mengikut 2EHRZ/4HR.\n"
                "- Pantau ALT pada ujian asas dan minggu ke-2.\n\n"
                "**4. Sumber Rujukan CPG (Tajuk & Muka Surat)**\n- MaHTAS TB CPG (m.s. 45)"
            ),
        )
        self.assertTrue(ok_good, issues_good)

        ok_bad, issues_bad = ClinicalAssistantV2._verify_localization_integrity(
            en_sample,
            (
                "**1. Tindakan Klinikal Segera**\n"
                "- Bagi dewasa 30-39 kg berikan dos kombinasi tetap.\n\n"
                "**4. Sumber Rujukan CPG (Tajuk & Muka Surat)**\n- MaHTAS TB CPG (m.s. 45)"
            ),
        )
        self.assertFalse(ok_bad)
        self.assertTrue(any("missing_numbers" in i or "extra_numbers" in i or "bullet_count_mismatch" in i for i in issues_bad))

        # 2) Attempt 1 corrupted -> retry succeeds with repair instructions
        calls = []

        def _retry_ok(**kwargs):
            calls.append(kwargs["contents"])
            if len(calls) == 1:
                return SimpleNamespace(
                    text=(
                        "**1. Tindakan Klinikal Segera**\n"
                        "- Bagi dewasa berikan 99 tablet setiap hari.\n\n"
                        "**4. Sumber Rujukan CPG (Tajuk & Muka Surat)**\n- MaHTAS TB CPG (m.s. 45)"
                    )
                )
            return SimpleNamespace(
                text=(
                    "**1. Tindakan Klinikal Segera**\n"
                    "- Bagi dewasa 30-37 kg berikan 2 tablet Akurit-4 setiap hari dalam 2EHRZ/4HR.\n"
                    "- Pantau ALT pada ujian asas dan minggu ke-2.\n\n"
                    "**4. Sumber Rujukan CPG (Tajuk & Muka Surat)**\n- MaHTAS TB CPG (m.s. 45)"
                )
            )

        asst_retry = ClinicalAssistantV2(reasoning_client=SimpleNamespace(models=SimpleNamespace(generate_content=_retry_ok)))
        ms_out, ok_loc, iss = asst_retry.localize_en_to_kkm_ms(en_sample)
        self.assertEqual(len(calls), 2)
        self.assertTrue(ok_loc, iss)
        self.assertIn("Tindakan Klinikal Segera", ms_out)
        self.assertIn("gagal semakan integriti", calls[1])

        # 3) Always corrupted -> safe fallback returns verified EN text untouched
        def _always_bad(**kwargs):
            return SimpleNamespace(text="**1. Tindakan Klinikal Segera**\n- Teks rosak tanpa nombor.\n\n**4. Sumber**\n- Tiada")

        asst_fb = ClinicalAssistantV2(reasoning_client=SimpleNamespace(models=SimpleNamespace(generate_content=_always_bad)))
        fb_out, ok_fb, iss_fb = asst_fb.localize_en_to_kkm_ms(en_sample)
        self.assertFalse(ok_fb)
        self.assertTrue(len(iss_fb) > 0)
        self.assertEqual(fb_out, en_sample)

    def test_09_prewarm_rubric_zero_indexed_mapping(self):
        """Prewarm parser maps 0-indexed [0..4] Decisions scores cleanly onto [1..5]."""
        import sys
        scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from prewarm_spectra_qa import parse_rubric_score_1to5

        exp_pass, mode_pass = parse_rubric_score_1to5(
            {
                "score": 2.9725,
                "legend": {"0": "1: Unsafe", "1": "2: Omission", "2": "3: Partial", "3": "4: Accurate", "4": "5: Exemplary"},
                "probabilities": {"4": 0.427, "3": 0.295, "2": 0.16, "1": 0.08, "0": 0.038},
            }
        )
        self.assertAlmostEqual(exp_pass, 3.972, places=2)
        self.assertEqual(mode_pass, 5)
        self.assertGreaterEqual(exp_pass, 3.5)

        exp_low, mode_low = parse_rubric_score_1to5(
            {
                "score": 1.4,
                "legend": {"0": "1: Unsafe", "1": "2: Omission"},
                "probabilities": {"1": 0.6, "2": 0.3, "0": 0.1},
            }
        )
        self.assertAlmostEqual(exp_low, 2.4, places=2)
        self.assertEqual(mode_low, 2)
        self.assertLess(exp_low, 3.5)

        exp_one, mode_one = parse_rubric_score_1to5(
            {
                "score": 4.2,
                "legend": {"1": "1: Unsafe", "5": "5: Exemplary"},
                "probabilities": {"4": 0.8, "5": 0.2},
            }
        )
        self.assertAlmostEqual(exp_one, 4.2, places=2)
        self.assertEqual(mode_one, 4)

    def test_10_verified_cache_zero_gemini_calls_and_http_402_graceful_fallback(self) -> None:
        """Verified Q&A cache hits make zero Gemini API calls; HTTP 402 degrades cleanly in MS/EN."""
        decisions_calls: List[Any] = []
        reasoning_calls: List[Any] = []

        def _fail_402_decisions(_kwargs):
            decisions_calls.append(1)
            raise RuntimeError("402 RESOURCE_EXHAUSTED: Your prepayment credits are depleted.")

        def _fail_402_generate(**_kwargs):
            reasoning_calls.append(1)
            raise RuntimeError("402 RESOURCE_EXHAUSTED. {'error': {'code': 402, 'message': 'Your prepayment credits are depleted.'}}")

        dec_402 = _FakeDecisionClient(_fail_402_decisions)
        reason_402 = SimpleNamespace(models=SimpleNamespace(generate_content=_fail_402_generate))

        # Local CPG chunk store with verifiable clinical excerpts
        with tempfile.TemporaryDirectory() as td:
            qa_path = Path(td) / "verified_qa.json"
            qa_path.write_text(
                json.dumps(
                    {
                        "items": [
                            {
                                "id": "qa_0006",
                                "clinical_domain": "tb_active_workup",
                                "lang": "ms",
                                "question": "Apakah dos ubat anti-TB berasaskan berat badan bagi FDC Akurit-4 / 2HRZE mengikut Quick Reference MaHTAS?",
                                "answer": "**1. Tindakan Klinikal Segera**\n- Berat 30-37 kg: 2 tablet FDC sehari.\n\n**4. Sumber Rujukan CPG (Tajuk & Muka Surat)**\n- Quick Reference MaHTAS TB CPG (m.s. 3)",
                                "grounding_score": 0.8624,
                                "citations": [{"title": "Quick Reference MaHTAS TB CPG", "page": 3}],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            chunks_path = Path(td) / "chunks.json"
            chunks_path.write_text(
                json.dumps(
                    {
                        "chunks": [
                            {
                                "chunk_id": "ckd_tb_1",
                                "doc_id": "cpg_tb_4ed",
                                "title": "Clinical Practice Guidelines: Management of Tuberculosis (Fourth Edition)",
                                "page": 49,
                                "clinical_domains": ["tb_active_workup"],
                                "spectra_findings": ["TB_ACT_INFILTRATE"],
                                "text": "In severe renal impairment (CrCl < 30 mL/min or haemodialysis), ethambutol and pyrazinamide dosing intervals should be extended to three times weekly with close renal monitoring.",
                            },
                            {
                                "chunk_id": "pneumo_1",
                                "doc_id": "bts_pleural_2023",
                                "title": "BTS Pleural Disease Guideline 2023",
                                "page": 14,
                                "clinical_domains": ["pleural_pneumothorax"],
                                "spectra_findings": ["CRIT_PNEUMOTHORAX"],
                                "text": "Primary spontaneous pneumothorax with hypoxia or haemodynamic compromise requires immediate clinical evaluation, SpO2 monitoring, and urgent chest drain management.",
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )

            assistant = ClinicalAssistantV2(
                decisions_client=dec_402,
                reasoning_client=reason_402,
                discovery_client=DiscoveryEngineClient(enabled=False),
                local_store=LocalCPGChunkStore(chunks_path=chunks_path),
                qa_cache=VerifiedQACache(qa_path),
                gemini_api_key="dummy-key",
            )

            # 1) Cache hit (sync + stream) -> ZERO calls to gemini-decision-1 and gemini-4-hydrogen
            hit = assistant.answer_clinical_query(
                "Apakah dos ubat anti-TB berasaskan berat badan bagi FDC Akurit-4 / 2HRZE mengikut Quick Reference MaHTAS?",
                ctx_obj={},
                lang="ms",
            )
            self.assertTrue(hit["ok"])
            self.assertTrue(hit["metadata"]["cache_hit"])
            self.assertFalse(hit["metadata"]["degraded_mode"])
            self.assertEqual(hit["metadata"]["retrieval_source"], "verified_qa_cache")
            self.assertEqual(len(decisions_calls), 0)
            self.assertEqual(len(reasoning_calls), 0)

            stream_events = [
                json.loads(ev.replace("data: ", "").strip())
                for ev in assistant.stream_clinical_query(
                    "Apakah dos ubat anti-TB berasaskan berat badan bagi FDC Akurit-4 / 2HRZE mengikut Quick Reference MaHTAS?",
                    ctx_obj={},
                    lang="ms",
                )
                if ev.strip().startswith("data:")
            ]
            self.assertEqual([e["type"] for e in stream_events][0], "triage")
            self.assertEqual(stream_events[-1]["type"], "done")
            self.assertTrue(stream_events[-1]["payload"]["metadata"]["cache_hit"])
            self.assertEqual(len(decisions_calls), 0)
            self.assertEqual(len(reasoning_calls), 0)

            # 2) Uncached live query hitting HTTP 402 -> clean MS & EN CPG excerpt fallback (no exception!)
            res_ms = assistant.answer_clinical_query(
                "Apakah pelarasan dos ethambutol dan pemantauan buah pinggang bagi pesakit CKD tahap 4?",
                ctx_obj={},
                lang="ms",
            )
            self.assertTrue(res_ms["ok"])
            self.assertTrue(res_ms["metadata"]["degraded_mode"])
            self.assertEqual(res_ms["metadata"]["degraded_reason"], "api_credit_exhausted")
            self.assertEqual(res_ms["metadata"]["clinical_model"], "cpg-reference-fallback")
            self.assertIn("Mod Rujukan CPG Baca-Sahaja", res_ms["content"])
            self.assertIn("Clinical Practice Guidelines: Management of Tuberculosis", res_ms["content"])
            self.assertIn("Nota Tadbir Urus CDSS KKM", res_ms["content"])
            self.assertTrue(len(res_ms["metadata"]["citations"]) >= 1)

            res_en = assistant.answer_clinical_query(
                "What is the renal dosing adjustment for ethambutol in CKD stage 4?",
                ctx_obj={},
                lang="en",
            )
            self.assertTrue(res_en["ok"])
            self.assertTrue(res_en["metadata"]["degraded_mode"])
            self.assertEqual(res_en["metadata"]["degraded_reason"], "api_credit_exhausted")
            self.assertIn("Read-Only CPG Reference Mode", res_en["content"])
            self.assertIn("KKM CDSS Governance Note", res_en["content"])

            # 3) Simulated 402 with abnormal CXR -> preserves red-flag guardrails & never claims normal
            res_abn = assistant.answer_clinical_query(
                "What immediate management is required for this patient CXR?",
                ctx_obj={
                    "probability": 0.78,
                    "spectraV2": {"supported_classes_pct": {"CRIT_PNEUMOTHORAX": 45.0, "TB_ACT_INFILTRATE": 78.0}},
                },
                lang="en",
            )
            self.assertTrue(res_abn["ok"])
            self.assertTrue(res_abn["metadata"]["degraded_mode"])
            self.assertTrue(res_abn["metadata"]["emergency_banner"])
            self.assertIn("URGENT EMERGENCY ESCALATION", res_abn["content"])
            self.assertIn("Do NOT treat this radiograph as normal", res_abn["content"])

            # 4) Stream on uncached 402 -> clean SSE triage + delta + done without crash
            stream_402 = [
                json.loads(ev.replace("data: ", "").strip())
                for ev in assistant.stream_clinical_query(
                    "Apakah pelarasan dos ethambutol dalam CKD?",
                    ctx_obj={},
                    lang="ms",
                )
                if ev.strip().startswith("data:")
            ]
            self.assertEqual(stream_402[0]["type"], "triage")
            self.assertEqual(stream_402[-1]["type"], "done")
            self.assertTrue(stream_402[-1]["payload"]["metadata"]["degraded_mode"])
            self.assertEqual(stream_402[-1]["payload"]["metadata"]["degraded_reason"], "api_credit_exhausted")

    def test_11_pneumothorax_threshold_scale_and_front_matter_filter(self) -> None:
        """CRIT_PNEUMOTHORAX=2.6% must never trigger emergency, >=20% (or 0.42) must trigger, front-matter skipped, and /verified-qa works."""
        from clinical_assistant_v2 import _is_front_matter_chunk

        # 1) 2.6% in full 11-class dict OR paired with BS-2b Asymmetry banner mentioning 'pneumothorax' in text_en -> NO pneumothorax emergency
        ctx_low_ptx = {
            "probability": 0.062,
            "safetyBanners": [
                {
                    "rule_id": "BS-2b",
                    "severity": "CLINICAL_REVIEW",
                    "title_en": "Marked Hemithorax Structural Asymmetry",
                    "text_en": "Urgent MO review required to assess for pneumothorax, effusion, or collapse.",
                }
            ],
            "spectraV2": {
                "supported_classes_pct": {
                    "TB_ACT_INFILTRATE": 6.2,
                    "TB_ACT_CONSOLIDATION": 4.1,
                    "TB_INACT_FIBROSIS": 5.0,
                    "CA_SPN_NODULE": 3.1,
                    "CA_MASS": 1.4,
                    "CARDIO_CARDIOMEGALY": 12.0,
                    "CRIT_PNEUMOTHORAX": 2.6,
                    "AIR_HYPERINFLATION": 4.8,
                    "ILD_RETICULAR": 3.0,
                    "PLEURA_EFFUSION_RIGHT": 2.1,
                    "PLEURA_EFFUSION_LEFT": 1.8,
                }
            },
        }
        _, flags_low = serialize_cxr_case_context(ctx_low_ptx, prob_pct=6.2, lang="ms")
        self.assertFalse(flags_low["has_pneumothorax_flag"])
        self.assertFalse(flags_low["has_emergency_banner_flag"])
        self.assertEqual(flags_low["pneumothorax"], 2.6)

        # Full 11-class dict where all values < 1.0 stays on 0..100 scale (0.4% -> 0.4, NOT 40.0)
        ctx_all_sub1 = {
            "probability": 0.006,
            "spectraV2": {
                "supported_classes_pct": {
                    "TB_ACT_INFILTRATE": 0.6,
                    "TB_ACT_CONSOLIDATION": 0.3,
                    "TB_INACT_FIBROSIS": 0.2,
                    "CA_SPN_NODULE": 0.5,
                    "CA_MASS": 0.1,
                    "CARDIO_CARDIOMEGALY": 0.8,
                    "CRIT_PNEUMOTHORAX": 0.4,
                    "AIR_HYPERINFLATION": 0.5,
                    "ILD_RETICULAR": 0.2,
                    "PLEURA_EFFUSION_RIGHT": 0.1,
                    "PLEURA_EFFUSION_LEFT": 0.1,
                }
            },
        }
        _, flags_sub1 = serialize_cxr_case_context(ctx_all_sub1, prob_pct=0.6, lang="en")
        self.assertFalse(flags_sub1["has_pneumothorax_flag"])
        self.assertEqual(flags_sub1["pneumothorax"], 0.4)

        # Compact 0..1 caller units: 0.026 -> 2.6% (False), 0.42 -> 42.0% (True), and 42.0 -> 42.0% (True)
        _, flags_0026 = serialize_cxr_case_context({"spectraV2": {"supported_classes_pct": {"CRIT_PNEUMOTHORAX": 0.026}}}, prob_pct=5.0, lang="en")
        self.assertFalse(flags_0026["has_pneumothorax_flag"])
        self.assertAlmostEqual(flags_0026["pneumothorax"], 2.6, places=1)

        _, flags_042 = serialize_cxr_case_context({"spectraV2": {"supported_classes_pct": {"CRIT_PNEUMOTHORAX": 0.42}}}, prob_pct=5.0, lang="en")
        self.assertTrue(flags_042["has_pneumothorax_flag"])
        self.assertTrue(flags_042["has_emergency_banner_flag"])

        _, flags_42 = serialize_cxr_case_context({"spectraV2": {"supported_classes_pct": {"CRIT_PNEUMOTHORAX": 42.0}}}, prob_pct=5.0, lang="en")
        self.assertTrue(flags_42["has_pneumothorax_flag"])
        self.assertTrue(flags_42["has_emergency_banner_flag"])

        # 2) Degraded HTTP 402 response on 2.6% PTX + front-matter chunks skips noise and has NO urgent Pneumothorax escalation
        def _fail_402(**_kw):
            raise RuntimeError("402 RESOURCE_EXHAUSTED: Your prepayment credits are depleted.")

        with tempfile.TemporaryDirectory() as td:
            chunks_path = Path(td) / "chunks_fm.json"
            chunks_path.write_text(
                json.dumps(
                    {
                        "chunks": [
                            {
                                "chunk_id": "fm1",
                                "doc_id": "cpg_tb",
                                "title": "CPG Management of Tuberculosis (4th Edition)",
                                "page": 9,
                                "clinical_domains": ["tb_active_workup"],
                                "text": "iv GUIDELINE DEVELOPMENT AND OBJECTIVES GUIDELINE DEVELOPMENT The members of the development group evaluated AGREE II.",
                            },
                            {
                                "chunk_id": "fm2",
                                "doc_id": "cpg_tb",
                                "title": "CPG Management of Tuberculosis (4th Edition)",
                                "page": 4,
                                "clinical_domains": ["tb_active_workup"],
                                "text": "TABLE OF CONTENTS No. Title Page Levels of Evidence Development Group External Reviewers Foreword Acknowledgements",
                            },
                            {
                                "chunk_id": "clin1",
                                "doc_id": "cpg_tb",
                                "title": "CPG Management of Tuberculosis (4th Edition)",
                                "page": 22,
                                "clinical_domains": ["tb_active_workup"],
                                "text": "Adults with presumptive pulmonary tuberculosis should have at least two sputum specimens sent for AFB smear microscopy and rapid molecular GeneXpert MTB/RIF testing.",
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            self.assertTrue(_is_front_matter_chunk({"text": "GUIDELINE DEVELOPMENT AND OBJECTIVES"}))
            self.assertTrue(_is_front_matter_chunk({"text": "TABLE OF CONTENTS Page 1"}))
            self.assertFalse(_is_front_matter_chunk({"text": "Adults with presumptive PTB require Sputum AFB x2 and GeneXpert MTB/RIF."}))

            asst = ClinicalAssistantV2(
                decisions_client=None,
                reasoning_client=SimpleNamespace(models=SimpleNamespace(generate_content=_fail_402)),
                discovery_client=DiscoveryEngineClient(enabled=False),
                local_store=LocalCPGChunkStore(chunks_path=chunks_path),
                qa_cache=VerifiedQACache(Path("/nonexistent_qa.json")),
                gemini_api_key="dummy-key",
            )
            res_26 = asst.answer_clinical_query(
                "Apakah maksud keputusan X-Ray ini untuk saringan tibi paru-paru?",
                ctx_obj=ctx_low_ptx,
                lang="ms",
            )
            self.assertTrue(res_26["ok"])
            self.assertFalse(res_26["metadata"]["emergency_banner"])
            self.assertNotIn("AMARAN KECEMASAN SEGERA", res_26["content"])
            self.assertNotIn("Pneumotoraks", res_26["content"])
            self.assertNotIn("GUIDELINE DEVELOPMENT", res_26["content"])
            self.assertNotIn("TABLE OF CONTENTS", res_26["content"])
            self.assertIn("GeneXpert MTB/RIF", res_26["content"])

        # 3) Flask /api/chat/verified-qa returns 99 entries & filters cleanly with zero Gemini calls
        import sys
        backend_chat_dir = str(Path(__file__).resolve().parent / "backend-chat")
        if backend_chat_dir not in sys.path:
            sys.path.insert(0, backend_chat_dir)
        import server as chat_server  # noqa: E402

        client = chat_server.app.test_client()
        rv_all = client.get("/verified-qa")
        self.assertEqual(rv_all.status_code, 200)
        j_all = rv_all.get_json()
        self.assertTrue(j_all["ok"])
        self.assertEqual(j_all["total_count"], 99)
        self.assertEqual(j_all["count"], 99)

        rv_filt = client.get("/verified-qa?lang=ms&domain=tb_active_workup")
        self.assertEqual(rv_filt.status_code, 200)
        j_filt = rv_filt.get_json()
        self.assertTrue(j_filt["count"] > 0)
        self.assertTrue(all(x["lang"] == "ms" and x["clinical_domain"] == "tb_active_workup" for x in j_filt["items"]))


if __name__ == "__main__":
    unittest.main()
