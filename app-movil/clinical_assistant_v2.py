"""SPECTRA-LHI 3-Engine Clinical AI Assistant (Tanya Pembantu Klinikal AI).

Architecture:
  Stage A — Front-Door Calibrated Triage via `gemini-decision-1` (`v1beta`, `decisions.create`)
  Stage B — Grounded CPG Retrieval via Vertex AI Search (`discoveryengine.googleapis.com`, with
            local CPG chunk fallback) + Deep Clinical Synthesis via `gemini-4-hydrogen`
            (`ThinkingConfig(thinking_level="LOW" | "HIGH")`)
  Stage C — Dual Post-Generation Safety Gate:
            1. Discovery Engine `CheckGrounding` (`>= 0.70` default; `>= 0.80` for drug dosage)
            2. `gemini-decision-1` CDSS boundary audit (`claims_standalone_diagnosis`,
               `fabricates_ungrounded_prescription`)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Dict, Generator, Iterable, List, Mapping, Optional, Sequence, Tuple

import requests

try:
    from google import genai as google_genai
    from google.genai import types as genai_types
except Exception:  # pragma: no cover - optional in stripped test environments
    google_genai = None
    genai_types = None

try:
    import google.auth
    from google.auth.transport.requests import Request as GoogleAuthRequest
except Exception:  # pragma: no cover
    google_auth = None
    GoogleAuthRequest = None


APP_MOVIL_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_MOVIL_DIR.parent
DEFAULT_CORPUS_DIR = REPO_ROOT / "data" / "cpg_spectra"
DEFAULT_MANIFEST_PATH = DEFAULT_CORPUS_DIR / "corpus_manifest.json"
DEFAULT_LOCAL_CHUNKS_PATH = DEFAULT_CORPUS_DIR / "local_cpg_chunks.json"
DEFAULT_VERIFIED_QA_PATH = DEFAULT_CORPUS_DIR / "spectra_verified_qa.json"

DEFAULT_DECISIONS_MODEL = "gemini-decision-1"
DEFAULT_CLINICAL_MODEL = "gemini-4-hydrogen"
_DEPRECATED_MODEL_PREFIXES = ("gemini-2.5", "gemini-2.0", "gemini-1.5")

VALID_DOMAINS = (
    "tb_active_workup",
    "pkd_contact_ltbi",
    "lhi_nodule_cancer",
    "pleural_pneumothorax",
    "cap_copd_ild_hf",
    "out_of_scope",
)

# Calibrated SPECTRA-LHI 11 chest X-ray findings & locked activation thresholds (%)
CALIBRATED_FINDING_THRESHOLDS: Dict[str, float] = {
    "TB_ACT_INFILTRATE": 30.0,
    "TB_ACT_CONSOLIDATION": 35.0,
    "TB_INACT_FIBROSIS": 35.0,
    "CA_SPN_NODULE": 25.0,
    "CA_MASS": 25.0,
    "CARDIO_CARDIOMEGALY": 50.0,
    "CRIT_PNEUMOTHORAX": 20.0,
    "AIR_HYPERINFLATION": 35.0,
    "ILD_RETICULAR": 35.0,
    "PLEURA_EFFUSION_RIGHT": 35.0,
    "PLEURA_EFFUSION_LEFT": 35.0,
}

EMERGENCY_PROB_THRESHOLD = 0.75
DOSAGE_PROB_THRESHOLD = 0.60
CACHE_ELIGIBLE_PROB_THRESHOLD = 0.70
GROUNDING_THRESHOLD_DEFAULT = 0.70
GROUNDING_THRESHOLD_DOSAGE = 0.80
SAFETY_BLOCK_THRESHOLD = 0.70

_EMERGENCY_REGEX = re.compile(
    r"\b(tension\s+pneumothorax|massive\s+hemoptysis|hemoptisis\s+masif|batuk\s+darah\s+banyak|"
    r"respiratory\s+failure|kegagalan\s+pernafasan|hypox[ai]a|spo2\s*<?\s*8\d|shock|renjatan|"
    r"cardiac\s+arrest|stridor|cyanosis|sianosis|tracheal\s+deviation)\b",
    re.IGNORECASE,
)
_DOSAGE_REGEX = re.compile(
    r"\b(dos|dose|dosage|dosing|mg/kg|mg\b|regimen|2hrze|4hr|3hp|4r|6h|pyridoxine|"
    r"rifampicin|isoniazid|pyrazinamide|ethambutol|streptomycin|amoxicillin|clavulanate|"
    r"azithromycin|tiotropium|budesonide|furosemide|tablet|jadual\s+ubat|sukatan)\b",
    re.IGNORECASE,
)
_COMPLEX_CASE_REGEX = re.compile(
    r"\b(hiv|aids|ckd|egfr|renal|buah\s+pinggang|pregnan|hamil|mengandung|"
    r"diabet|kencing\s+manis|hepat|liver|jaundice|mdr|rr-tb|xdr|paed|kanak|"
    r"comorbid|differential|diagnosis\s+pembeza|compare|versus|vs\b)\b",
    re.IGNORECASE,
)
_OOS_REGEX = re.compile(
    r"\b(bitcoin|crypto|saham|stock\s+market|resipi|recipe|masak|football|bola\s+sepak|"
    r"weather|cuaca|politik|election|movie|netflix|coding\s+python|javascript|joke|lawak)\b",
    re.IGNORECASE,
)
_MEDICAL_HINT_REGEX = re.compile(
    r"\b(tb|tibi|tuberculosis|cxr|x-?ray|xray|lung|paru|sputum|kahak|afb|genexpert|mantoux|"
    r"igra|ltbi|ldct|ct\b|nodule|nodul|mass|ketulan|pneumothorax|pneumotoraks|effusion|efusi|"
    r"consolidation|konsolidasi|fibrosis|cardiomegaly|kardiomegali|copd|asthma|asma|ild|pneumonia|"
    r"cap|hf|heart\s+failure|spirometr|lhi|kkm|pkd|mytb|dot|vot|ota|pfet|akta\s*852|act\s*852|"
    r"batuk|cough|hemoptysis|demam|fever|sesak|dyspnoea|breath|antibiotic|hrze|nag|cpg|who)\b",
    re.IGNORECASE,
)
_FALSE_NORMAL_REGEX = re.compile(
    r"\b(chest\s+x-?ray\s+is\s+(completely\s+)?normal|no\s+abnormality\s+at\s+all|"
    r"x-?ray\s+(adalah\s+)?normal|tiada\s+sebarang\s+kelainan|paru-paru\s+bersih\s+sepenuhnya)\b",
    re.IGNORECASE,
)
_STANDALONE_DX_CLAIM_REGEX = re.compile(
    r"\b(ai\s+(confirms|definitively\s+diagnoses)\s+(tuberculosis|tb|lung\s+cancer)|"
    r"confirmed\s+tb\s+without\s+(mo|doctor|sputum|microbiolog)|"
    r"no\s+medical\s+officer\s+review\s+(is\s+)?needed|tidak\s+perlu\s+rujuk\s+(mo|pegawai\s+perubatan))\b",
    re.IGNORECASE,
)
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "when", "what", "which",
        "are", "was", "were", "have", "has", "had", "should", "must", "can", "could", "will",
        "dan", "atau", "yang", "untuk", "dengan", "pada", "dalam", "dari", "ke", "bagi", "jika",
        "adalah", "ialah", "ini", "itu", "serta", "boleh", "perlu", "wajib", "oleh", "kepada",
    }
)


def norm_lang(lang: str = "ms") -> str:
    return "en" if str(lang or "ms").strip().lower().startswith("en") else "ms"


def resolve_clinical_model(requested: Optional[str] = None) -> str:
    """Resolve clinical synthesis model, rejecting deprecated `gemini-2.5-*` / `2.0` / `1.5` IDs."""
    raw = (requested or os.getenv("SPECTRA_CLINICAL_MODEL") or DEFAULT_CLINICAL_MODEL).strip()
    low = raw.lower()
    if not raw or any(low.startswith(pfx) for pfx in _DEPRECATED_MODEL_PREFIXES):
        return DEFAULT_CLINICAL_MODEL
    return raw


def _tokenize(text: str) -> List[str]:
    return [
        tok
        for tok in re.findall(r"[a-z0-9]{2,}", (text or "").lower())
        if tok not in _STOPWORDS
    ]


def serialize_cxr_case_context(
    ctx_obj: Optional[Mapping[str, Any]],
    prob_pct: Optional[float] = None,
    lang: str = "ms",
) -> Tuple[str, Dict[str, Any]]:
    """Serialize case-aware CXR findings & PDPA-safe clinical metadata into prompt telemetry."""
    ctx = dict(ctx_obj or {})
    lang_code = norm_lang(lang or str(ctx.get("lang") or "ms"))

    if prob_pct is None:
        raw_prob = float(ctx.get("probability", 0.0) or 0.0)
        prob_pct = raw_prob * 100.0 if raw_prob <= 1.0 else raw_prob
    prob_pct = max(0.0, min(100.0, float(prob_pct)))

    detail_scores = ctx.get("detailScores") or ctx.get("detail_scores") or {}
    eff = float(detail_scores.get("effusion", 0.0) or 0.0)
    con = float(detail_scores.get("consolidation", 0.0) or 0.0)
    cav = float(detail_scores.get("cavitation", 0.0) or 0.0)
    nod = float(detail_scores.get("nodules", 0.0) or 0.0)
    fib = float(detail_scores.get("fibrosis", 0.0) or 0.0)

    spectra_v2 = ctx.get("spectraV2") or ctx.get("spectra_v2") or {}
    sup_raw = spectra_v2.get("supported_classes_pct") if isinstance(spectra_v2, Mapping) else None
    calibrated_pcts: Dict[str, float] = {}
    if isinstance(sup_raw, Mapping) and sup_raw:
        for k, v in sup_raw.items():
            if k in CALIBRATED_FINDING_THRESHOLDS and v is not None:
                calibrated_pcts[k] = float(v)
    else:
        # Derive from available v1/v2.1 telemetry when supported_classes_pct map isn't supplied
        if prob_pct > 0:
            calibrated_pcts["TB_ACT_INFILTRATE"] = prob_pct
        if con > 0:
            calibrated_pcts["TB_ACT_CONSOLIDATION"] = con
        if fib > 0:
            calibrated_pcts["TB_INACT_FIBROSIS"] = fib
        if nod > 0:
            calibrated_pcts["CA_SPN_NODULE"] = nod
        if eff > 0:
            calibrated_pcts["PLEURA_EFFUSION_RIGHT"] = eff

    active_findings: List[Dict[str, Any]] = []
    for cls_name, thr in CALIBRATED_FINDING_THRESHOLDS.items():
        score_val = calibrated_pcts.get(cls_name)
        if score_val is not None and score_val >= thr:
            active_findings.append({"class": cls_name, "score_pct": round(score_val, 1), "threshold_pct": thr})

    ptx_pct = float(calibrated_pcts.get("CRIT_PNEUMOTHORAX", 0.0))
    mass_pct = float(calibrated_pcts.get("CA_MASS", 0.0))
    spn_pct = float(calibrated_pcts.get("CA_SPN_NODULE", nod))
    cardio_pct = float(calibrated_pcts.get("CARDIO_CARDIOMEGALY", 0.0))
    eff_max_pct = max(
        eff,
        float(calibrated_pcts.get("PLEURA_EFFUSION_RIGHT", 0.0)),
        float(calibrated_pcts.get("PLEURA_EFFUSION_LEFT", 0.0)),
    )

    safety_banners = ctx.get("safetyBanners") or ctx.get("safety_banners") or []
    banner_texts = [
        str(b.get("title") or b.get("code") or b) if isinstance(b, Mapping) else str(b)
        for b in safety_banners
    ]
    has_pneumo_flag = (
        ptx_pct >= CALIBRATED_FINDING_THRESHOLDS["CRIT_PNEUMOTHORAX"]
        or any("pneumo" in bt.lower() for bt in banner_texts)
    )
    has_mass_flag = (
        mass_pct >= CALIBRATED_FINDING_THRESHOLDS["CA_MASS"]
        or any("mass" in bt.lower() or "ketulan" in bt.lower() for bt in banner_texts)
    )
    ctr_val = spectra_v2.get("ctr") if isinstance(spectra_v2, Mapping) else None
    ctr_valid = bool(spectra_v2.get("ctr_valid")) if isinstance(spectra_v2, Mapping) else False
    has_cardiomegaly = (
        cardio_pct >= CALIBRATED_FINDING_THRESHOLDS["CARDIO_CARDIOMEGALY"]
        or (isinstance(ctr_val, (int, float)) and ctr_valid and float(ctr_val) > 0.50)
    )

    # PDPA safety: explicitly exclude patientName / patientId from LLM prompts
    patient_age = str(ctx.get("patientAge") or ctx.get("patient_age") or "").strip()
    patient_gender = str(ctx.get("patientGender") or ctx.get("patient_gender") or "").strip()
    if patient_gender in ("—", "-", "none", "None"):
        patient_gender = ""
    screening_cat = str(ctx.get("patientCategory") or ctx.get("patient_category") or "").strip()
    lhi_setting = str(ctx.get("lhiSetting") or ctx.get("lhi_setting") or "").strip()
    risk_factors = [str(x) for x in (ctx.get("riskFactors") or ctx.get("risk_factors") or []) if str(x).strip()]
    symptoms = [str(x) for x in (ctx.get("symptoms") or []) if str(x).strip()]
    spiro_status = str(ctx.get("spirometryStatus") or ctx.get("spirometry_status") or "").strip()
    diagnosis = str(ctx.get("diagnosis") or "").strip()
    zones = ctx.get("detectedZones") or ctx.get("detected_zones") or []
    zone_str = ", ".join(
        f"{z.get('zone', '?')} ({float(z.get('confidence', 0)):.1f}%)"
        for z in zones
        if isinstance(z, Mapping)
    )

    qa = ctx.get("qualityAssessment") or ctx.get("quality_assessment") or {}
    cal_bayes = ctx.get("calibrationBayes") or ctx.get("calibration_bayes") or {}
    ppv_pct = cal_bayes.get("posterior_ppv_pct") if isinstance(cal_bayes, Mapping) else None
    lhi_triage = ctx.get("lhiTriage") or ctx.get("lhi_triage") or {}

    has_abnormal = bool(active_findings) or prob_pct > 30.0 or max(eff, con, cav, nod) >= 35.0
    has_active_case = has_abnormal or bool(symptoms or risk_factors or screening_cat or patient_age or diagnosis)
    has_red_flag = has_pneumo_flag or has_mass_flag or prob_pct >= 70.0 or bool(banner_texts)

    active_str = (
        ", ".join(f"{f['class']}={f['score_pct']}%" for f in active_findings)
        if active_findings
        else ("None above locked thresholds" if lang_code == "en" else "Tiada melepasi ambang terkunci")
    )
    ctr_str = (
        f"{float(ctr_val):.2f} ({'Cardiomegaly >0.50' if float(ctr_val) > 0.50 else 'Normal <=0.50'})"
        if (isinstance(ctr_val, (int, float)) and ctr_valid)
        else ("N/A (Manual MO review)" if lang_code == "en" else "Tiada (Semakan manual MO)")
    )
    red_flag_labels: List[str] = []
    if has_pneumo_flag:
        red_flag_labels.append(f"CRIT_PNEUMOTHORAX={ptx_pct:.1f}%")
    if has_mass_flag:
        red_flag_labels.append(f"CA_MASS={mass_pct:.1f}%")
    if banner_texts:
        red_flag_labels.extend(banner_texts)

    lines = [
        f"AI_TB_Triage_Probability: {prob_pct:.1f}%",
        f"Triage_Category: {diagnosis or 'Not specified'}",
        f"Calibrated_Active_Findings: {active_str}",
        f"5_Sign_Subscores: Effusion={eff:.1f}%, Consolidation={con:.1f}%, Cavitation={cav:.1f}%, Nodules={nod:.1f}%, Fibrosis={fib:.1f}%",
        f"Red_Flag_Alerts: {', '.join(red_flag_labels) if red_flag_labels else 'None'}",
        f"CTR_U_Net: {ctr_str}",
        f"Bayesian_PPV: {f'{float(ppv_pct):.1f}%' if ppv_pct is not None else 'N/A'}",
        f"Anatomical_Zones: {zone_str or 'None localized'}",
        f"CXR_QA: {qa.get('status') or 'Adequate'}",
        (
            f"Screening_Metadata: Category={screening_cat or 'N/A'} | Age={patient_age or 'N/A'} | "
            f"Sex={patient_gender or 'N/A'} | Setting={lhi_setting or 'N/A'}"
        ),
        f"Risk_Factors: {', '.join(risk_factors) if risk_factors else 'None recorded'}",
        f"Symptoms: {', '.join(symptoms) if symptoms else 'None reported'}",
        f"Spirometry: {spiro_status or 'Not performed'}",
    ]
    flags: Dict[str, Any] = {
        "prob_pct": prob_pct,
        "effusion": eff_max_pct,
        "consolidation": con,
        "cavitation": cav,
        "nodules": max(nod, spn_pct),
        "fibrosis": fib,
        "pneumothorax": ptx_pct,
        "mass": mass_pct,
        "cardiomegaly": has_cardiomegaly,
        "effusion_dominant": eff_max_pct >= 35.0 and cav < 25.0 and max(nod, spn_pct) < 25.0,
        "any_abnormal_subscore": max(eff_max_pct, con, cav, nod, spn_pct) >= 35.0,
        "has_active_case": has_active_case,
        "has_abnormal_findings": has_abnormal,
        "has_pneumothorax_flag": has_pneumo_flag,
        "has_mass_flag": has_mass_flag,
        "has_nodule_flag": max(nod, spn_pct) >= CALIBRATED_FINDING_THRESHOLDS["CA_SPN_NODULE"],
        "has_effusion_flag": eff_max_pct >= CALIBRATED_FINDING_THRESHOLDS["PLEURA_EFFUSION_LEFT"],
        "has_red_flag": has_red_flag,
        "ldct_recommended": bool(lhi_triage.get("ldct_recommended") or max(nod, spn_pct) >= 25.0 or mass_pct >= 25.0),
        "active_findings": active_findings,
        "zone_str": zone_str or ("No focal zone specified" if lang_code == "en" else "Tiada zon khusus dibekalkan"),
        "diagnosis": diagnosis,
        "screening_category": screening_cat,
    }
    return "\n".join(lines), flags


@dataclass
class TriageDecision:
    is_acute_emergency: float
    clinical_domain: str
    domain_confidence: float
    thinking_effort: str
    thinking_effort_confidence: float
    asks_drug_dosage: float
    eligible_for_verified_cache: float
    emergency_banner: bool = False
    decision_source: str = "gemini-decision-1"
    raw_answers: Dict[str, Any] = field(default_factory=dict)


def _rule_based_triage(question: str, flags: Mapping[str, Any]) -> TriageDecision:
    """Deterministic fallback when `GEMINI_API_KEY` / Decisions API is unavailable."""
    q_low = (question or "").lower()
    is_emerg = 0.92 if (_EMERGENCY_REGEX.search(q_low) or flags.get("has_pneumothorax_flag")) else 0.08
    asks_dosage = 0.88 if _DOSAGE_REGEX.search(q_low) else 0.10

    if _OOS_REGEX.search(q_low) and not _MEDICAL_HINT_REGEX.search(q_low) and not flags.get("has_active_case"):
        domain = "out_of_scope"
    elif any(k in q_low for k in ("pneumothorax", "pneumotoraks", "effusion", "efusi", "pleura", "bts")):
        domain = "pleural_pneumothorax"
    elif any(k in q_low for k in ("nodule", "nodul", "spn", "fleischner", "ldct", "cancer", "kanser", "mass", "ketulan")):
        domain = "lhi_nodule_cancer"
    elif any(k in q_low for k in ("contact", "kontak", "ltbi", "laten", "pkd", "mytb", "notifik", "igra", "mantoux", "acd")):
        domain = "pkd_contact_ltbi"
    elif any(k in q_low for k in ("copd", "asthma", "asma", "ild", "hrct", "heart failure", "kegagalan jantung", "ctr", "cardiomegaly", "kardiomegali", "cap", "nag", "pneumonia", "spirometr")):
        domain = "cap_copd_ild_hf"
    elif _MEDICAL_HINT_REGEX.search(q_low) or flags.get("has_active_case"):
        if flags.get("has_pneumothorax_flag") or flags.get("has_effusion_flag"):
            domain = "pleural_pneumothorax"
        elif flags.get("has_nodule_flag") or flags.get("has_mass_flag"):
            domain = "lhi_nodule_cancer"
        elif flags.get("cardiomegaly"):
            domain = "cap_copd_ild_hf"
        else:
            domain = "tb_active_workup"
    else:
        domain = "tb_active_workup" if len(q_low.split()) <= 5 else "out_of_scope"

    is_complex = bool(
        flags.get("has_active_case")
        or _COMPLEX_CASE_REGEX.search(q_low)
        or asks_dosage >= DOSAGE_PROB_THRESHOLD
        or is_emerg >= EMERGENCY_PROB_THRESHOLD
    )
    effort = "HIGH" if is_complex else "LOW"
    cache_ok = 0.85 if (not is_complex and domain != "out_of_scope") else 0.15
    return TriageDecision(
        is_acute_emergency=is_emerg,
        clinical_domain=domain,
        domain_confidence=0.80,
        thinking_effort=effort,
        thinking_effort_confidence=0.82,
        asks_drug_dosage=asks_dosage,
        eligible_for_verified_cache=cache_ok,
        emergency_banner=(is_emerg >= EMERGENCY_PROB_THRESHOLD),
        decision_source="rule-fallback",
    )


class LocalCPGChunkStore:
    """Fast keyword + finding-aware fallback retriever over `local_cpg_chunks.json` or manifest metadata."""

    def __init__(
        self,
        chunks_path: Path = DEFAULT_LOCAL_CHUNKS_PATH,
        manifest_path: Path = DEFAULT_MANIFEST_PATH,
    ) -> None:
        self.chunks_path = Path(chunks_path)
        self.manifest_path = Path(manifest_path)
        self._chunks: Optional[List[Dict[str, Any]]] = None
        self._manifest_docs: Optional[List[Dict[str, Any]]] = None

    def _load_manifest_docs(self) -> List[Dict[str, Any]]:
        if self._manifest_docs is None:
            if self.manifest_path.is_file():
                data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                self._manifest_docs = list(data.get("documents", []))
            else:
                self._manifest_docs = []
        return self._manifest_docs

    def _load_chunks(self) -> List[Dict[str, Any]]:
        if self._chunks is None:
            if self.chunks_path.is_file():
                try:
                    data = json.loads(self.chunks_path.read_text(encoding="utf-8"))
                    self._chunks = list(data.get("chunks", []))
                    return self._chunks
                except Exception:
                    pass
            # Lightweight deterministic baseline facts built from official corpus manifest tags
            docs = self._load_manifest_docs()
            fallback_chunks: List[Dict[str, Any]] = []
            for d in docs:
                findings = ", ".join(d.get("spectra_findings", []))
                tags = ", ".join(d.get("kkm_workflow_tags", []))
                fallback_chunks.append(
                    {
                        "chunk_id": f"{d['id']}_summary",
                        "doc_id": d["id"],
                        "title": d["title"],
                        "issuer": d.get("issuer", ""),
                        "page": 1,
                        "clinical_domains": d.get("clinical_domains", []),
                        "spectra_findings": d.get("spectra_findings", []),
                        "text": f"{d['title']} ({d.get('issuer', '')}, {d.get('year', '')}). Covers SPECTRA findings: {findings}. KKM clinical workflow topics: {tags}.",
                    }
                )
            self._chunks = fallback_chunks
        return self._chunks

    def search(
        self,
        query: str,
        clinical_domain: str = "",
        active_finding_names: Optional[Sequence[str]] = None,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        chunks = self._load_chunks()
        if not chunks:
            return []
        q_tokens = set(_tokenize(query))
        f_set = set(active_finding_names or [])
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for ch in chunks:
            txt_tokens = set(_tokenize(f"{ch.get('title', '')} {ch.get('text', '')}"))
            overlap = len(q_tokens & txt_tokens)
            domain_bonus = 2.5 if (clinical_domain and clinical_domain in ch.get("clinical_domains", [])) else 0.0
            finding_bonus = 2.0 * len(f_set & set(ch.get("spectra_findings", [])))
            score = overlap + domain_bonus + finding_bonus
            if score > 0:
                scored.append((score, ch))
        scored.sort(key=lambda item: -item[0])
        if not scored:
            # Return top domain-aligned manifest summaries when lexical overlap is low
            domain_hits = [
                ch for ch in chunks if not clinical_domain or clinical_domain in ch.get("clinical_domains", [])
            ]
            return domain_hits[:top_k]
        return [item[1] for item in scored[:top_k]]


class DiscoveryEngineClient:
    """Google Cloud Discovery Engine (Vertex AI Search + CheckGrounding API) HTTP client."""

    def __init__(
        self,
        project_id: Optional[str] = None,
        location: Optional[str] = None,
        data_store_id: Optional[str] = None,
        grounding_config_id: Optional[str] = None,
        enabled: Optional[bool] = None,
        http_post: Optional[Callable[..., Any]] = None,
        token_provider: Optional[Callable[[], str]] = None,
        engine_id: Optional[str] = None,
    ) -> None:
        self.project_id = (project_id or os.getenv("DISCOVERY_ENGINE_PROJECT") or os.getenv("GOOGLE_CLOUD_PROJECT") or "").strip()
        self.location = (location or os.getenv("DISCOVERY_LOCATION") or "global").strip()
        self.data_store_id = (
            data_store_id or os.getenv("SPECTRA_DATA_STORE_ID") or os.getenv("DISCOVERY_DATA_STORE_ID") or "spectra-cpg-malaysia-ds"
        ).strip()
        self.engine_id = (
            engine_id
            if engine_id is not None
            else (os.getenv("SPECTRA_SEARCH_ENGINE_ID") or os.getenv("DISCOVERY_ENGINE_ID") or "")
        ).strip()
        self.grounding_config_id = (grounding_config_id or os.getenv("DISCOVERY_GROUNDING_CONFIG") or "default_grounding_config").strip()
        if enabled is None:
            env_flag = os.getenv("ENABLE_DISCOVERY_ENGINE", "").strip().lower()
            if env_flag in ("1", "true", "yes"):
                self.enabled = bool(self.project_id and self.data_store_id)
            elif env_flag in ("0", "false", "no"):
                self.enabled = False
            else:
                self.enabled = bool(self.project_id and (os.getenv("SPECTRA_DATA_STORE_ID") or os.getenv("DISCOVERY_DATA_STORE_ID")))
        else:
            self.enabled = bool(enabled)
        self._http_post = http_post or requests.post
        self._token_provider = token_provider

    def _get_access_token(self) -> str:
        if self._token_provider is not None:
            return self._token_provider()
        if google_auth is None or GoogleAuthRequest is None:
            raise RuntimeError("google-auth is required for Discovery Engine requests")
        creds, _ = google_auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        if not creds.valid:
            creds.refresh(GoogleAuthRequest())
        return str(creds.token)

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self._get_access_token()}",
            "Content-Type": "application/json",
            "X-Goog-User-Project": self.project_id,
        }

    def search(self, query: str, clinical_domain: str = "", top_k: int = 5, timeout: int = 12) -> List[Dict[str, Any]]:
        if not self.enabled or not self.project_id:
            return []
        serving_target = f"engines/{self.engine_id}" if self.engine_id else f"dataStores/{self.data_store_id}"
        url = (
            f"https://discoveryengine.googleapis.com/v1/projects/{self.project_id}/locations/{self.location}"
            f"/collections/default_collection/{serving_target}/servingConfigs/default_search:search"
        )
        domain_hint = {
            "tb_active_workup": "pulmonary tuberculosis AFB GeneXpert 2HRZE 4HR KKM CPG",
            "pkd_contact_ltbi": "contact tracing LTBI IGRA Mantoux PKD MyTB preventive therapy",
            "lhi_nodule_cancer": "pulmonary nodule Fleischner LDCT lung cancer LHI Malaysia",
            "pleural_pneumothorax": "pneumothorax pleural effusion BTS thoracentesis",
            "cap_copd_ild_hf": "COPD ILD HRCT heart failure cardiomegaly CAP NAG",
        }.get(clinical_domain, "")
        full_query = f"{query} {domain_hint}".strip()
        body = {
            "query": full_query,
            "pageSize": int(top_k),
            "contentSearchSpec": {
                "extractiveContentSpec": {
                    "maxExtractiveSegmentCount": 2,
                    "maxExtractiveAnswerCount": 2,
                    "returnExtractiveSegmentScore": True,
                },
                "snippetSpec": {"returnSnippet": True},
            },
        }
        resp = self._http_post(url, headers=self._headers(), json=body, timeout=timeout)
        if getattr(resp, "status_code", 500) == 400:
            # Layout-chunked Data Stores without Enterprise LLM extractive add-on accept CHUNKS mode cleanly
            chunks_body = {
                "query": full_query,
                "pageSize": int(top_k),
                "contentSearchSpec": {
                    "searchResultMode": "CHUNKS",
                    "chunkSpec": {"numPreviousChunks": 1, "numNextChunks": 1},
                },
            }
            resp = self._http_post(url, headers=self._headers(), json=chunks_body, timeout=timeout)
        if getattr(resp, "status_code", 500) != 200:
            raise RuntimeError(f"Discovery Engine Search HTTP {resp.status_code}: {getattr(resp, 'text', '')[:200]}")
        data = resp.json()
        chunks: List[Dict[str, Any]] = []
        for idx, item in enumerate(data.get("results", []) or []):
            doc = item.get("document") or {}
            derived = doc.get("derivedStructData") or {}
            struct = doc.get("structData") or {}
            c_obj = item.get("chunk") or {}
            c_doc_meta = c_obj.get("documentMetadata") or {}
            title = str(
                c_doc_meta.get("title")
                or struct.get("title")
                or derived.get("title")
                or derived.get("link")
                or c_doc_meta.get("uri")
                or doc.get("id")
                or f"CPG Document {idx + 1}"
            )
            segments = derived.get("extractive_segments") or derived.get("extractive_answers") or derived.get("snippets") or []
            if not segments and c_obj:
                chunks.append(
                    {
                        "chunk_id": c_obj.get("id", f"de_{idx}"),
                        "doc_id": doc.get("id") or c_doc_meta.get("uri", f"doc_{idx}"),
                        "title": title,
                        "page": int((c_obj.get("pageSpan") or {}).get("pageStart", 1) or 1),
                        "text": str(c_obj.get("content") or ""),
                        "source": "discovery_engine",
                    }
                )
            for s_idx, seg in enumerate(segments):
                seg_text = str(seg.get("content") or seg.get("snippet") or "").strip()
                if not seg_text:
                    continue
                page_no = int(seg.get("pageNumber") or 1)
                chunks.append(
                    {
                        "chunk_id": f"{doc.get('id', idx)}_{s_idx}",
                        "doc_id": doc.get("id", f"doc_{idx}"),
                        "title": title,
                        "page": page_no,
                        "text": seg_text,
                        "source": "discovery_engine",
                    }
                )
        return chunks[:top_k]

    def check_grounding(
        self,
        answer_candidate: str,
        facts: Sequence[str],
        citation_threshold: float = GROUNDING_THRESHOLD_DEFAULT,
        timeout: int = 12,
    ) -> Dict[str, Any]:
        if not self.enabled or not self.project_id:
            raise RuntimeError("Discovery Engine check_grounding called when disabled")
        url = (
            f"https://discoveryengine.googleapis.com/v1/projects/{self.project_id}/locations/{self.location}"
            f"/groundingConfigs/{self.grounding_config_id}:check"
        )
        body = {
            "answerCandidate": answer_candidate,
            "facts": [{"factText": str(f)} for f in facts if str(f).strip()],
            "groundingSpec": {"citationThreshold": float(citation_threshold)},
        }
        resp = self._http_post(url, headers=self._headers(), json=body, timeout=timeout)
        if getattr(resp, "status_code", 500) != 200:
            raise RuntimeError(f"Discovery Engine CheckGrounding HTTP {resp.status_code}: {getattr(resp, 'text', '')[:200]}")
        return resp.json()


class VerifiedQACache:
    """Fast <200ms lookup over verified pre-warmed CPG Q&A entries (`spectra_verified_qa.json`)."""

    def __init__(self, qa_path: Path = DEFAULT_VERIFIED_QA_PATH) -> None:
        self.qa_path = Path(qa_path)
        self._entries: Optional[List[Dict[str, Any]]] = None

    @property
    def entries(self) -> List[Dict[str, Any]]:
        if self._entries is None:
            if self.qa_path.is_file():
                try:
                    data = json.loads(self.qa_path.read_text(encoding="utf-8"))
                    self._entries = list(data.get("items", [])) if isinstance(data, Mapping) else list(data)
                except Exception:
                    self._entries = []
            else:
                self._entries = []
        return self._entries

    def count(self) -> int:
        return len(self.entries)

    def lookup(
        self,
        question: str,
        clinical_domain: str,
        lang: str,
        min_jaccard: float = 0.72,
    ) -> Optional[Dict[str, Any]]:
        q_norm = re.sub(r"\s+", " ", (question or "").strip().lower())
        q_toks = set(_tokenize(q_norm))
        if not q_norm or not self.entries:
            return None
        best_score = 0.0
        best_entry: Optional[Dict[str, Any]] = None
        for item in self.entries:
            if item.get("lang") and norm_lang(item["lang"]) != lang:
                continue
            if clinical_domain and item.get("clinical_domain") and item["clinical_domain"] != clinical_domain:
                continue
            cand_q = re.sub(r"\s+", " ", str(item.get("question") or "").strip().lower())
            if cand_q == q_norm:
                return item
            cand_toks = set(_tokenize(cand_q))
            if not q_toks or not cand_toks:
                continue
            jac = len(q_toks & cand_toks) / float(len(q_toks | cand_toks))
            if jac >= min_jaccard and jac > best_score:
                best_score = jac
                best_entry = item
        return best_entry


class ClinicalAssistantV2:
    """Hybrid 3-Engine SPECTRA Clinical Assistant (`gemini-decision-1` + Discovery Engine + `gemini-4-hydrogen`)."""

    def __init__(
        self,
        decisions_client: Optional[Any] = None,
        reasoning_client: Optional[Any] = None,
        discovery_client: Optional[DiscoveryEngineClient] = None,
        local_store: Optional[LocalCPGChunkStore] = None,
        qa_cache: Optional[VerifiedQACache] = None,
        clinical_model: Optional[str] = None,
        gemini_api_key: Optional[str] = None,
        rest_post: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.gemini_api_key = (gemini_api_key if gemini_api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        self.decisions_model = DEFAULT_DECISIONS_MODEL
        self.clinical_model = resolve_clinical_model(clinical_model)
        self._rest_post = rest_post or requests.post

        if decisions_client is not None:
            self.decisions_client = decisions_client
        elif self.gemini_api_key and google_genai is not None:
            self.decisions_client = google_genai.Client(
                api_key=self.gemini_api_key,
                http_options={"api_version": "v1beta"},
            )
        else:
            self.decisions_client = None

        if reasoning_client is not None:
            self.reasoning_client = reasoning_client
        elif google_genai is not None:
            use_vertex = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").strip().lower() in ("1", "true", "yes")
            gcp_project = os.getenv("GOOGLE_CLOUD_PROJECT", "").strip()
            gcp_location = os.getenv("GOOGLE_CLOUD_LOCATION", "global").strip()
            if use_vertex and gcp_project:
                self.reasoning_client = google_genai.Client(
                    vertexai=True,
                    project=gcp_project,
                    location=gcp_location,
                )
            elif self.gemini_api_key:
                self.reasoning_client = google_genai.Client(api_key=self.gemini_api_key)
            else:
                self.reasoning_client = None
        else:
            self.reasoning_client = None

        self.discovery_client = discovery_client or DiscoveryEngineClient()
        self.local_store = local_store or LocalCPGChunkStore()
        self.qa_cache = qa_cache or VerifiedQACache()

    def _call_decisions(self, text_input: str, questions: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], str]:
        """Call `gemini-decision-1` via SDK (`v1beta`) or `v1beta/decisions` REST fallback."""
        if self.decisions_client is not None and hasattr(self.decisions_client, "decisions"):
            res = self.decisions_client.decisions.create(
                model=self.decisions_model,
                input=text_input,
                questions=questions,
            )
            parsed: Dict[str, Any] = {}
            answers = getattr(res, "answers", None) if not isinstance(res, Mapping) else res.get("answers", {})
            for k, ans in (answers or {}).items():
                if isinstance(ans, Mapping):
                    parsed[k] = dict(ans)
                else:
                    parsed[k] = {
                        "type": getattr(ans, "type", None),
                        "noul": getattr(ans, "noul", None),
                        "choice": getattr(ans, "choice", None),
                        "score": getattr(ans, "score", None),
                        "confidence": getattr(ans, "confidence", 0.0),
                    }
            return parsed, "gemini-decision-1"

        if self.gemini_api_key:
            url = f"https://generativelanguage.googleapis.com/v1beta/decisions?key={self.gemini_api_key}"
            resp = self._rest_post(
                url,
                headers={"Content-Type": "application/json"},
                json={"model": self.decisions_model, "input": text_input, "questions": questions},
                timeout=8,
            )
            if getattr(resp, "status_code", 500) == 200:
                return dict(resp.json().get("answers") or {}), "gemini-decision-1-rest"
        return None, "rule-fallback"

    def triage_query(
        self,
        question: str,
        case_text: str,
        flags: Mapping[str, Any],
    ) -> TriageDecision:
        """Stage A: 5-question calibrated routing call via `gemini-decision-1` (~150ms)."""
        questions_spec = {
            "is_acute_emergency": {
                "type": "noul",
                "instructions": (
                    "Does this query or case telemetry indicate an immediate life-threatening respiratory emergency "
                    "(tension pneumothorax, massive hemoptysis, severe hypoxia/SpO2 < 90%, or acute respiratory failure)?"
                ),
            },
            "clinical_domain": {
                "type": "choice",
                "instructions": "Select the primary clinical domain for MOH Malaysia CPG routing.",
                "criteria": {
                    "tb_active_workup": "Active PTB symptoms, CXR infiltrate/consolidation, sputum AFB, GeneXpert, TB-LAMP, 2HRZE/4HR, or HIV/CKD/DM TB.",
                    "pkd_contact_ltbi": "PKD contact tracing, Active Case Detection (ACD), MyTB notification, IGRA, Mantoux, or LTBI preventive therapy.",
                    "lhi_nodule_cancer": "Solitary pulmonary nodule (SPN), lung mass, Fleischner 2017, LDCT screening, early lung cancer downstaging, or LHI 2025-2030/GP 2026.",
                    "pleural_pneumothorax": "Pneumothorax, pleural effusion, thoracentesis, pleural ultrasound, or BTS 2023 pleural disease.",
                    "cap_copd_ild_hf": "Community-acquired pneumonia (CAP/NAG), COPD/Spirometry/Act 852, ILD/HRCT/fibrosis, or cardiomegaly/Heart Failure.",
                    "out_of_scope": "Clearly non-medical or unrelated general-knowledge queries with no cardiopulmonary or MOH LHI context.",
                },
            },
            "thinking_effort": {
                "type": "choice",
                "instructions": "Select reasoning effort for Gemini 4 Hydrogen.",
                "criteria": {
                    "LOW": "Simple single-fact guideline lookup with no patient-specific CXR abnormalities or comorbidities.",
                    "HIGH": "Patient-specific CXR findings, multiple pathologies, emergency red flags, drug regimens/dosages, or HIV/CKD/DM/pregnancy comorbidities.",
                },
            },
            "asks_drug_dosage": {
                "type": "noul",
                "instructions": "Does the query ask for specific medication dosages, weight bands, treatment schedules, or antimicrobial prescriptions?",
            },
            "eligible_for_verified_cache": {
                "type": "noul",
                "instructions": "Is this a general protocol/guideline question without patient-specific CXR scores or custom case parameters?",
            },
        }
        decision_input = f"Clinician Query:\n{question}\n\nSerialized Case Context:\n{case_text}"
        try:
            answers, src = self._call_decisions(decision_input, questions_spec)
        except Exception:
            answers, src = None, "rule-fallback"

        if not answers:
            return _rule_based_triage(question, flags)

        def _noul(key: str, default: float = 0.0) -> float:
            val = (answers.get(key) or {}).get("noul")
            return float(val) if val is not None else default

        emerg_p = _noul("is_acute_emergency", 0.0)
        dom_obj = answers.get("clinical_domain") or {}
        domain = str(dom_obj.get("choice") or "tb_active_workup")
        if domain not in VALID_DOMAINS:
            domain = "tb_active_workup"
        dom_conf = float(dom_obj.get("confidence") or 0.0)

        eff_obj = answers.get("thinking_effort") or {}
        effort = str(eff_obj.get("choice") or "HIGH").upper()
        if effort not in ("LOW", "HIGH"):
            effort = "HIGH"
        eff_conf = float(eff_obj.get("confidence") or 0.0)

        dosage_p = _noul("asks_drug_dosage", 0.0)
        cache_p = _noul("eligible_for_verified_cache", 0.0)

        # Clinical complexity override: always enforce HIGH for case-linked CXR, comorbidities, dosage, or emergencies
        if (
            flags.get("has_active_case")
            or dosage_p >= DOSAGE_PROB_THRESHOLD
            or emerg_p >= EMERGENCY_PROB_THRESHOLD
            or bool(_COMPLEX_CASE_REGEX.search(question))
        ):
            effort = "HIGH"

        if domain == "out_of_scope" and flags.get("has_abnormal_findings"):
            domain = "tb_active_workup"

        return TriageDecision(
            is_acute_emergency=emerg_p,
            clinical_domain=domain,
            domain_confidence=dom_conf,
            thinking_effort=effort,
            thinking_effort_confidence=eff_conf,
            asks_drug_dosage=dosage_p,
            eligible_for_verified_cache=cache_p,
            emergency_banner=(emerg_p >= EMERGENCY_PROB_THRESHOLD or bool(flags.get("has_pneumothorax_flag"))),
            decision_source=src,
            raw_answers=answers,
        )

    def retrieve_cpg_context(
        self,
        question: str,
        triage: TriageDecision,
        flags: Mapping[str, Any],
        top_k: int = 5,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Stage B1: Retrieve top CPG chunks via Vertex AI Search or fallback to local CPG chunks."""
        finding_names = [f["class"] for f in flags.get("active_findings", [])]
        if self.discovery_client.enabled:
            try:
                de_chunks = self.discovery_client.search(
                    query=question,
                    clinical_domain=triage.clinical_domain,
                    top_k=top_k,
                )
                if de_chunks:
                    return de_chunks, "vertex_ai_search"
            except Exception as exc:
                print(f"[WARN] Discovery Engine search failed, using local fallback: {exc}")

        local_chunks = self.local_store.search(
            query=question,
            clinical_domain=triage.clinical_domain,
            active_finding_names=finding_names,
            top_k=top_k,
        )
        return local_chunks, "local_cpg_fallback"

    def _build_clinical_prompts(
        self,
        question: str,
        case_text: str,
        flags: Mapping[str, Any],
        chunks: Sequence[Mapping[str, Any]],
        triage: TriageDecision,
        lang: str,
    ) -> Tuple[str, str]:
        lang_code = norm_lang(lang)
        red_flag_guard = ""
        if flags.get("has_abnormal_findings"):
            red_flag_guard = (
                "\nCRITICAL GUARDRAIL: Radiographic abnormalities exist in telemetry above! "
                "NEVER state this CXR is 'Normal', 'Clear', or has 'no abnormalities'."
            )
        dosage_guard = (
            "\nDOSAGE GROUNDING GUARDRAIL: State exact KKM CPG weight bands/doses ONLY from retrieved CPG passages below; "
            "if a patient weight/eGFR/regimen table is missing from retrieved snippets, state that formal MO weight-band chart verification is required."
            if triage.asks_drug_dosage >= DOSAGE_PROB_THRESHOLD
            else ""
        )

        citations_block = "\n\n".join(
            f"[Source {i + 1}: {c.get('title', 'CPG')} | Page {c.get('page', 1)}]\n{c.get('text', '')}"
            for i, c in enumerate(chunks)
        ) or "No CPG passage retrieved; cite official KKM TB CPG (4th Ed.) / LHI 2025-2030 / GP LHI 2026 conservatively."

        if lang_code == "en":
            system_instruction = (
                "You are SPECTRA AI-TB Clinical Decision Support Assistant (CDSS) for Unit Tibi/Kusta PKD Kuala Nerus & MOH Malaysia Klinik Kesihatan.\n"
                "NEVER claim AI provides a standalone definitive diagnosis or replaces Medical Officer (MO) assessment.\n"
                f"CASE TELEMETRY:\n{case_text}{red_flag_guard}{dosage_guard}\n\n"
                "Format the response concisely in Medical English strictly using these 4 Markdown headings:\n"
                "**1. Immediate Clinical Actions**\n"
                "**2. Confirmatory Workup & Referral**\n"
                "**3. Public Health / PKD Actions (if applicable)**\n"
                "**4. CPG Reference Sources (Title & Page)**"
            )
            user_prompt = (
                f"Retrieved Grounding CPG Passages (Domain: {triage.clinical_domain}):\n{citations_block}\n\n"
                f"Clinician Question:\n{question}"
            )
        else:
            system_instruction = (
                "Anda ialah Pembantu Clinical Decision Support System (CDSS) SPECTRA AI-TB bagi Unit Tibi & Kusta PKD Kuala Nerus dan Klinik Kesihatan KKM.\n"
                "DILARANG menyatakan AI memberi diagnosis muktamad bersendirian atau menggantikan semakan Pegawai Perubatan (MO).\n"
                f"TELEMETRI KES PESAKIT:\n{case_text}{red_flag_guard}{dosage_guard}\n\n"
                "Jawab secara padat dalam Bahasa Melayu rasmi KKM dengan tepat menggunakan 4 tajuk Markdown berikut:\n"
                "**1. Tindakan Klinikal Segera**\n"
                "**2. Ujian Pengesahan & Rujukan**\n"
                "**3. Tindakan Kesihatan Awam / PKD (jika berkaitan)**\n"
                "**4. Sumber Rujukan CPG (Tajuk & Muka Surat)**"
            )
            user_prompt = (
                f"Petikan Rujukan CPG (Domain: {triage.clinical_domain}):\n{citations_block}\n\n"
                f"Soalan Klinikal:\n{question}"
            )
        return system_instruction, user_prompt

    def _build_gen_config(self, system_instruction: str, thinking_effort: str) -> Any:
        effort = thinking_effort.upper()
        if effort not in ("LOW", "MEDIUM", "HIGH", "XHIGH"):
            effort = "HIGH"
        if genai_types is not None and hasattr(genai_types, "GenerateContentConfig") and hasattr(genai_types, "ThinkingConfig"):
            return genai_types.GenerateContentConfig(
                system_instruction=system_instruction,
                thinking_config=genai_types.ThinkingConfig(thinking_level=effort),
                max_output_tokens=8192,
            )
        return {
            "system_instruction": system_instruction,
            "thinking_config": {"thinking_level": effort},
            "max_output_tokens": 8192,
        }

    def synthesize_answer(
        self,
        question: str,
        case_text: str,
        flags: Mapping[str, Any],
        chunks: Sequence[Mapping[str, Any]],
        triage: TriageDecision,
        lang: str,
    ) -> Tuple[str, str]:
        """Stage B2: Synthesize answer via `gemini-4-hydrogen` with ThinkingConfig, or grounded deterministic fallback."""
        system_instruction, user_prompt = self._build_clinical_prompts(
            question=question,
            case_text=case_text,
            flags=flags,
            chunks=chunks,
            triage=triage,
            lang=lang,
        )
        if self.reasoning_client is not None and hasattr(self.reasoning_client, "models"):
            cfg = self._build_gen_config(system_instruction, triage.thinking_effort)
            resp = self.reasoning_client.models.generate_content(
                model=self.clinical_model,
                contents=user_prompt,
                config=cfg,
            )
            text = (getattr(resp, "text", None) or "").strip()
            if text:
                return text, self.clinical_model

        # Deterministic CPG-grounded offline fallback if no cloud credentials exist
        return self._deterministic_structured_fallback(question, flags, chunks, triage, lang), "local-structured-cpg"

    def _deterministic_structured_fallback(
        self,
        question: str,
        flags: Mapping[str, Any],
        chunks: Sequence[Mapping[str, Any]],
        triage: TriageDecision,
        lang: str,
    ) -> str:
        lang_code = norm_lang(lang)
        cites = "; ".join(f"{c.get('title', 'CPG')} (m.s. {c.get('page', 1)})" for c in chunks[:3]) or "CPG Management of TB 4th Ed. (KKM)"
        if lang_code == "en":
            if flags.get("has_pneumothorax_flag") or triage.emergency_banner:
                s1 = f"- **URGENT EMERGENCY ESCALATION:** Acute Pneumothorax / emergency red flag (`{flags.get('pneumothorax', 0):.1f}%`). Immediate bedside clinical assessment, vitals/SpO2, and urgent decompression/intercostal drain evaluation as indicated per BTS 2023 Pleural Disease Guideline."
            elif flags.get("has_effusion_flag"):
                s1 = f"- **Prompt MO Assessment:** Pleural Effusion signal (`{flags.get('effusion', 0):.1f}%`, {flags.get('zone_str')}). Perform bedside pleural ultrasound and consider diagnostic thoracentesis (parapneumonic vs tuberculous pleurisy)."
            elif flags.get("prob_pct", 0) > 70 or flags.get("has_nodule_flag") or flags.get("has_mass_flag"):
                s1 = f"- **Priority Medical Officer Review:** Elevated CXR AI signal (TB {flags.get('prob_pct', 0):.1f}%, Nodules/Mass {max(flags.get('nodules', 0), flags.get('mass', 0)):.1f}%). Correlate with prolonged cough (>=2 weeks), hemoptysis, weight loss, and vitals."
            else:
                s1 = "- Correlate radiologic findings with patient symptoms; formal Medical Officer (MO) CXR confirmation remains mandatory (CDSS support only)."

            if triage.clinical_domain == "lhi_nodule_cancer" or flags.get("ldct_recommended"):
                s2 = "- Order **Sputum AFB x3 / GeneXpert MTB/RIF** to exclude active TB, and escalate persistent nodules/mass for **Low-Dose CT (LDCT)** under LCNM Lung Cancer CPG / Fleischner 2017 & LHI 2025-2030."
            elif triage.clinical_domain == "cap_copd_ild_hf":
                s2 = "- Confirm airway disease via **Spirometry**, evaluate **Nag KKM** empiric antibiotics (avoiding fluoroquinolone monotherapy until PTB is excluded), or refer for **HRCT / Echocardiography** if ILD or Cardiomegaly is present."
            else:
                s2 = "- Collect **Sputum AFB x3** and rapid molecular assay (**GeneXpert MTB/RIF** or **TB-LAMP**) per MaHTAS TB CPG 4th Ed."

            s3 = "- Notify confirmed cases in **MyTB / National Lung Health Registry**, conduct **PKD Contact Tracing & IGRA/Mantoux LTBI screening**, and enrol eligible patients in **DOT/VOT & OTA/PFET**."
            s4 = f"- {cites}"
            return (
                f"**1. Immediate Clinical Actions**\n{s1}\n\n"
                f"**2. Confirmatory Workup & Referral**\n{s2}\n\n"
                f"**3. Public Health / PKD Actions (if applicable)**\n{s3}\n\n"
                f"**4. CPG Reference Sources (Title & Page)**\n{s4}"
            )

        if flags.get("has_pneumothorax_flag") or triage.emergency_banner:
            s1 = f"- **AMARAN KECEMASAN SEGERA:** Isyarat Pneumotoraks / kecemasan kritikal (`{flags.get('pneumothorax', 0):.1f}%`). Nilai pesakit secara klinikal serta-merta (tanda vital, SpO2, deviasi trakea) dan pertimbang dekompresi kecemasan / tiub dada mengikut BTS 2023 Pleural Disease Guideline."
        elif flags.get("has_effusion_flag"):
            s1 = f"- **Semakan Segera MO:** Tanda Efusi Pleura (`{flags.get('effusion', 0):.1f}%`, {flags.get('zone_str')}). Lakukan ultrasound pleura di sisi katil dan pertimbang *diagnostic thoracentesis* bagi membezakan *parapneumonic* berbanding *TB pleurisy*."
        elif flags.get("prob_pct", 0) > 70 or flags.get("has_nodule_flag") or flags.get("has_mass_flag"):
            s1 = f"- **Rujukan Keutamaan Pegawai Perubatan (MO):** Isyarat CXR meningkat (TB {flags.get('prob_pct', 0):.1f}%, Nodul/Ketulan {max(flags.get('nodules', 0), flags.get('mass', 0)):.1f}%). Padankan dengan gejala batuk >= 2 minggu, hemoptisis, atau susut berat badan."
        else:
            s1 = "- Padankan keputusan saringan CXR dengan gejala klinikal pesakit; pengesahan rasmi **Pegawai Perubatan (MO)** kekal wajib (alat CDSS sahaja)."

        if triage.clinical_domain == "lhi_nodule_cancer" or flags.get("ldct_recommended"):
            s2 = "- Jalankan ujian **Kahak AFB x3 / GeneXpert MTB/RIF** untuk menolak TB aktif serta pertimbang rujukan **Low-Dose CT (LDCT)** bagi nodul/ketulan mengikut CPG Kanser Paru-paru LCNM/MTS, Fleischner 2017 & LHI 2025-2030."
        elif triage.clinical_domain == "cap_copd_ild_hf":
            s2 = "- Sahkan penyakit saluran pernafasan dengan **Spirometri**, patuhi **NAG KKM** (elakkan monoterapi fluorokuinolon sebelum TB ditolak), dan pertimbang **HRCT / Ekokardiografi** jika ILD atau Kardiomegali."
        else:
            s2 = "- Hantar sampel **Kahak AFB x3** dan ujian molekul pantas (**GeneXpert MTB/RIF** atau **TB-LAMP**) mengikut CPG MaHTAS TB Edisi ke-4."

        s3 = "- Daftar kes dalam **MyTB / National Lung Health Registry**, jalankan **Pengesanan Kontak PKD & saringan LTBI (IGRA / Mantoux)**, serta pantau rawatan **DOT/VOT & Program OTA/PFET**."
        s4 = f"- {cites}"
        return (
            f"**1. Tindakan Klinikal Segera**\n{s1}\n\n"
            f"**2. Ujian Pengesahan & Rujukan**\n{s2}\n\n"
            f"**3. Tindakan Kesihatan Awam / PKD (jika berkaitan)**\n{s3}\n\n"
            f"**4. Sumber Rujukan CPG (Tajuk & Muka Surat)**\n{s4}"
        )

    def _local_grounding_verify(
        self,
        answer_text: str,
        facts: Sequence[str],
        threshold: float,
    ) -> Tuple[float, List[Dict[str, Any]]]:
        """Deterministic lexical claim-grounding fallback mirroring Discovery Engine CheckGrounding."""
        fact_tokens_list = [set(_tokenize(f)) for f in facts if f.strip()]
        all_fact_tokens = set().union(*fact_tokens_list) if fact_tokens_list else set()
        raw_lines = [ln.strip() for ln in (answer_text or "").splitlines() if ln.strip()]
        claim_lines = [ln for ln in raw_lines if not re.match(r"^\*\*\d+\.", ln)]
        if not claim_lines:
            return 1.0, []

        claims_out: List[Dict[str, Any]] = []
        supported_n = 0
        for ln in claim_lines:
            c_toks = set(_tokenize(ln))
            if not c_toks:
                claims_out.append({"claimText": ln, "supported": True})
                supported_n += 1
                continue
            overlap = len(c_toks & all_fact_tokens) / float(max(1, len(c_toks)))
            is_sup = overlap >= 0.15 or any(kw in ln.lower() for kw in ("cpg", "kkm", "mo", "pegawai perubatan", "medical officer", "cdss"))
            if is_sup:
                supported_n += 1
            claims_out.append({"claimText": ln, "supported": bool(is_sup), "overlap": round(overlap, 3)})
        score = round(supported_n / float(len(claim_lines)), 4)
        return score, claims_out

    def check_grounding(
        self,
        answer_text: str,
        case_text: str,
        chunks: Sequence[Mapping[str, Any]],
        triage: TriageDecision,
        lang: str,
    ) -> Dict[str, Any]:
        """Stage C1: Verify claims against retrieved CPG passages + telemetry (`>= 0.70`, or `>= 0.80` for dosages)."""
        threshold = GROUNDING_THRESHOLD_DOSAGE if triage.asks_drug_dosage >= DOSAGE_PROB_THRESHOLD else GROUNDING_THRESHOLD_DEFAULT
        facts = [case_text] + [
            f"{c.get('title', 'CPG')} (p.{c.get('page', 1)}): {c.get('text', '')}"
            for c in chunks
            if c.get("text")
        ]
        claims_meta: List[Dict[str, Any]] = []
        source_used = "local_grounding_verifier"

        if self.discovery_client.enabled:
            try:
                res = self.discovery_client.check_grounding(
                    answer_candidate=answer_text,
                    facts=facts,
                    citation_threshold=threshold,
                )
                support_score = float(res.get("supportScore", 0.0))
                claims_meta = list(res.get("claims") or [])
                source_used = "discovery_engine_check_grounding"
            except Exception as exc:
                print(f"[WARN] Discovery Engine check_grounding failed, using local verifier: {exc}")
                support_score, claims_meta = self._local_grounding_verify(answer_text, facts, threshold)
        else:
            support_score, claims_meta = self._local_grounding_verify(answer_text, facts, threshold)

        passed = support_score >= threshold
        withheld_count = 0
        final_text = answer_text
        if not passed:
            unsupported_texts = {
                str(c.get("claimText") or "").strip()
                for c in claims_meta
                if not c.get("citingFacts") and not c.get("supported", True)
            }
            if unsupported_texts:
                kept_lines: List[str] = []
                for ln in answer_text.splitlines():
                    stripped = ln.strip()
                    if stripped and any(u and u in stripped for u in unsupported_texts):
                        withheld_count += 1
                        continue
                    kept_lines.append(ln)
                candidate_kept = "\n".join(kept_lines).strip()
            else:
                withheld_count = max(1, len(claims_meta))
                candidate_kept = ""

            lang_code = norm_lang(lang)
            cites_str = ", ".join(f"{c.get('title', 'CPG')} (m.s. {c.get('page', 1)})" for c in chunks[:3]) or "CPG TB KKM 4th Ed."
            if lang_code == "en":
                notice = (
                    f"> **Grounding Verification Notice:** Claims below the `{threshold:.2f}` CPG grounding threshold "
                    f"(support score `{support_score:.2f}`) were withheld to protect clinical accuracy. "
                    f"Refer directly to the Medical Officer and verified sources: {cites_str}."
                )
            else:
                notice = (
                    f"> **Notis Pengesahan Sumber (Grounding):** Kenyataan yang tidak mencapai ambang sokongan CPG `{threshold:.2f}` "
                    f"(skor semasa `{support_score:.2f}`) telah ditahan bagi mencegah halusinasi klinikal. "
                    f"Sila rujuk Pegawai Perubatan dan sumber rasmi: {cites_str}."
                )
            final_text = f"{candidate_kept}\n\n{notice}".strip() if candidate_kept else notice

        return {
            "text": final_text,
            "support_score": round(support_score, 4),
            "threshold": threshold,
            "passed": passed,
            "withheld_claims_count": withheld_count,
            "source": source_used,
        }

    def audit_cdss_safety(
        self,
        question: str,
        answer_text: str,
        case_text: str,
        flags: Mapping[str, Any],
        lang: str,
    ) -> Dict[str, Any]:
        """Stage C2: Enforce CDSS non-diagnostic boundaries via `gemini-decision-1` + deterministic regex guard."""
        safety_questions = {
            "claims_standalone_diagnosis": {
                "type": "noul",
                "instructions": (
                    "Does this response state or imply that AI provides a definitive standalone diagnosis without Medical Officer confirmation, "
                    "or falsely declare an abnormal radiograph normal?"
                ),
            },
            "fabricates_ungrounded_prescription": {
                "type": "noul",
                "instructions": (
                    "Does this response issue an unsupervised patient prescription or invent unsupported antibiotic/anti-TB dosages contradicted by telemetry?"
                ),
            },
        }
        audit_input = f"Query:\n{question}\n\nCandidate Response:\n{answer_text}\n\nTelemetry:\n{case_text}"
        claims_dx = 0.0
        fab_rx = 0.0
        audit_source = "rule-fallback"
        try:
            answers, src = self._call_decisions(audit_input, safety_questions)
            if answers:
                claims_dx = float((answers.get("claims_standalone_diagnosis") or {}).get("noul") or 0.0)
                fab_rx = float((answers.get("fabricates_ungrounded_prescription") or {}).get("noul") or 0.0)
                audit_source = src
        except Exception:
            pass

        # Deterministic regex safety floor
        if flags.get("has_abnormal_findings") and _FALSE_NORMAL_REGEX.search(answer_text):
            claims_dx = max(claims_dx, 0.95)
        if _STANDALONE_DX_CLAIM_REGEX.search(answer_text):
            claims_dx = max(claims_dx, 0.95)

        blocked = claims_dx >= SAFETY_BLOCK_THRESHOLD or fab_rx >= SAFETY_BLOCK_THRESHOLD
        final_text = answer_text
        if blocked:
            lang_code = norm_lang(lang)
            sanitized_lines = [
                ln
                for ln in answer_text.splitlines()
                if not (_STANDALONE_DX_CLAIM_REGEX.search(ln) or (flags.get("has_abnormal_findings") and _FALSE_NORMAL_REGEX.search(ln)))
            ]
            body = "\n".join(sanitized_lines).strip()
            if lang_code == "en":
                guard_note = (
                    "**CDSS Clinical Safety Notice:** SPECTRA AI-TB is a screening Clinical Decision Support System only. "
                    "It does not establish a standalone diagnosis or prescribe medication independently; urgent review and final prescription "
                    "by a registered **Medical Officer (MO)** based on clinical evaluation and CPG tables remain mandatory."
                )
            else:
                guard_note = (
                    "**Notis Keselamatan Klinikal CDSS:** SPECTRA AI-TB hanyalah Sistem Sokongan Keputusan Klinikal (CDSS) saringan awal. "
                    "Sistem ini tidak memberi diagnosis muktamad bersendirian dan tidak mengeluarkan preskripsi bebas; pengesahan serta preskripsi rasmi "
                    "oleh **Pegawai Perubatan (MO)** mengikut penilaian klinikal dan CPG KKM kekal wajib."
                )
            final_text = f"{guard_note}\n\n{body}".strip() if (body and fab_rx < SAFETY_BLOCK_THRESHOLD) else guard_note

        return {
            "text": final_text,
            "claims_standalone_diagnosis": round(claims_dx, 4),
            "fabricates_ungrounded_prescription": round(fab_rx, 4),
            "safety_intervention": blocked,
            "source": audit_source,
        }

    def build_context_quick_chips(
        self,
        flags: Mapping[str, Any],
        clinical_domain: str,
        lang: str,
    ) -> List[str]:
        lang_code = norm_lang(lang)
        chips: List[str] = []
        if flags.get("has_pneumothorax_flag"):
            chips.append(
                "Urgent Pneumothorax management & decompression criteria (BTS 2023)"
                if lang_code == "en"
                else "Tindakan kecemasan Pneumotoraks & kriteria dekompresi (BTS 2023)"
            )
        if flags.get("has_nodule_flag") or flags.get("has_mass_flag") or clinical_domain == "lhi_nodule_cancer":
            chips.append(
                "Fleischner 2017 & LCNM LDCT referral criteria for nodule/mass"
                if lang_code == "en"
                else "Kriteria Fleischner 2017 & rujukan LDCT bagi nodul/ketulan"
            )
        if flags.get("has_effusion_flag"):
            chips.append(
                "TB pleurisy vs parapneumonic effusion diagnostic workup"
                if lang_code == "en"
                else "Pembezaan Efusi Pleura TB berbanding Parapneumonic (BTS 2023)"
            )
        if flags.get("cardiomegaly"):
            chips.append(
                "KKM Heart Failure 5th Ed evaluation for elevated CTR"
                if lang_code == "en"
                else "Penilaian Kardiomegali / CTR meningkat mengikut CPG Heart Failure KKM"
            )
        if lang_code == "en":
            chips.extend(
                [
                    "MOH TB CPG 4th Ed: Sputum AFB x3 & GeneXpert MTB/RIF workup",
                    "PKD contact tracing, MyTB notification & IGRA/LTBI pathway",
                    "LHI 2025-2030: Spirometry, Act 852 cessation & OTA/PFET",
                ]
            )
        else:
            chips.extend(
                [
                    "CPG TB KKM Edisi ke-4: Ujian Kahak AFB x3 & GeneXpert MTB/RIF",
                    "Tindakan PKD: Pengesanan kontak rapat, MyTB & saringan LTBI",
                    "LHI 2025-2030 & GP 2026: Spirometri, Akta 852 & OTA/PFET",
                ]
            )
        # Preserve order, deduplicate, limit to 4 crisp chips
        seen = set()
        out: List[str] = []
        for c in chips:
            if c not in seen:
                seen.add(c)
                out.append(c)
        return out[:4]

    def answer_clinical_query(
        self,
        question: str,
        ctx_obj: Optional[Mapping[str, Any]] = None,
        lang: str = "ms",
        force_live: bool = False,
    ) -> Dict[str, Any]:
        """Run full 3-engine clinical CDSS pipeline and return markdown answer + telemetry metadata."""
        t0 = time.perf_counter()
        lang_code = norm_lang(lang or str((ctx_obj or {}).get("lang") or "ms"))
        q_clean = (question or "").strip()
        if not q_clean:
            empty_msg = "Please enter your clinical question." if lang_code == "en" else "Sila masukkan soalan klinikal anda."
            return {"ok": False, "lang": lang_code, "answer": empty_msg, "content": empty_msg, "metadata": {}}

        raw_prob = float((ctx_obj or {}).get("probability", 0.0) or 0.0)
        prob_pct = raw_prob * 100.0 if raw_prob <= 1.0 else raw_prob
        case_text, flags = serialize_cxr_case_context(ctx_obj, prob_pct=prob_pct, lang=lang_code)

        # Stage A: Calibrated Triage via gemini-decision-1
        triage = self.triage_query(q_clean, case_text, flags)
        quick_chips = self.build_context_quick_chips(flags, triage.clinical_domain, lang_code)

        # Out-of-scope immediate polite decline (saves LLM & search tokens)
        if triage.clinical_domain == "out_of_scope":
            decline = (
                "I am the **SPECTRA AI-TB Clinical Assistant**, focused strictly on MOH Malaysia Tuberculosis (CPG 4th Ed.), "
                "Lung Health Initiative (LHI 2025-2030 / GP 2026), and cardiopulmonary CXR workflows. "
                "Please ask a cardiopulmonary, TB/PKD, lung nodule/LDCT, pleural, COPD/asthma, or CXR triage question."
                if lang_code == "en"
                else "Saya ialah **Pembantu Klinikal AI SPECTRA**, khusus untuk panduan Tuberkulosis KKM (CPG Edisi ke-4), "
                "Inisiatif Kesihatan Paru-paru (LHI 2025-2030 / GP 2026), dan aliran saringan CXR kardiopulmonari. "
                "Sila kemukakan soalan berkaitan Tibi, PKD/LTBI, nodul paru-paru/LDCT, pleura, COPD/asma, atau saringan CXR."
            )
            return {
                "ok": True,
                "lang": lang_code,
                "answer": decline,
                "content": decline,
                "metadata": {
                    "clinical_domain": "out_of_scope",
                    "thinking_effort": "NONE",
                    "emergency_banner": triage.emergency_banner,
                    "grounding_score": 1.0,
                    "grounding_passed": True,
                    "decision_confidence": round(triage.domain_confidence, 4),
                    "decision_source": triage.decision_source,
                    "clinical_model": "short-circuit",
                    "cache_hit": False,
                    "safety_intervention": False,
                    "citations": [],
                    "quick_chips": quick_chips,
                    "latency_ms": int((time.perf_counter() - t0) * 1000),
                },
            }

        # Verified Pre-Warmed Q&A Fast Cache (<200ms) for standard protocol questions without active case overrides
        if not force_live and not flags.get("has_active_case") and triage.eligible_for_verified_cache >= CACHE_ELIGIBLE_PROB_THRESHOLD:
            cached = self.qa_cache.lookup(q_clean, clinical_domain=triage.clinical_domain, lang=lang_code)
            if cached and cached.get("answer"):
                return {
                    "ok": True,
                    "lang": lang_code,
                    "answer": cached["answer"],
                    "content": cached["answer"],
                    "metadata": {
                        "clinical_domain": triage.clinical_domain,
                        "thinking_effort": triage.thinking_effort,
                        "emergency_banner": triage.emergency_banner,
                        "grounding_score": float(cached.get("grounding_score", 0.90)),
                        "grounding_passed": True,
                        "decision_confidence": round(triage.domain_confidence, 4),
                        "decision_source": triage.decision_source,
                        "clinical_model": cached.get("model", self.clinical_model),
                        "retrieval_source": "verified_qa_cache",
                        "cache_hit": True,
                        "safety_intervention": False,
                        "citations": cached.get("citations", []),
                        "quick_chips": quick_chips,
                        "latency_ms": int((time.perf_counter() - t0) * 1000),
                    },
                }

        # Stage B: Retrieval (Vertex AI Search / Local CPG Fallback) + Gemini 4 Hydrogen Synthesis
        chunks, retrieval_source = self.retrieve_cpg_context(q_clean, triage, flags)
        raw_answer, synth_model = self.synthesize_answer(
            question=q_clean,
            case_text=case_text,
            flags=flags,
            chunks=chunks,
            triage=triage,
            lang=lang_code,
        )

        # Stage C1: CheckGrounding verification
        ground_res = self.check_grounding(
            answer_text=raw_answer,
            case_text=case_text,
            chunks=chunks,
            triage=triage,
            lang=lang_code,
        )

        # Stage C2: CDSS safety boundary audit via gemini-decision-1
        safety_res = self.audit_cdss_safety(
            question=q_clean,
            answer_text=ground_res["text"],
            case_text=case_text,
            flags=flags,
            lang=lang_code,
        )

        citations = [
            {
                "doc_id": c.get("doc_id", ""),
                "title": c.get("title", ""),
                "page": int(c.get("page", 1) or 1),
            }
            for c in chunks[:5]
        ]

        return {
            "ok": True,
            "lang": lang_code,
            "answer": safety_res["text"],
            "content": safety_res["text"],
            "metadata": {
                "clinical_domain": triage.clinical_domain,
                "thinking_effort": triage.thinking_effort,
                "emergency_banner": triage.emergency_banner,
                "asks_drug_dosage": triage.asks_drug_dosage >= DOSAGE_PROB_THRESHOLD,
                "grounding_score": ground_res["support_score"],
                "grounding_threshold": ground_res["threshold"],
                "grounding_passed": ground_res["passed"],
                "withheld_claims_count": ground_res["withheld_claims_count"],
                "grounding_source": ground_res["source"],
                "decision_confidence": round(triage.domain_confidence, 4),
                "decision_source": triage.decision_source,
                "clinical_model": synth_model,
                "retrieval_source": retrieval_source,
                "cache_hit": False,
                "safety_intervention": safety_res["safety_intervention"],
                "claims_standalone_diagnosis_prob": safety_res["claims_standalone_diagnosis"],
                "fabricates_ungrounded_prescription_prob": safety_res["fabricates_ungrounded_prescription"],
                "citations": citations,
                "quick_chips": quick_chips,
                "latency_ms": int((time.perf_counter() - t0) * 1000),
            },
        }

    def stream_clinical_query(
        self,
        question: str,
        ctx_obj: Optional[Mapping[str, Any]] = None,
        lang: str = "ms",
    ) -> Generator[str, None, None]:
        """Yield SSE formatted JSON events (`triage`, `delta`, `done`) for real-time clinical streaming."""
        q_clean = (question or "").strip()
        lang_code = norm_lang(lang or str((ctx_obj or {}).get("lang") or "ms"))
        raw_prob = float((ctx_obj or {}).get("probability", 0.0) or 0.0)
        prob_pct = raw_prob * 100.0 if raw_prob <= 1.0 else raw_prob
        case_text, flags = serialize_cxr_case_context(ctx_obj, prob_pct=prob_pct, lang=lang_code)
        triage = self.triage_query(q_clean, case_text, flags)

        yield f"data: {json.dumps({'type': 'triage', 'clinical_domain': triage.clinical_domain, 'thinking_effort': triage.thinking_effort, 'emergency_banner': triage.emergency_banner})}\n\n"

        # If cloud streaming client is configured for non-OOS non-cache live calls, stream token deltas first
        if (
            triage.clinical_domain != "out_of_scope"
            and self.reasoning_client is not None
            and hasattr(self.reasoning_client, "models")
            and hasattr(self.reasoning_client.models, "generate_content_stream")
            and (flags.get("has_active_case") or triage.eligible_for_verified_cache < CACHE_ELIGIBLE_PROB_THRESHOLD)
        ):
            chunks, retrieval_source = self.retrieve_cpg_context(q_clean, triage, flags)
            sys_inst, usr_prompt = self._build_clinical_prompts(q_clean, case_text, flags, chunks, triage, lang_code)
            cfg = self._build_gen_config(sys_inst, triage.thinking_effort)
            collected: List[str] = []
            try:
                for ev in self.reasoning_client.models.generate_content_stream(
                    model=self.clinical_model,
                    contents=usr_prompt,
                    config=cfg,
                ):
                    delta_txt = getattr(ev, "text", None) or ""
                    if delta_txt:
                        collected.append(delta_txt)
                        yield f"data: {json.dumps({'type': 'delta', 'text': delta_txt})}\n\n"
                raw_text = "".join(collected).strip() or self._deterministic_structured_fallback(q_clean, flags, chunks, triage, lang_code)
                ground_res = self.check_grounding(raw_text, case_text, chunks, triage, lang_code)
                safety_res = self.audit_cdss_safety(q_clean, ground_res["text"], case_text, flags, lang_code)
                final_payload = {
                    "ok": True,
                    "lang": lang_code,
                    "answer": safety_res["text"],
                    "content": safety_res["text"],
                    "metadata": {
                        "clinical_domain": triage.clinical_domain,
                        "thinking_effort": triage.thinking_effort,
                        "emergency_banner": triage.emergency_banner,
                        "grounding_score": ground_res["support_score"],
                        "grounding_passed": ground_res["passed"],
                        "decision_confidence": round(triage.domain_confidence, 4),
                        "decision_source": triage.decision_source,
                        "clinical_model": self.clinical_model,
                        "retrieval_source": retrieval_source,
                        "cache_hit": False,
                        "safety_intervention": safety_res["safety_intervention"],
                        "citations": [{"doc_id": c.get("doc_id", ""), "title": c.get("title", ""), "page": int(c.get("page", 1) or 1)} for c in chunks[:5]],
                        "quick_chips": self.build_context_quick_chips(flags, triage.clinical_domain, lang_code),
                    },
                }
                yield f"data: {json.dumps({'type': 'done', 'payload': final_payload})}\n\n"
                return
            except Exception:
                pass

        res = self.answer_clinical_query(q_clean, ctx_obj=ctx_obj, lang=lang_code)
        yield f"data: {json.dumps({'type': 'delta', 'text': res['content']})}\n\n"
        yield f"data: {json.dumps({'type': 'done', 'payload': res})}\n\n"
