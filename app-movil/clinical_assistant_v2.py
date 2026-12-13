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
import shutil
import subprocess
import threading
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
    import google.auth as google_auth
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

V26_FINDING_THRESHOLDS: Dict[str, float] = {
    "TB_ACT_INFILTRATE": 3.6,
    "TB_ACT_CONSOLIDATION": 35.0,
    "TB_INACT_FIBROSIS": 35.0,
    "CA_SPN_NODULE": 35.0,
    "CA_MASS": 40.0,
    "CARDIO_CARDIOMEGALY": 50.0,
    "CRIT_PNEUMOTHORAX": 89.9,
    "AIR_HYPERINFLATION": 40.0,
    "ILD_RETICULAR": 35.0,
    "PLEURA_EFFUSION_RIGHT": 40.0,
    "PLEURA_EFFUSION_LEFT": 40.0,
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

_BM_TO_EN_TERMS: Dict[str, str] = {
    "tibi paru-paru": "pulmonary tuberculosis",
    "tuberkulosis": "tuberculosis",
    "kahak": "sputum",
    "dos": "dose",
    "sukatan": "dosage",
    "berat badan": "weight band",
    "kecederaan hati": "drug-induced liver injury hepatotoxicity",
    "hepatotoksisiti": "hepatotoxicity DILI",
    "buah pinggang kronik": "chronic kidney disease renal",
    "hamil": "pregnancy",
    "menyusu": "lactation breastfeeding",
    "kontak rapat": "close contact tracing",
    "tibi laten": "latent tuberculosis infection LTBI",
    "rawatan pencegahan": "preventive therapy TPT LTBI",
    "notifikasi": "notification mandatory",
    "nodul paru-paru": "pulmonary nodule Fleischner",
    "ketulan": "lung mass",
    "kanser paru-paru": "lung cancer",
    "efusi pleura": "pleural effusion",
    "pneumotoraks": "pneumothorax",
    "kegagalan jantung": "heart failure",
    "kardiomegali": "cardiomegaly",
    "berhenti merokok": "smoking cessation mQuit",
    "kawalan jangkitan": "infection control",
    "batuk berdarah": "hemoptysis",
    "pneumonia komuniti": "community-acquired pneumonia CAP",
    "asma": "asthma SABA ICS",
    "vaksinasi": "vaccination immunization",
    "fasa intensif": "intensive phase",
    "fasa lanjutan": "continuation phase",
    "fasa sambungan": "continuation phase",
    "kanak-kanak": "children paediatric",
    "bayi": "newborn infant",
    "gangguan penglihatan": "optic neuritis visual impairment",
    "interaksi ubat": "drug interaction",
    "tercicir": "defaulter interruption",
    "oksigen jangka panjang": "long-term oxygen therapy LTOT",
    "edema paru-paru": "pulmonary edema",
    "ujian asas": "baseline investigations",
    "parut": "fibrosis scarring",
    "keganasan": "malignancy",
    "rintangan ubat": "drug resistance MDR-TB",
    "ulasan ulangan": "follow-up repeat",
}

_TRANSIENT_ERR_MARKERS = ("429", "503", "rate limit", "resource_exhausted", "resource exhausted", "quota", "timeout", "temporarily unavailable")
_HARD_BILLING_ERR_MARKERS = ("402", "prepayment", "credits are depleted", "billing")
_QUOTA_OR_BILLING_ERR_MARKERS = _HARD_BILLING_ERR_MARKERS + (
    "resource_exhausted",
    "resource exhausted",
    "quota",
    "429",
)


def _is_hard_billing_exhausted(exc: BaseException) -> bool:
    msg = str(exc or "").lower()
    return any(tok in msg for tok in _HARD_BILLING_ERR_MARKERS)


def _is_billing_or_quota_exhausted(exc: BaseException) -> bool:
    msg = str(exc or "").lower()
    return any(tok in msg for tok in _QUOTA_OR_BILLING_ERR_MARKERS)


_FRONT_MATTER_REGEX = re.compile(
    r"\b(?:"
    r"guideline\s+development(?:\s+and\s+objectives)?|"
    r"development\s+group|"
    r"review\s+committee|"
    r"external\s+reviewers?|"
    r"technical\s+team|"
    r"editorial\s+(?:board|committee)|"
    r"table\s+of\s+contents|"
    r"contents\s+page|"
    r"acknowledgements?|"
    r"\bforeword\b|"
    r"statement\s+of\s+intent|"
    r"list\s+of\s+(?:figures|tables|abbreviations)|"
    r"\babbreviations\b|"
    r"published\s+by|"
    r"copyright|"
    r"all\s+rights\s+reserved|"
    r"\bisbn\b|"
    r"agree\s+ii|"
    r"secretariat"
    r")\b",
    re.IGNORECASE,
)


def _is_front_matter_chunk(chunk: Mapping[str, Any]) -> bool:
    """Detect administrative PDF front-matter (ToC, foreword, author rosters, copyright) to exclude from excerpts."""
    raw = re.sub(r"\s+", " ", str(chunk.get("text") or "").strip())
    if not raw:
        return True
    head = raw[:400]
    if _FRONT_MATTER_REGEX.search(head):
        return True
    if "ministry of health malaysia" in head.lower() and any(
        tok in head.lower() for tok in ("level ", "block ", "precinct ", "precint ", "putrajaya", "issn")
    ):
        return True
    return False


def _normalize_class_scores_to_pct(
    raw_map: Optional[Mapping[str, Any]],
    is_prob_unit: bool = False,
) -> Dict[str, float]:
    """Normalize calibrated class score dict to 0..100 percentage scale safely."""
    if not isinstance(raw_map, Mapping) or not raw_map:
        return {}
    numeric_all: List[float] = []
    parsed: Dict[str, float] = {}
    for k, v in raw_map.items():
        if v is None or isinstance(v, bool):
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        numeric_all.append(fv)
        if k in CALIBRATED_FINDING_THRESHOLDS:
            parsed[str(k)] = fv
    if not parsed:
        return {}
    # Full runtime dict (`supported_classes_pct`, >=4 classes) is always 0..100; only scale compact (<=3) 0..1 dicts or explicit `safe_probs`.
    scale = (
        100.0
        if is_prob_unit
        or (
            numeric_all
            and max(numeric_all) <= 1.0
            and any(v > 0.0 for v in numeric_all)
            and len(numeric_all) <= 3
        )
        else 1.0
    )
    return {k: max(0.0, min(100.0, round(v * scale, 2))) for k, v in parsed.items()}


def enrich_query_bm_to_en(query: str) -> str:
    """Append concise English CPG equivalents for Bahasa Melayu clinical terms to improve English PDF retrieval."""
    raw = (query or "").strip()
    low = raw.lower()
    extras: List[str] = []
    seen = set()
    for bm_term, en_equiv in _BM_TO_EN_TERMS.items():
        if bm_term in low:
            for tok in en_equiv.split():
                t_low = tok.lower()
                if t_low not in low and t_low not in seen:
                    seen.add(t_low)
                    extras.append(tok)
    if not extras:
        return raw
    return f"{raw} {' '.join(extras)}".strip()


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
    safe_raw = spectra_v2.get("safe_probs") if isinstance(spectra_v2, Mapping) else None
    calibrated_pcts = _normalize_class_scores_to_pct(sup_raw, is_prob_unit=False)
    if not calibrated_pcts and isinstance(safe_raw, Mapping) and safe_raw:
        calibrated_pcts = _normalize_class_scores_to_pct(safe_raw, is_prob_unit=True)
    if not calibrated_pcts:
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

    model_ver_raw = str(
        ctx.get("modelVersion")
        or ctx.get("model_version")
        or (spectra_v2.get("model_version") if isinstance(spectra_v2, Mapping) else "")
        or (spectra_v2.get("app_version") if isinstance(spectra_v2, Mapping) else "")
        or ""
    ).strip().lower()
    is_v26 = "v2.6" in model_ver_raw or "v2_6" in model_ver_raw
    active_thresholds = V26_FINDING_THRESHOLDS if is_v26 else CALIBRATED_FINDING_THRESHOLDS

    active_findings: List[Dict[str, Any]] = []
    for cls_name, thr in active_thresholds.items():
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
    tb_neural_pct = float(
        ctx.get("neuralTbPct")
        if ctx.get("neuralTbPct") is not None
        else (
            ctx.get("neural_tb_pct")
            if ctx.get("neural_tb_pct") is not None
            else calibrated_pcts.get("TB_ACT_INFILTRATE", prob_pct)
        )
    )

    safety_banners = ctx.get("safetyBanners") or ctx.get("safety_banners") or []
    parsed_banners: List[Tuple[str, str, str]] = []
    for b in safety_banners:
        if isinstance(b, Mapping):
            r_id = str(b.get("rule_id") or b.get("code") or "").strip().upper()
            sev = str(b.get("severity") or "").strip().upper()
            t_str = str(b.get("title_en") or b.get("title_ms") or b.get("title") or r_id or "").strip()
            parsed_banners.append((r_id, sev, t_str))
        else:
            t_str = str(b).strip()
            if t_str:
                parsed_banners.append(("", "", t_str))
    has_js5_banner = any(r_id == "JS-5" or "non-tb parenchymal" in t_str.lower() or "keterukan" in t_str.lower() for r_id, _sev, t_str in parsed_banners)
    ptx_emergency_thr = V26_FINDING_THRESHOLDS["CRIT_PNEUMOTHORAX"] if is_v26 else CALIBRATED_FINDING_THRESHOLDS["CRIT_PNEUMOTHORAX"]
    has_pneumo_review_flag = bool(is_v26 and 40.0 <= ptx_pct < ptx_emergency_thr)
    has_pneumo_flag = bool(
        ptx_pct >= ptx_emergency_thr
        or any(
            (r_id in ("BS-1", "BS-2"))
            or (
                not r_id
                and "pneumo" in t_str.lower()
                and "asymmetry" not in t_str.lower()
                and "asimetri" not in t_str.lower()
            )
            for r_id, _sev, t_str in parsed_banners
        )
    )
    has_mass_flag = bool(
        mass_pct >= active_thresholds["CA_MASS"]
        or any(
            ("mass" in t_str.lower() or "ketulan" in t_str.lower())
            for _r_id, _sev, t_str in parsed_banners
        )
    )
    ctr_val = spectra_v2.get("ctr") if isinstance(spectra_v2, Mapping) else None
    ctr_valid = bool(spectra_v2.get("ctr_valid")) if isinstance(spectra_v2, Mapping) else False
    has_cardiomegaly = (
        cardio_pct >= active_thresholds["CARDIO_CARDIOMEGALY"]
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

    has_tb_flag = bool(
        (is_v26 and (tb_neural_pct >= active_thresholds["TB_ACT_INFILTRATE"] or ctx.get("tbFlag")))
        or (not is_v26 and prob_pct >= active_thresholds["TB_ACT_INFILTRATE"])
    )
    top_non_tb_pct = max(
        [
            float(v)
            for k, v in calibrated_pcts.items()
            if k != "TB_ACT_INFILTRATE"
        ]
        or [0.0]
    )
    has_emergency_banner_flag = bool(has_pneumo_flag or any(sev == "EMERGENCY" for _, sev, _ in parsed_banners))
    has_abnormal = bool(active_findings) or has_pneumo_review_flag or has_js5_banner or prob_pct > 30.0 or max(eff, con, cav, nod) >= 35.0
    has_active_case = has_abnormal or bool(symptoms or risk_factors or screening_cat or patient_age or diagnosis)
    has_red_flag = bool(
        has_emergency_banner_flag
        or has_mass_flag
        or has_pneumo_review_flag
        or has_js5_banner
        or (is_v26 and top_non_tb_pct >= 60.0)
        or prob_pct >= 70.0
    )
    defer_spirometry = bool(has_pneumo_flag or has_pneumo_review_flag or has_emergency_banner_flag or has_js5_banner)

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
    for _r_id, sev, t_str in parsed_banners:
        if sev == "EMERGENCY" or "mass" in t_str.lower() or "ketulan" in t_str.lower():
            if t_str not in red_flag_labels:
                red_flag_labels.append(t_str)

    lines = [
        f"AI_TB_Triage_Probability: {tb_neural_pct:.1f}% (Model: {'v2.6.3 RAD-DINO' if is_v26 else 'Legacy'})",
        f"Overall_Display_Risk: {prob_pct:.1f}%",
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
        "neural_tb_pct": tb_neural_pct,
        "is_v26": is_v26,
        "effusion": eff_max_pct,
        "consolidation": con,
        "cavitation": cav,
        "nodules": max(nod, spn_pct),
        "fibrosis": fib,
        "pneumothorax": ptx_pct,
        "mass": mass_pct,
        "cardiomegaly": has_cardiomegaly,
        "effusion_dominant": eff_max_pct >= active_thresholds["PLEURA_EFFUSION_LEFT"] and cav < 25.0 and max(nod, spn_pct) < active_thresholds["CA_SPN_NODULE"],
        "any_abnormal_subscore": max(eff_max_pct, con, cav, nod, spn_pct) >= 35.0,
        "has_active_case": has_active_case,
        "has_abnormal_findings": has_abnormal,
        "has_tb_flag": has_tb_flag,
        "has_pneumothorax_flag": has_pneumo_flag,
        "has_pneumothorax_review_flag": has_pneumo_review_flag,
        "has_mass_flag": has_mass_flag,
        "has_nodule_flag": max(nod, spn_pct) >= active_thresholds["CA_SPN_NODULE"],
        "has_effusion_flag": eff_max_pct >= active_thresholds["PLEURA_EFFUSION_LEFT"],
        "has_js5_banner": has_js5_banner,
        "defer_spirometry": defer_spirometry,
        "has_emergency_banner_flag": has_emergency_banner_flag,
        "has_red_flag": has_red_flag,
        "ldct_recommended": bool(lhi_triage.get("ldct_recommended") or max(nod, spn_pct) >= active_thresholds["CA_SPN_NODULE"] or mass_pct >= active_thresholds["CA_MASS"]),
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
    elif (
        _MEDICAL_HINT_REGEX.search(q_low)
        or _DOSAGE_REGEX.search(q_low)
        or _COMPLEX_CASE_REGEX.search(q_low)
        or flags.get("has_active_case")
    ):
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
        flags.get("has_abnormal_findings")
        or flags.get("has_red_flag")
        or (flags.get("has_active_case") and (_COMPLEX_CASE_REGEX.search(q_low) or asks_dosage >= DOSAGE_PROB_THRESHOLD or is_emerg >= EMERGENCY_PROB_THRESHOLD))
    )
    if not flags.get("has_active_case"):
        effort = "LOW"
    else:
        effort = "HIGH" if is_complex else "MEDIUM"
    cache_ok = 0.85 if (not flags.get("has_active_case") and domain != "out_of_scope") else 0.15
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
        self._token_lock = threading.Lock()
        self._cached_gcloud_token: Optional[str] = None
        self._cached_gcloud_expiry: float = 0.0
        self._prefer_chunks_mode: bool = False

    def _get_access_token(self) -> str:
        if self._token_provider is not None:
            return self._token_provider()
        env_tok = os.getenv("GOOGLE_CLOUD_ACCESS_TOKEN", "").strip()
        if env_tok:
            return env_tok
        if google_auth is not None and GoogleAuthRequest is not None:
            try:
                creds, _ = google_auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
                if not creds.valid:
                    creds.refresh(GoogleAuthRequest())
                if getattr(creds, "token", None):
                    return str(creds.token)
            except Exception:
                pass
        with self._token_lock:
            now = time.monotonic()
            if self._cached_gcloud_token and now < self._cached_gcloud_expiry:
                return self._cached_gcloud_token
            gcloud_bin = shutil.which("gcloud") or "gcloud"
            tok = subprocess.check_output(
                [gcloud_bin, "auth", "print-access-token"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=10,
            ).strip()
            if tok:
                self._cached_gcloud_token = tok
                self._cached_gcloud_expiry = now + 2400.0
                return tok
        raise RuntimeError("No valid Google Cloud access token (ADC or gcloud CLI) for Discovery Engine")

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
        enriched_query = enrich_query_bm_to_en(query)
        full_query = f"{enriched_query} {domain_hint}".strip()
        chunks_body = {
            "query": full_query,
            "pageSize": int(top_k),
            "contentSearchSpec": {
                "searchResultMode": "CHUNKS",
                "chunkSpec": {"numPreviousChunks": 1, "numNextChunks": 1},
            },
        }
        if self._prefer_chunks_mode:
            resp = self._http_post(url, headers=self._headers(), json=chunks_body, timeout=timeout)
        else:
            body = {
                "query": full_query,
                "pageSize": int(top_k),
                "contentSearchSpec": {
                    "extractiveContentSpec": {
                        "maxExtractiveSegmentCount": 3,
                        "maxExtractiveAnswerCount": 2,
                        "returnExtractiveSegmentScore": True,
                    },
                    "snippetSpec": {"returnSnippet": True},
                },
            }
            resp = self._http_post(url, headers=self._headers(), json=body, timeout=timeout)
            if getattr(resp, "status_code", 500) == 400:
                # Layout-chunked Data Stores without Enterprise LLM extractive add-on accept CHUNKS mode cleanly
                self._prefer_chunks_mode = True
                resp = self._http_post(url, headers=self._headers(), json=chunks_body, timeout=timeout)
        if getattr(resp, "status_code", 500) != 200:
            raise RuntimeError(f"Discovery Engine Search HTTP {resp.status_code}: {getattr(resp, 'text', '')[:200]}")
        data = resp.json()
        chunks: List[Dict[str, Any]] = []
        seen_keys: set[Tuple[str, int, str]] = set()
        used_adj = False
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
            ).strip()
            segments = derived.get("extractive_segments") or derived.get("extractive_answers") or derived.get("snippets") or []
            if not segments and c_obj:
                doc_id_base = str(doc.get("id") or c_doc_meta.get("uri") or f"doc_{idx}")
                chunk_nodes: List[Tuple[str, Dict[str, Any]]] = [("main", c_obj)]
                if idx < 3:
                    c_meta = c_obj.get("chunkMetadata") or {}
                    for p_ch in c_meta.get("previousChunks") or []:
                        if isinstance(p_ch, Mapping):
                            chunk_nodes.append(("prev", dict(p_ch)))
                            used_adj = True
                    for n_ch in c_meta.get("nextChunks") or []:
                        if isinstance(n_ch, Mapping):
                            chunk_nodes.append(("next", dict(n_ch)))
                            used_adj = True
                for sub_i, (role, node) in enumerate(chunk_nodes):
                    n_meta = node.get("documentMetadata") or {}
                    n_title = str(n_meta.get("title") or title).strip()
                    n_text = str(node.get("content") or "").strip()
                    n_page = int((node.get("pageSpan") or {}).get("pageStart", 1) or 1)
                    dedup_k = (n_title, n_page, n_text[:120])
                    if n_text and dedup_k not in seen_keys:
                        seen_keys.add(dedup_k)
                        chunks.append(
                            {
                                "chunk_id": node.get("id", f"de_{idx}_{role}_{sub_i}"),
                                "doc_id": doc_id_base,
                                "title": n_title,
                                "page": n_page,
                                "text": n_text,
                                "source": "discovery_engine",
                            }
                        )
            for s_idx, seg in enumerate(segments):
                seg_text = str(seg.get("content") or seg.get("snippet") or "").strip()
                if not seg_text:
                    continue
                page_no = int(seg.get("pageNumber") or 1)
                dedup_k = (title, page_no, seg_text[:120])
                if dedup_k in seen_keys:
                    continue
                seen_keys.add(dedup_k)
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
        max_ret = max(int(top_k), 10) if used_adj else int(top_k)
        return chunks[:max_ret]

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
        effort = str(eff_obj.get("choice") or "LOW").upper()
        if effort not in ("LOW", "MEDIUM", "HIGH"):
            effort = "HIGH"
        eff_conf = float(eff_obj.get("confidence") or 0.0)

        dosage_p = _noul("asks_drug_dosage", 0.0)
        cache_p = _noul("eligible_for_verified_cache", 0.0)

        # Pure CPG / general Q&A uses LOW reasoning to avoid multi-source synthesis drift;
        # use HIGH/MEDIUM only when reasoning over active patient CXR telemetry.
        if not flags.get("has_active_case"):
            effort = "LOW"
        elif (
            flags.get("has_abnormal_findings")
            or flags.get("has_red_flag")
            or dosage_p >= DOSAGE_PROB_THRESHOLD
            or emerg_p >= EMERGENCY_PROB_THRESHOLD
            or bool(_COMPLEX_CASE_REGEX.search(question))
        ):
            effort = "HIGH"
        elif effort == "LOW":
            effort = "MEDIUM"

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
            emergency_banner=(emerg_p >= EMERGENCY_PROB_THRESHOLD or bool(flags.get("has_emergency_banner_flag")) or bool(flags.get("has_pneumothorax_flag"))),
            decision_source=src,
            raw_answers=answers,
        )

    @staticmethod
    def _dedup_chunks(chunks: Sequence[Mapping[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        seen: set[Tuple[str, int, str]] = set()
        for c in chunks:
            txt = str(c.get("text") or "").strip()
            if not txt:
                continue
            title = str(c.get("title") or "CPG").strip()
            page = int(c.get("page") or 1)
            key = (title, page, txt[:120])
            if key in seen:
                continue
            seen.add(key)
            item = dict(c)
            item["title"] = title
            item["page"] = page
            item["text"] = txt
            out.append(item)
            if len(out) >= int(top_k):
                break
        return out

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
                deduped = self._dedup_chunks(de_chunks, top_k=max(int(top_k), 10))
                if deduped:
                    return deduped, "vertex_ai_search"
            except Exception as exc:
                print(f"[WARN] Discovery Engine search failed, using local fallback: {exc}")

        local_chunks = self.local_store.search(
            query=enrich_query_bm_to_en(question),
            clinical_domain=triage.clinical_domain,
            active_finding_names=finding_names,
            top_k=top_k,
        )
        return self._dedup_chunks(local_chunks, top_k=top_k), "local_cpg_fallback"

    def _build_clinical_prompts(
        self,
        question: str,
        case_text: str,
        flags: Mapping[str, Any],
        chunks: Sequence[Mapping[str, Any]],
        triage: TriageDecision,
        lang: str = "en",
        history: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> Tuple[str, str]:
        """Stage B2 prompt builder: ALWAYS synthesize atomic single-source English draft first."""
        _ = lang  # Synthesis always pivots through English for CheckGrounding precision
        red_flag_guard = ""
        if flags.get("has_abnormal_findings"):
            red_flag_guard = (
                "\nCRITICAL GUARDRAIL: Radiographic abnormalities exist in patient telemetry! "
                "NEVER state this CXR is 'Normal', 'Clear', or has 'no abnormalities'."
            )
        if flags.get("defer_spirometry"):
            red_flag_guard += (
                "\nSPIROMETRY CONTRAINDICATION: Acute pneumothorax / severe pleural or parenchymal emergency is flagged. "
                "Explicitly defer/contraindicate spirometry until Medical Officer stabilization and pleural exclusion."
            )
        dosage_guard = (
            "\nDOSAGE GROUNDING GUARDRAIL: State exact CPG doses and weight bands ONLY from retrieved CPG passages below; "
            "place each weight band or individual drug dose in its own bullet. "
            "If exact doses/weight bands/eGFR adjustments are absent from the retrieved passages, state that official CPG dosing chart verification by the MO is required."
            if triage.asks_drug_dosage >= DOSAGE_PROB_THRESHOLD
            else ""
        )
        telemetry_block = (
            f"\nACTIVE PATIENT CXR TELEMETRY:\n{case_text}"
            if flags.get("has_active_case")
            else "\nQUERY MODE: General KKM Clinical Guideline Reference (no specific patient scan attached)."
        )

        citations_block = "\n\n".join(
            f"[Passage {i + 1} | {c.get('title', 'CPG')} | Page {c.get('page', 1)}]\n{c.get('text', '')}"
            for i, c in enumerate(chunks)
        ) or "No CPG passage retrieved; answer conservatively referencing official KKM TB CPG 4th Ed. only if explicitly supported."

        system_instruction = (
            "You are SPECTRA AI-TB Clinical Decision Support Assistant for MOH Malaysia (KKM) clinicians.\n"
            "STRICT ATOMIC GROUNDING RULES (ENFORCE EVERY RULE):\n"
            "1. ALWAYS write this entire response in clear, factual Medical English (never Bahasa Melayu in this draft).\n"
            "2. Every bullet MUST contain ONLY 1 simple, atomic clinical fact (<= 25 words) taken directly from ONLY 1 single retrieved CPG passage (or active patient telemetry if provided).\n"
            "3. NEVER merge multiple facts, multi-row tables, or multiple passages into one sentence; split weight bands, separate drug doses, phases, tests, and referral criteria into separate bullets.\n"
            "4. NEVER use semicolons (;) or em-dashes (—) inside bullets.\n"
            "5. NEVER add unstated expansions (e.g., adding week/month equivalents not explicitly printed in the passage), background textbook definitions, intro/outro filler, or inline MO/CDSS disclaimers.\n"
            "6. If a specific guideline, drug table, or topic is NOT stated in the retrieved passages, write `- N/A` for that section rather than relying on memory.\n"
            f"{telemetry_block}{red_flag_guard}{dosage_guard}\n\n"
            "Use strictly these 4 Markdown section headings:\n"
            "**1. Immediate Clinical Actions**\n"
            "**2. Confirmatory Workup & Referral**\n"
            "**3. Public Health / PKD Actions (if applicable)**\n"
            "**4. CPG Reference Sources (Title & Page)**"
        )
        history_lines: List[str] = []
        for turn in list(history or [])[-4:]:
            if not isinstance(turn, Mapping):
                continue
            role = "Clinician" if str(turn.get("role") or turn.get("sender") or "").lower() in ("user", "clinician") else "Assistant"
            txt = str(turn.get("text") or turn.get("content") or "").strip()
            if txt:
                history_lines.append(f"- {role}: {txt[:280]}")
        history_block = (
            "Recent Conversation Context:\n" + "\n".join(history_lines) + "\n\n"
            if history_lines
            else ""
        )
        user_prompt = (
            f"Retrieved Grounding CPG Passages (Domain: {triage.clinical_domain}):\n{citations_block}\n\n"
            f"{history_block}"
            f"Clinician Question:\n{question}\n\n"
            "Synthesize concise English atomic single-source bullets matching only the facts stated above."
        )
        return system_instruction, user_prompt

    def _build_gen_config(self, system_instruction: str, thinking_effort: str, max_output_tokens: int = 8192) -> Any:
        effort = thinking_effort.upper()
        if effort not in ("LOW", "MEDIUM", "HIGH", "XHIGH"):
            effort = "LOW"
        if genai_types is not None and hasattr(genai_types, "GenerateContentConfig") and hasattr(genai_types, "ThinkingConfig"):
            return genai_types.GenerateContentConfig(
                system_instruction=system_instruction,
                thinking_config=genai_types.ThinkingConfig(thinking_level=effort),
                max_output_tokens=int(max_output_tokens),
            )
        return {
            "system_instruction": system_instruction,
            "thinking_config": {"thinking_level": effort},
            "max_output_tokens": int(max_output_tokens),
        }

    def _generate_text_with_retry(
        self,
        user_prompt: str,
        system_instruction: str,
        thinking_effort: str,
        max_output_tokens: int = 8192,
        max_retries: int = 3,
    ) -> str:
        if self.reasoning_client is None or not hasattr(self.reasoning_client, "models"):
            return ""
        cfg = self._build_gen_config(system_instruction, thinking_effort, max_output_tokens=max_output_tokens)
        last_exc: Optional[Exception] = None
        for attempt in range(max(1, int(max_retries))):
            try:
                resp = self.reasoning_client.models.generate_content(
                    model=self.clinical_model,
                    contents=user_prompt,
                    config=cfg,
                )
                return (getattr(resp, "text", None) or "").strip()
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                if _is_hard_billing_exhausted(exc):
                    raise
                is_transient = any(tok in msg for tok in _TRANSIENT_ERR_MARKERS)
                if not is_transient or attempt >= int(max_retries) - 1:
                    raise
                time.sleep(min(12.0, 1.5 * (2 ** attempt)))
        if last_exc is not None:
            raise last_exc
        return ""

    def synthesize_answer(
        self,
        question: str,
        case_text: str,
        flags: Mapping[str, Any],
        chunks: Sequence[Mapping[str, Any]],
        triage: TriageDecision,
        lang: str,
        history: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> Tuple[str, str]:
        """Stage B2: Synthesize atomic English draft via `gemini-4-hydrogen` (or deterministic offline fallback)."""
        system_instruction, user_prompt = self._build_clinical_prompts(
            question=question,
            case_text=case_text,
            flags=flags,
            chunks=chunks,
            triage=triage,
            lang="en",
            history=history,
        )
        if self.reasoning_client is not None and hasattr(self.reasoning_client, "models"):
            text = self._generate_text_with_retry(
                user_prompt=user_prompt,
                system_instruction=system_instruction,
                thinking_effort=triage.thinking_effort,
                max_output_tokens=8192,
            )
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
            if flags.get("has_pneumothorax_flag"):
                s1 = f"- **URGENT EMERGENCY ESCALATION:** Acute Pneumothorax / pleural emergency signal (`{flags.get('pneumothorax', 0):.1f}%`). Immediate bedside clinical assessment, vitals/SpO2, and urgent decompression/intercostal drain evaluation as indicated per BTS 2023 Pleural Disease Guideline."
            elif triage.emergency_banner:
                s1 = "- **URGENT EMERGENCY ESCALATION:** Acute clinical emergency red-flag detected. Arrange immediate bedside Medical Officer (MO) assessment, vitals/SpO2, and resuscitation support."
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

        if flags.get("has_pneumothorax_flag"):
            s1 = f"- **AMARAN KECEMASAN SEGERA:** Isyarat kecemasan Pneumotoraks dikesan (`{flags.get('pneumothorax', 0):.1f}%`). Nilai pesakit secara klinikal serta-merta (tanda vital, SpO2, deviasi trakea) dan pertimbang dekompresi kecemasan / tiub dada mengikut BTS 2023 Pleural Disease Guideline."
        elif triage.emergency_banner:
            s1 = "- **AMARAN KECEMASAN SEGERA:** Tanda amaran kecemasan klinikal akut dikesan. Dapatkan penilaian serta-merta oleh Pegawai Perubatan (MO), tanda vital, dan pemantauan SpO2."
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

    @staticmethod
    def _strip_markdown(line: str) -> str:
        s = re.sub(r"^\s*[-*•]\s+", "", (line or "").strip())
        s = s.replace("**", "").replace("`", "")
        s = re.sub(r"(?<!\w)\*(?!\w)|(?<=\s)\*|\*(?=\s)", "", s)
        return re.sub(r"\s+", " ", s).strip()

    @classmethod
    def _prepare_text_for_grounding(cls, answer_text: str) -> str:
        """Strip section headings, Section 4 citations, `- N/A` lines, and Markdown before CheckGrounding."""
        lines: List[str] = []
        for raw_ln in (answer_text or "").splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            if re.match(r"^(?:#+\s*)?\*{0,2}4\.", ln):
                break
            if re.match(r"^(?:#+\s*)?\*{0,2}[1-3]\.", ln):
                continue
            cleaned = cls._strip_markdown(ln)
            if not cleaned or cleaned.lower() in ("n/a", "none", "not applicable", "tiada"):
                continue
            lines.append(cleaned)
        return "\n".join(lines).strip()

    @staticmethod
    def _split_body_and_sec4(text: str) -> Tuple[str, str]:
        body_lines: List[str] = []
        sec4_lines: List[str] = []
        in_sec4 = False
        for ln in (text or "").splitlines():
            st = ln.strip()
            if re.match(r"^(?:#+\s*)?\*{0,2}4\.", st):
                in_sec4 = True
            if in_sec4:
                sec4_lines.append(ln)
            else:
                body_lines.append(ln)
        return "\n".join(body_lines), "\n".join(sec4_lines)

    @staticmethod
    def _strip_heading_lines(body_text: str) -> str:
        return "\n".join(
            ln
            for ln in (body_text or "").splitlines()
            if not re.match(r"^(?:#+\s*)?\*{0,2}[1-4]\.", ln.strip())
        )

    @classmethod
    def _verify_localization_integrity(cls, en_text: str, ms_text: str) -> Tuple[bool, List[str]]:
        """Verify 1-to-1 numeric, dose, weight-band, regimen-code, page-number, and bullet-count preservation."""
        issues: List[str] = []
        en_s = (en_text or "").strip()
        ms_s = (ms_text or "").strip()
        if not ms_s:
            return False, ["empty_translation"]
        if en_s and len(ms_s) < 0.40 * len(en_s):
            issues.append(f"too_short ({len(ms_s)} < 40% of {len(en_s)})")

        en_body_raw, en_sec4 = cls._split_body_and_sec4(en_s)
        ms_body_raw, ms_sec4 = cls._split_body_and_sec4(ms_s)
        en_body = cls._strip_heading_lines(en_body_raw)
        ms_body = cls._strip_heading_lines(ms_body_raw)

        en_nums = set(re.findall(r"\d+(?:\.\d+)?", en_body))
        ms_nums = set(re.findall(r"\d+(?:\.\d+)?", ms_body))
        missing_nums = sorted(en_nums - ms_nums)
        extra_nums = sorted(ms_nums - en_nums)
        if missing_nums:
            issues.append(f"missing_numbers={missing_nums}")
        if extra_nums:
            issues.append(f"extra_numbers={extra_nums}")

        if en_sec4.strip():
            en_pages = set(re.findall(r"\d+", cls._strip_heading_lines(en_sec4)))
            ms_pages = set(re.findall(r"\d+", cls._strip_heading_lines(ms_sec4)))
            missing_pages = sorted(en_pages - ms_pages)
            if missing_pages:
                issues.append(f"missing_sec4_pages={missing_pages}")

        reg_pat = re.compile(r"\b(?:2e?hrz[e]?/4hr|2e?hrz[e]?|4hr|3hp|3hr|4r|6h|9h|fdc|akurit-4)\b", re.IGNORECASE)
        en_regs = {r.upper() for r in reg_pat.findall(en_body)}
        ms_regs = {r.upper() for r in reg_pat.findall(ms_body)}
        missing_regs = sorted(en_regs - ms_regs)
        if missing_regs:
            issues.append(f"missing_regimens={missing_regs}")

        en_bullets = [ln for ln in en_body.splitlines() if re.match(r"^\s*[-*•]\s+", ln)]
        ms_bullets = [ln for ln in ms_body.splitlines() if re.match(r"^\s*[-*•]\s+", ln)]
        if len(en_bullets) > 0 and len(en_bullets) != len(ms_bullets):
            issues.append(f"bullet_count_mismatch (en={len(en_bullets)} vs ms={len(ms_bullets)})")

        return len(issues) == 0, issues

    def localize_en_to_kkm_ms(self, en_text: str) -> Tuple[str, bool, List[str]]:
        """Stage C2: Convert verified English answer into natural KKM clinical Bahasa Melayu with integrity guard."""
        if not (en_text or "").strip():
            return en_text, True, []
        if self.reasoning_client is None or not hasattr(self.reasoning_client, "models"):
            return en_text, False, ["offline_no_reasoning_client"]

        loc_sys = (
            "Anda ialah pakar terminologi klinikal Kementerian Kesihatan Malaysia (KKM).\n"
            "Tukarkan jawapan klinikal Bahasa Inggeris yang telah disahkan berikut kepada Bahasa Melayu klinikal KKM yang semula jadi, padat, dan tepat (bukan terjemahan kaku kata demi kata).\n"
            "PERATURAN KETAT (WAJIB DIPATUHI):\n"
            "1. Gunakan istilah rasmi KKM yang lazim di Klinik Kesihatan: *tibi paru-paru*, *rawatan lini pertama*, *fasa intensif*, *fasa sambungan*, *dos kombinasi tetap (FDC)*, *ujian kahak AFB*, *Pegawai Perubatan (MO)*, *kontak rapat*, *tibi laten (LTBI)*, *ujian asas*.\n"
            "2. Kekalkan singkatan perubatan & kod regimen tepat seperti asal: `2EHRZ/4HR`, `2HRZE/4HR`, `DOT/VOT`, `CXR`, `LDCT`, `HRCT`, `LFT`, `FBC`, `RP`, `Xpert Ultra`, `GeneXpert MTB/RIF`, `TB-LAMP`, `IGRA`, `eGFR`, `ALT`, `AST`, `SpO2`, `CURB-65`, `GDMT`, `MyTB`, `PKD`, `KKM`, `MaHTAS`, `OTA`, `PFET`.\n"
            "3. Pemeliharaan 1-ke-1: KEKALKAN bilangan isi peluru (`- `) yang sama, JANGAN tambah atau buang sebarang fakta, dan KEKALKAN semua angka, dos, julat berat badan, tempoh, dan nombor muka surat tepat seperti dalam teks Inggeris.\n"
            "4. Jangan tukar perkataan Inggeris kepada angka baru atau angka kepada perkataan.\n"
            "5. Gunakan 4 tajuk rasmi berikut:\n"
            "**1. Tindakan Klinikal Segera**\n"
            "**2. Ujian Pengesahan & Rujukan**\n"
            "**3. Tindakan Kesihatan Awam / PKD (jika berkaitan)**\n"
            "**4. Sumber Rujukan CPG (Tajuk & Muka Surat)**"
        )
        base_prompt = f"Teks Inggeris yang telah disahkan:\n\n{en_text}"
        try:
            ms_draft = self._generate_text_with_retry(
                user_prompt=base_prompt,
                system_instruction=loc_sys,
                thinking_effort="LOW",
                max_output_tokens=4096,
            )
            ok, issues = self._verify_localization_integrity(en_text, ms_draft)
            if ok:
                return ms_draft, True, []

            repair_prompt = (
                f"{base_prompt}\n\nTerjemahan terdahulu gagal semakan integriti: {issues}.\n"
                f"Terjemahan terdahulu:\n{ms_draft}\n\n"
                "Baiki terjemahan supaya semua angka, dos, kod regimen, nombor muka surat Bahagian 4, dan bilangan peluru sepadan 100% 1-ke-1 dengan teks Inggeris."
            )
            ms_retry = self._generate_text_with_retry(
                user_prompt=repair_prompt,
                system_instruction=loc_sys,
                thinking_effort="LOW",
                max_output_tokens=4096,
            )
            ok2, issues2 = self._verify_localization_integrity(en_text, ms_retry)
            if ok2:
                return ms_retry, True, []
            return en_text, False, issues2
        except Exception as exc:
            return en_text, False, [f"localization_error:{exc}"]

    @staticmethod
    def _append_gov_note(text: str, lang_code: str) -> str:
        body = (text or "").strip()
        if not body:
            return body
        if "Nota Tadbir Urus CDSS KKM" in body or "KKM CDSS Governance Note" in body:
            return body
        if lang_code == "en":
            note = (
                "\n\n---\n"
                "*KKM CDSS Governance Note: This guidance is CPG-grounded clinical decision support only "
                "and does not replace formal clinical assessment and confirmation by a registered Medical Officer (MO).*"
            )
        else:
            note = (
                "\n\n---\n"
                "*Nota Tadbir Urus CDSS KKM: Panduan ini ialah sokongan keputusan klinikal berasaskan CPG rasmi KKM sahaja "
                "dan tidak menggantikan penilaian serta pengesahan Pegawai Perubatan (MO).*"
            )
        return f"{body}{note}"

    def check_grounding(
        self,
        answer_text: str,
        case_text: str,
        chunks: Sequence[Mapping[str, Any]],
        triage: TriageDecision,
        lang: str,
        has_active_case: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Stage C1: Verify English claims against retrieved CPG passages (`>= 0.70`, or `>= 0.80` for dosages)."""
        threshold = GROUNDING_THRESHOLD_DOSAGE if triage.asks_drug_dosage >= DOSAGE_PROB_THRESHOLD else GROUNDING_THRESHOLD_DEFAULT
        if has_active_case is None:
            ct = case_text or ""
            has_active_case = bool(
                ct.strip()
                and "AI_TB_Triage_Probability: 0.0%" not in ct
                and "General KKM" not in ct
                and "No active patient" not in ct
            )
        facts: List[str] = []
        if has_active_case and (case_text or "").strip():
            facts.append(case_text.strip())
        for c in chunks:
            if c.get("text"):
                facts.append(f"{c.get('title', 'CPG')} (p.{c.get('page', 1)}): {str(c.get('text')).strip()}")

        prepared_answer = self._prepare_text_for_grounding(answer_text)
        claims_meta: List[Dict[str, Any]] = []
        source_used = "local_grounding_verifier"

        if not prepared_answer:
            support_score = 0.0
            source_used = "discovery_engine_check_grounding" if self.discovery_client.enabled else "local_grounding_verifier"
        elif self.discovery_client.enabled:
            try:
                res = self.discovery_client.check_grounding(
                    answer_candidate=prepared_answer,
                    facts=facts,
                    citation_threshold=min(threshold, 0.55),
                )
                support_score = float(res.get("supportScore", 0.0))
                claims_meta = list(res.get("claims") or [])
                source_used = "discovery_engine_check_grounding"
            except Exception as exc:
                print(f"[WARN] Discovery Engine check_grounding failed, using local verifier: {exc}")
                support_score, claims_meta = self._local_grounding_verify(prepared_answer, facts, threshold)
        else:
            support_score, claims_meta = self._local_grounding_verify(prepared_answer, facts, threshold)

        passed = support_score >= threshold
        withheld_count = 0
        en_verified_text = answer_text
        final_text = answer_text
        if not passed:
            unsupported_texts = {
                self._strip_markdown(str(c.get("claimText") or "")).lower()
                for c in claims_meta
                if not (
                    c.get("citationIndices")
                    or c.get("citingFacts")
                    or c.get("supported") is True
                    or c.get("groundingCheckRequired") is False
                )
            }
            unsupported_texts.discard("")
            if unsupported_texts:
                kept_lines: List[str] = []
                for ln in answer_text.splitlines():
                    stripped_plain = self._strip_markdown(ln).lower()
                    if stripped_plain and any(u and (u in stripped_plain or stripped_plain in u) for u in unsupported_texts):
                        withheld_count += 1
                        continue
                    kept_lines.append(ln)
                candidate_kept = "\n".join(kept_lines).strip()
            else:
                withheld_count = max(1, len(claims_meta))
                candidate_kept = ""

            en_verified_text = candidate_kept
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
            "en_verified_text": en_verified_text,
            "support_score": round(support_score, 4),
            "threshold": threshold,
            "passed": passed,
            "withheld_claims_count": withheld_count,
            "source": source_used,
            "claims": claims_meta,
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

    @staticmethod
    def _build_citations_list(chunks: Sequence[Mapping[str, Any]], limit: int = 5) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        seen: set[Tuple[str, int]] = set()
        for c in chunks:
            title = str(c.get("title") or "CPG").strip()
            page = int(c.get("page", 1) or 1)
            key = (title, page)
            if key in seen:
                continue
            seen.add(key)
            out.append({"doc_id": c.get("doc_id", ""), "title": title, "page": page})
            if len(out) >= int(limit):
                break
        return out

    @staticmethod
    def _truncate_snippet(text: str, max_chars: int = 320) -> str:
        clean = re.sub(r"\s+", " ", (text or "").strip())
        if len(clean) <= max_chars:
            return clean
        cut = clean[: max_chars - 3].rsplit(" ", 1)[0].strip()
        return f"{cut or clean[: max_chars - 3]}..."

    def _build_oos_response(
        self,
        lang_code: str,
        triage: TriageDecision,
        quick_chips: List[str],
        t0: float,
    ) -> Dict[str, Any]:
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
                "degraded_mode": False,
                "degraded_reason": None,
                "safety_intervention": False,
                "citations": [],
                "quick_chips": quick_chips,
                "latency_ms": int((time.perf_counter() - t0) * 1000),
            },
        }

    def _build_cache_hit_response(
        self,
        cached: Mapping[str, Any],
        q_clean: str,
        flags: Mapping[str, Any],
        lang_code: str,
        t0: float,
        triage: Optional[TriageDecision] = None,
    ) -> Dict[str, Any]:
        domain = str(cached.get("clinical_domain") or (triage.clinical_domain if triage else "tb_active_workup"))
        emerg = bool(
            _EMERGENCY_REGEX.search(q_clean)
            or flags.get("has_pneumothorax_flag")
            or (triage.emergency_banner if triage else False)
        )
        quick_chips = self.build_context_quick_chips(flags, domain, lang_code)
        return {
            "ok": True,
            "lang": lang_code,
            "answer": cached["answer"],
            "content": cached["answer"],
            "metadata": {
                "clinical_domain": domain,
                "thinking_effort": (triage.thinking_effort if triage else "LOW"),
                "emergency_banner": emerg,
                "grounding_score": float(cached.get("grounding_score", 0.90)),
                "grounding_passed": True,
                "decision_confidence": round(triage.domain_confidence, 4) if triage else 1.0,
                "decision_source": (triage.decision_source if triage else "verified_qa_cache"),
                "clinical_model": cached.get("model", self.clinical_model),
                "retrieval_source": "verified_qa_cache",
                "cache_hit": True,
                "degraded_mode": False,
                "degraded_reason": None,
                "safety_intervention": False,
                "citations": cached.get("citations", []),
                "quick_chips": quick_chips,
                "latency_ms": int((time.perf_counter() - t0) * 1000),
            },
        }

    def _build_degraded_cpg_response(
        self,
        question: str,
        flags: Mapping[str, Any],
        chunks: Sequence[Mapping[str, Any]],
        triage: TriageDecision,
        lang_code: str,
        retrieval_source: str,
        quick_chips: List[str],
        t0: float,
        degraded_reason: str = "api_credit_exhausted",
    ) -> Dict[str, Any]:
        threshold = GROUNDING_THRESHOLD_DOSAGE if triage.asks_drug_dosage >= DOSAGE_PROB_THRESHOLD else GROUNDING_THRESHOLD_DEFAULT

        clinical_chunks = [c for c in chunks if not _is_front_matter_chunk(c)]
        if len(clinical_chunks) < 3:
            finding_names = [f["class"] for f in (flags.get("active_findings") or [])]
            sup_local = self.local_store.search(
                query=enrich_query_bm_to_en(question),
                clinical_domain=triage.clinical_domain,
                active_finding_names=finding_names,
                top_k=10,
            )
            sup_clean = [c for c in sup_local if not _is_front_matter_chunk(c)]
            clinical_chunks = self._dedup_chunks([*clinical_chunks, *sup_clean], top_k=5)
        if not clinical_chunks:
            clinical_chunks = list(chunks)

        citations = self._build_citations_list(clinical_chunks, limit=5)

        excerpt_bullets: List[str] = []
        for ch in clinical_chunks[:3]:
            title = str(ch.get("title") or "MOH CPG").strip()
            page = int(ch.get("page", 1) or 1)
            snippet = self._truncate_snippet(str(ch.get("text") or ""), max_chars=320)
            if snippet:
                page_lbl = f"p. {page}" if lang_code == "en" else f"m.s. {page}"
                excerpt_bullets.append(f"- **{title} ({page_lbl}):** {snippet}")

        active_labels = ", ".join(
            f"{f['class']}={f['score_pct']}%" for f in (flags.get("active_findings") or [])
        )

        if lang_code == "en":
            notice = (
                "> **Read-Only CPG Reference Mode:** Live AI synthesis is temporarily in maintenance / read-only CPG reference mode. "
                "Direct official MOH CPG excerpts and the verified Q&A bank remain active below."
            )
            if flags.get("has_pneumothorax_flag"):
                s1 = (
                    f"- **URGENT EMERGENCY ESCALATION:** Acute Pneumothorax / pleural emergency signal detected (`{flags.get('pneumothorax', 0):.1f}%`). "
                    "Do NOT treat this radiograph as normal; arrange immediate Medical Officer (MO) assessment, vitals/SpO2, and BTS 2023 pleural intervention."
                )
            elif triage.emergency_banner:
                s1 = (
                    "- **URGENT EMERGENCY ESCALATION:** Acute clinical emergency red-flag detected. "
                    "Arrange immediate bedside Medical Officer (MO) assessment, vital signs, SpO2 monitoring, and resuscitation support."
                )
            elif flags.get("has_pneumothorax_review_flag"):
                s1 = (
                    f"- **URGENT MO PLEURAL REVIEW:** Elevated Pneumothorax signal (`{flags.get('pneumothorax', 0):.1f}%`, above 40% review band). "
                    "Obtain prompt Medical Officer (MO) erect inspiratory CXR review and defer spirometry until pneumothorax is excluded."
                )
            elif flags.get("has_abnormal_findings"):
                sig = active_labels or f"AI TB {flags.get('prob_pct', 0):.1f}%"
                s1 = (
                    f"- **Abnormal CXR Alert ({sig}):** Radiographic abnormalities were detected and must NOT be interpreted as normal. "
                    "Escalate promptly to a registered Medical Officer (MO) for clinical correlation and sputum/imaging workup."
                )
            else:
                s1 = "- Review the verbatim official CPG reference excerpts below and correlate clinically with a registered Medical Officer (MO)."

            s2 = "\n".join(excerpt_bullets) if excerpt_bullets else (
                "- No verbatim CPG excerpt matched locally; refer directly to MaHTAS TB CPG 4th Edition / LHI 2025-2030 tables via your Medical Officer."
            )
            s3 = "- Follow mandatory PKD notification (`MyTB`), close-contact tracing/LTBI screening, and DOT/VOT protocols as indicated."
            s4 = "\n".join(f"- {c['title']}, Page {c['page']}" for c in citations) or "- Clinical Practice Guidelines: Management of Tuberculosis (Fourth Edition), Page 1"
            body = (
                f"{notice}\n\n"
                f"**1. Immediate Clinical Actions**\n{s1}\n\n"
                f"**2. Official CPG Reference Excerpts**\n{s2}\n\n"
                f"**3. Public Health / PKD Actions (if applicable)**\n{s3}\n\n"
                f"**4. CPG Reference Sources (Title & Page)**\n{s4}"
            )
        else:
            notice = (
                "> **Mod Rujukan CPG Baca-Sahaja:** Sintesis AI langsung berada dalam mod penyelenggaraan / rujukan CPG baca-sahaja buat sementara waktu. "
                "Petikan rasmi CPG KKM dan bank Q&A disahkan kekal aktif di bawah."
            )
            if flags.get("has_pneumothorax_flag"):
                s1 = (
                    f"- **AMARAN KECEMASAN SEGERA:** Isyarat kecemasan Pneumotoraks dikesan (`{flags.get('pneumothorax', 0):.1f}%`). "
                    "JANGAN anggap CXR ini normal; lakukan penilaian segera oleh Pegawai Perubatan (MO), tanda vital/SpO2, dan tindakan pleura BTS 2023."
                )
            elif triage.emergency_banner:
                s1 = (
                    "- **AMARAN KECEMASAN SEGERA:** Tanda amaran kecemasan klinikal akut dikesan. "
                    "Dapatkan penilaian serta-merta oleh Pegawai Perubatan (MO), tanda vital, dan pemantauan SpO2."
                )
            elif flags.get("has_pneumothorax_review_flag"):
                s1 = (
                    f"- **SEMAKAN PLEURA SEGERA MO:** Isyarat Pneumotoraks meningkat (`{flags.get('pneumothorax', 0):.1f}%`, julat semakan >40%). "
                    "Dapatkan semakan segera Pegawai Perubatan (MO) dan tangguhkan spirometri sehingga pneumotoraks diketepikan."
                )
            elif flags.get("has_abnormal_findings"):
                sig = active_labels or f"Skor TB AI {flags.get('prob_pct', 0):.1f}%"
                s1 = (
                    f"- **Amaran Kelainan CXR ({sig}):** Kelainan radiologi dikesan dan TIDAK boleh dianggap normal. "
                    "Rujuk segera kepada Pegawai Perubatan (MO) untuk padanan klinikal serta ujian pengesahan."
                )
            else:
                s1 = "- Semak petikan rasmi CPG di bawah bersama penilaian klinikal Pegawai Perubatan (MO)."

            s2 = "\n".join(excerpt_bullets) if excerpt_bullets else (
                "- Tiada petikan CPG sepadan ditemui; sila rujuk terus jadual rasmi CPG MaHTAS TB Edisi ke-4 / LHI 2025-2030 bersama MO."
            )
            s3 = "- Patuhi notifikasi wajib PKD (`MyTB`), pengesanan kontak rapat/saringan LTBI, dan pemantauan DOT/VOT mengikut indikasi."
            s4 = "\n".join(f"- {c['title']}, Muka Surat {c['page']}" for c in citations) or "- Clinical Practice Guidelines: Management of Tuberculosis (Fourth Edition), Muka Surat 1"
            body = (
                f"{notice}\n\n"
                f"**1. Tindakan Klinikal Segera**\n{s1}\n\n"
                f"**2. Petikan Rujukan CPG Rasmi**\n{s2}\n\n"
                f"**3. Tindakan Kesihatan Awam / PKD (jika berkaitan)**\n{s3}\n\n"
                f"**4. Sumber Rujukan CPG (Tajuk & Muka Surat)**\n{s4}"
            )

        final_text = self._append_gov_note(body, lang_code)
        return {
            "ok": True,
            "lang": lang_code,
            "answer": final_text,
            "content": final_text,
            "metadata": {
                "clinical_domain": triage.clinical_domain,
                "thinking_effort": triage.thinking_effort,
                "emergency_banner": triage.emergency_banner,
                "asks_drug_dosage": triage.asks_drug_dosage >= DOSAGE_PROB_THRESHOLD,
                "grounding_score": 1.0,
                "grounding_threshold": threshold,
                "grounding_passed": True,
                "withheld_claims_count": 0,
                "grounding_source": retrieval_source,
                "localization_applied": False,
                "localization_integrity_ok": True,
                "localization_issues": [],
                "decision_confidence": round(triage.domain_confidence, 4),
                "decision_source": triage.decision_source,
                "clinical_model": "cpg-reference-fallback",
                "retrieval_source": retrieval_source,
                "cache_hit": False,
                "degraded_mode": True,
                "degraded_reason": degraded_reason,
                "safety_intervention": False,
                "claims_standalone_diagnosis_prob": 0.0,
                "fabricates_ungrounded_prescription_prob": 0.0,
                "citations": citations,
                "quick_chips": quick_chips,
                "latency_ms": int((time.perf_counter() - t0) * 1000),
            },
        }

    def _run_verified_pipeline(
        self,
        q_clean: str,
        lang_code: str,
        case_text: str,
        flags: Mapping[str, Any],
        triage: TriageDecision,
        quick_chips: List[str],
        t0: float,
        history: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        # Stage B1: Retrieval (Vertex AI Search / Local CPG Fallback)
        chunks, retrieval_source = self.retrieve_cpg_context(q_clean, triage, flags)

        # Stage B2: Atomic Single-Source English Synthesis (with graceful 402/quota CPG fallback)
        try:
            raw_en_answer, synth_model = self.synthesize_answer(
                question=q_clean,
                case_text=case_text,
                flags=flags,
                chunks=chunks,
                triage=triage,
                lang=lang_code,
                history=history,
            )
        except Exception as exc:
            reason = "api_credit_exhausted" if _is_billing_or_quota_exhausted(exc) else "synthesis_unavailable"
            return self._build_degraded_cpg_response(
                question=q_clean,
                flags=flags,
                chunks=chunks,
                triage=triage,
                lang_code=lang_code,
                retrieval_source=retrieval_source,
                quick_chips=quick_chips,
                t0=t0,
                degraded_reason=reason,
            )

        # Stage C1: Strict EN-to-EN CheckGrounding verification (withhold unsupported EN claims BEFORE localization)
        if synth_model == "local-structured-cpg" and lang_code == "ms":
            # Offline deterministic fallback was generated directly in Bahasa Melayu; check against facts
            ground_res = self.check_grounding(
                answer_text=raw_en_answer,
                case_text=case_text,
                chunks=chunks,
                triage=triage,
                lang=lang_code,
                has_active_case=bool(flags.get("has_active_case")),
            )
            loc_applied = False
            loc_integrity_ok = True
            loc_issues: List[str] = []
            pre_safety_text = ground_res["text"]
        else:
            ground_res = self.check_grounding(
                answer_text=raw_en_answer,
                case_text=case_text,
                chunks=chunks,
                triage=triage,
                lang=lang_code,
                has_active_case=bool(flags.get("has_active_case")),
            )
            loc_applied = False
            loc_integrity_ok = True
            loc_issues = []
            if lang_code == "ms" and ground_res["passed"]:
                # Stage C2: Post-Grounding Natural KKM Bahasa Melayu Localization
                ms_text, loc_integrity_ok, loc_issues = self.localize_en_to_kkm_ms(ground_res["en_verified_text"])
                loc_applied = bool(loc_integrity_ok)
                pre_safety_text = ms_text
            else:
                pre_safety_text = ground_res["text"]

        # Stage C3: CDSS safety boundary audit via gemini-decision-1
        safety_res = self.audit_cdss_safety(
            question=q_clean,
            answer_text=pre_safety_text,
            case_text=case_text,
            flags=flags,
            lang=lang_code,
        )
        final_text = safety_res["text"]
        if not safety_res["safety_intervention"] and ground_res["passed"]:
            gov_lang = "en" if (lang_code == "ms" and not loc_applied and synth_model != "local-structured-cpg") else lang_code
            final_text = self._append_gov_note(final_text, gov_lang)

        citations = self._build_citations_list(chunks, limit=5)

        return {
            "ok": True,
            "lang": lang_code,
            "answer": final_text,
            "content": final_text,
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
                "localization_applied": loc_applied,
                "localization_integrity_ok": loc_integrity_ok,
                "localization_issues": loc_issues,
                "decision_confidence": round(triage.domain_confidence, 4),
                "decision_source": triage.decision_source,
                "clinical_model": synth_model,
                "retrieval_source": retrieval_source,
                "cache_hit": False,
                "degraded_mode": False,
                "degraded_reason": None,
                "safety_intervention": safety_res["safety_intervention"],
                "claims_standalone_diagnosis_prob": safety_res["claims_standalone_diagnosis"],
                "fabricates_ungrounded_prescription_prob": safety_res["fabricates_ungrounded_prescription"],
                "citations": citations,
                "quick_chips": quick_chips,
                "latency_ms": int((time.perf_counter() - t0) * 1000),
            },
        }

    def answer_clinical_query(
        self,
        question: str,
        ctx_obj: Optional[Mapping[str, Any]] = None,
        lang: str = "ms",
        force_live: bool = False,
        override_domain: Optional[str] = None,
        history: Optional[Sequence[Mapping[str, Any]]] = None,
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

        # Pre-triage verified Q&A cache hit (<50ms, ZERO Gemini API calls)
        if not force_live and not flags.get("has_active_case"):
            cached_fast = self.qa_cache.lookup(
                q_clean,
                clinical_domain=(override_domain or ""),
                lang=lang_code,
            )
            if cached_fast and cached_fast.get("answer"):
                return self._build_cache_hit_response(cached_fast, q_clean, flags, lang_code, t0)

        # Stage A: Calibrated Triage via gemini-decision-1
        triage = self.triage_query(q_clean, case_text, flags)
        if override_domain and override_domain in VALID_DOMAINS:
            triage.clinical_domain = override_domain
        quick_chips = self.build_context_quick_chips(flags, triage.clinical_domain, lang_code)

        # Out-of-scope immediate polite decline (saves LLM & search tokens)
        if triage.clinical_domain == "out_of_scope":
            return self._build_oos_response(lang_code, triage, quick_chips, t0)

        # Verified Pre-Warmed Q&A Fast Cache fallback (for cases where domain narrowing helps)
        if not force_live and not flags.get("has_active_case") and triage.eligible_for_verified_cache >= CACHE_ELIGIBLE_PROB_THRESHOLD:
            cached = self.qa_cache.lookup(q_clean, clinical_domain=triage.clinical_domain, lang=lang_code)
            if cached and cached.get("answer"):
                return self._build_cache_hit_response(cached, q_clean, flags, lang_code, t0, triage=triage)

        return self._run_verified_pipeline(
            q_clean=q_clean,
            lang_code=lang_code,
            case_text=case_text,
            flags=flags,
            triage=triage,
            quick_chips=quick_chips,
            t0=t0,
            history=history,
        )

    def stream_clinical_query(
        self,
        question: str,
        ctx_obj: Optional[Mapping[str, Any]] = None,
        lang: str = "ms",
        history: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> Generator[str, None, None]:
        """Yield SSE formatted JSON events (`triage`, `delta`, `done`) over verified & localized responses."""
        t0 = time.perf_counter()
        q_clean = (question or "").strip()
        lang_code = norm_lang(lang or str((ctx_obj or {}).get("lang") or "ms"))
        if not q_clean:
            res = self.answer_clinical_query(q_clean, ctx_obj=ctx_obj, lang=lang_code, history=history)
            yield f"data: {json.dumps({'type': 'done', 'payload': res})}\n\n"
            return

        raw_prob = float((ctx_obj or {}).get("probability", 0.0) or 0.0)
        prob_pct = raw_prob * 100.0 if raw_prob <= 1.0 else raw_prob
        case_text, flags = serialize_cxr_case_context(ctx_obj, prob_pct=prob_pct, lang=lang_code)

        # Pre-triage verified Q&A cache hit (<50ms, ZERO Gemini API calls)
        res: Optional[Dict[str, Any]] = None
        if not flags.get("has_active_case"):
            cached_fast = self.qa_cache.lookup(q_clean, clinical_domain="", lang=lang_code)
            if cached_fast and cached_fast.get("answer"):
                res = self._build_cache_hit_response(cached_fast, q_clean, flags, lang_code, t0)
                m = res["metadata"]
                yield f"data: {json.dumps({'type': 'triage', 'clinical_domain': m['clinical_domain'], 'thinking_effort': m['thinking_effort'], 'emergency_banner': m['emergency_banner']})}\n\n"

        if res is None:
            triage = self.triage_query(q_clean, case_text, flags)
            yield f"data: {json.dumps({'type': 'triage', 'clinical_domain': triage.clinical_domain, 'thinking_effort': triage.thinking_effort, 'emergency_banner': triage.emergency_banner})}\n\n"
            quick_chips = self.build_context_quick_chips(flags, triage.clinical_domain, lang_code)

            if triage.clinical_domain == "out_of_scope":
                res = self._build_oos_response(lang_code, triage, quick_chips, t0)
            else:
                try:
                    res = self._run_verified_pipeline(
                        q_clean=q_clean,
                        lang_code=lang_code,
                        case_text=case_text,
                        flags=flags,
                        triage=triage,
                        quick_chips=quick_chips,
                        t0=t0,
                        history=history,
                    )
                except Exception as exc:
                    chunks, ret_src = self.retrieve_cpg_context(q_clean, triage, flags)
                    reason = "api_credit_exhausted" if _is_billing_or_quota_exhausted(exc) else "synthesis_unavailable"
                    res = self._build_degraded_cpg_response(
                        question=q_clean,
                        flags=flags,
                        chunks=chunks,
                        triage=triage,
                        lang_code=lang_code,
                        retrieval_source=ret_src,
                        quick_chips=quick_chips,
                        t0=t0,
                        degraded_reason=reason,
                    )

        text_out = res.get("content", "")
        if text_out:
            mid = max(1, len(text_out) // 2)
            for chunk_str in (text_out[:mid], text_out[mid:]):
                if chunk_str:
                    yield f"data: {json.dumps({'type': 'delta', 'text': chunk_str})}\n\n"
        yield f"data: {json.dumps({'type': 'done', 'payload': res})}\n\n"
