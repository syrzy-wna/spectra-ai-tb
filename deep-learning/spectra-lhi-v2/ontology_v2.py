"""SPECTRA-LHI v2 5-Domain Clinical Ontology, 4-State Targets & Anti-Hallucination Guardrail."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import re

SCHEMA_VERSION = "spectra-v2.0"

# 4-State Target Convention (Clinical Data Curation Standard)
LABEL_NEGATIVE = 0
LABEL_POSITIVE = 1
LABEL_UNCERTAIN = -1
LABEL_UNANNOTATED = -9
VALID_LABEL_STATES = {LABEL_NEGATIVE, LABEL_POSITIVE, LABEL_UNCERTAIN, LABEL_UNANNOTATED}

# 5-Domain Hierarchical Pathology + Technical QA Ontology (21 primitives)
LABELS_DOMAIN_1_TB_ACT: Tuple[str, ...] = (
    "TB_ACT_INFILTRATE",
    "TB_ACT_CONSOLIDATION",
    "TB_ACT_CAVITATION",
    "TB_ACT_MILIARY",
    "TB_ACT_HILAR_ADENOPATHY",
)
LABELS_DOMAIN_2_TB_INACT: Tuple[str, ...] = (
    "TB_INACT_FIBROSIS",
    "TB_INACT_CALCIFICATION",
)
LABELS_DOMAIN_3_CA_AIR: Tuple[str, ...] = (
    "CA_SPN_NODULE",
    "CA_MASS",
    "CA_MEDIASTINAL_WIDENING",
    "AIR_BRONCHIECTASIS",
    "AIR_HYPERINFLATION",
    "ILD_RETICULAR",
)
LABELS_DOMAIN_4_PLEURA_CARDIO: Tuple[str, ...] = (
    "CRIT_PNEUMOTHORAX",
    "PLEURA_EFFUSION_RIGHT",
    "PLEURA_EFFUSION_LEFT",
    "CARDIO_CARDIOMEGALY",
)
LABELS_DOMAIN_5_QA: Tuple[str, ...] = (
    "QA_PAC_ROTATED_INCOMPLETE",
    "QA_EXTRAPULM_ARTIFACTS",
    "QA_PORTABLE_AP_LOW_INSP",
    "QA_OVER_UNDER_EXPOSED",
)

PATHOLOGY_LABELS: Tuple[str, ...] = (
    LABELS_DOMAIN_1_TB_ACT
    + LABELS_DOMAIN_2_TB_INACT
    + LABELS_DOMAIN_3_CA_AIR
    + LABELS_DOMAIN_4_PLEURA_CARDIO
)
QA_LABELS: Tuple[str, ...] = LABELS_DOMAIN_5_QA
ALL_LABELS: Tuple[str, ...] = PATHOLOGY_LABELS + QA_LABELS

SEG_ANATOMICAL_MASKS: Tuple[str, ...] = (
    "right_lung",
    "left_lung",
    "heart",
    "mediastinum",
    "right_costophrenic",
    "left_costophrenic",
)

LHI_PREVALENCE_PRESETS: Dict[str, float] = {
    "Workplace_NHSI": 0.005,
    "Outreach_Community": 0.020,
    "KK_ACD": 0.040,
    "Referral_Hospital": 0.150,
}

_NORMAL_CLAIM_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\bwithin normal limits\b", re.IGNORECASE),
    re.compile(r"\bnormal cxr\b", re.IGNORECASE),
    re.compile(r"\bmedan paru[- ]paru (kelihatan )?bersih\b", re.IGNORECASE),
    re.compile(r"\bclear lung fields?\b", re.IGNORECASE),
    re.compile(r"\btiada kelainan\b", re.IGNORECASE),
    re.compile(r"\bno active disease\b", re.IGNORECASE),
)

_EFFUSION_CLAIM_NEGATION_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\btiada (tanda )?(efusi pleura|pleural effusion)\b", re.IGNORECASE),
    re.compile(r"\bno (evidence of )?pleural effusion\b", re.IGNORECASE),
)


def _noisy_or(probs: Sequence[float]) -> float:
    """Compute bounded Noisy-OR composite probability over calibrated primitives."""
    survival = 1.0
    for p in probs:
        clamped = max(0.0, min(1.0, float(p)))
        survival *= 1.0 - clamped
    return float(max(0.0, min(1.0, 1.0 - survival)))


def compute_hierarchical_rollup(
    scores: Mapping[str, float],
    ctr_ratio: Optional[float] = None,
) -> Dict[str, float]:
    """Roll up 17 pathology primitives + geometric CTR into LHI clinical domains."""
    s = {k: max(0.0, min(1.0, float(v))) for k, v in scores.items()}

    tb_active = _noisy_or([s.get(lbl, 0.0) for lbl in LABELS_DOMAIN_1_TB_ACT])
    # Unilateral effusion contributes modestly to active TB suspect unless bilat cardiogenic
    eff_r = s.get("PLEURA_EFFUSION_RIGHT", 0.0)
    eff_l = s.get("PLEURA_EFFUSION_LEFT", 0.0)
    eff_max = max(eff_r, eff_l)
    unilateral_eff = abs(eff_r - eff_l) > 0.25 and eff_max >= 0.35
    if unilateral_eff:
        tb_active = max(tb_active, 0.70 * eff_max)

    tb_inactive = _noisy_or([s.get(lbl, 0.0) for lbl in LABELS_DOMAIN_2_TB_INACT])

    lung_ca_suspect = _noisy_or(
        [
            s.get("CA_SPN_NODULE", 0.0),
            s.get("CA_MASS", 0.0),
            s.get("CA_MEDIASTINAL_WIDENING", 0.0),
        ]
    )
    chronic_airway = _noisy_or(
        [
            s.get("AIR_HYPERINFLATION", 0.0),
            s.get("AIR_BRONCHIECTASIS", 0.0),
            0.65 * s.get("TB_INACT_FIBROSIS", 0.0),
        ]
    )
    ild_score = s.get("ILD_RETICULAR", 0.0)

    pneumo = s.get("CRIT_PNEUMOTHORAX", 0.0)
    cardio = s.get("CARDIO_CARDIOMEGALY", 0.0)
    if ctr_ratio is not None and ctr_ratio > 0.50:
        cardio = max(cardio, min(0.99, 0.55 + (ctr_ratio - 0.50) * 2.5))

    pleural_effusion = max(eff_r, eff_l)
    critical_non_tb = max(pneumo, pleural_effusion if pleural_effusion >= 0.45 else 0.0, cardio if cardio >= 0.65 else 0.0)

    return {
        "TB_ACTIVE_PROB": round(tb_active, 4),
        "TB_INACTIVE_PROB": round(tb_inactive, 4),
        "LUNG_CA_SUSPECT_PROB": round(lung_ca_suspect, 4),
        "CHRONIC_AIRWAY_PROB": round(chronic_airway, 4),
        "ILD_PROB": round(ild_score, 4),
        "PLEURAL_EFFUSION_MAX_PROB": round(pleural_effusion, 4),
        "CARDIOMEGALY_PROB": round(cardio, 4),
        "CRITICAL_PNEUMOTHORAX_PROB": round(pneumo, 4),
        "CRITICAL_NON_TB_URGENT_PROB": round(critical_non_tb, 4),
    }


def route_lhi_pathway(
    rollup: Mapping[str, float],
    qa_scores: Optional[Mapping[str, float]] = None,
    ctr_ratio: Optional[float] = None,
    age_years: Optional[int] = None,
    smoking_history: bool = False,
    occupational_exposure: bool = False,
    persistent_cough_ge_2w: bool = False,
) -> Dict[str, Any]:
    """Route structured domain probabilities + clinical context into KKM LHI pathways."""
    qa = qa_scores or {}
    qa_reject = (
        qa.get("QA_PAC_ROTATED_INCOMPLETE", 0.0) >= 0.70
        or qa.get("QA_OVER_UNDER_EXPOSED", 0.0) >= 0.75
    )
    qa_artifact_caution = (
        qa.get("QA_EXTRAPULM_ARTIFACTS", 0.0) >= 0.50
        or qa.get("QA_PORTABLE_AP_LOW_INSP", 0.0) >= 0.55
    )

    active_pathways: List[str] = []
    actions_bm: List[str] = []

    if qa_reject:
        active_pathways.append("PATHWAY_5_QA_REPEAT")
        actions_bm.append(
            "Kualiti teknikal CXR tidak memuaskan (potongan apeks/kostofrenik atau pendedahan ekstrem). Ulang radiograf sebelum penutupan kes."
        )

    if (
        rollup.get("CRITICAL_PNEUMOTHORAX_PROB", 0.0) >= 0.35
        or rollup.get("PLEURAL_EFFUSION_MAX_PROB", 0.0) >= 0.40
        or (ctr_ratio is not None and ctr_ratio > 0.50)
        or rollup.get("CARDIOMEGALY_PROB", 0.0) >= 0.55
    ):
        active_pathways.append("PATHWAY_4_CRITICAL_NON_TB")
        actions_bm.append(
            "Keabnormalan bukan-TB kritikal/struktural (Pneumothorax, Efusi Pleura, atau Kardiomegali CTR > 0.50) — rujuk segera Pegawai Perubatan & ultrasound pleura/ekokardiografi."
        )

    if rollup.get("TB_ACTIVE_PROB", 0.0) >= 0.35 or persistent_cough_ge_2w:
        active_pathways.append("PATHWAY_1_TB_ACT")
        actions_bm.append(
            "Suspek Pulmonary TB aktif / bergejala — jalankan Sputum AFB x3, GeneXpert MTB/RIF & pendaftaran National Lung Health Registry (CPG TB KKM)."
        )

    ca_risk_factor = (age_years is not None and age_years >= 45) or smoking_history or occupational_exposure
    if rollup.get("LUNG_CA_SUSPECT_PROB", 0.0) >= 0.35 or (ca_risk_factor and rollup.get("TB_INACT_FIBROSIS", 0.0) >= 0.35):
        active_pathways.append("PATHWAY_2_CA_LDCT")
        actions_bm.append(
            "Nodul / jisim / risiko tinggi kanser paru-paru LHI — pertimbangkan rujukan Low-Dose CT (LDCT) untuk downstaging awal Stage 1–2."
        )

    if (
        rollup.get("CHRONIC_AIRWAY_PROB", 0.0) >= 0.35
        or smoking_history
        or occupational_exposure
    ):
        active_pathways.append("PATHWAY_3_AIRWAY_SPIRO")
        actions_bm.append(
            "Penyakit saluran udara kronik / risiko merokok-pekerjaan — laksanakan Spirometry / FENO Tier 1 dan intervensi berhenti merokok (Akta 852 / mQuit)."
        )

    if not active_pathways:
        actions_bm.append(
            "Tiada lesi parenkima atau pleura aktif dikesan dalam skop AI. Semakan Pegawai Perubatan tetap diperlukan sebelum pelepasan klinikal."
        )

    return {
        "qa_gate_status": "REPEAT_RECOMMENDED" if qa_reject else ("CAUTION_ARTIFACT" if qa_artifact_caution else "PASS"),
        "active_pathways": active_pathways,
        "recommended_actions_bm": actions_bm,
        "requires_mo_review": bool(active_pathways) or qa_artifact_caution,
    }


def build_grounding_payload(
    pathology_scores: Mapping[str, float],
    qa_scores: Optional[Mapping[str, float]] = None,
    ctr_ratio: Optional[float] = None,
    setting: str = "KK_ACD",
    clinical_context: Optional[Mapping[str, Any]] = None,
    bayes_ppv_active_tb: Optional[float] = None,
    patient_ref: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble strict `spectra-v2.0` structured JSON grounding payload for LLM / PDF."""
    ctx = dict(clinical_context or {})
    rollup = compute_hierarchical_rollup(pathology_scores, ctr_ratio=ctr_ratio)
    routing = route_lhi_pathway(
        rollup=rollup,
        qa_scores=qa_scores,
        ctr_ratio=ctr_ratio,
        age_years=ctx.get("age_years"),
        smoking_history=bool(ctx.get("smoking_history", False)),
        occupational_exposure=bool(ctx.get("occupational_exposure", False)),
        persistent_cough_ge_2w=bool(ctx.get("persistent_cough_ge_2w", False)),
    )

    elevated_findings = [
        {"label": k, "probability": round(float(v), 4)}
        for k, v in sorted(pathology_scores.items(), key=lambda kv: kv[1], reverse=True)
        if float(v) >= 0.30
    ]

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "patient_ref": patient_ref or "UNSPECIFIED",
        "lhi_setting": setting if setting in LHI_PREVALENCE_PRESETS else "KK_ACD",
        "pre_test_prevalence": LHI_PREVALENCE_PRESETS.get(setting, 0.04),
        "bayes_ppv_active_tb": round(float(bayes_ppv_active_tb), 4) if bayes_ppv_active_tb is not None else None,
        "geometric_ctr": round(float(ctr_ratio), 4) if ctr_ratio is not None else None,
        "pathology_scores": {k: round(float(v), 4) for k, v in pathology_scores.items()},
        "qa_scores": {k: round(float(v), 4) for k, v in (qa_scores or {}).items()},
        "domain_rollup": rollup,
        "elevated_findings": elevated_findings,
        "lhi_routing": routing,
    }


@dataclass
class GuardrailAuditResult:
    """Verification outcome from comparing generated text against structured JSON grounding."""

    status: str
    violations: List[str] = field(default_factory=list)


def validate_llm_report_against_grounding(
    report_text: str,
    grounding_json: Mapping[str, Any],
) -> GuardrailAuditResult:
    """Block hallucinatory 'normal' templates or critical finding omissions in LLM reports."""
    violations: List[str] = []

    if grounding_json.get("schema_version") != SCHEMA_VERSION:
        violations.append(f"Unsupported or missing schema_version (expected {SCHEMA_VERSION}).")

    rollup = grounding_json.get("domain_rollup", {})
    scores = grounding_json.get("pathology_scores", {})
    routing = grounding_json.get("lhi_routing", {})
    ctr = grounding_json.get("geometric_ctr")

    has_positive_pathology = any(float(v) >= 0.35 for v in scores.values())
    has_effusion = (
        max(float(scores.get("PLEURA_EFFUSION_RIGHT", 0.0)), float(scores.get("PLEURA_EFFUSION_LEFT", 0.0))) >= 0.35
    )
    has_pneumothorax = float(scores.get("CRIT_PNEUMOTHORAX", 0.0)) >= 0.30
    has_cardiomegaly = (ctr is not None and float(ctr) > 0.50) or float(scores.get("CARDIO_CARDIOMEGALY", 0.0)) >= 0.50
    qa_rejected = routing.get("qa_gate_status") == "REPEAT_RECOMMENDED"

    # Rule 1: Never allow normal/clear assertions when pathology, CTR elevation, or QA failure exists
    if has_positive_pathology or has_cardiomegaly or qa_rejected:
        for pat in _NORMAL_CLAIM_PATTERNS:
            if pat.search(report_text):
                violations.append(
                    f"Hallucination blocked: normal/clear claim '{pat.pattern}' emitted despite active pathology/CTR/QA alert."
                )

    # Rule 2: Never allow "no pleural effusion" when unilateral/bilateral effusion >= 0.35
    if has_effusion:
        for pat in _EFFUSION_CLAIM_NEGATION_PATTERNS:
            if pat.search(report_text):
                violations.append(
                    "Hallucination blocked: report denies pleural effusion while grounding scores show effusion >= 0.35."
                )
        if not re.search(r"efusi|effusion|pleura", report_text, re.IGNORECASE):
            violations.append("Omission blocked: pleural effusion >= 0.35 missing from narrative report.")

    # Rule 3: Urgent pneumothorax must appear explicitly
    if has_pneumothorax and not re.search(r"pneumothorax", report_text, re.IGNORECASE):
        violations.append("Omission blocked: CRIT_PNEUMOTHORAX alert >= 0.30 missing from narrative report.")

    # Rule 4: Cardiomegaly / high CTR must appear explicitly
    if has_cardiomegaly and not re.search(r"kardiomegali|cardiomegaly|ctr", report_text, re.IGNORECASE):
        violations.append("Omission blocked: elevated CTR (>0.50) or cardiomegaly missing from narrative report.")

    status = "APPROVED" if not violations else "BLOCKED_HALLUCINATION"
    return GuardrailAuditResult(status=status, violations=violations)

