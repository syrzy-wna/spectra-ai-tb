from flask import Flask, Response, jsonify, request, stream_with_context
from flask_cors import CORS
from dotenv import load_dotenv
from datetime import datetime
import json
import requests
import os
import pickle
import sys
import numpy as np
import time
import csv

# Memuatkan pembolehubah persekitaran daripada fail .env
load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
APP_MOVIL_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
if APP_MOVIL_DIR not in sys.path:
    sys.path.insert(0, APP_MOVIL_DIR)

from clinical_assistant_v2 import ClinicalAssistantV2  # noqa: E402

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "deepseek/deepseek-chat-v3.1")

# Memulakan aplikasi Flask dan membenarkan CORS
app = Flask(__name__)
CORS(app)

# Lazily loaded legacy SentenceTransformer + FAISS (no blocking HF weights on startup)
embedder = None
_ALL_CHUNKS = None
_FAISS_INDEX = None
_CLINICAL_ASSISTANT = None
CLINICAL_ASSISTANT_READY = True


def get_clinical_assistant() -> ClinicalAssistantV2:
    global _CLINICAL_ASSISTANT
    if _CLINICAL_ASSISTANT is None:
        _CLINICAL_ASSISTANT = ClinicalAssistantV2()
    return _CLINICAL_ASSISTANT


def _get_embedder():
    global embedder
    if embedder is None:
        from sentence_transformers import SentenceTransformer

        try:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            embedder = SentenceTransformer("distiluse-base-multilingual-cased", local_files_only=True)
        except Exception:
            os.environ["HF_HUB_OFFLINE"] = "0"
            embedder = SentenceTransformer("distiluse-base-multilingual-cased")
    return embedder


def _load_faiss_resources():
    global _ALL_CHUNKS, _FAISS_INDEX
    if _ALL_CHUNKS is None or _FAISS_INDEX is None:
        import faiss

        chunks_path = os.path.join(BASE_DIR, "resources", "faiss_chunks.pkl")
        index_path = os.path.join(BASE_DIR, "resources", "faiss_index.bin")
        with open(chunks_path, "rb") as f:
            _ALL_CHUNKS = pickle.load(f)
        _FAISS_INDEX = faiss.read_index(index_path)
    return _ALL_CHUNKS, _FAISS_INDEX


def get_most_relevant_chunks(question: str, k: int = 5):
    """
    Mengambil k serpihan teks yang paling berkaitan menggunakan FAISS dan keserupaan semantik.
    """
    all_chunks, faiss_index = _load_faiss_resources()
    question_embedding = _get_embedder().encode([question])
    _, indices = faiss_index.search(np.array(question_embedding), k)
    return [all_chunks[i] for i in indices[0] if 0 <= i < len(all_chunks)]


def _norm_lang(lang: str = "ms") -> str:
    return "en" if str(lang or "ms").strip().lower().startswith("en") else "ms"


def _summarize_structured_context(ctx_obj: dict, prob_pct: float, lang: str = "ms") -> tuple[str, dict]:
    """
    Menyediakan ringkasan konteks diagnostik penuh & flag keselamatan untuk menghalang halusinasi LLM/fallback.
    """
    lang_code = _norm_lang(lang)
    detail_scores = ctx_obj.get("detailScores") or ctx_obj.get("detail_scores") or {}
    eff = float(detail_scores.get("effusion", 0.0) or 0.0)
    con = float(detail_scores.get("consolidation", 0.0) or 0.0)
    cav = float(detail_scores.get("cavitation", 0.0) or 0.0)
    nod = float(detail_scores.get("nodules", 0.0) or 0.0)
    fib = float(detail_scores.get("fibrosis", 0.0) or 0.0)

    diagnosis = (ctx_obj.get("diagnosis") or "").strip()
    qa = ctx_obj.get("qualityAssessment") or ctx_obj.get("quality_assessment") or {}
    lhi_triage = ctx_obj.get("lhiTriage") or ctx_obj.get("lhi_triage") or {}
    zones = ctx_obj.get("detectedZones") or ctx_obj.get("detected_zones") or []
    lhi_setting = (ctx_obj.get("lhiSetting") or ctx_obj.get("lhi_setting") or "").strip()
    risk_factors = ctx_obj.get("riskFactors") or ctx_obj.get("risk_factors") or []
    symptoms = ctx_obj.get("symptoms") or []
    spiro_status = (ctx_obj.get("spirometryStatus") or ctx_obj.get("spirometry_status") or "").strip()
    spectra_v2 = ctx_obj.get("spectraV2") or ctx_obj.get("spectra_v2") or {}
    ctr_val = spectra_v2.get("ctr") if isinstance(spectra_v2, dict) else None
    ctr_valid = bool(spectra_v2.get("ctr_valid")) if isinstance(spectra_v2, dict) else False
    sup_pct = spectra_v2.get("supported_classes_pct") if isinstance(spectra_v2, dict) else {}
    sup_pct = sup_pct if isinstance(sup_pct, dict) else {}
    ptx_pct = float(sup_pct.get("CRIT_PNEUMOTHORAX", 0.0) or 0.0)
    mass_pct = float(sup_pct.get("CA_MASS", 0.0) or 0.0)
    model_ver_raw = str(
        ctx_obj.get("modelVersion")
        or ctx_obj.get("model_version")
        or (spectra_v2.get("model_version") if isinstance(spectra_v2, dict) else "")
        or ""
    ).strip().lower()
    is_v26 = "v2.6" in model_ver_raw or "v2_6" in model_ver_raw
    ptx_emerg_thr = 89.9 if is_v26 else 20.0
    safety_banners = ctx_obj.get("safetyBanners") or ctx_obj.get("safety_banners") or []
    has_bs1 = any(
        (isinstance(b, dict) and str(b.get("rule_id") or b.get("code") or "").upper() in ("BS-1", "BS-2"))
        for b in safety_banners
    )
    has_js5 = any(
        (isinstance(b, dict) and str(b.get("rule_id") or b.get("code") or "").upper() == "JS-5")
        for b in safety_banners
    )
    pneumo_emergency = ptx_pct >= ptx_emerg_thr or has_bs1
    pneumo_review = is_v26 and (40.0 <= ptx_pct < ptx_emerg_thr)

    default_zone = "No focal zone specified" if lang_code == "en" else "Tiada zon khusus dibekalkan"
    zone_str = ", ".join(
        f"{z.get('zone', '?')} ({float(z.get('confidence', 0)):.1f}%)"
        for z in zones if isinstance(z, dict)
    ) or default_zone

    eff_thr = 40.0 if is_v26 else 35.0
    nod_thr = 35.0 if is_v26 else 25.0
    flags = {
        "effusion": eff,
        "consolidation": con,
        "cavitation": cav,
        "nodules": nod,
        "fibrosis": fib,
        "pneumothorax": ptx_pct,
        "mass": mass_pct,
        "pneumo_emergency": pneumo_emergency,
        "pneumo_review": pneumo_review,
        "has_js5": has_js5,
        "defer_spirometry": pneumo_emergency or pneumo_review or has_js5,
        "effusion_dominant": eff >= eff_thr and cav < 25.0 and nod < nod_thr,
        "any_abnormal_subscore": max(eff, con, cav, nod) >= 35.0 or (is_v26 and mass_pct >= 40.0) or pneumo_review or has_js5,
        "has_artifact": bool(qa.get("has_artifact")),
        "artifact_status": qa.get("status", ""),
        "ldct_recommended": bool(lhi_triage.get("ldct_recommended") or nod >= nod_thr or mass_pct >= 40.0),
        "spiro_recommended": bool(lhi_triage.get("spirometry_recommended")) and not (pneumo_emergency or pneumo_review or has_js5),
        "diagnosis": diagnosis,
        "zone_str": zone_str,
        "ctr": float(ctr_val) if isinstance(ctr_val, (int, float)) else None,
        "ctr_valid": ctr_valid,
    }

    ctr_note = (
        f"{flags['ctr']:.2f} ({'Cardiomegaly' if flags['ctr'] > 0.50 else 'Normal <= 0.50'})"
        if (flags["ctr"] is not None and flags["ctr_valid"])
        else ("N/A / Manual MO Review Required" if lang_code == "en" else "Tiada / Perlu Semakan Manual MO")
    )

    if lang_code == "en":
        lines = [
            f"- Primary AI CXR Triage Probability: {prob_pct:.1f}%",
            f"- System Triage Category: {diagnosis or 'Not specified'}",
            f"- 5 Sub-Scores: Effusion={eff:.1f}%, Consolidation={con:.1f}%, Cavitation={cav:.1f}%, Nodules={nod:.1f}%, Fibrosis={fib:.1f}%",
            f"- Automated CTR (U-Net): {ctr_note}",
            f"- Highlighted Anatomical Zones: {zone_str}",
            f"- Radiograph QA Status: {qa.get('status') or 'Adequate'}" + (f" ({qa.get('artifact_type')})" if qa.get('has_artifact') else ""),
        ]
        if lhi_setting or risk_factors or symptoms or spiro_status:
            lines.append(
                f"- Patient LHI Profile: Care Setting={lhi_setting or 'Health Facility'} | Risk Exposures={', '.join(risk_factors) or 'None recorded'} | Symptoms={', '.join(symptoms) or 'None reported'} | Spirometry={spiro_status or 'Not performed'}"
            )
    else:
        lines = [
            f"- Skor Utama Saringan X-Ray AI: {prob_pct:.1f}%",
            f"- Klasifikasi Sistem AI: {diagnosis or 'Tidak dinyatakan'}",
            f"- 5 Sub-Skor Indikator Radiologi: Effusion={eff:.1f}%, Consolidation={con:.1f}%, Cavitation={cav:.1f}%, Nodules={nod:.1f}%, Fibrosis={fib:.1f}%",
            f"- Nisbah Saiz Jantung (CTR Automatik): {ctr_note}",
            f"- Zon Paru-paru Dikesan: {zone_str}",
            f"- Kualiti Imej CXR (QA): {qa.get('status') or 'Memuaskan'}" + (f" ({qa.get('artifact_type')})" if qa.get('has_artifact') else ""),
        ]
        if lhi_setting or risk_factors or symptoms or spiro_status:
            lines.append(
                f"- Profil LHI Pesakit: Lokasi Saringan={lhi_setting or 'Fasiliti Kesihatan'} | Faktor Risiko={', '.join(risk_factors) or 'Tiada'} | Gejala={', '.join(symptoms) or 'Tiada'} | Spirometri={spiro_status or 'Belum Dilakukan'}"
            )
    return "\n".join(lines), flags


def get_local_clinical_fallback(question: str, prob_pct: float = 0.0, ctx_obj: dict = None, lang: str = "") -> str:
    """
    Jawapan klinikal sandaran dwibahasa (BM Standard KKM & Medical English) berdasarkan CPG TB KKM
    serta Pelan Strategik Kebangsaan Lung Health Initiative (LHI) Malaysia 2025–2030.
    """
    ctx_safe = ctx_obj or {}
    lang_code = _norm_lang(lang or ctx_safe.get("lang") or "ms")
    q_lower = (question or "").lower()
    _, flags = _summarize_structured_context(ctx_safe, prob_pct, lang=lang_code)
    eff = flags["effusion"]
    nod = flags["nodules"]
    effective_risk = max(prob_pct, eff * 0.90 if flags["any_abnormal_subscore"] else 0.0)
    is_single_line = any(tok in q_lower for tok in (
        "satu **ayat pendek",
        "satu baris sahaja",
        "one concise clinical sentence",
        "one sentence only",
    ))

    # Respons Bahasa Inggeris Perubatan (EN)
    if lang_code == "en":
        if flags["pneumo_emergency"]:
            return (
                f"URGENT EMERGENCY ESCALATION: Acute Pneumothorax signal ({flags['pneumothorax']:.1f}%) detected. "
                "Obtain immediate Medical Officer (MO) clinical review, vitals/SpO2, and pleural decompression evaluation; DO NOT perform spirometry."
            )
        if flags["pneumo_review"] or flags["has_js5"]:
            return (
                "Urgent Medical Officer (MO) review required for acute non-TB pleural/parenchymal finding. "
                "Defer spirometry until pneumothorax/acute thoracic emergency is formally excluded."
            )
        if is_single_line:
            if flags["effusion_dominant"] and effective_risk > 30:
                return (
                    f"Basal opacity / Pleural Effusion ({eff:.1f}%) detected; refer urgently to a Medical Officer (MO) for clinical evaluation, "
                    "pleural ultrasound, differentiation of parapneumonic vs tuberculous pleurisy, and Sputum AFB / GeneXpert MTB/RIF testing."
                )
            if effective_risk > 70:
                return "Refer urgently to a Medical Officer (MO) for direct CXR review, clinical correlation, and Sputum AFB x3 plus GeneXpert MTB/RIF in line with MOH TB CPG."
            elif effective_risk > 30 or flags["any_abnormal_subscore"]:
                extra = " Consider Low-Dose CT (LDCT) escalation for persistent pulmonary nodules." if flags["ldct_recommended"] else ""
                return f"Correlate radiologic findings with clinical symptoms, obtain Medical Officer (MO) CXR confirmation, and consider Sputum AFB / GeneXpert MTB/RIF or interval follow-up CXR.{extra}"
            return "No radiographic features of active pulmonary TB detected within AI triage scope. Formal Medical Officer review of cardiac silhouette (CTR), pneumothorax, and bony thorax remains mandatory, especially if symptomatic."

        if any(w in q_lower for w in ["lhi", "2025", "2030", "wha", "pathway", "integration", "strategik", "laluan"]):
            return (
                "**National Strategic Plan for Lung Health Initiative (LHI) Malaysia 2025–2030 (`MOH/K/EPI/88.26(BP)-e` · WHA78.5):**\n"
                "- **4 Integrated Priority Conditions:** *Tuberculosis (TB)*, *Lung Cancer*, *COPD*, and *Asthma* (alongside *Pneumonia/LRTI* prevention).\n"
                "- **Tier 1 (Screening & Primary Prevention):** **AI-Assisted CXR** & **Spirometry** across Health Facilities, High-Risk Workplaces, and NHSI Outreach, tobacco/vape control (**Act 852**), and adult immunisation (*Influenza, Pneumococcal, RSV* — 95% target).\n"
                "- **Tier 2–3 (Molecular Triage & Registry):** Rapid molecular assays (**GeneXpert MTB/RIF, TB-LAMP, IGRA**) and standardised logging in the **National Lung Health Registry**.\n"
                "- **Escalation & Access:** **Low-Dose CT (LDCT)** referral for early *Lung Cancer downstaging (Stage 1–2)*, **Newer/Shorter DOT & VOT**, and **On-Time Access (OTA) Program & PFET**."
            )

        if any(w in q_lower for w in ["ota", "on-time", "pfet", "vot", "dot", "dots", "regimen", "treatment", "rawat", "ubat"]):
            return (
                "**TB Treatment Regimens, DOT/VOT & On-Time Access (OTA) Pathway (LHI 2025–2030 & MOH CPG):**\n"
                "- **Standard & Shorter PTB Regimens:** Drug-susceptible pulmonary TB is treated with **2HRZE / 4HR** (6 months) or eligible **Newer/Shorter Regimens**, supervised via **DOT** or **VOT (Video Observed Therapy)**.\n"
                "- **On-Time Access (OTA) & PFET:** Uses the **Patient Financial Eligibility Tool (PFET)** co-share framework to accelerate targeted therapy access (*Phase 1: Lung Cancer*; *Phase 2: COPD, Asthma & Tuberculosis*).\n"
                "- **National Targets (2025–2030):** **>90% TB treatment success rate** and **30% reduction in TB mortality**."
            )

        if any(w in q_lower for w in ["act 852", "akta 852", "smok", "vape", "spirometr", "copd", "asthma", "asma", "vaccin", "vaksin", "pneumonia", "rsv"]):
            return (
                "**Primary Prevention, Baseline Spirometry & Risk Mitigation (LHI Malaysia 2025–2030):**\n"
                "- **Tobacco & Vape Cessation:** Enforce **Act 852 (*Control of Smoking Products for Public Health Act*)** alongside clinic-based *mQuit* cessation services.\n"
                "- **COPD & Asthma (Tier 1 Functional):** Aim for **100% spirometric confirmation**, **zero SABA monotherapy** prescribing in Asthma, and structured **Pulmonary Rehabilitation**.\n"
                "- **Adult Respiratory Immunisation:** Target **95% coverage for Influenza, Pneumococcal, and RSV vaccines** among elderly and comorbid adults."
            )

        if any(w in q_lower for w in ["test", "workup", "sputum", "genexpert", "lamp", "ldct", "igra", "afb", "ujian", "kahak"]):
            return (
                "**3-Tier Diagnostic Tech Stack (LHI Malaysia 2025–2030 & MOH CPG):**\n"
                "- **Tier 3 (Primary Care Rapid Molecular):** **Sputum AFB smear ×3**, **GeneXpert MTB/RIF**, **TB-LAMP**, plus **IGRA** for *Latent TB Infection (LTBI)*.\n"
                "- **Tier 1 (Functional Baseline):** **Spirometry**, **FeNO**, and **CPET** for chronic airway assessment.\n"
                "- **Tier 2 (Referral Hospital Imaging):** **Low-Dose CT (LDCT) / CECT Thorax**, **Bronchoscopy & EBUS** supporting **20% Stage 1–2 Lung Cancer downstaging**."
            )

        if any(w in q_lower for w in ["symptom", "cough", "hemoptysis", "simptom", "gejala", "batuk"]):
            return (
                "**Cardinal Symptoms of Pulmonary TB & Chronic Airway Disease:**\n"
                "- **Prolonged cough** (>= 2 weeks), productive sputum, or **hemoptysis**.\n"
                "- **Fever, drenching night sweats**, and **unexplained weight loss**.\n"
                "- **Progressive dyspnoea or wheezing** — warrant **Spirometry** screening for *COPD / Asthma*.\n\n"
                "For symptomatic patients, collect **Sputum AFB ×3**, order **GeneXpert MTB/RIF / TB-LAMP**, and obtain Medical Officer review."
            )

        if any(w in q_lower for w in ["infect", "spread", "contact", "family", "ltbi", "jangkit", "kontak"]):
            return (
                "**Active Case Detection (ACD), Contact Tracing & LTBI Care:**\n"
                "- *Mycobacterium tuberculosis* spreads via **airborne respiratory droplets** during coughing or sneezing.\n"
                "- Under **LHI 2025–2030**, close contacts should receive symptom screening, **AI-Assisted CXR**, and **IGRA / Mantoux** testing to guide preventive **LTBI treatment**."
            )

        if flags["effusion_dominant"] and effective_risk > 30:
            return (
                f"Radiograph triage identifies dominant **Pleural Effusion / Basal Opacity ({eff:.1f}%)** across **{flags['zone_str']}** "
                "(distinct from classic upper-zone cavitary PTB). Escalate promptly to a **Medical Officer (MO)** for bedside pleural ultrasound / diagnostic thoracentesis, "
                "parapneumonic vs tuberculous pleurisy workup, and **Sputum AFB ×3 + GeneXpert MTB/RIF** as clinically indicated."
            )
        if effective_risk > 70:
            return (
                f"With a **High AI Triage Score of {effective_risk:.1f}%** ({diagnosis or 'Significant Finding'}) in **{flags['zone_str']}**, "
                "refer promptly to a **Medical Officer (MO)** under **MOH TB CPG** protocols for **Sputum AFB ×3, GeneXpert MTB/RIF**, and clinical management."
            )
        elif effective_risk > 30 or flags["any_abnormal_subscore"]:
            return (
                f"With an **Indeterminate / Moderate AI Score of {effective_risk:.1f}%** "
                f"(Effusion {eff:.1f}%, Consolidation {flags['consolidation']:.1f}%, Nodules {nod:.1f}%), "
                "correlate with clinical symptoms, obtain Medical Officer confirmation, and consider **Sputum AFB / GeneXpert MTB/RIF** "
                f"{'or **Low-Dose CT (LDCT)** for pulmonary nodules' if flags['ldct_recommended'] else 'or an interval repeat CXR'}."
            )
        return (
            f"Based on a **Low AI TB Probability of {prob_pct:.1f}%**, no active parenchymal infiltrate or significant basal pleural effusion is detected within AI scope. "
            "Formal clinician review of the cardiothoracic ratio (CTR), subtle pneumothorax, and bony structures remains essential if respiratory symptoms persist."
        )

    # Respons Bahasa Melayu Rasmi Standard KKM (MS)
    if flags["pneumo_emergency"]:
        return (
            f"AMARAN KECEMASAN SEGERA: Isyarat Pneumotoraks akut ({flags['pneumothorax']:.1f}%) dikesan. "
            "Rujuk Pegawai Perubatan (MO) serta-merta untuk penilaian klinikal, SpO2 dan pengurusan pleura; JANGAN lakukan spirometri."
        )
    if flags["pneumo_review"] or flags["has_js5"]:
        return (
            "Semakan segera Pegawai Perubatan (MO) diperlukan bagi kelainan pleura/parenkima bukan TB. "
            "Tangguhkan spirometri sehingga pneumotoraks/kecemasan toraks akut diketepikan."
        )
    if is_single_line:
        if flags["effusion_dominant"] and effective_risk > 30:
            return (
                f"Tanda cecair pleura / Efusi Pleura ({eff:.1f}%) dikesan; rujuk segera Pegawai Perubatan (MO) untuk pemeriksaan klinikal, "
                "ultrasound pleura, pembezaan Parapneumonic berbanding Tuberculous Pleurisy, serta ujian kahak AFB / GeneXpert MTB/RIF mengikut indikasi."
            )
        if effective_risk > 70:
            return "Rujuk segera Pegawai Perubatan (MO) untuk semakan langsung X-Ray dada, pemeriksaan klinikal, serta ujian kahak AFB x3 dan GeneXpert MTB/RIF mengikut garis panduan CPG TB KKM."
        elif effective_risk > 30 or flags["any_abnormal_subscore"]:
            extra = " Pertimbangkan rujukan imbasan Low-Dose CT (LDCT) bagi menilai nodul paru-paru." if flags["ldct_recommended"] else ""
            return f"Padankan keputusan X-Ray dengan gejala pesakit, dapatkan pengesahan Pegawai Perubatan (MO), dan pertimbangkan ujian kahak AFB / GeneXpert MTB/RIF atau ulang X-Ray jika perlu.{extra}"
        else:
            return "Tiada tanda Tibi Paru-paru (PTB) aktif dikesan dalam skop AI. Semakan Pegawai Perubatan (MO) tetap diperlukan bagi saiz jantung (CTR), pneumotoraks kecil dan tulang dada, terutama jika batuk ≥ 2 minggu."

    # Soalan mengenai LHI Malaysia 2025-2030 / WHA78.5 / Laluan Integrasi
    if any(w in q_lower for w in ["lhi", "2025", "2030", "wha", "strategik", "laluan", "integrasi", "integration"]):
        return (
            "**Pelan Strategik Kebangsaan Lung Health Initiative (LHI) Malaysia 2025–2030 (`MOH/K/EPI/88.26(BP)-e` · WHA78.5):**\n"
            "- **4 Penyakit Paru-paru Utama:** *Tuberkulosis (TB)*, *Kanser Paru-paru*, *COPD*, dan *Asma* (serta pencegahan radang paru-paru / pneumonia).\n"
            "- **Fasa 1 (Saringan & Pencegahan):** Saringan **X-Ray Dada AI** & **Spirometri (Tier 1)** di Klinik Kesihatan, tempat kerja berisiko dan saringan komuniti (NHSI), penguatkuasaan **Akta 852**, serta vaksinasi (*Influenza, Pneumococcal & RSV* — sasaran 95%).\n"
            "- **Fasa 2 (Ujian Pengesahan & Rekod Kes):** Ujian molekul pantas (**GeneXpert MTB/RIF, TB-LAMP, IGRA**) dan pendaftaran ke dalam **National Lung Health Registry**.\n"
            "- **Fasa 3 (Rawatan Susulan & Rujukan Pakar):** Rujukan **Low-Dose CT (LDCT)** untuk kesan awal kanser paru-paru (Tahap 1–2), rawatan **DOT / VOT**, serta bantuan **Program OTA & PFET**."
        )

    # Soalan mengenai On-Time Access (OTA) / PFET / DOT / VOT
    if any(w in q_lower for w in ["ota", "on-time", "pfet", "vot", "dot", "dots", "rawat", "ubat", "regimen", "treatment"]):
        return (
            "**Pengurusan Rawatan TB, DOT/VOT & Program Akses Rawatan Tepat Masa (OTA — CPG KKM & LHI 2025–2030):**\n"
            "- **Regimen Rawatan TB:** Kes PTB sensitif ubat dirawat dengan **2HRZE / 4HR** (6 bulan) atau **Regimen Jangka Pendek Terkini** di bawah pengawasan **DOT** atau **VOT (Video Observed Therapy)**.\n"
            "- **Program OTA & PFET:** Menggunakan **Patient Financial Eligibility Tool (PFET)** secara pembiayaan bersama untuk membantu pesakit layak mendapat rawatan segera (*Fasa 1: Kanser Paru-paru*; *Fasa 2: COPD, Asma & TB*).\n"
            "- **Sasaran Kebangsaan LHI 2025–2030:** Mencapai **>90% kadar kejayaan rawatan TB** dan **mengurangkan 30% kadar kematian akibat TB**."
        )

    # Soalan mengenai Akta 852, Spirometry, COPD, Asthma & Vaksinasi
    if any(w in q_lower for w in ["akta 852", "merokok", "vape", "spirometr", "copd", "asthma", "asma", "vaksin", "pneumonia", "rsv"]):
        return (
            "**Pencegahan Awal, Ujian Spirometri & Kawalan Faktor Risiko (LHI Malaysia 2025–2030):**\n"
            "- **Kawalan Rokok & Vape:** Penguatkuasaan **Akta 852** serta rujukan khidmat berhenti merokok (**mQuit**) di Klinik Kesihatan.\n"
            "- **Pengurusan COPD & Asma (Tier 1):** Sasaran **100% pengesahan melalui Spirometri**, **tiada lagi preskripsi penyedut SABA sahaja (tanpa ubat kawalan)** bagi Asma, dan rujukan Pemulihan Pernafasan.\n"
            "- **Vaksinasi Golongan Berisiko:** Sasaran **95% liputan vaksin Influenza, Pneumococcal, dan RSV** untuk warga emas serta pesakit penyakit kronik."
        )

    # Soalan mengenai Ujian Diagnostik 3-Tier (GeneXpert, TB-LAMP, IGRA, LDCT)
    if any(w in q_lower for w in ["ujian", "kahak", "sputum", "genexpert", "lamp", "ldct", "igra", "pengesahan", "workup", "afb"]):
        return (
            "**Rangkaian Ujian Diagnostik 3 Peringkat (CPG KKM & LHI 2025–2030):**\n"
            "- **Peringkat 3 (Ujian Pengesahan Pantas):** **Ujian Kahak AFB x3**, **GeneXpert MTB/RIF**, **TB-LAMP**, serta ujian darah **IGRA** bagi mengesan Tibi Laten (LTBI).\n"
            "- **Peringkat 1 (Fungsi Paru-paru):** **Spirometri**, **FeNO**, dan **CPET** bagi saringan COPD dan Asma.\n"
            "- **Peringkat 2 (Imbasan Hospital Pakar):** **Low-Dose CT (LDCT) / CECT Thorax**, **Bronchoscopy & EBUS** bagi mengesan awal kanser paru-paru (sasaran 20% kes dikesan pada Tahap 1 & 2)."
        )

    # Soalan mengenai Simptom Klinikal
    if any(w in q_lower for w in ["simptom", "gejala", "tanda", "batuk", "symptom"]):
        return (
            "**Gejala Utama Tibi Paru-paru (PTB) & Penyakit Paru-paru Kronik:**\n"
            "- **Batuk berpanjangan** (&ge; 2 minggu), sama ada berkahak atau **batuk berdarah (hemoptisis)**.\n"
            "- **Demam berlarutan, berpeluh pada waktu malam**, serta **susut berat badan tanpa sebab jelas**.\n"
            "- **Sesak nafas atau nafas berbunyi (wheezing)** — perlu diperiksa dengan ujian **Spirometri** untuk menilai *COPD atau Asma*.\n\n"
            "Sekiranya pesakit bergejala, hantar sampel **Kahak AFB x3**, buat **GeneXpert MTB/RIF / TB-LAMP**, dan rujuk Pegawai Perubatan (MO)."
        )

    # Soalan mengenai Transmisi & Contact Tracing
    if any(w in q_lower for w in ["jangkit", "sebar", "kontak", "keluarga", "contact", "ltbi"]):
        return (
            "**Pengesanan Kes Aktif (ACD), Saringan Kontak Rapat & Rawatan Tibi Laten (LTBI):**\n"
            "- Kuman tibi (*Mycobacterium tuberculosis*) merebak melalui **titisan udara** apabila pesakit Tibi aktif batuk atau bersin.\n"
            "- Mengikut garis panduan **KKM & LHI 2025–2030**, semua kontak rapat perlu menjalani saringan gejala, **X-Ray Dada (AI CXR)**, serta ujian **IGRA / Mantoux** untuk menilai keperluan rawatan pencegahan **LTBI**."
        )

    # Jawapan umum berdasarkan tahap risiko & patologi dominan semasa
    if flags["effusion_dominant"] and effective_risk > 30:
        return (
            f"Analisis X-Ray mengesan **tanda dominan Efusi Pleura / Cecair Pleura ({eff:.1f}%)** di zon **{flags['zone_str']}** "
            "(bukan sekadar TB bahagian atas paru-paru). Rujuk segera kepada **Pegawai Perubatan (MO)** untuk pemeriksaan klinikal, "
            "ultrasound pleura, pembezaan punca (*Parapneumonic* berbanding *TB Pleuritis*), serta ujian **Kahak AFB x3 & GeneXpert MTB/RIF** mengikut indikasi."
        )
    if effective_risk > 70:
        return (
            f"Berdasarkan **Skor Kebarangkalian AI: {effective_risk:.1f}% (Risiko Tinggi)** ({diagnosis or 'Kelainan Ketara'}) di **{flags['zone_str']}**, "
            "pesakit perlu **dirujuk segera kepada Pegawai Perubatan (MO)** mengikut garis panduan **CPG TB KKM** untuk penghantaran sampel "
            "**Kahak AFB x3 & GeneXpert MTB/RIF** serta penilaian memulakan rawatan."
        )
    elif effective_risk > 30 or flags["any_abnormal_subscore"]:
        return (
            f"Berdasarkan **Skor Risiko AI: {effective_risk:.1f}% (Risiko Sederhana / Kelainan Dikesan)** "
            f"(Effusion {eff:.1f}%, Consolidation {flags['consolidation']:.1f}%, Nodules {nod:.1f}%), "
            "sila padankan dengan gejala pesakit, rujuk untuk pengesahan Pegawai Perubatan (MO), dan pertimbangkan ujian **Kahak AFB / GeneXpert MTB/RIF** "
            f"{'atau imbasan **Low-Dose CT (LDCT)** bagi menilai nodul paru-paru' if flags['ldct_recommended'] else 'atau ulang X-Ray Dada jika perlu'}."
        )
    else:
        return (
            f"Berdasarkan **Skor Kebarangkalian TB: {prob_pct:.1f}% (Risiko Rendah dalam Skop AI)**, tiada tompokan paru-paru aktif mencurigakan TB atau efusi pleura ketara dikesan oleh AI. "
            "Walau bagaimanapun, semakan **Pegawai Perubatan (MO)** tetap diperlukan bagi mengesahkan saiz jantung (CTR), pneumotoraks kecil, serta struktur tulang dada terutama jika pesakit masih bergejala seperti batuk ≥ 2 minggu."
        )


def get_deepseek_via_openrouter(context: str, question: str, system_prompt: str, prob_pct: float = 0.0, ctx_obj: dict = None, lang: str = "ms") -> str:
    """
    Menjana respons menggunakan model DeepSeek melalui OpenRouter API (REST).
    Jika kunci API tiada atau permintaan gagal, gunakan enjin sandaran klinikal tempatan.
    """
    lang_code = _norm_lang(lang)
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip() or OPENROUTER_API_KEY
    if not api_key:
        return get_local_clinical_fallback(question, prob_pct, ctx_obj=ctx_obj, lang=lang_code)

    if lang_code == "en":
        prompt = f"""{system_prompt}

Clinical Reference Context:
{context}

Question:
{question}

Answer (in clear, concise Medical English):"""
    else:
        prompt = f"""{system_prompt}

Konteks Rujukan Perubatan:
{context}

Soalan:
{question}

Jawapan (dalam Bahasa Melayu rasmi standard KKM):"""

    try:
        resp = requests.post(
            OPENROUTER_API_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": OPENROUTER_MODEL,
                "max_tokens": 512,
                "temperature": 0.3,
                "messages": [
                    {"role": "user", "content": prompt}
                ],
            },
            timeout=25,
        )
        if resp.status_code == 200:
            data = resp.json()
            content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            if content and content.strip():
                return content.strip()
        print(f"[AMARAN] OpenRouter mengembalikan status {resp.status_code}: {resp.text[:200]}")
    except Exception as e:
        print(f"[AMARAN] Ralat sambungan OpenRouter: {e}")

    return get_local_clinical_fallback(question, prob_pct, ctx_obj=ctx_obj, lang=lang_code)


def count_tokens(text: str) -> int:
    """
    Menganggarkan bilangan token teks.
    """
    return max(1, int(len((text or "").split()) * 1.35))


def log_to_csv(question: str, result: dict):
    log_dir = os.path.join(BASE_DIR, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "benchmark_log.csv")
    file_exists = os.path.isfile(log_file)

    with open(log_file, mode="a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(["Tarikh", "Soalan", "Jawapan", "Token", "Masa Keseluruhan (s)", "Masa Model (s)", "Cache", "K"])
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            question,
            result["answer"],
            result["tokens"],
            result["time_total"],
            result["time_model"],
            "Ya" if result["cached"] else "Tidak",
            result["k"],
        ])


def evaluate_question(question: str, custom_prompt: str = None, k: int = 5):
    """
    Menilai soalan perubatan menggunakan carian semantik FAISS + model AI.
    Mengembalikan jawapan, jumlah masa, masa model, anggaran token, dan nilai k.
    """
    total_start = time.time()

    relevant_chunks = get_most_relevant_chunks(question, k=k)
    context = "\n\n".join(relevant_chunks)

    base_prompt = """
Jawab secara jelas, profesional, dan mesra dalam Bahasa Melayu rasmi berdasarkan konteks perubatan berikut mengenai tuberkulosis (tibi).

Anda mesti menjawab dalam satu perenggan maksimum 3-4 baris. Jangan gunakan perkataan "Jawapan:" di awal. Elakkan pengulangan dan pengenalan seperti "Sudah tentu". Jangan ulang soalan.
"""
    system_prompt = custom_prompt if custom_prompt else base_prompt

    full_prompt = f"""{system_prompt}

Konteks:
{context}

Soalan:
{question}

Jawapan:"""

    token_count = count_tokens(full_prompt)

    model_start = time.time()
    answer = get_deepseek_via_openrouter(context, question, system_prompt, prob_pct=0.0, ctx_obj={})
    model_end = time.time()
    total_end = time.time()

    result = {
        "answer": answer,
        "time_total": round(total_end - total_start, 2),
        "time_model": round(model_end - model_start, 2),
        "tokens": token_count,
        "cached": False,
        "k": k,
    }

    log_to_csv(question, result)
    return result


@app.route("/ping", methods=["GET"])
def ping():
    """
    Titik akhir untuk mengesahkan pelayan pembantu AI sedang aktif.
    """
    assistant = get_clinical_assistant()
    return jsonify({
        "message": "Pelayan Pembantu Klinikal AI SPECTRA Aktif [OK]",
        "clinical_ai_v2": True,
        "decisions_model": assistant.decisions_model,
        "clinical_model": assistant.clinical_model,
        "discovery_engine_enabled": bool(assistant.discovery_client.enabled),
        "verified_qa_count": assistant.qa_cache.count(),
    }), 200


@app.route("/verified-qa", methods=["GET"])
def verified_qa():
    """Zero-cost read-only endpoint returning verified CPG Q&A entries filterable by lang, domain, and keyword."""
    entries = list(get_clinical_assistant().qa_cache.entries or [])
    lang_f = (request.args.get("lang") or "").strip().lower()
    dom_f = (request.args.get("domain") or "").strip().lower()
    q_f = (request.args.get("q") or "").strip().lower()

    dom_counts = {}
    lang_counts = {}
    filtered = []
    for it in entries:
        dom = str(it.get("clinical_domain") or "tb_active_workup")
        lg = str(it.get("lang") or "ms").lower()
        dom_counts[dom] = dom_counts.get(dom, 0) + 1
        lang_counts[lg] = lang_counts.get(lg, 0) + 1

        if lang_f and lang_f != "all" and lg != lang_f:
            continue
        if dom_f and dom_f != "all" and dom.lower() != dom_f:
            continue
        if q_f:
            cites_txt = " ".join(str(c.get("title") or "") for c in (it.get("citations") or []))
            hay = f"{it.get('question', '')} {it.get('answer', '')} {cites_txt}".lower()
            if q_f not in hay:
                continue

        filtered.append({
            "id": it.get("id", ""),
            "clinical_domain": dom,
            "lang": lg,
            "question": it.get("question", ""),
            "answer": it.get("answer", ""),
            "grounding_score": float(it.get("grounding_score", 0.90) or 0.90),
            "rubric_score": float(it.get("rubric_score", 4.0) or 4.0),
            "model": it.get("model", "gemini-4-hydrogen"),
            "citations": list(it.get("citations") or []),
        })

    return jsonify({
        "ok": True,
        "total_count": len(entries),
        "count": len(filtered),
        "domains": dom_counts,
        "langs": lang_counts,
        "items": filtered,
    }), 200


@app.route("/recommendation", methods=["POST"])
@app.route("/chat", methods=["POST"])
def recommendation():
    """
    Titik akhir utama Pembantu Klinikal AI 3-enjin (`gemini-decision-1` + Vertex AI Search/CheckGrounding + `gemini-4-hydrogen`).
    Menyokong kedua-dua laluan /recommendation dan /chat serta kekunci 'question' atau 'query'.
    """
    lang = "ms"
    try:
        data = request.get_json(silent=True) or {}
        question = (data.get("question") or data.get("query") or "").strip()
        ctx_obj = data.get("context") or {}
        lang = _norm_lang(data.get("lang") or ctx_obj.get("lang") or "ms")

        raw_prob = float(ctx_obj.get("probability", 0.0) or 0.0)
        prob_pct = raw_prob * 100.0 if raw_prob <= 1.0 else raw_prob

        if not question:
            empty_msg = "Please enter your clinical question." if lang == "en" else "Sila masukkan soalan klinikal anda."
            return jsonify({"ok": False, "lang": lang, "content": empty_msg, "metadata": {}}), 200

        q_low = question.lower()
        if any(tok in q_low for tok in ("satu **ayat pendek", "satu baris sahaja", "one concise clinical sentence", "one sentence only")):
            single_line = get_local_clinical_fallback(question, prob_pct=prob_pct, ctx_obj=ctx_obj, lang=lang)
            return jsonify({
                "ok": True,
                "lang": lang,
                "answer": single_line,
                "content": single_line,
                "metadata": {"clinical_domain": "summary_card", "thinking_effort": "FAST", "cache_hit": False},
            })

        history = data.get("history") if isinstance(data.get("history"), list) else None
        res = get_clinical_assistant().answer_clinical_query(
            question=question,
            ctx_obj=ctx_obj,
            lang=lang,
            force_live=bool(data.get("force_live")),
            history=history,
        )
        return jsonify(res), 200
    except Exception as e:
        err_prefix = "Error retrieving clinical recommendation" if lang == "en" else "Ralat semasa mendapatkan cadangan klinikal"
        return jsonify({
            "ok": False,
            "lang": lang,
            "content": f"{err_prefix}: {str(e)}",
            "metadata": {},
        }), 200


@app.route("/stream", methods=["POST"])
@app.route("/recommendation/stream", methods=["POST"])
def stream_recommendation():
    """Titik akhir SSE streaming untuk Pembantu Klinikal AI 3-enjin."""
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or data.get("query") or "").strip()
    ctx_obj = data.get("context") or {}
    lang = _norm_lang(data.get("lang") or ctx_obj.get("lang") or "ms")
    if not question:
        empty_msg = "Please enter your clinical question." if lang == "en" else "Sila masukkan soalan klinikal anda."
        return jsonify({"ok": False, "lang": lang, "content": empty_msg}), 400

    assistant = get_clinical_assistant()
    history = data.get("history") if isinstance(data.get("history"), list) else None

    def _safe_stream():
        try:
            for chunk in assistant.stream_clinical_query(question=question, ctx_obj=ctx_obj, lang=lang, history=history):
                yield chunk
        except Exception:
            fallback_msg = (
                "Live AI clinical synthesis is temporarily in read-only CPG reference mode. "
                "Please verify clinical decisions directly with a registered Medical Officer (MO) and MOH CPG."
                if lang == "en"
                else "Sintesis AI klinikal langsung berada dalam mod rujukan CPG baca-sahaja buat sementara waktu. "
                "Sila sahkan keputusan klinikal terus bersama Pegawai Perubatan (MO) dan CPG rasmi KKM."
            )
            payload = {
                "ok": True,
                "lang": lang,
                "answer": fallback_msg,
                "content": fallback_msg,
                "metadata": {
                    "degraded_mode": True,
                    "degraded_reason": "stream_fallback",
                    "grounding_passed": True,
                    "grounding_score": 1.0,
                    "cache_hit": False,
                    "safety_intervention": False,
                },
            }
            yield f"data: {json.dumps({'type': 'delta', 'text': fallback_msg})}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'payload': payload})}\n\n"

    return Response(
        stream_with_context(_safe_stream()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "5001"))
    app.run(host=host, port=port)
