import base64
from collections import OrderedDict
import datetime
import html as _html
from html.parser import HTMLParser
import io
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
import warnings
from typing import Any, Dict, List, Optional, Tuple

try:
    from zoneinfo import ZoneInfo
    _MY_TZ = ZoneInfo("Asia/Kuala_Lumpur")
except Exception:
    _MY_TZ = datetime.timezone(datetime.timedelta(hours=8))

try:
    from PIL import Image
except ImportError:
    Image = None

logger = logging.getLogger("spectra.safety")

# URL rasmi logo (digunakan sebagai sandaran jika fail aset tempatan tidak ditemui)
LOGO_URL_KKM     = "https://i.imgur.com/RilrhDJ.png"
LOGO_URL_PKDKN   = "https://i.imgur.com/288XoKY.png"
LOGO_URL_SPECTRA = "https://i.imgur.com/GCCfVRq.png"

MOTTO_PKDKN = "Satu Hati, Satu Tekad: Memacu Kecemerlangan Kesihatan Kuala Nerus"

def load_thresholds_config_v2_2(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load config/thresholds_v2.2.yaml if present; return empty dict if missing or invalid."""
    candidates = [
        config_path,
        os.environ.get("SPECTRA_THRESHOLDS_V2_2_PATH"),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "config", "thresholds_v2.2.yaml")),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "config", "thresholds_v2.2.yaml")),
    ]
    for cand in candidates:
        if not cand or not os.path.isfile(cand):
            continue
        try:
            import yaml  # type: ignore

            with open(cand, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


_TH_CFG_V2_2 = load_thresholds_config_v2_2()
_LOCKED_PNEUMO_BANNER = (
    (_TH_CFG_V2_2.get("safety_banners") or {}).get("banner_threshold_pneumo_pct")
    if _TH_CFG_V2_2.get("status") == "LOCKED_VALIDATION_V2_2"
    else None
)
BANNER_THRESHOLD_PNEUMO = (
    float(_LOCKED_PNEUMO_BANNER) if _LOCKED_PNEUMO_BANNER is not None else 20.0
)  # INTERIM v2.1.1 — automatically overridden once config/thresholds_v2.2.yaml is LOCKED_VALIDATION_V2_2


def load_thresholds_config_v2_6(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load config/thresholds_v2.6.yaml if present; return empty dict if missing or invalid."""
    candidates = [
        config_path,
        os.environ.get("SPECTRA_THRESHOLDS_V2_6_PATH"),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "config", "thresholds_v2.6.yaml")),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "config", "thresholds_v2.6.yaml")),
    ]
    for cand in candidates:
        if not cand or not os.path.isfile(cand):
            continue
        try:
            import yaml  # type: ignore

            with open(cand, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


_TH_CFG_V2_6 = load_thresholds_config_v2_6()
_LOCKED_PNEUMO_BANNER_V2_6 = float(
    ((_TH_CFG_V2_6.get("safety_banners") or {}).get("banner_threshold_pneumo_pct")) or 89.9
)
_LOCKED_TB_THRESHOLD_V2_6 = float(
    (((_TH_CFG_V2_6.get("classes") or {}).get("TB_ACT_INFILTRATE") or {}).get("threshold_pct")) or 3.6
)

def get_v2_2_uncalibrated_classes(
    config_path: Optional[str] = None,
    cal_csv_path: Optional[str] = None,
) -> List[str]:
    """Return ordered list of pathology classes lacking valid v2.2 calibration (ECE < 0.05 & valid val split)."""
    import csv as _csv

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    cfg = _TH_CFG_V2_2 if config_path is None else load_thresholds_config_v2_2(config_path)
    cfg_locked = isinstance(cfg, dict) and cfg.get("status") == "LOCKED_VALIDATION_V2_2"
    cfg_classes = (cfg.get("classes") or {}) if cfg_locked else {}

    csv_candidates = [
        cal_csv_path,
        os.path.join(repo_root, "deep-learning", "spectra-lhi-v2_2", "artifacts_v2_2", "calibration_report_v2.2.csv"),
        os.path.join(os.path.dirname(__file__), "deep-learning", "spectra-lhi-v2_2", "artifacts_v2_2", "calibration_report_v2.2.csv"),
    ]
    cal_rows: Dict[str, Dict[str, Any]] = {}
    for cand in csv_candidates:
        if cand and os.path.isfile(cand):
            with open(cand, "r", encoding="utf-8", newline="") as cf:
                for row in _csv.DictReader(cf):
                    cname = str(row.get("class") or "").strip()
                    if cname:
                        cal_rows[cname] = dict(row)
            break

    suppressed: List[str] = []
    all_names = list(cfg_classes.keys()) if cfg_classes else list(cal_rows.keys())
    for lbl in all_names:
        is_ok = True
        if cfg_classes:
            c_info = cfg_classes.get(lbl)
            if not isinstance(c_info, dict) or c_info.get("sensitivity") is None or c_info.get("rule") == "default_unannotated":
                is_ok = False
        if cal_rows:
            r_info = cal_rows.get(lbl)
            if not isinstance(r_info, dict) or str(r_info.get("meets_ece_lt_0_05") or "").strip().lower() != "true":
                is_ok = False
        if not is_ok and lbl not in suppressed:
            suppressed.append(lbl)
    return suppressed


def _is_v2_2_context(spectra_v2: Optional[Dict[str, Any]], model_version: str = "") -> bool:
    sv2 = spectra_v2 if isinstance(spectra_v2, dict) else {}
    tokens = [
        str(model_version or ""),
        str(sv2.get("model_version") or ""),
        str(sv2.get("schema_version") or ""),
        str(sv2.get("engine_id") or ""),
    ]
    return any(("v2.2" in t.lower() or "v2_2" in t.lower() or "v2.6" in t.lower() or "v2_6" in t.lower() or "raddino" in t.lower()) for t in tokens if t)


def _is_v2_6_context(spectra_v2: Optional[Dict[str, Any]], model_version: str = "") -> bool:
    sv2 = spectra_v2 if isinstance(spectra_v2, dict) else {}
    tokens = [
        str(model_version or ""),
        str(sv2.get("model_version") or ""),
        str(sv2.get("schema_version") or ""),
        str(sv2.get("engine_id") or ""),
        str(sv2.get("ctr_reason") or ""),
    ]
    return any(("v2.6" in t.lower() or "v2_6" in t.lower() or "raddino" in t.lower()) for t in tokens if t)


def get_v2_6_uncalibrated_classes(config_path: Optional[str] = None) -> List[str]:
    """Return ordered list of pathology classes withheld / uncalibrated in config/thresholds_v2.6.yaml."""
    cfg = _TH_CFG_V2_6 if config_path is None else load_thresholds_config_v2_6(config_path)
    cfg_classes = (cfg.get("classes") or {}) if isinstance(cfg, dict) else {}
    suppressed: List[str] = []
    for lbl, c_info in cfg_classes.items():
        if not isinstance(c_info, dict) or c_info.get("sensitivity") is None or c_info.get("rule") == "default_unannotated":
            suppressed.append(str(lbl))
    if not suppressed:
        return [
            "TB_ACT_CAVITATION",
            "TB_ACT_MILIARY",
            "TB_ACT_HILAR_ADENOPATHY",
            "TB_INACT_CALCIFICATION",
            "CA_MEDIASTINAL_WIDENING",
            "AIR_BRONCHIECTASIS",
        ]
    return suppressed


def _first_num(*vals: Any, default: float = 0.0) -> float:
    """Return float(v) for the first non-None numeric argument (preserving valid 0.0 values)."""
    for v in vals:
        if v is None:
            continue
        try:
            return float(v)
        except (TypeError, ValueError):
            continue
    return float(default)


def _resolve_suppressed_classes(
    spectra_v2: Optional[Dict[str, Any]],
    model_version: str = "",
) -> set[str]:
    sv2 = spectra_v2 if isinstance(spectra_v2, dict) else {}
    if "suppressed_uncalibrated_classes" in sv2 and sv2.get("suppressed_uncalibrated_classes") is not None:
        return {str(c) for c in (sv2.get("suppressed_uncalibrated_classes") or []) if str(c).strip()}
    if "untrained_classes_excluded" in sv2 and sv2.get("untrained_classes_excluded") is not None:
        return {str(c) for c in (sv2.get("untrained_classes_excluded") or []) if str(c).strip()}
    if _is_v2_6_context(sv2, model_version=model_version):
        return set(get_v2_6_uncalibrated_classes())
    if _is_v2_2_context(sv2, model_version=model_version):
        return set(get_v2_2_uncalibrated_classes())
    return set()


EXPERIMENTAL_WARNING_MS = "EKSPERIMEN — sensitiviti belum terbukti; nilai rendah TIDAK menyingkirkan penyakit ini"
EXPERIMENTAL_WARNING_EN = "EXPERIMENTAL — sensitivity unproven; low values do NOT exclude this condition"
EXPERIMENTAL_CLASSES = ("CRIT_PNEUMOTHORAX", "CA_SPN_NODULE")
WITHHELD_CLASSES = ("TB_ACT_MILIARY", "TB_INACT_CALCIFICATION", "AIR_BRONCHIECTASIS")

CDSS_DISCLAIMER_MS = (
    "SPECTRA ialah alat sokongan saringan (CDSS), bukan alat diagnostik. "
    "Keputusan klinikal muktamad ialah tanggungjawab Pegawai Perubatan yang menyemak."
)
CDSS_DISCLAIMER_EN = (
    "SPECTRA is a clinical decision support screening tool (CDSS), not a diagnostic device. "
    "Final clinical decisions remain the responsibility of the reviewing Medical Officer."
)

ANATOMICAL_COMPARTMENT_MEDIASTINAL_HILAR = "MEDIASTINAL_HILAR"
ANATOMICAL_COMPARTMENT_PLEURAL = "PLEURAL"
ANATOMICAL_COMPARTMENT_PARENCHYMAL = "PARENCHYMAL"

_LOGO_CACHE: Dict[str, str] = {}
_REF_LOCK = threading.Lock()
_PDF_RENDER_LOCK = threading.Lock()
_PYMUPDF_LOCK = _PDF_RENDER_LOCK
_ISSUED_REF_IDS: set[str] = set()
_REF_COUNTER = 0


def _ensure_weasyprint_dlls() -> None:
    """Register GTK3/Pango/Cairo DLL directories on Windows when running outside Linux/Docker."""
    if sys.platform != "win32":
        return
    candidates: List[str] = []
    env_dirs = os.environ.get("WEASYPRINT_DLL_DIRECTORIES", "").strip()
    if env_dirs:
        candidates.extend([d.strip() for d in env_dirs.split(os.pathsep) if d.strip()])
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        candidates.append(os.path.join(local_app, "weasyprint-v70", "onedir", "weasyprint", "_internal"))
    candidates.append(r"C:\Program Files\GTK3-Runtime Win64\bin")

    seen: set[str] = set()
    valid_dirs: List[str] = []
    for d in candidates:
        if d and d not in seen and os.path.isdir(d):
            seen.add(d)
            valid_dirs.append(d)
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(d)
                except Exception:
                    pass
    if valid_dirs and not env_dirs:
        os.environ["WEASYPRINT_DLL_DIRECTORIES"] = os.pathsep.join(valid_dirs)


class EffusionConsistencyError(ValueError):
    """Dikehendaki oleh KL-1 / ZK-3 apabila skor efusi 5-Tanda bercanggah > 2.0 mata daripada max(kanan, kiri)."""


def validate_effusion_consistency(
    five_sign_effusion: float,
    right_effusion: Optional[float],
    left_effusion: Optional[float],
) -> float:
    """Sahkan Single Source of Truth (KL-1): |5-Sign Effusion - max(Right, Left)| <= 2.0 mata peratus."""
    if right_effusion is None and left_effusion is None:
        return round(float(five_sign_effusion), 1)
    max_side = max(float(right_effusion or 0.0), float(left_effusion or 0.0))
    diff = abs(float(five_sign_effusion) - max_side)
    if diff > 2.0:
        msg = (
            f"[KL-1 / ZK-3] Kontradiksi Efusi dikesan: 5-Sign Effusion={float(five_sign_effusion):.1f}% "
            f"berbanding max(Kanan={float(right_effusion or 0.0):.1f}%, Kiri={float(left_effusion or 0.0):.1f}%)="
            f"{max_side:.1f}% (beza {diff:.1f} > 2.0 mata). Penjanaan laporan disekat."
        )
        logger.error(msg)
        raise EffusionConsistencyError(msg)
    return round(max_side, 1)


def check_batch_score_saturation(scores: List[float], threshold_frac: float = 0.10) -> Dict[str, Any]:
    """Pengesan ketepuan skor (saturation monitor): beri amaran eksplisit jika 99.0 atau 88.0 melebihi 10% batch."""
    total = len(scores)
    if total == 0:
        return {"saturated": False, "saturated_count": 0, "total": 0, "saturated_fraction": 0.0, "warning": ""}
    sat_count = sum(1 for s in scores if round(float(s), 1) in (88.0, 99.0))
    frac = float(sat_count) / float(total)
    saturated = frac > threshold_frac
    warn_msg = ""
    if saturated:
        warn_msg = (
            f"[SATURATION WARNING] Repeated ceiling scores (99.0 or 88.0) occurred in "
            f"{sat_count}/{total} ({frac * 100.0:.1f}% > {threshold_frac * 100.0:.0f}%) of test batch."
        )
        logger.warning(warn_msg)
        warnings.warn(warn_msg, UserWarning, stacklevel=2)
    return {
        "saturated": saturated,
        "saturated_count": sat_count,
        "total": total,
        "saturated_fraction": round(frac, 4),
        "warning": warn_msg,
    }


class ReportStoreAdapter:
    """Antara muka penyesuai stor laporan untuk carian sejarah mengikut No. Rujukan (v2.1.1 CI)."""

    def save(self, ref_id: str, record: Dict[str, Any]) -> None:
        raise NotImplementedError

    def get(self, ref_id: str) -> Optional[Dict[str, Any]]:
        raise NotImplementedError


class InMemoryFileReportStore(ReportStoreAdapter):
    """Stor memori terhad (LRU + TTL) untuk laporan rasmi mengikut No. Rujukan."""

    def __init__(self, max_records: Optional[int] = None, ttl_seconds: Optional[int] = None) -> None:
        self._lock = threading.Lock()
        self._records: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._max_records = max(10, int(max_records or os.getenv("SPECTRA_REPORT_STORE_MAX", "100") or 100))
        self._ttl_seconds = max(60, int(ttl_seconds or os.getenv("SPECTRA_REPORT_STORE_TTL_SECONDS", "7200") or 7200))

    def _evict_expired_locked(self, now_ts: float) -> None:
        expired_keys = [
            k for k, v in self._records.items()
            if (now_ts - float(v.get("_saved_at", now_ts))) > float(self._ttl_seconds)
        ]
        for k in expired_keys:
            self._records.pop(k, None)

    def save(self, ref_id: str, record: Dict[str, Any]) -> None:
        key = str(ref_id or "").strip().upper()
        if not key:
            return
        now_ts = time.time()
        with self._lock:
            self._evict_expired_locked(now_ts)
            rec = dict(record)
            rec["_saved_at"] = now_ts
            if key in self._records:
                self._records.pop(key, None)
            self._records[key] = rec
            while len(self._records) > self._max_records:
                self._records.popitem(last=False)

    def get(self, ref_id: str) -> Optional[Dict[str, Any]]:
        key = str(ref_id or "").strip().upper()
        if not key:
            return None
        now_ts = time.time()
        with self._lock:
            self._evict_expired_locked(now_ts)
            rec = self._records.get(key)
            if rec is None:
                return None
            self._records.move_to_end(key)
            return dict(rec)


REPORT_STORE: ReportStoreAdapter = InMemoryFileReportStore()


def get_report_by_ref(ref_id: str) -> Optional[Dict[str, Any]]:
    """Dapatkan rekod laporan yang telah dijana mengikut No. Rujukan (KL-4)."""
    return REPORT_STORE.get(ref_id)


def _generate_unique_ref_id() -> Tuple[str, str]:
    """Jana ID dokumen dan No. Rujukan unik deterministik-bebas-perlanggaran (KL-4)."""
    global _REF_COUNTER
    with _REF_LOCK:
        for _ in range(16):
            raw_int = str(uuid.uuid4().int)
            doc_id = raw_int[:13]
            cand = f"REF-{raw_int[:8]}"
            if cand not in _ISSUED_REF_IDS:
                _ISSUED_REF_IDS.add(cand)
                return doc_id, cand
        _REF_COUNTER += 1
        raw_int = str(uuid.uuid4().int)
        cand = f"REF-{raw_int[:6]}{_REF_COUNTER:02d}"
        _ISSUED_REF_IDS.add(cand)
        return raw_int[:13], cand


def _infer_mass_compartment(
    spectra_v2: Optional[Dict[str, Any]],
    detected_zones: Optional[list] = None,
) -> str:
    """Tentukan kompartmen anatomi bagi CA_MASS (KL-3): Mediastinum/Hilar berbanding Parenkim Paru-paru."""
    sv2 = spectra_v2 if isinstance(spectra_v2, dict) else {}
    explicit = str(sv2.get("mass_anatomical_compartment") or "").strip().upper()
    if explicit in (ANATOMICAL_COMPARTMENT_MEDIASTINAL_HILAR, ANATOMICAL_COMPARTMENT_PARENCHYMAL):
        return explicit
    sup = sv2.get("supported_classes_pct") if isinstance(sv2.get("supported_classes_pct"), dict) else {}
    hilar_pct = float(sup.get("TB_ACT_HILAR_ADENOPATHY", 0.0) or 0.0)
    med_pct = float(sup.get("CA_MEDIASTINAL_WIDENING", 0.0) or 0.0)
    if hilar_pct >= 20.0 or med_pct >= 25.0:
        return ANATOMICAL_COMPARTMENT_MEDIASTINAL_HILAR
    for z in (detected_zones or []):
        if isinstance(z, dict):
            z_comp = str(z.get("compartment") or "").upper()
            z_name = str(z.get("zone") or "").lower()
            if z_comp == ANATOMICAL_COMPARTMENT_MEDIASTINAL_HILAR or any(
                k in z_name for k in ("mediastin", "hilar", "hilum", "paratracheal")
            ):
                return ANATOMICAL_COMPARTMENT_MEDIASTINAL_HILAR
    return ANATOMICAL_COMPARTMENT_PARENCHYMAL


def evaluate_clinical_safety_rules(
    tb_prediction_percentage: float = 0.0,
    detail_scores: Optional[Dict[str, float]] = None,
    spectra_v2: Optional[Dict[str, Any]] = None,
    ctr_value: Optional[float] = None,
    validation_result: str = "Valid CXR",
    detected_zones: Optional[list] = None,
    patient_age: str = "—",
    risk_factors: Optional[list] = None,
    symptoms: Optional[list] = None,
    quality_warning: str = "",
    quality_warning_en: str = "",
) -> Dict[str, Any]:
    """
    Enjin Peraturan Keselamatan Klinikal Deterministik SPECTRA-LHI v2.1.1 (Task 2 & Task 3).
    Mengembalikan senarai `triggered_rules` (`rule_id`), `safety_banners` seragam UI/PDF,
    status sekatan kontradiksi efusi (`KL-1`/`BS-2a`), dan kompartmen anatomi (`KL-3`).
    """
    score = max(0.0, min(100.0, round(float(tb_prediction_percentage or 0.0), 1)))
    ds = detail_scores or {}
    eff_score = float(ds.get("effusion", 0.0) or 0.0)
    con_score = float(ds.get("consolidation", 0.0) or 0.0)
    cav_score = float(ds.get("cavitation", 0.0) or 0.0)
    fib_score = float(ds.get("fibrosis", 0.0) or 0.0)
    nod_score = float(ds.get("nodules", 0.0) or 0.0)

    sv2 = spectra_v2 if isinstance(spectra_v2, dict) else {}
    suppressed = _resolve_suppressed_classes(sv2)
    is_v2_2_payload = _is_v2_2_context(sv2) or ("suppressed_uncalibrated_classes" in sv2)
    _is_v2_6_eval = _is_v2_6_context(sv2)
    active_pneumo_thr = float(
        sv2.get("banner_threshold_pneumo_pct")
        if sv2.get("banner_threshold_pneumo_pct") is not None
        else (_LOCKED_PNEUMO_BANNER_V2_6 if _is_v2_6_eval else (BANNER_THRESHOLD_PNEUMO if is_v2_2_payload else 20.0))
    )
    sup_raw = sv2.get("supported_classes_pct") if isinstance(sv2.get("supported_classes_pct"), dict) else {}
    sup = {k: v for k, v in sup_raw.items() if k not in suppressed}

    if "TB_ACT_CONSOLIDATION" in suppressed:
        con_score = 0.0
    if "TB_ACT_CAVITATION" in suppressed:
        cav_score = 0.0
    if "TB_INACT_FIBROSIS" in suppressed:
        fib_score = 0.0
    if "CA_SPN_NODULE" in suppressed:
        nod_score = 0.0

    pneumo_pct = 0.0 if "CRIT_PNEUMOTHORAX" in suppressed else float(sup.get("CRIT_PNEUMOTHORAX", 0.0) or 0.0)
    mass_pct = 0.0 if "CA_MASS" in suppressed else float(sup.get("CA_MASS", 0.0) or 0.0)
    hyper_pct = 0.0 if "AIR_HYPERINFLATION" in suppressed else float(sup.get("AIR_HYPERINFLATION", 0.0) or 0.0)
    cardio_pct = 0.0 if "CARDIO_CARDIOMEGALY" in suppressed else float(sup.get("CARDIO_CARDIOMEGALY", sv2.get("cardiomegaly_pct", 0.0)) or 0.0)
    med_pct = 0.0 if "CA_MEDIASTINAL_WIDENING" in suppressed else float(sup.get("CA_MEDIASTINAL_WIDENING", 0.0) or 0.0)
    hilar_pct = 0.0 if "TB_ACT_HILAR_ADENOPATHY" in suppressed else float(sup.get("TB_ACT_HILAR_ADENOPATHY", 0.0) or 0.0)
    ild_pct = 0.0 if "ILD_RETICULAR" in suppressed else float(sup.get("ILD_RETICULAR", 0.0) or 0.0)
    if _is_v2_6_eval and ("TB_INACT_FIBROSIS" not in suppressed):
        fib_score = round(max(fib_score, float(sup.get("TB_INACT_FIBROSIS", 0.0) or 0.0), ild_pct), 1)
    infiltrate_pct = 0.0 if "TB_ACT_INFILTRATE" in suppressed else float(sup.get("TB_ACT_INFILTRATE", 0.0) or 0.0)
    miliary_pct = 0.0 if "TB_ACT_MILIARY" in suppressed else float(sup.get("TB_ACT_MILIARY", sv2.get("miliary_pct", ds.get("miliary", 0.0))) or 0.0)

    eff_r_raw = sv2.get("right_effusion_pct", sup.get("PLEURA_EFFUSION_RIGHT", ds.get("right_effusion")))
    eff_l_raw = sv2.get("left_effusion_pct", sup.get("PLEURA_EFFUSION_LEFT", ds.get("left_effusion")))
    eff_r = float(eff_r_raw) if eff_r_raw is not None else None
    eff_l = float(eff_l_raw) if eff_l_raw is not None else None
    max_side_eff = max(float(eff_r or 0.0), float(eff_l or 0.0)) if (eff_r is not None or eff_l is not None) else eff_score

    _neural_prob_pct = (
        float(sv2.get("neural_tb_prob")) * 100.0
        if sv2.get("neural_tb_prob") is not None
        else None
    )
    _inf_fallback = infiltrate_pct if ("TB_ACT_INFILTRATE" in sup) else None
    tb_cal_pct = _first_num(sv2.get("neural_tb_pct"), _neural_prob_pct, _inf_fallback, score)

    seg_cov = sv2.get("seg_coverage") if isinstance(sv2.get("seg_coverage"), dict) else {}
    r_cov = float(seg_cov.get("right_lung", 0.0) or 0.0)
    l_cov = float(seg_cov.get("left_lung", 0.0) or 0.0)
    sym_cov = float(sv2.get("sym_ratio_clean")) if sv2.get("sym_ratio_clean") is not None else (
        (min(r_cov, l_cov) / max(r_cov, l_cov, 1e-4)) if (r_cov > 0.0 and l_cov > 0.0) else 1.0
    )
    asym_pct = float(sv2.get("hemithorax_asymmetry_pct", 0.0) or 0.0)
    asym_flag = bool(
        sv2.get("hemithorax_asymmetry_detected")
        or asym_pct >= 35.0
        or (r_cov > 0.0 and l_cov > 0.0 and sym_cov < 0.65)
    )
    tension_indicator = bool(
        asym_flag
        or med_pct >= 35.0
        or bool(sv2.get("structural_tension_indicator"))
        or bool(sv2.get("unilateral_whiteout_detected"))
    )

    age_years = _parse_age_years(str(patient_age))
    is_infant = bool(age_years is not None and age_years < 1.0)
    is_pediatric = bool(age_years is not None and age_years < 18.0)
    ctr_limit = 0.60 if is_infant else (0.55 if is_pediatric else 0.50)
    raw_ctr = ctr_value if ctr_value is not None else sv2.get("ctr")
    try:
        ctr_num: Optional[float] = float(raw_ctr) if raw_ctr is not None else None
    except (TypeError, ValueError):
        ctr_num = None
    if ctr_num is not None and ctr_num <= 0.0:
        ctr_num = None
    ctr_valid_flag = bool(sv2.get("ctr_valid", ctr_num is not None and 0.25 <= ctr_num <= 0.80))

    has_qa_suboptimal = bool(
        (quality_warning and str(quality_warning).strip())
        or (quality_warning_en and str(quality_warning_en).strip())
        or "suboptim" in str(validation_result or "").lower()
        or "kurang jelas" in str(validation_result or "").lower()
    )

    max_cam_val = 0.0
    for z in (detected_zones or []):
        if isinstance(z, dict):
            z_lbl = str(z.get("zone", "")).lower()
            if "bersih" not in z_lbl and "clear" not in z_lbl:
                try:
                    max_cam_val = max(max_cam_val, float(z.get("confidence", 0.0) or 0.0))
                except (TypeError, ValueError):
                    pass

    all_8_scores = [
        infiltrate_pct,
        con_score,
        fib_score,
        nod_score,
        mass_pct,
        cardio_pct,
        pneumo_pct,
        hyper_pct,
    ]
    all_class_scores = all_8_scores + [cav_score, eff_score, med_pct, hilar_pct, ild_pct, miliary_pct]
    max_all_classes = max(all_class_scores) if all_class_scores else 0.0
    max_non_tb_scores = max(
        fib_score,
        nod_score,
        mass_pct,
        pneumo_pct,
        cardio_pct,
        hyper_pct,
        med_pct,
        hilar_pct,
        ild_pct,
        eff_score,
    )

    banners: List[Dict[str, str]] = []
    triggered_rules: List[str] = []

    def _add_banner(rule_id: str, severity: str, title_ms: str, title_en: str, text_ms: str, text_en: str) -> None:
        clean_rid = str(rule_id or "").strip() or "JS-1"
        if clean_rid.upper() == "FS-1":
            clean_rid = "JS-1"
        if clean_rid not in triggered_rules:
            triggered_rules.append(clean_rid)
        banners.append(
            {
                "rule_id": clean_rid,
                "severity": severity,
                "title_ms": title_ms,
                "title_en": title_en,
                "text_ms": text_ms,
                "text_en": text_en,
            }
        )

    # Task 1 (KL-1) + Task 2 (BS-2a): Kontradiksi skor efusi 5-Tanda vs kanan/kiri
    report_blocked = False
    block_reason = ""
    if (eff_r is not None or eff_l is not None) and abs(eff_score - max_side_eff) > 2.0:
        report_blocked = True
        triggered_rules.append("KL-1")
        block_reason = (
            f"[KL-1 / ZK-3] Kontradiksi Efusi: 5-Sign Effusion={eff_score:.1f}% vs "
            f"max(Kanan={float(eff_r or 0.0):.1f}%, Kiri={float(eff_l or 0.0):.1f}%)={max_side_eff:.1f}%."
        )
        logger.error(block_reason)
        if eff_score >= 50.0 and all(s < 5.0 for s in all_8_scores):
            _add_banner(
                "BS-2a",
                "SAFETY_REVIEW",
                "AMARAN SEMAKAN KESELAMATAN (Kontradiksi Output)",
                "CLINICAL SAFETY ALERT (Output Contradiction Detected)",
                "Kontradiksi output dikesan: Efusi >= 50% dilaporkan walaupun semua 8 skor kelas < 5%. Penjanaan laporan biasa disekat dan semakan MO wajib.",
                "Output contradiction detected: Effusion >= 50% paired with all 8 class scores < 5%. Standard report blocked; mandatory MO review required.",
            )

    # BS-1: Pneumotoraks >= active_pneumo_thr (89.9% terkunci v2.6 / 6.4% v2.2 / 20% interim v2.1.1)
    if pneumo_pct >= active_pneumo_thr:
        is_v2_6_payload = _is_v2_6_eval
        _thr_lbl = f"{active_pneumo_thr:.1f}%" if (is_v2_2_payload or is_v2_6_payload) else f"{active_pneumo_thr:.0f}%"
        _thr_note_ms = "ambang terkunci v2.6" if is_v2_6_payload else ("ambang terkunci v2.2" if is_v2_2_payload else "ambang interim")
        _thr_note_en = "locked v2.6 threshold" if is_v2_6_payload else ("locked v2.2 threshold" if is_v2_2_payload else "interim threshold")
        _add_banner(
            "BS-1",
            "EMERGENCY",
            "AMARAN KECEMASAN (Disyaki Pneumotoraks)",
            "EMERGENCY ALERT (Suspected Pneumothorax)",
            f"Isyarat Pneumotoraks dikesan pada {pneumo_pct:.1f}% (>= {_thr_lbl} {_thr_note_ms}). Semak garisan pleura dan pesakit dengan segera oleh Pegawai Perubatan (MO).",
            f"Pneumothorax signal detected at {pneumo_pct:.1f}% (>= {_thr_lbl} {_thr_note_en}). Immediate Medical Officer bedside and pleural line review required.",
        )

    # BS-2: Corak pneumotoraks ketegangan disalahlabel sebagai efusi
    if eff_score >= 50.0 and pneumo_pct >= 5.0 and tension_indicator:
        _add_banner(
            "BS-2",
            "EMERGENCY",
            "AMARAN KECEMASAN (Corak Ketegangan / Efusi + Pneumotoraks)",
            "EMERGENCY ALERT (Suspected Tension Pattern / Effusion + Pneumothorax)",
            "Sahkan pneumothorax dahulu sebelum rawatan efusi. Petunjuk ketegangan struktur hemitoraks dikesan bersama efusi tinggi.",
            "Assess for pneumothorax first before treating effusion. Structural tension indicators coexist with elevated effusion score.",
        )

    # BS-2b (WAJIB untuk pola RM-16): Asimetri/kolaps hemitoraks ketara dengan skor efusi & pneumotoraks rendah
    if asym_flag and max_side_eff < 20.0 and pneumo_pct < 20.0:
        _add_banner(
            "BS-2b",
            "EMERGENCY",
            "AMARAN KECEMASAN (Asimetri Struktur Hemitoraks Ketara)",
            "EMERGENCY ALERT (Marked Hemithorax Structural Asymmetry)",
            "Keabnormalan / asimetri struktur hemitoraks ketara dikesan walaupun skor kelas rendah — sahkan pneumotoraks, efusi atau kolaps paru-paru dengan segera oleh Pegawai Perubatan.",
            "Marked hemithorax structural asymmetry/abnormality detected despite low class scores — urgent Medical Officer review required to assess for pneumothorax, effusion, or lung collapse.",
        )

    # JS-5: Kelegapan Penuh Hemitoraks Unilateral ("White-Out") pada medan toraks penuh (keselamatan P0-1)
    # Dinilai sebelum JS-1 supaya kes kecemasan JS-5 tidak bertindih dengan amaran JS-1
    if bool(sv2.get("unilateral_whiteout_detected")):
        _wo_side = str(sv2.get("unilateral_whiteout_side") or "Hemitoraks Unilateral")
        _wo_pct = float(sv2.get("unilateral_whiteout_pct") or 0.0)
        _add_banner(
            "JS-5",
            "SAFETY_REVIEW",
            "AMARAN SEMAKAN KESELAMATAN (Kelegapan Penuh Hemitoraks Unilateral)",
            "CLINICAL SAFETY ALERT (Massive Unilateral Hemithorax White-Out)",
            f"Jaring keselamatan JS-5 mengesan kelegapan penuh hemitoraks unilateral ({_wo_side}, indeks asimetri {_wo_pct:.1f}%). Wajib disemak segera oleh Pegawai Perubatan (MO) untuk menyingkirkan efusi pleura masif, kolaps penuh paru-paru atau punca selepas pembedahan.",
            f"JS-5 safety net detected massive unilateral hemithorax opacification ({_wo_side}, asymmetry index {_wo_pct:.1f}%). Urgent Medical Officer (MO) review mandatory to exclude massive pleural effusion, total lung collapse, or post-pneumonectomy change.",
        )

    # JS-1: Peta haba >= 65% walaupun semua skor kelas < 50%
    # Untuk v2.6+ (RAD-DINO), aktif HANYA apabila 35% <= max_kelas < 50% dan tiada amaran kecemasan BS-1/BS-2/BS-2b/JS-5
    _js1_min_class = 35.0 if _is_v2_6_eval else 0.0
    _js1_suppressed_by_emergency = bool(
        ("BS-1" in triggered_rules)
        or ("BS-2" in triggered_rules)
        or ("BS-2b" in triggered_rules)
        or ("JS-5" in triggered_rules)
        or bool(sv2.get("ptx_banner"))
        or bool(sv2.get("unilateral_whiteout_detected"))
        or any(b.get("severity") == "EMERGENCY" for b in banners)
    )
    if (
        max_cam_val >= 65.0
        and max_all_classes < 50.0
        and score < 50.0
        and max_all_classes >= _js1_min_class
        and (not _js1_suppressed_by_emergency)
    ):
        _sal_ms = "Peta Perhatian Ruang RAD-DINO" if _is_v2_6_eval else "peta haba AI"
        _sal_en = "RAD-DINO Spatial Attention" if _is_v2_6_eval else "AI Grad-CAM"
        _add_banner(
            "JS-1",
            "SAFETY_REVIEW",
            "AMARAN SEMAKAN KESELAMATAN (Peta Haba Tinggi)",
            "CLINICAL SAFETY ALERT (High Spatial Saliency)",
            f"Zon {_sal_ms} menunjukkan aktiviti tinggi ({max_cam_val:.1f}% >= 65%) walaupun semua skor kelas < 50%. Semakan wajib oleh Pegawai Perubatan (MO).",
            f"{_sal_en} saliency reached {max_cam_val:.1f}% (>= 65%) while all class scores remained < 50%. Mandatory Medical Officer (MO) review required.",
        )

    # JS-2: PTB 20%-49% dengan penemuan sekunder >= 40% (papar nama penemuan tertinggi sebenar)
    _js2_candidates = [
        (eff_score, "Efusi Pleura", "Pleural Effusion"),
        (con_score, "Konsolidasi", "Consolidation"),
        (fib_score, "Fibrosis / Parut Lama", "Fibrosis / Scarring"),
        (nod_score, "Nodul SPN", "SPN / Nodule"),
        (mass_pct, "Massa Toraks", "Thoracic Mass"),
        (ild_pct, "Corak Retikular / ILD", "Reticular / ILD"),
        (miliary_pct, "Corak Miliar", "Miliary Pattern"),
        (hilar_pct, "Adenopati Hilar", "Hilar Adenopathy"),
        (med_pct, "Pelebaran Mediastinum", "Mediastinal Widening"),
        (cav_score, "Kavitas", "Cavitation"),
    ]
    js2_sec, _js2_lbl_ms, _js2_lbl_en = max(_js2_candidates, key=lambda x: x[0])
    _js2_tb_in_range = (20.0 <= tb_cal_pct < 50.0) if _is_v2_6_eval else ((20.0 <= tb_cal_pct < 50.0) or (20.0 <= score < 50.0))
    if _js2_tb_in_range and js2_sec >= 40.0:
        _add_banner(
            "JS-2",
            "SAFETY_REVIEW",
            "AMARAN SEMAKAN KESELAMATAN (PTB Sederhana + Corak Sekunder Tinggi)",
            "CLINICAL SAFETY ALERT (Borderline PTB + High Secondary Signal)",
            f"Skor PTB dalam julat sempadan ({tb_cal_pct:.1f}%) disertai penemuan sekunder ketara ({_js2_lbl_ms}: {js2_sec:.1f}% >= 40%). Semakan wajib Pegawai Perubatan (MO).",
            f"Borderline PTB probability ({tb_cal_pct:.1f}%) paired with prominent secondary finding ({_js2_lbl_en}: {js2_sec:.1f}% >= 40%). Mandatory MO review required.",
        )

    # JS-3: Sebarang skor kelas bukan-TB terkalibrasi >= 40%
    _sv2_mass_tmp = dict(sv2)
    _sv2_mass_tmp["supported_classes_pct"] = sup
    _is_med_js3 = _infer_mass_compartment(_sv2_mass_tmp, detected_zones) == ANATOMICAL_COMPARTMENT_MEDIASTINAL_HILAR
    if _is_v2_6_eval:
        _fib_consolidated = max(fib_score, ild_pct)
        _non_tb_named_v26 = []
        if pneumo_pct < active_pneumo_thr:
            _non_tb_named_v26.append((pneumo_pct, "Pneumotoraks", "Pneumothorax"))
        _non_tb_named_v26.extend([
            (mass_pct, "Massa Mediastinum / Hilar" if _is_med_js3 else "Massa Toraks", "Mediastinal / Hilar Mass" if _is_med_js3 else "Thoracic Mass"),
            (_fib_consolidated, "Fibrosis / Parut Retikular", "Fibrosis / Reticular Scarring"),
            (eff_score, "Efusi Pleura", "Pleural Effusion"),
        ])
        if tb_cal_pct < 50.0:
            _non_tb_named_v26.append((con_score, "Konsolidasi Paru-paru", "Consolidation"))
        _non_tb_named_v26.extend([
            (nod_score, "Nodul Paru-paru (SPN)", "Pulmonary Nodule (SPN)"),
            (cardio_pct, "Kardiomegali", "Cardiomegaly"),
            (hyper_pct, "Hiperinflasi Paru-paru", "Pulmonary Hyperinflation"),
        ])
        _max_ntb_v26, _top_ntb_ms, _top_ntb_en = max(_non_tb_named_v26, key=lambda x: x[0])
        if _max_ntb_v26 >= 40.0 and "JS-2" not in triggered_rules:
            _add_banner(
                "JS-3",
                "SAFETY_REVIEW",
                "AMARAN SEMAKAN KESELAMATAN (Penemuan Bukan-TB >= 40%)",
                "CLINICAL SAFETY ALERT (Non-TB Finding >= 40%)",
                f"Penemuan bukan-TB ketara dikesan: {_top_ntb_ms} ({_max_ntb_v26:.1f}% >= 40%), dengan kebarangkalian PTB aktif {tb_cal_pct:.1f}%. Semakan wajib oleh Pegawai Perubatan (MO).",
                f"Significant non-TB abnormality detected: {_top_ntb_en} ({_max_ntb_v26:.1f}% >= 40%) alongside active PTB probability {tb_cal_pct:.1f}%. Mandatory Medical Officer (MO) review required.",
            )
    elif score <= 30.0 and max_non_tb_scores >= 40.0:
        _add_banner(
            "JS-3",
            "SAFETY_REVIEW",
            "AMARAN SEMAKAN KESELAMATAN (Penemuan Bukan-TB >= 40%)",
            "CLINICAL SAFETY ALERT (Non-TB Finding >= 40%)",
            f"Penemuan bukan-TB ketara ({max_non_tb_scores:.1f}% >= 40%) dikesan walaupun skor risiko PTB keseluruhan rendah ({score:.1f}%). Kes diturunkan taraf daripada Risiko Rendah untuk semakan MO.",
            f"Significant non-TB abnormality ({max_non_tb_scores:.1f}% >= 40%) detected despite low overall PTB score ({score:.1f}%). Case escalated away from Low Risk for MO review.",
        )

    # JS-4: CTR tidak dapat diukur atau luar julat normal pada imej yang lulus QC
    # Langkau JS-4 secara terkawal apabila not_applicable_raddino atau partial_view (sudah ditangani oleh amaran Partial View QA)
    skip_ctr_raddino = str(sv2.get("ctr_reason") or "").strip().lower() in ("not_applicable_raddino", "partial_view")
    if (not skip_ctr_raddino) and (not has_qa_suboptimal) and (not ctr_valid_flag or ctr_num is None or round(ctr_num, 2) > ctr_limit or ctr_num < 0.25):
        ctr_note_ms = "tidak dapat diukur" if (ctr_num is None or not ctr_valid_flag) else f"luar julat normal ({ctr_num:.2f})"
        ctr_note_en = "not measurable" if (ctr_num is None or not ctr_valid_flag) else f"out of reference range ({ctr_num:.2f})"
        _add_banner(
            "JS-4",
            "SAFETY_REVIEW",
            "AMARAN SEMAKAN KESELAMATAN (Biometrik CTR)",
            "CLINICAL SAFETY ALERT (CTR Biometrics Review)",
            f"Nisbah saiz jantung (CTR) {ctr_note_ms} pada radiograf yang lulus semakan kualiti — semakan Pegawai Perubatan (MO) diperlukan sebelum menamatkan kes.",
            f"Cardiothoracic Ratio (CTR) is {ctr_note_en} on a QC-passing radiograph — Medical Officer (MO) review required prior to clinical sign-off.",
        )

    # BS-4: Penguatkuasaan kekal bahawa amaran aktif tidak boleh dipadam oleh skor Platt rendah / kategori saringan
    if banners and "BS-4" not in triggered_rules:
        triggered_rules.append("BS-4")

    has_emergency_banner = any(b["severity"] == "EMERGENCY" for b in banners)
    has_safety_banner = len(banners) > 0
    sv2_mass = dict(sv2)
    sv2_mass["supported_classes_pct"] = sup
    mass_compartment = _infer_mass_compartment(sv2_mass, detected_zones)

    return {
        "triggered_rules": triggered_rules,
        "safety_banners": banners,
        "has_emergency_banner": has_emergency_banner,
        "has_safety_banner": has_safety_banner,
        "report_blocked": report_blocked,
        "block_reason": block_reason,
        "mass_anatomical_compartment": mass_compartment,
        "effusion_consistency_max_side": round(max_side_eff, 1),
        "suppressed_uncalibrated_classes": sorted(suppressed),
        "experimental_warnings": (
            {}
            if _is_v2_6_eval
            else {
                "CRIT_PNEUMOTHORAX": {
                    "ms": EXPERIMENTAL_WARNING_MS,
                    "en": EXPERIMENTAL_WARNING_EN,
                },
                "CA_SPN_NODULE": {
                    "ms": EXPERIMENTAL_WARNING_MS,
                    "en": EXPERIMENTAL_WARNING_EN,
                },
            }
        ),
        "cdss_disclaimer": {
            "ms": CDSS_DISCLAIMER_MS,
            "en": CDSS_DISCLAIMER_EN,
        },
    }


def resolve_v2_6_headline(
    spectra_v2: Optional[Dict[str, Any]],
    detail_scores: Optional[Dict[str, Any]] = None,
    rule_eval: Optional[Dict[str, Any]] = None,
    tb_prediction_percentage: float = 0.0,
) -> Dict[str, Any]:
    """Deterministic 5-tier clinical headline priority resolver shared across API, Screen UI, and PDF."""
    sv2 = spectra_v2 if isinstance(spectra_v2, dict) else {}
    ds = detail_scores or {}
    suppressed = _resolve_suppressed_classes(sv2)
    sup_raw = sv2.get("supported_classes_pct") if isinstance(sv2.get("supported_classes_pct"), dict) else {}
    sup = {k: float(v) for k, v in sup_raw.items() if k not in suppressed and v is not None}
    reval = rule_eval if isinstance(rule_eval, dict) else {}
    trig = [str(r) for r in (reval.get("triggered_rules") or sv2.get("triggered_rules") or []) if str(r).strip()]

    active_pneumo_thr = float(
        sv2.get("banner_threshold_pneumo_pct")
        if sv2.get("banner_threshold_pneumo_pct") is not None
        else _LOCKED_PNEUMO_BANNER_V2_6
    )
    active_tb_thr = float(
        sv2.get("tb_threshold_pct")
        if sv2.get("tb_threshold_pct") is not None
        else _LOCKED_TB_THRESHOLD_V2_6
    )

    pneumo_pct = 0.0 if "CRIT_PNEUMOTHORAX" in suppressed else float(sup.get("CRIT_PNEUMOTHORAX", 0.0) or 0.0)
    if "TB_ACT_INFILTRATE" in suppressed:
        tb_cal_pct = 0.0
    elif sv2.get("neural_tb_pct") is not None:
        tb_cal_pct = float(sv2.get("neural_tb_pct") or 0.0)
    elif "TB_ACT_INFILTRATE" in sup:
        tb_cal_pct = float(sup.get("TB_ACT_INFILTRATE") or 0.0)
    else:
        tb_cal_pct = float(tb_prediction_percentage or 0.0)

    eff_r = sv2.get("right_effusion_pct", sup.get("PLEURA_EFFUSION_RIGHT", ds.get("right_effusion")))
    eff_l = sv2.get("left_effusion_pct", sup.get("PLEURA_EFFUSION_LEFT", ds.get("left_effusion")))
    eff_pct = max(
        float(ds.get("effusion", 0.0) or 0.0),
        float(eff_r or 0.0),
        float(eff_l or 0.0),
    )
    con_pct = 0.0 if "TB_ACT_CONSOLIDATION" in suppressed else float(sup.get("TB_ACT_CONSOLIDATION", ds.get("consolidation", 0.0)) or 0.0)
    fib_raw = 0.0 if "TB_INACT_FIBROSIS" in suppressed else float(sup.get("TB_INACT_FIBROSIS", ds.get("fibrosis", 0.0)) or 0.0)
    ild_raw = 0.0 if "ILD_RETICULAR" in suppressed else float(sup.get("ILD_RETICULAR", 0.0) or 0.0)
    fib_pct = round(max(fib_raw, ild_raw), 1)
    nod_pct = 0.0 if "CA_SPN_NODULE" in suppressed else float(sup.get("CA_SPN_NODULE", ds.get("nodules", 0.0)) or 0.0)
    mass_pct = 0.0 if "CA_MASS" in suppressed else float(sup.get("CA_MASS", 0.0) or 0.0)
    cardio_pct = 0.0 if "CARDIO_CARDIOMEGALY" in suppressed else float(sup.get("CARDIO_CARDIOMEGALY", sv2.get("cardiomegaly_pct", 0.0)) or 0.0)
    hyper_pct = 0.0 if "AIR_HYPERINFLATION" in suppressed else float(sup.get("AIR_HYPERINFLATION", sv2.get("hyperinflation_pct", 0.0)) or 0.0)

    is_med_mass = _infer_mass_compartment({"supported_classes_pct": sup, **sv2}) == ANATOMICAL_COMPARTMENT_MEDIASTINAL_HILAR
    non_tb_candidates = [
        (pneumo_pct, "CRIT_PNEUMOTHORAX", "Pneumothorax", "Pneumotoraks"),
        (mass_pct, "CA_MASS", "Mediastinal / Hilar Mass" if is_med_mass else "Thoracic Mass", "Massa Mediastinum / Hilar" if is_med_mass else "Massa Toraks"),
        (nod_pct, "CA_SPN_NODULE", "Pulmonary Nodule (SPN)", "Nodul Paru-paru (SPN)"),
        (con_pct, "TB_ACT_CONSOLIDATION", "Consolidation", "Konsolidasi Paru-paru"),
        (eff_pct, "PLEURA_EFFUSION", "Pleural Effusion", "Efusi Pleura"),
        (fib_pct, "TB_INACT_FIBROSIS", "Fibrosis / Reticular Scarring", "Fibrosis / Parut Retikular"),
        (cardio_pct, "CARDIO_CARDIOMEGALY", "Cardiomegaly", "Kardiomegali"),
        (hyper_pct, "AIR_HYPERINFLATION", "Pulmonary Hyperinflation", "Hiperinflasi Paru-paru"),
    ]
    top_pct, top_code, top_en, top_ms = max(non_tb_candidates, key=lambda x: x[0])

    def _nontb_headline_pair() -> Tuple[str, str]:
        if top_code in ("CA_SPN_NODULE", "CA_MASS") or ("Nodule" in top_en) or ("Mass" in top_en):
            return (
                f"Suspected Pulmonary Nodule / Mass ({top_pct:.1f}%) — Urgent MO & LDCT Review",
                f"Disyaki Nodul / Massa Paru-paru ({top_pct:.1f}%) — Semakan MO & LDCT Segera",
            )
        if top_code == "TB_ACT_CONSOLIDATION":
            return (
                f"Suspected Parenchymal Consolidation / Pneumonia ({top_pct:.1f}%) — MO Review",
                f"Disyaki Konsolidasi Parenkima / Pneumonia ({top_pct:.1f}%) — Semakan MO",
            )
        return (
            f"{top_en} Detected ({top_pct:.1f}%) — MO Review Required",
            f"{top_ms} Dikesan ({top_pct:.1f}%) — Semakan MO Diperlukan",
        )

    # Priority 1: Emergency Pneumothorax (BS-1 >= 89.9%)
    if ("BS-1" in trig) or (pneumo_pct >= active_pneumo_thr) or bool(sv2.get("ptx_banner")):
        sub_en = (
            f"Borderline TB Signal ({tb_cal_pct:.1f}% >= {active_tb_thr:.1f}% floor) — Correlate Clinically After Stabilisation"
            if tb_cal_pct >= active_tb_thr
            else ""
        )
        sub_ms = (
            f"Isyarat TB Sempadan ({tb_cal_pct:.1f}% >= ambang {active_tb_thr:.1f}%) — Korelasi Klinikal Selepas Stabil"
            if tb_cal_pct >= active_tb_thr
            else ""
        )
        return {
            "priority_tier": 1,
            "priority_subtier": "emergency_ptx",
            "headline_en": f"EMERGENCY: Suspected Pneumothorax ({pneumo_pct:.1f}%) — Immediate MO Review",
            "headline_ms": f"KECEMASAN: Disyaki Pneumotoraks ({pneumo_pct:.1f}%) — Semakan MO Segera",
            "sub_note_en": sub_en,
            "sub_note_ms": sub_ms,
            "color": "#dc2626",
            "top_class_code": "CRIT_PNEUMOTHORAX",
            "top_class_en": "Pneumothorax",
            "top_class_ms": "Pneumotoraks",
            "top_class_pct": round(pneumo_pct, 1),
        }

    # Priority 2: High-Risk Active PTB (TB >= 50.0%)
    if tb_cal_pct >= 50.0:
        return {
            "priority_tier": 2,
            "priority_subtier": "high_ptb",
            "headline_en": f"High-Risk Active Pulmonary TB Suspected ({tb_cal_pct:.1f}%) — Urgent MO & Microbiology Workup",
            "headline_ms": f"Risiko Tinggi Tibi Paru-paru Aktif Disyaki ({tb_cal_pct:.1f}%) — Semakan MO & Mikrobiologi Segera",
            "sub_note_en": "",
            "sub_note_ms": "",
            "color": "#dc2626",
            "top_class_code": "TB_ACT_INFILTRATE",
            "top_class_en": "Active Pulmonary TB",
            "top_class_ms": "Tibi Paru-paru (PTB) Aktif",
            "top_class_pct": round(tb_cal_pct, 1),
        }

    # Priority 3: Borderline TB (3.6% <= TB < 50.0%) WITH Higher Non-TB Pathology (>= 20.0% & > TB)
    _tb_floor_hit = bool(sv2.get("tb_flag")) or (tb_cal_pct >= active_tb_thr)
    if _tb_floor_hit and (top_pct >= 20.0) and (top_pct > tb_cal_pct):
        hl_en, hl_ms = _nontb_headline_pair()
        return {
            "priority_tier": 3,
            "priority_subtier": "borderline_tb_nontb_dominant",
            "headline_en": hl_en,
            "headline_ms": hl_ms,
            "sub_note_en": f"Borderline TB Signal ({tb_cal_pct:.1f}% >= {active_tb_thr:.1f}% floor) — Correlate Clinically & Exclude Coexisting PTB",
            "sub_note_ms": f"Isyarat TB Sempadan ({tb_cal_pct:.1f}% >= ambang {active_tb_thr:.1f}%) — Korelasi Klinikal & Singkirkan PTB Serentak",
            "color": "#dc2626" if top_pct >= 70.0 else "#d97706",
            "top_class_code": top_code,
            "top_class_en": top_en,
            "top_class_ms": top_ms,
            "top_class_pct": round(top_pct, 1),
        }

    # Priority 4: Isolated Borderline / Indeterminate TB (3.6% <= TB < 50.0%, no higher non-TB >= 20.0%)
    if _tb_floor_hit:
        return {
            "priority_tier": 4,
            "priority_subtier": "isolated_borderline_tb",
            "headline_en": f"Indeterminate / Borderline TB Triage ({tb_cal_pct:.1f}% >= {active_tb_thr:.1f}% Floor) — MO Review Required",
            "headline_ms": f"Saringan TB Tidak Pasti / Sempadan ({tb_cal_pct:.1f}% >= Ambang {active_tb_thr:.1f}%) — Semakan MO Diperlukan",
            "sub_note_en": "",
            "sub_note_ms": "",
            "color": "#d97706",
            "top_class_code": "TB_ACT_INFILTRATE",
            "top_class_en": "Borderline Pulmonary TB",
            "top_class_ms": "Isyarat TB Sempadan",
            "top_class_pct": round(tb_cal_pct, 1),
        }

    # Priority 5: Low TB Risk (< 3.6%): 5a Non-TB >= 40%, 5b Safety-Net, 5c Clean Low Risk
    if top_pct >= 40.0:
        hl_en, hl_ms = _nontb_headline_pair()
        return {
            "priority_tier": 5,
            "priority_subtier": "nontb_high",
            "headline_en": hl_en,
            "headline_ms": hl_ms,
            "sub_note_en": "",
            "sub_note_ms": "",
            "color": "#dc2626" if top_pct >= 70.0 else "#d97706",
            "top_class_code": top_code,
            "top_class_en": top_en,
            "top_class_ms": top_ms,
            "top_class_pct": round(top_pct, 1),
        }

    safety_rules = [r for r in trig if r not in ("BS-4", "JS-4")]
    has_safety_net = (
        bool(safety_rules)
        or bool(reval.get("has_safety_banner"))
        or bool(sv2.get("non_tb_safety_net"))
        or bool(sv2.get("unilateral_whiteout_detected"))
    )
    if has_safety_net:
        return {
            "priority_tier": 5,
            "priority_subtier": "safety_net",
            "headline_en": "Clinical Safety Review Required (Non-TB / Unilateral Opacity) — Mandatory MO Review",
            "headline_ms": "Semakan Keselamatan Klinikal Diperlukan (Bukan-TB / Kelegapan Unilateral) — Semakan MO Wajib",
            "sub_note_en": "",
            "sub_note_ms": "",
            "color": "#f39c12",
            "top_class_code": top_code,
            "top_class_en": top_en,
            "top_class_ms": top_ms,
            "top_class_pct": round(top_pct, 1),
        }

    return {
        "priority_tier": 5,
        "priority_subtier": "low_risk",
        "headline_en": "Low Risk / No Active PTB Detected (AI Scope)",
        "headline_ms": "Risiko Rendah / Tiada Tanda PTB Aktif (Skop AI)",
        "sub_note_en": "",
        "sub_note_ms": "",
        "color": "#2ecc71",
        "top_class_code": top_code,
        "top_class_en": top_en,
        "top_class_ms": top_ms,
        "top_class_pct": round(top_pct, 1),
    }


_VOID_HTML_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr",
}

_PDF_EMOJI_MAP = (
    ("🖨️", ""),
    ("🖨", ""),
    ("📥", ""),
    ("📤", ""),
    ("📋", ""),
    ("🏛️", "[KKM]"),
    ("🏛", "[KKM]"),
    ("🚨", "[EMERGENCY]"),
    ("⚠️", "[!]"),
    ("⚠", "[!]"),
)


def _sanitize_pdf_text_tokens(text: str) -> str:
    out = str(text or "")
    out = out.replace("&#128680;", "[EMERGENCY]").replace("&#9888;&#65039;", "[!]").replace("&#9888;", "[!]")
    for k, rep in _PDF_EMOJI_MAP:
        out = out.replace(k, rep)
    # Strip any remaining non-BMP 4-byte emoji codepoints that corrupt MuPDF Story glyphs
    out = "".join(ch for ch in out if ord(ch) <= 0xFFFF)
    return out


class _ReportHtmlStripper(HTMLParser):
    """Stack-safe HTML stripper removing scripts, styles, toolbars, display:none nodes, and opposite-language spans."""

    def __init__(self, drop_cls: str, drop_styles: bool = False) -> None:
        super().__init__(convert_charrefs=False)
        self.drop_cls = drop_cls
        self.drop_styles = drop_styles
        self._stack: List[Tuple[str, bool]] = []
        self._skip_depth = 0
        self._out: List[str] = []

    def _should_drop_attr(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> bool:
        t = tag.lower()
        if t in ("script", "textarea", "svg"):
            return True
        if self.drop_styles and t == "style":
            return True
        attr_map = {str(k).lower(): str(v or "") for k, v in attrs}
        cls_tokens = set(attr_map.get("class", "").lower().split())
        if "no-print" in cls_tokens or self.drop_cls in cls_tokens:
            return True
        style_low = re.sub(r"\s+", "", attr_map.get("style", "").lower())
        if "display:none" in style_low:
            return True
        return False

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        is_void = t in _VOID_HTML_TAGS
        should_drop = self._skip_depth > 0 or self._should_drop_attr(t, attrs)
        if should_drop:
            if not is_void:
                self._stack.append((t, True))
                self._skip_depth += 1
            return
        attr_txt = ""
        for k, v in attrs:
            if v is None:
                attr_txt += f" {k}"
            else:
                attr_txt += f' {k}="{_html.escape(str(v), quote=True)}"'
        self._out.append(f"<{t}{attr_txt}>")
        if not is_void:
            self._stack.append((t, False))

    def handle_startendtag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if self._skip_depth > 0 or self._should_drop_attr(tag, attrs):
            return
        attr_txt = ""
        for k, v in attrs:
            if v is None:
                attr_txt += f" {k}"
            else:
                attr_txt += f' {k}="{_html.escape(str(v), quote=True)}"'
        self._out.append(f"<{tag.lower()}{attr_txt}/>")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if not self._stack:
            return
        pop_idx = None
        for idx in range(len(self._stack) - 1, -1, -1):
            if self._stack[idx][0] == t:
                pop_idx = idx
                break
        if pop_idx is None:
            return
        while len(self._stack) > pop_idx:
            popped_tag, was_dropped = self._stack.pop()
            if was_dropped:
                self._skip_depth = max(0, self._skip_depth - 1)
            elif popped_tag not in _VOID_HTML_TAGS:
                self._out.append(f"</{popped_tag}>")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._out.append(data)

    def handle_entityref(self, name: str) -> None:
        if self._skip_depth == 0:
            self._out.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        if self._skip_depth == 0:
            self._out.append(f"&#{name};")

    def handle_decl(self, decl: str) -> None:
        if self._skip_depth == 0:
            self._out.append(f"<!{decl}>")

    def get_html(self) -> str:
        return "".join(self._out)


def _strip_report_lang_html(report_html: str, lang: str = "en", ref_id: str = "") -> str:
    """Prepare bilingual SPECTRA HTML report for deterministic static WeasyPrint PDF rendering."""
    raw = str(report_html or "").strip()
    if not raw:
        ref_lbl = _html.escape(ref_id or "SPECTRA-ARCHIVE")
        return f"<html><body><h2>SPECTRA AI-TB Official Report — {ref_lbl}</h2><p>Report content unavailable.</p></body></html>"

    lang_code = _norm_lang(lang)
    drop_cls = "i18n-ms" if lang_code == "en" else "i18n-en"
    parser = _ReportHtmlStripper(drop_cls=drop_cls, drop_styles=False)
    try:
        parser.feed(raw)
        parser.close()
        cleaned = parser.get_html()
    except Exception:
        cleaned = raw
    return _sanitize_pdf_text_tokens(cleaned)


def _strip_inline_lang_html(fragment: str, lang: str = "en") -> str:
    """Strip opposite-language tags for an inline HTML fragment, returning empty string when blank."""
    raw = str(fragment or "").strip()
    if not raw:
        return ""
    lang_code = _norm_lang(lang)
    drop_cls = "i18n-ms" if lang_code == "en" else "i18n-en"
    parser = _ReportHtmlStripper(drop_cls=drop_cls, drop_styles=False)
    try:
        parser.feed(raw)
        parser.close()
        cleaned = parser.get_html()
    except Exception:
        cleaned = raw
    return _sanitize_pdf_text_tokens(cleaned).strip()


_SVG_WARN_ICO = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10" viewBox="0 0 24 24" '
    'fill="none" stroke="#b45309" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" '
    'style="vertical-align: -1.5px; margin-right: 3px;">'
    '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>'
    '<line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
)
_SVG_EMG_ICO = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10" viewBox="0 0 24 24" '
    'fill="none" stroke="#dc2626" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" '
    'style="vertical-align: -1.5px; margin-right: 3px;">'
    '<circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>'
)
_SVG_KKM_ICO = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10" viewBox="0 0 24 24" '
    'fill="none" stroke="#005BAC" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" '
    'style="vertical-align: -1.5px; margin-right: 4px;">'
    '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
    '<line x1="12" y1="8" x2="12" y2="16"/><line x1="8" y1="12" x2="16" y2="12"/></svg>'
)


def _clean_weasyprint_fragment(raw: str, lang_code: str) -> str:
    stripped = _strip_inline_lang_html(raw, lang=lang_code)
    # Remove literal ASCII fallback markers so SVG/CSS badges take over cleanly
    for tok in ("[!] ", "[!]", "[KKM] ", "[KKM]", "[EMERGENCY] ", "[EMERGENCY]", "[ALERT] ", "[ALERT]"):
        stripped = stripped.replace(tok, "")
    return stripped


def _build_weasyprint_report_html(lang_code: str, pdf_fields: Dict[str, Any]) -> str:
    """Build hospital-grade 2-page A4 KKM/PKDKN HTML5 + CSS3 template for WeasyPrint."""
    is_en = _norm_lang(lang_code) == "en"
    f = pdf_fields
    ref_raw = str(f.get("ref_id") or "").strip() or "SPECTRA-REF"
    ref_esc = _html.escape(ref_raw)
    doc_esc = _html.escape(str(f.get("document_id") or ""))
    date_esc = _html.escape(str(f.get("current_date") or ""))
    mv_esc = _html.escape(str(f.get("model_version_clean") or "SPECTRA-LHI v2.6.5"))
    mshort_esc = _html.escape(str(f.get("model_short_tag") or "SPECTRA-LHI v2.6.5"))

    p_name = _html.escape(str((f.get("patient_name_en") if is_en else f.get("patient_name_ms")) or "Not Provided"))
    p_cat = _html.escape(str((f.get("cat_en") if is_en else f.get("cat_ms")) or "—"))
    p_ag = _html.escape(str((f.get("age_gender_en") if is_en else f.get("age_gender_ms")) or "—"))
    lhi_set = _html.escape(str((f.get("lhi_set_en") if is_en else f.get("lhi_set_ms")) or "—"))
    spiro_txt = _html.escape(str((f.get("spiro_en") if is_en else f.get("spiro_ms")) or "—"))
    rf_txt = _html.escape(str((f.get("rf_str_en") if is_en else f.get("rf_str_ms")) or "—"))
    sym_txt = _html.escape(str((f.get("sym_str_en") if is_en else f.get("sym_str_ms")) or "—"))

    headline = _html.escape(str((f.get("klas_en") if is_en else f.get("klas_ms")) or ""))
    sub_note_txt = _html.escape(str((f.get("sub_note_en") if is_en else f.get("sub_note_ms")) or "").strip())
    sub_note_html = f'<div class="sub-note">{sub_note_txt}</div>' if sub_note_txt else ""
    color = str(f.get("color") or "#005BAC")
    score_lbl = _html.escape(str((f.get("primary_score_label_en") if is_en else f.get("primary_score_label_ms")) or "TB TRIAGE PROBABILITY"))
    score_disp = _html.escape(str(f.get("score_disp") or f.get("score_str") or "0.0%"))
    try:
        prog_pct = max(0.0, min(100.0, float(re.sub(r"[^0-9.]", "", score_disp) or "0")))
    except ValueError:
        prog_pct = 0.0
    desc_html = _clean_weasyprint_fragment(str((f.get("desc_en") if is_en else f.get("desc_ms")) or ""), lang_code)

    ctr_disp = _html.escape(str((f.get("ctr_display_en") if is_en else f.get("ctr_display_ms")) or "Not Computed"))
    ctr_pct_str = _html.escape(str(f.get("ctr_pct_str") or "—"))
    ctr_sub = _clean_weasyprint_fragment(str((f.get("ctr_status_en") if is_en else f.get("ctr_status_ms")) or ""), lang_code)
    ctr_col = str(f.get("ctr_color") or "#475569")
    ctr_bg = str(f.get("ctr_bg") or "#f8fafc")

    ppv_disp = _html.escape(str(f.get("ppv_display") or "0.0%"))
    prev_disp = _html.escape(str(f.get("prev_display") or "8.0%"))
    bayes_prof = _html.escape(str((f.get("bayes_profile_en") if is_en else f.get("bayes_profile_ms")) or ""))
    platt_lbl = _html.escape(
        str(
            (f.get("cal_sbar_lbl_en") if is_en else f.get("cal_sbar_lbl_ms"))
            or ("CALIBRATED TB (TEMP)" if is_en else "SKOR TB DIKALIBRASI (SUHU)")
        )
    )
    platt_disp = _html.escape(str(f.get("platt_display") or "0.0%"))

    core_items = [
        ("CAVITATION" if is_en else "KAVITAS", f.get("cavitation_val", "—")),
        ("CONSOLIDATION" if is_en else "KONSOLIDASI", f.get("consolidation_val", "—")),
        ("FIBROSIS" if is_en else "FIBROSIS", f.get("fibrosis_val", "—")),
        ("EFFUSION" if is_en else "EFUSI PLEURA", f.get("effusion_val", "—")),
        ("SPN / NODULES" if is_en else "NODUL SPN", f.get("nodules_val", "—")),
    ]
    core_cards = "".join(
        f'<div class="tile"><div class="tile-k">{_html.escape(lbl)}</div><div class="tile-v">{_html.escape(str(val))}</div></div>'
        for lbl, val in core_items
    )

    mp_rows = list(f.get("mp_rows") or [])
    mp_grid_html = ""
    if mp_rows:
        cards = []
        for item in mp_rows[:8]:
            lbl = _html.escape(str((item.get("lbl_en") if is_en else item.get("lbl_ms")) or ""))
            val = float(item.get("val") or 0.0)
            cls_mod = "mp-high" if val >= 45.0 else ("mp-mod" if val >= 20.0 else "mp-low")
            cards.append(f'<div class="mp-cell {cls_mod}"><span class="mp-name">{lbl}: <strong>{val:.1f}%</strong></span></div>')
        mp_title = f"{mshort_esc} · {'8 CALIBRATED THORACIC PATHOLOGY CLASSES' if is_en else 'SARINGAN 8 KEADAAN PARU-PARU & DADA (DIKALIBRASI)'}"
        mp_grid_html = (
            f'<div class="mp-hdr">{mp_title}</div>'
            f'<div class="mp-grid">{"".join(cards)}</div>'
        )

    withheld_str = _html.escape(", ".join(f.get("effective_withheld") or []))
    pilot_scope = (
        "<strong>Official Pilot Scope:</strong> PTB Triage + Emergency Pneumothorax (100% MO Review Required; secondary classes advisory). "
        f"<strong>Withheld:</strong> {withheld_str} (Absence of flag does NOT indicate normal)."
        if is_en
        else "<strong>Skop Pilot Rasmi:</strong> Triage PTB + Pneumotoraks Kecemasan (100% Semakan MO Wajib; kelas sekunder penasihat sahaja). "
        f"<strong>Kelas Tidak Aktif:</strong> {withheld_str} (Ketiadaan bendera bukan bermakna normal)."
    )

    def _logo_img(src: str, cls: str, alt: str) -> str:
        s = (src or "").strip()
        if s.startswith("data:image/"):
            return f'<img src="{_html.escape(s, quote=True)}" class="{cls}" alt="{alt}" />'
        return ""

    logos_html = "".join(x for x in (
        _logo_img(str(f.get("logo_kkm_src") or ""), "logo-kkm", "KKM"),
        _logo_img(str(f.get("logo_pkdkn_src") or ""), "logo-pkdkn", "PKDKN"),
        _logo_img(str(f.get("logo_spectra_src") or ""), "logo-spectra", "SPECTRA"),
    ) if x)

    cxr_src = str(f.get("clean_b64") or "").strip()
    if cxr_src.startswith("data:image/"):
        cxr_box_html = f'<div class="cxr-frame"><img src="{_html.escape(cxr_src, quote=True)}" alt="Chest Radiograph AI CAD" /></div>'
    else:
        cxr_box_html = '<div class="cxr-frame cxr-empty">CHEST X-RAY (CAD VIEW)</div>'
    cad_cap = _clean_weasyprint_fragment(str((f.get("cad_cap_en") if is_en else f.get("cad_cap_ms")) or ""), lang_code)

    findings_raw = _clean_weasyprint_fragment(f"<ul>{f.get('findings_li', '')}</ul>", lang_code)
    val_status = _html.escape(str((f.get("val_en") if is_en else f.get("val_ms")) or ""))
    imp_html = _clean_weasyprint_fragment(str((f.get("imp_en") if is_en else f.get("imp_ms")) or ""), lang_code)
    cad_html = _clean_weasyprint_fragment(str((f.get("cad_en") if is_en else f.get("cad_ms")) or ""), lang_code)
    nota_html = _clean_weasyprint_fragment(str((f.get("nota_en") if is_en else f.get("nota_ms")) or ""), lang_code)
    qw_html = _clean_weasyprint_fragment(str(f.get("quality_alert_html") or ""), lang_code)

    banner_items = []
    for _b in (f.get("safety_banners") or []):
        _rid = _html.escape(str(_b.get("rule_id") or ""))
        if _rid.upper() == "FS-1":
            _rid = "JS-1"
        _is_emg = _b.get("severity") == "EMERGENCY"
        _cls = "banner-emg" if _is_emg else "banner-warn"
        _ico = _SVG_EMG_ICO if _is_emg else _SVG_WARN_ICO
        _bt = _html.escape(str((_b.get("title_en") if is_en else _b.get("title_ms")) or ""))
        _bx = _html.escape(str((_b.get("text_en") if is_en else _b.get("text_ms")) or ""))
        banner_items.append(
            f'<div class="safety-banner {_cls}">{_ico}<strong>[{_rid}] {_bt}:</strong> {_bx}</div>'
        )
    if (f.get("safety_warning_en") or f.get("safety_warning")) and not (f.get("safety_banners")):
        _sw_txt = _html.escape(
            re.sub(
                r"^\s*\[(?:FS-1|JS-1)\]\s*",
                "",
                str((f.get("safety_warning_en") if is_en else f.get("safety_warning")) or "").strip(),
                flags=re.IGNORECASE,
            )
        )
        banner_items.append(
            f'<div class="safety-banner banner-emg">{_SVG_WARN_ICO}<strong>[JS-1] {"Clinical Safety Alert" if is_en else "Amaran Keselamatan"}:</strong> {_sw_txt}</div>'
        )
    safety_html = "".join(banner_items)

    lhi1 = _clean_weasyprint_fragment(str((f.get("lhi_stage1_en") if is_en else f.get("lhi_stage1_ms")) or ""), lang_code)
    lhi2 = _clean_weasyprint_fragment(str((f.get("lhi_stage2_en") if is_en else f.get("lhi_stage2_ms")) or ""), lang_code)
    lhi3 = _clean_weasyprint_fragment(str((f.get("lhi_stage3_en") if is_en else f.get("lhi_stage3_ms")) or ""), lang_code)
    is_ped = bool(f.get("is_pediatric"))
    disc_txt = _html.escape(CDSS_DISCLAIMER_EN if is_en else CDSS_DISCLAIMER_MS)

    mo_opts = [
        ("Concur with AI Triage" if is_en else "Setuju dengan Saringan AI"),
        ("MO Clinical Amendment" if is_en else "Pindaan Klinikal MO"),
        ("Order GeneXpert / Sputum AFB ×3" if is_en else "Ujian GeneXpert / Kahak AFB ×3"),
        ("Refer Physician / Respiratory Specialist" if is_en else "Rujuk Pakar Perubatan / Respiratori"),
        (("Refer Pediatric Specialist" if is_ped else "Order Tier 1 Spirometry / LDCT") if is_en else ("Rujuk Pakar Pediatrik" if is_ped else "Ujian Spirometri / Imbasan LDCT")),
        ("No Active TB Evidence — Follow-up" if is_en else "Tiada Tanda TB Aktif — Pantau Gejala"),
    ]
    mo_grid = '<div class="mo-checks-grid">' + "".join(
        f'<div class="mo-check-item"><span class="mo-cb"></span><span class="mo-label">{_html.escape(opt)}</span></div>'
        for opt in mo_opts
    ) + "</div>"

    lhi_profile_html = ""
    if f.get("has_custom_lhi_profile"):
        lhi_profile_html = f"""
        <div class="lhi-bar">
          <div><span class="meta-k">{"LHI SETTING" if is_en else "LOKASI LHI"}</span><span class="meta-v">{lhi_set}</span></div>
          <div><span class="meta-k">{"SPIROMETRY" if is_en else "SPIROMETRI"}</span><span class="meta-v">{spiro_txt}</span></div>
          <div><span class="meta-k">{"RISK FACTORS" if is_en else "FAKTOR RISIKO"}</span><span class="meta-v">{rf_txt}</span></div>
          <div><span class="meta-k">{"SYMPTOMS" if is_en else "GEJALA"}</span><span class="meta-v">{sym_txt}</span></div>
        </div>"""

    return f"""<!DOCTYPE html>
<html lang="{lang_code}">
<head>
  <meta charset="UTF-8" />
  <title>SPECTRA-LHI Clinical CXR Report - {ref_esc}</title>
  <style>
    @page {{ size: A4 portrait; margin: 7mm 9mm; }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ font-family: 'DejaVu Sans', 'Liberation Sans', Arial, sans-serif; color: #1e293b; font-size: 7.7pt; line-height: 1.28; background: #ffffff; }}
    .pdf-page {{ width: 100%; }}
    .pdf-page-1 {{ page-break-after: always; break-after: page; }}
    .pdf-page-2 {{ page-break-inside: avoid; break-inside: avoid; }}
    .hdr {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 2px solid #003B73; padding-bottom: 5px; margin-bottom: 5px; }}
    .logos {{ display: flex; align-items: center; gap: 6px; }}
    .logo-kkm, .logo-spectra {{ height: 31px; width: auto; }}
    .logo-pkdkn {{ height: 29px; width: auto; }}
    .hdr-right {{ text-align: right; }}
    .hdr-min {{ font-size: 6.7pt; font-weight: 700; color: #475569; letter-spacing: 0.4px; }}
    .hdr-title {{ font-size: 12pt; font-weight: 700; color: #003B73; line-height: 1.18; margin: 1px 0; }}
    .hdr-sub {{ font-size: 7.2pt; font-weight: 700; color: #0f766e; }}
    .motto {{ background: #eff6ff; border-left: 3px solid #005BAC; padding: 3px 7px; font-size: 6.7pt; font-weight: 700; color: #003B73; margin-bottom: 5px; border-radius: 0 3px 3px 0; }}
    .meta-grid {{ display: grid; grid-template-columns: 1.35fr 1.1fr 0.85fr 1fr 0.9fr; border: 1px solid #cbd5e1; background: #f8fafc; border-radius: 4px; margin-bottom: 5px; }}
    .meta-grid > div {{ padding: 4px 6px; border-right: 1px solid #e2e8f0; }}
    .meta-grid > div:last-child {{ border-right: none; }}
    .meta-k {{ display: block; font-size: 5.9pt; font-weight: 700; color: #64748b; text-transform: uppercase; letter-spacing: 0.2px; }}
    .meta-v {{ display: block; font-size: 7.3pt; font-weight: 700; color: #0f172a; margin-top: 1px; word-break: break-word; }}
    .ref-v {{ color: #005BAC; }}
    .lhi-bar {{ display: grid; grid-template-columns: repeat(4, 1fr); border: 1px solid #cbd5e1; background: #f8fafc; border-radius: 4px; margin-bottom: 5px; }}
    .lhi-bar > div {{ padding: 3px 6px; border-right: 1px solid #e2e8f0; }}
    .lhi-bar > div:last-child {{ border-right: none; }}
    .hero-row {{ display: flex; gap: 9px; align-items: flex-start; }}
    .col-img {{ width: 35%; flex-shrink: 0; }}
    .cxr-frame {{ width: 100%; height: 215px; background: #0d1b2a; border: 1px solid #cbd5e1; border-radius: 5px; overflow: hidden; display: flex; align-items: center; justify-content: center; }}
    .cxr-frame img {{ max-width: 100%; max-height: 100%; object-fit: contain; display: block; }}
    .cxr-empty {{ background: #f1f5f9; color: #64748b; font-size: 7.5pt; font-weight: 700; }}
    .cad-cap {{ font-size: 6.5pt; color: #475569; margin-top: 4px; line-height: 1.25; }}
    .col-data {{ width: 65%; }}
    .triage-card {{ display: flex; justify-content: space-between; align-items: center; background: #f8fafc; border: 1.5px solid {color}; border-radius: 5px; padding: 6px 8px; }}
    .triage-left {{ width: 73%; padding-right: 6px; }}
    .triage-right {{ width: 27%; text-align: right; border-left: 1px solid #cbd5e1; padding-left: 6px; }}
    .sub-lbl {{ font-size: 6.1pt; font-weight: 700; color: #475569; letter-spacing: 0.3px; text-transform: uppercase; }}
    .headline-val {{ font-size: 9.4pt; font-weight: 700; color: {color}; line-height: 1.2; margin-top: 1px; }}
    .score-val {{ font-size: 14.5pt; font-weight: 700; color: {color}; line-height: 1.1; }}
    .sub-note {{ margin-top: 3px; padding: 2px 6px; background: #fef3c7; border-left: 3px solid #d97706; color: #92400e; font-size: 6.8pt; font-weight: 700; border-radius: 2px; }}
    .prog-track {{ width: 100%; height: 6px; background: #e2e8f0; border-radius: 4px; overflow: hidden; margin: 4px 0; }}
    .prog-fill {{ width: {prog_pct:.1f}%; height: 100%; background: {color}; }}
    .desc-box {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 4px; padding: 4px 6px; font-size: 7.2pt; color: #334155; }}
    .bio-grid {{ display: grid; grid-template-columns: 1.05fr 1fr 1fr; gap: 5px; margin-top: 4px; }}
    .bio-card {{ border: 1px solid #cbd5e1; border-radius: 4px; padding: 4px 6px; background: #f8fafc; }}
    .bio-k {{ font-size: 5.8pt; font-weight: 700; color: #475569; text-transform: uppercase; }}
    .bio-v {{ font-size: 7.8pt; font-weight: 700; color: #0f172a; margin: 1px 0; }}
    .bio-s {{ font-size: 5.9pt; color: #64748b; line-height: 1.2; }}
    .tiles-5 {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 4px; margin-top: 4px; }}
    .tile {{ background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 4px; padding: 3px 3px; text-align: center; }}
    .tile-k {{ font-size: 5.6pt; font-weight: 700; color: #475569; }}
    .tile-v {{ font-size: 7.8pt; font-weight: 700; color: #0f172a; margin-top: 1px; }}
    .mp-hdr {{ font-size: 6.5pt; font-weight: 700; color: #005BAC; margin: 4px 0 2px 0; }}
    .mp-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 3px 6px; }}
    .mp-cell {{ border: 1px solid #cbd5e1; border-radius: 3px; padding: 2px 6px; font-size: 6.5pt; }}
    .mp-name {{ white-space: nowrap; }}
    .mp-low {{ background: #f8fafc; border-color: #cbd5e1; color: #334155; }}
    .mp-mod {{ background: #fffbeb; border-color: #fcd34d; color: #92400e; }}
    .mp-high {{ background: #fef2f2; border-color: #fca5a5; color: #991b1b; }}
    .scope-box {{ margin-top: 4px; padding: 4px 6px; background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 4px; font-size: 6.4pt; color: #1e3a8a; line-height: 1.24; }}
    .qa-section {{ margin-top: 6px; border-top: 1.5px solid #005BAC; padding-top: 4px; }}
    .sec-hdr {{ font-size: 7.6pt; font-weight: 700; color: #003B73; border-bottom: 1px solid #cbd5e1; padding-bottom: 2px; margin-bottom: 3px; text-transform: uppercase; }}
    .safety-banner {{ margin-top: 3px; padding: 4px 6px; border-radius: 4px; font-size: 6.8pt; line-height: 1.24; }}
    .banner-emg {{ background: #fef2f2; border: 1px solid #ef4444; border-left: 3.5px solid #dc2626; color: #991b1b; }}
    .banner-warn {{ background: #fffbeb; border: 1px solid #f59e0b; border-left: 3.5px solid #d97706; color: #92400e; }}
    .p2-hdr {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 2px solid #003B73; background: #f8fafc; padding: 4px 7px; margin-bottom: 6px; font-size: 7.1pt; border-radius: 3px; }}
    .p2-cols {{ display: flex; gap: 10px; align-items: flex-start; }}
    .p2-left {{ width: 52%; }}
    .p2-right {{ width: 48%; }}
    .findings-list ul {{ margin: 2px 0 0 13px; }}
    .findings-list li {{ font-size: 7.1pt; margin-bottom: 2.5px; color: #1e293b; line-height: 1.24; }}
    .rec-card {{ background: #f0f7ff; border: 1px solid #bfdbfe; border-radius: 4px; padding: 5px 7px; font-size: 7.1pt; color: #1e3a8a; line-height: 1.26; }}
    .rec-card p {{ margin-bottom: 3px; }}
    .rec-card p:last-child {{ margin-bottom: 0; }}
    .gov-note {{ font-size: 7pt; font-style: italic; color: #475569; line-height: 1.25; }}
    .lhi-card {{ margin-top: 6px; border: 1px solid #0d9488; background: #f0fdfa; border-radius: 4px; padding: 5px 7px; }}
    .lhi-hdr {{ font-size: 7.3pt; font-weight: 700; color: #0f766e; margin-bottom: 4px; }}
    .lhi-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 5px; }}
    .lhi-col {{ background: #ffffff; border: 1px solid #99f6e4; border-radius: 3px; padding: 4px 5px; font-size: 6.7pt; line-height: 1.22; color: #1e293b; }}
    .lhi-col-t {{ font-weight: 700; color: #0f766e; margin-bottom: 2px; font-size: 6.8pt; }}
    .mo-box {{ margin-top: 6px; border: 1.5px solid #94a3b8; border-radius: 5px; padding: 6px 8px; background: #ffffff; }}
    .mo-hdr {{ font-size: 7.5pt; font-weight: 700; color: #0f172a; border-bottom: 1px solid #cbd5e1; padding-bottom: 2px; margin-bottom: 5px; }}
    .mo-body {{ display: flex; gap: 10px; align-items: stretch; }}
    .mo-left {{ width: 63%; }}
    .mo-right {{ width: 37%; border: 1px dashed #94a3b8; background: #f8fafc; border-radius: 4px; padding: 5px 7px; display: flex; flex-direction: column; justify-content: space-between; min-height: 68px; }}
    .mo-checks-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 5px 14px; margin-bottom: 5px; }}
    .mo-check-item {{ display: flex; align-items: center; gap: 6px; font-size: 7.1pt; line-height: 1.22; color: #0f172a; }}
    .mo-cb {{ width: 9px; height: 9px; min-width: 9px; min-height: 9px; border: 1.2px solid #334155; border-radius: 1.5px; background: #ffffff; display: inline-block; flex-shrink: 0; }}
    .mo-notes-lbl {{ font-size: 6.6pt; font-weight: 700; color: #64748b; margin-top: 3px; }}
    .mo-line {{ border-bottom: 1px dotted #94a3b8; height: 11px; }}
    .ftr-meta {{ display: flex; justify-content: space-between; align-items: center; margin-top: 6px; border-top: 1.5px solid #cbd5e1; padding-top: 4px; font-size: 6.7pt; color: #475569; }}
    .ftr-disc {{ margin-top: 3px; font-size: 6.5pt; color: #64748b; text-align: center; line-height: 1.28; }}
  </style>
</head>
<body>
  <section class="pdf-page pdf-page-1">
    <div class="hdr">
      <div class="logos">{logos_html}</div>
      <div class="hdr-right">
        <div class="hdr-min">{"MINISTRY OF HEALTH MALAYSIA · WHA78.5" if is_en else "KEMENTERIAN KESIHATAN MALAYSIA · WHA78.5"}</div>
        <div class="hdr-title">{"CHEST RADIOGRAPH (CXR) AI TRIAGE REPORT" if is_en else "LAPORAN SARINGAN X-RAY DADA (CXR) AI"}</div>
        <div class="hdr-sub">{"LUNG HEALTH INITIATIVE & TB SCREENING (2025–2030) · UNIT TIBI/KUSTA PKD KUALA NERUS" if is_en else "SARINGAN KESIHATAN PARU-PARU & TB (LHI 2025–2030) · UNIT TIBI/KUSTA PKD KUALA NERUS"}</div>
      </div>
    </div>
    <div class="motto">"{MOTTO_PKDKN}" &nbsp;|&nbsp; MOH/K/EPI/88.26(BP)-e &nbsp;|&nbsp; {mv_esc}</div>
    <div class="meta-grid">
      <div><span class="meta-k">{"PATIENT NAME" if is_en else "NAMA PESAKIT"}</span><span class="meta-v">{p_name}</span></div>
      <div><span class="meta-k">{"INDICATION" if is_en else "KATEGORI"}</span><span class="meta-v">{p_cat}</span></div>
      <div><span class="meta-k">{"AGE / SEX" if is_en else "UMUR / JANTINA"}</span><span class="meta-v">{p_ag}</span></div>
      <div><span class="meta-k">{"DATE / TIME" if is_en else "TARIKH / MASA"}</span><span class="meta-v">{date_esc}</span></div>
      <div><span class="meta-k">{"REF. NO." if is_en else "NO. RUJUKAN"}</span><span class="meta-v ref-v">{ref_esc}</span></div>
    </div>
    {lhi_profile_html}
    <div class="hero-row">
      <div class="col-img">
        {cxr_box_html}
        <div class="cad-cap">{cad_cap}</div>
      </div>
      <div class="col-data">
        <div class="triage-card">
          <div class="triage-left">
            <div class="sub-lbl">{"AI TRIAGE CATEGORY" if is_en else "KLASIFIKASI SARINGAN AI"}</div>
            <div class="headline-val">{headline}</div>
            {sub_note_html}
          </div>
          <div class="triage-right">
            <div class="sub-lbl">{score_lbl}</div>
            <div class="score-val">{score_disp}</div>
          </div>
        </div>
        <div class="prog-track"><div class="prog-fill"></div></div>
        <div class="desc-box">{desc_html}</div>
        <div class="bio-grid">
          <div class="bio-card" style="background:{ctr_bg}; border-color:{ctr_col}55;">
            <div class="bio-k">{"CTR BIOMETRY" if is_en else "NISBAH JANTUNG (CTR)"}</div>
            <div class="bio-v" style="color:{ctr_col};">{ctr_disp} <span style="font-size:6.5pt;">({ctr_pct_str})</span></div>
            <div class="bio-s">{ctr_sub}</div>
          </div>
          <div class="bio-card">
            <div class="bio-k">{"BAYES POST-TEST PPV" if is_en else "ANGGARAN PPV TB"}</div>
            <div class="bio-v" style="color:#005BAC;">{ppv_disp}</div>
            <div class="bio-s">{"Prior" if is_en else "Prevalens"} {prev_disp} | {bayes_prof}</div>
          </div>
          <div class="bio-card">
            <div class="bio-k">{platt_lbl}</div>
            <div class="bio-v">{platt_disp}</div>
            <div class="bio-s">{mshort_esc}</div>
          </div>
        </div>
        <div class="tiles-5">{core_cards}</div>
        {mp_grid_html}
        <div class="scope-box">
          {pilot_scope}<br />
          {_SVG_WARN_ICO}<strong>{"CDSS DISCLAIMER" if is_en else "PENAFIAN CDSS"}:</strong> {disc_txt}
        </div>
      </div>
    </div>
    <div class="qa-section">
      <div class="sec-hdr">{"CLINICAL IMPRESSION & IMAGE QA" if is_en else "RUMUSAN KLINIKAL & KUALITI IMEJ"}</div>
      <div style="font-size:7.2pt; line-height:1.26;"><strong>{"CXR Image Quality" if is_en else "Status Kualiti CXR"}:</strong> <em>{val_status}</em>. {imp_html}</div>
      {qw_html}
      {safety_html}
    </div>
  </section>

  <section class="pdf-page pdf-page-2">
    <div class="p2-hdr">
      <div style="font-weight:700; color:#003B73;">SPECTRA AI-TB · {mshort_esc} · {"CONTINUATION PAGE 2/2" if is_en else "SAMBUNGAN HALAMAN 2/2"}</div>
      <div><strong>{p_name}</strong> &nbsp;|&nbsp; <strong style="color:#005BAC;">{ref_esc}</strong> &nbsp;|&nbsp; {date_esc}</div>
    </div>
    <div class="p2-cols">
      <div class="p2-left">
        <div class="sec-hdr">{"RADIOLOGICAL FINDINGS (CXR)" if is_en else "PENEMUAN RADIOLOGI (X-RAY DADA)"}</div>
        <div class="findings-list">{findings_raw}</div>
      </div>
      <div class="p2-right">
        <div class="sec-hdr">{"CLINICAL MANAGEMENT RECOMMENDATION" if is_en else "CADANGAN TINDAKAN KLINIKAL"}</div>
        <div class="rec-card">{cad_html}</div>
        <div class="sec-hdr" style="margin-top:6px;">{"CLINICAL GOVERNANCE NOTE" if is_en else "NOTA RUJUKAN KLINIKAL"}</div>
        <div class="gov-note">{nota_html}</div>
      </div>
    </div>
    <div class="lhi-card">
      <div class="lhi-hdr">{"INTEGRATED 3-TIER LHI CARE PATHWAY (MALAYSIA 2025–2030 · WHA78.5)" if is_en else "LALUAN INTEGRASI & SARINGAN 3 PERINGKAT (LHI MALAYSIA 2025–2030 · WHA78.5)"}</div>
      <div class="lhi-grid">
        <div class="lhi-col"><div class="lhi-col-t">{"TIER 1: SCREENING & PREVENTION" if is_en else "FASA 1: SARINGAN & PENCEGAHAN"}</div>{lhi1}</div>
        <div class="lhi-col"><div class="lhi-col-t">{"TIER 2–3: MOLECULAR TRIAGE" if is_en else "FASA 2: UJIAN PENGESAHAN"}</div>{lhi2}</div>
        <div class="lhi-col"><div class="lhi-col-t">{"MANAGEMENT & ESCALATION" if is_en else "FASA 3: RAWATAN & RUJUKAN"}</div>{lhi3}</div>
      </div>
    </div>
    <div class="mo-box">
      <div class="mo-hdr">{"MEDICAL OFFICER (MO) CLINICAL VERIFICATION & SIGN-OFF" if is_en else "PENGESAHAN & TINDAKAN KLINIKAL PEGAWAI PERUBATAN (MO SIGN-OFF)"}</div>
      <div class="mo-body">
        <div class="mo-left">
          {mo_grid}
          <div class="mo-notes-lbl">{"MEDICAL OFFICER CLINICAL NOTES:" if is_en else "CATATAN KLINIKAL PEGAWAI PERUBATAN:"}</div>
          <div class="mo-line"></div>
          <div class="mo-line"></div>
        </div>
        <div class="mo-right">
          <div style="font-size:6.5pt; font-weight:700; color:#475569;">{"SIGNATURE, NAME, MMC REG. NO. & OFFICIAL STAMP:" if is_en else "TANDATANGAN, NAMA, NO. MMC & COP RASMI KKM:"}</div>
          <div style="border-top:1px solid #cbd5e1; padding-top:3px; font-size:6.5pt; color:#64748b;">
            {"Date & Time Reviewed: ______________________" if is_en else "Tarikh & Masa Semakan: ______________________"}
          </div>
        </div>
      </div>
    </div>
    <div class="ftr-meta">
      <div>{"Generated by" if is_en else "Dijana oleh"} <strong>SPECTRA AI-TB</strong> · {mv_esc}<br />{"Document ID" if is_en else "ID Dokumen"}: {doc_esc} &nbsp;|&nbsp; {"Ref No." if is_en else "No. Rujukan"}: <strong>{ref_esc}</strong></div>
      <div style="font-weight:700; color:#005BAC; letter-spacing:0.6px;">DIGITALLY VERIFIED · PKDKN</div>
    </div>
    <div class="ftr-disc">
      {_SVG_WARN_ICO}<strong>{disc_txt}</strong><br />
      {_SVG_KKM_ICO}{"TB & LEPROSY CONTROL UNIT, KUALA NERUS DISTRICT HEALTH OFFICE · MINISTRY OF HEALTH MALAYSIA" if is_en else "UNIT TIBI & KUSTA, PEJABAT KESIHATAN DAERAH KUALA NERUS · KEMENTERIAN KESIHATAN MALAYSIA"}<br />
      <span style="color:#005BAC; font-style:italic;">"{MOTTO_PKDKN}"</span>
    </div>
  </section>
</body>
</html>"""


def _build_pdf_pages_html(lang_code: str, pdf_fields: Dict[str, Any]) -> Tuple[str, str]:
    """Build crisp Page 1 and Page 2 A4 table HTML specifically calibrated for PyMuPDF Story rendering."""
    is_en = _norm_lang(lang_code) == "en"
    f = pdf_fields
    ref_esc = _html.escape(str(f.get("ref_id") or "REF-00000000"))
    doc_esc = _html.escape(str(f.get("document_id") or ""))
    date_esc = _html.escape(str(f.get("current_date") or ""))
    mv_esc = _html.escape(str(f.get("model_version_clean") or "SPECTRA-LHI"))
    mshort_esc = _html.escape(str(f.get("model_short_tag") or "SPECTRA-LHI"))

    p_name = _html.escape(str(f.get("patient_name_en") if is_en else f.get("patient_name_ms") or "Not Provided"))
    p_cat = _html.escape(str(f.get("cat_en") if is_en else f.get("cat_ms") or "-"))
    p_ag = _html.escape(str(f.get("age_gender_en") if is_en else f.get("age_gender_ms") or "-"))
    lhi_set = _html.escape(str(f.get("lhi_set_en") if is_en else f.get("lhi_set_ms") or "-"))
    spiro_txt = _html.escape(str(f.get("spiro_en") if is_en else f.get("spiro_ms") or "-"))
    rf_txt = _html.escape(str(f.get("rf_str_en") if is_en else f.get("rf_str_ms") or "-"))
    sym_txt = _html.escape(str(f.get("sym_str_en") if is_en else f.get("sym_str_ms") or "-"))

    headline = _html.escape(str(f.get("klas_en") if is_en else f.get("klas_ms") or ""))
    sub_note_txt = _html.escape(str((f.get("sub_note_en") if is_en else f.get("sub_note_ms")) or "").strip())
    sub_note_pdf_html = (
        f'<div style="font-size:7pt; font-weight:bold; color:#92400e; background-color:#fef3c7; border-left:3px solid #d97706; padding:2px 5px; margin-top:3px;">{sub_note_txt}</div>'
        if sub_note_txt
        else ""
    )
    color = str(f.get("color") or "#005BAC")
    score_lbl = _html.escape(str(f.get("primary_score_label_en") if is_en else f.get("primary_score_label_ms") or "TB TRIAGE SCORE"))
    score_disp = _html.escape(str(f.get("score_disp") or f.get("score_str") or "0.0%"))
    desc_html = _sanitize_pdf_text_tokens(_strip_inline_lang_html(str(f.get("desc_en") if is_en else f.get("desc_ms") or ""), lang=lang_code))

    ctr_disp = _html.escape(str(f.get("ctr_display_en") if is_en else f.get("ctr_display_ms") or "Not Computed"))
    ctr_pct_str = _html.escape(str(f.get("ctr_pct_str") or "-"))
    ctr_sub = _sanitize_pdf_text_tokens(str(f.get("ctr_status_en") if is_en else f.get("ctr_status_ms") or ""))
    ctr_col = str(f.get("ctr_color") or "#475569")
    ctr_bg = str(f.get("ctr_bg") or "#f8fafc")

    ppv_disp = _html.escape(str(f.get("ppv_display") or "0.0%"))
    prev_disp = _html.escape(str(f.get("prev_display") or "8.0%"))
    bayes_prof = _html.escape(str(f.get("bayes_profile_en") if is_en else f.get("bayes_profile_ms") or ""))
    platt_lbl = _html.escape(str((f.get("cal_sbar_lbl_en") if is_en else f.get("cal_sbar_lbl_ms")) or ("CALIBRATED TB (TEMP)" if is_en else "SKOR TB DIKALIBRASI (SUHU)")))
    platt_disp = _html.escape(str(f.get("platt_display") or "0.0%"))

    core_items = [
        ("CAVITATION" if is_en else "KAVITAS", f.get("cavitation_val", "-")),
        ("CONSOLIDATION" if is_en else "KONSOLIDASI", f.get("consolidation_val", "-")),
        ("FIBROSIS" if is_en else "FIBROSIS", f.get("fibrosis_val", "-")),
        ("EFFUSION" if is_en else "EFUSI PLEURA", f.get("effusion_val", "-")),
        ("SPN / NODULES" if is_en else "NODUL SPN", f.get("nodules_val", "-")),
    ]
    core_cells = "".join(
        f'<td style="background-color:#f8fafc; border:1px solid #cbd5e1; padding:3px; text-align:center;">'
        f'<div style="font-size:6pt; font-weight:bold; color:#475569;">{_html.escape(lbl)}</div>'
        f'<div style="font-size:8pt; font-weight:bold; color:#0f172a;">{_html.escape(str(val))}</div>'
        f'</td>'
        for lbl, val in core_items
    )

    mp_rows = list(f.get("mp_rows") or [])
    mp_table_html = ""
    if mp_rows:
        row1, row2 = mp_rows[:4], mp_rows[4:8]

        def _mp_td(item: Dict[str, Any]) -> str:
            lbl = _html.escape(str(item.get("lbl_en") if is_en else item.get("lbl_ms") or ""))
            val = float(item.get("val") or 0.0)
            if val >= 45.0:
                bg, bd, fg = "#fef2f2", "#fca5a5", "#991b1b"
            elif val >= 20.0:
                bg, bd, fg = "#fffbeb", "#fcd34d", "#92400e"
            else:
                bg, bd, fg = "#f8fafc", "#cbd5e1", "#334155"
            return (
                f'<td style="background-color:{bg}; border:1px solid {bd}; padding:3px 4px; font-size:6.8pt; color:{fg};">'
                f'<span style="font-weight:bold;">{lbl}:</span> <strong>{val:.1f}%</strong></td>'
            )

        tr1 = "<tr>" + "".join(_mp_td(x) for x in row1) + "</tr>" if row1 else ""
        tr2 = "<tr>" + "".join(_mp_td(x) for x in row2) + "</tr>" if row2 else ""
        mp_title = f"{mshort_esc} | {'8 CALIBRATED THORACIC PATHOLOGY CLASSES' if is_en else 'SARINGAN 8 KEADAAN PARU-PARU & DADA (DIKALIBRASI)'}"
        mp_table_html = (
            f'<div style="font-size:6.8pt; font-weight:bold; color:#005BAC; margin:5px 0 2px 0;">{mp_title}</div>'
            f'<table width="100%" cellspacing="2" cellpadding="2" style="width:100%; border-collapse:separate;">{tr1}{tr2}</table>'
        )

    withheld_str = _html.escape(", ".join(f.get("effective_withheld") or []))
    pilot_scope = (
        "<strong>Official Pilot Scope:</strong> PTB Triage + Emergency Pneumothorax (100% MO Review Required; secondary classes advisory). "
        f"<strong>Withheld:</strong> {withheld_str} (Absence of flag does NOT indicate normal)."
        if is_en
        else "<strong>Skop Pilot Rasmi:</strong> Triage PTB + Pneumotoraks Kecemasan (100% Semakan MO Wajib; kelas sekunder penasihat sahaja). "
        f"<strong>Kelas Tidak Aktif:</strong> {withheld_str} (Ketiadaan bendera bukan bermakna normal)."
    )

    logo_kkm = str(f.get("logo_kkm_src") or "")
    logo_pkdkn = str(f.get("logo_pkdkn_src") or "")
    logo_spectra = str(f.get("logo_spectra_src") or "")

    def _img_tag_if_data(src: str, width_pt: int, height_pt: int) -> str:
        s = src.strip()
        if s.startswith("data:image/"):
            return f'<img src="{_html.escape(s, quote=True)}" width="{width_pt}" height="{height_pt}" />'
        return ""

    logos_html = " ".join(x for x in (
        _img_tag_if_data(logo_kkm, 30, 30),
        _img_tag_if_data(logo_pkdkn, 42, 30),
        _img_tag_if_data(logo_spectra, 30, 30),
    ) if x)

    cxr_src = str(f.get("clean_b64") or "").strip()
    if cxr_src.startswith("data:image/"):
        cxr_img_tag = f'<img src="{_html.escape(cxr_src, quote=True)}" width="182" height="218" style="background-color:#0d1b2a; border:1px solid #cbd5e1;" />'
    else:
        cxr_img_tag = '<table width="182" height="190" style="background-color:#f1f5f9; border:1px solid #cbd5e1;"><tr><td align="center" valign="middle" style="color:#64748b; font-size:8pt;">[CHEST X-RAY]</td></tr></table>'
    cad_cap = _sanitize_pdf_text_tokens(str(f.get("cad_cap_en") if is_en else f.get("cad_cap_ms") or ""))

    findings_raw = _strip_inline_lang_html(f"<ul>{f.get('findings_li', '')}</ul>", lang=lang_code)
    val_status = _html.escape(str(f.get("val_en") if is_en else f.get("val_ms") or ""))
    imp_html = _sanitize_pdf_text_tokens(_strip_inline_lang_html(str(f.get("imp_en") if is_en else f.get("imp_ms") or ""), lang=lang_code))
    cad_html = _sanitize_pdf_text_tokens(_strip_inline_lang_html(str(f.get("cad_en") if is_en else f.get("cad_ms") or ""), lang=lang_code))
    nota_html = _sanitize_pdf_text_tokens(_strip_inline_lang_html(str(f.get("nota_en") if is_en else f.get("nota_ms") or ""), lang=lang_code))
    qw_html = _strip_inline_lang_html(str(f.get("quality_alert_html") or ""), lang=lang_code)

    banner_items = []
    for _b in (f.get("safety_banners") or []):
        _rid = _html.escape(str(_b.get("rule_id") or ""))
        if _rid.upper() == "FS-1":
            _rid = "JS-1"
        _is_emg = _b.get("severity") == "EMERGENCY"
        _bg = "#fef2f2" if _is_emg else "#fffbeb"
        _bd = "#dc2626" if _is_emg else "#d97706"
        _fg = "#991b1b" if _is_emg else "#92400e"
        _tag = "[EMERGENCY]" if _is_emg else "[ALERT]"
        _bt = _html.escape(str(_b.get("title_en") if is_en else _b.get("title_ms") or ""))
        _bx = _html.escape(str(_b.get("text_en") if is_en else _b.get("text_ms") or ""))
        banner_items.append(
            f'<div style="margin-top:3px; padding:4px 6px; background-color:{_bg}; border:1px solid {_bd}; color:{_fg}; font-size:7pt;">'
            f'<strong>{_tag} [{_rid}] {_bt}:</strong> {_bx}</div>'
        )
    if (f.get("safety_warning_en") or f.get("safety_warning")) and not (f.get("safety_banners")):
        _sw_txt = _html.escape(re.sub(r"^\s*\[(?:FS-1|JS-1)\]\s*", "", str(f.get("safety_warning_en") if is_en else f.get("safety_warning") or "").strip(), flags=re.IGNORECASE))
        banner_items.append(
            f'<div style="margin-top:3px; padding:4px 6px; background-color:#fef2f2; border:1px solid #dc2626; color:#991b1b; font-size:7pt;">'
            f'<strong>[ALERT] [JS-1] {"Clinical Safety Alert" if is_en else "Amaran Keselamatan"}:</strong> {_sw_txt}</div>'
        )
    safety_html = "".join(banner_items)

    lhi1 = _sanitize_pdf_text_tokens(_strip_inline_lang_html(str(f.get("lhi_stage1_en") if is_en else f.get("lhi_stage1_ms") or ""), lang=lang_code))
    lhi2 = _sanitize_pdf_text_tokens(_strip_inline_lang_html(str(f.get("lhi_stage2_en") if is_en else f.get("lhi_stage2_ms") or ""), lang=lang_code))
    lhi3 = _sanitize_pdf_text_tokens(_strip_inline_lang_html(str(f.get("lhi_stage3_en") if is_en else f.get("lhi_stage3_ms") or ""), lang=lang_code))
    is_ped = bool(f.get("is_pediatric"))
    disc_txt = _html.escape(CDSS_DISCLAIMER_EN if is_en else CDSS_DISCLAIMER_MS)

    mo_opts = [
        ("Concur with AI Triage" if is_en else "Setuju dengan Saringan AI"),
        ("MO Clinical Amendment" if is_en else "Pindaan Klinikal MO"),
        ("Order GeneXpert / Sputum AFB x3" if is_en else "Ujian GeneXpert / Kahak AFB x3"),
        ("Refer Physician / Respiratory Specialist" if is_en else "Rujuk Pakar Perubatan / Respiratori"),
        (("Refer Pediatric Specialist" if is_ped else "Order Tier 1 Spirometry / LDCT") if is_en else ("Rujuk Pakar Pediatrik" if is_ped else "Ujian Spirometri / Imbasan LDCT")),
        ("No Active TB Evidence - Follow-up" if is_en else "Tiada Tanda TB Aktif - Pantau Gejala"),
    ]
    _cb_cell = (
        '<td width="11" valign="middle" style="padding:1px 3px 1px 0;">'
        '<table cellspacing="0" cellpadding="0" style="width:8px; height:8px; border:1px solid #334155; background-color:#ffffff;"><tr><td></td></tr></table>'
        '</td>'
    )
    mo_grid = (
        '<table width="100%" cellspacing="0" cellpadding="1" style="width:100%; font-size:7pt; color:#0f172a;">'
        + f'<tr><td width="50%"><table cellspacing="0" cellpadding="0"><tr>{_cb_cell}<td>{_html.escape(mo_opts[0])}</td></tr></table></td><td width="50%"><table cellspacing="0" cellpadding="0"><tr>{_cb_cell}<td>{_html.escape(mo_opts[1])}</td></tr></table></td></tr>'
        + f'<tr><td><table cellspacing="0" cellpadding="0"><tr>{_cb_cell}<td>{_html.escape(mo_opts[2])}</td></tr></table></td><td><table cellspacing="0" cellpadding="0"><tr>{_cb_cell}<td>{_html.escape(mo_opts[3])}</td></tr></table></td></tr>'
        + f'<tr><td><table cellspacing="0" cellpadding="0"><tr>{_cb_cell}<td>{_html.escape(mo_opts[4])}</td></tr></table></td><td><table cellspacing="0" cellpadding="0"><tr>{_cb_cell}<td>{_html.escape(mo_opts[5])}</td></tr></table></td></tr>'
        + '</table>'
    )

    lhi_profile_row = ""
    if f.get("has_custom_lhi_profile"):
        lhi_profile_row = f"""
        <table width="100%" cellspacing="0" cellpadding="4" style="width:100%; margin-top:4px; border:1px solid #cbd5e1; background-color:#f8fafc; font-size:7pt; border-collapse:collapse;">
          <tr>
            <td width="25%" style="border:1px solid #e2e8f0;"><strong>{"LHI SETTING" if is_en else "LOKASI LHI"}</strong><br>{lhi_set}</td>
            <td width="25%" style="border:1px solid #e2e8f0;"><strong>{"SPIROMETRY" if is_en else "SPIROMETRI"}</strong><br>{spiro_txt}</td>
            <td width="25%" style="border:1px solid #e2e8f0;"><strong>{"RISK FACTORS" if is_en else "FAKTOR RISIKO"}</strong><br>{rf_txt}</td>
            <td width="25%" style="border:1px solid #e2e8f0;"><strong>{"SYMPTOMS" if is_en else "GEJALA"}</strong><br>{sym_txt}</td>
          </tr>
        </table>"""

    common_css = """
    <style>
      * { box-sizing: border-box; }
      body { font-family: Arial, Helvetica, sans-serif; color: #1e293b; font-size: 7.8pt; line-height: 1.25; margin: 0; padding: 0; }
      table { width: 100%; }
      ul { margin: 2px 0 2px 13px; padding: 0; }
      li { margin-bottom: 2px; }
      p { margin: 0 0 3px 0; }
    </style>"""

    page1_html = f"""<!DOCTYPE html>
<html lang="{lang_code}">
<head><meta charset="UTF-8" />{common_css}</head>
<body>
  <table width="100%" cellspacing="0" cellpadding="2" style="width:100%; border-bottom:2px solid #005BAC; margin-bottom:4px;">
    <tr>
      <td width="28%" valign="middle">{logos_html}</td>
      <td width="72%" align="right" valign="middle">
        <div style="font-size:6.8pt; font-weight:bold; color:#475569;">{"MINISTRY OF HEALTH MALAYSIA | WHA78.5" if is_en else "KEMENTERIAN KESIHATAN MALAYSIA | WHA78.5"}</div>
        <div style="font-size:11.5pt; font-weight:bold; color:#005BAC;">{"CHEST RADIOGRAPH (CXR) AI TRIAGE REPORT" if is_en else "LAPORAN SARINGAN X-RAY DADA (CXR) AI"}</div>
        <div style="font-size:7.2pt; font-weight:bold; color:#0f766e;">{"LUNG HEALTH INITIATIVE & TB SCREENING (2025-2030) | UNIT TIBI/KUSTA PKD KUALA NERUS" if is_en else "SARINGAN KESIHATAN PARU-PARU & TB (LHI 2025-2030) | UNIT TIBI/KUSTA PKD KUALA NERUS"}</div>
      </td>
    </tr>
  </table>

  <div style="background-color:#f0f7ff; border-left:3px solid #005BAC; padding:3px 6px; font-size:6.8pt; font-weight:bold; color:#005BAC; margin-bottom:4px;">
    "{MOTTO_PKDKN}" | MOH/K/EPI/88.26(BP)-e | {mv_esc}
  </div>

  <table width="100%" cellspacing="0" cellpadding="4" style="width:100%; border:1px solid #cbd5e1; background-color:#f8fafc; font-size:7.2pt; border-collapse:collapse;">
    <tr>
      <td width="24%" style="border:1px solid #e2e8f0;"><strong>{"PATIENT NAME" if is_en else "NAMA PESAKIT"}</strong><br>{p_name}</td>
      <td width="22%" style="border:1px solid #e2e8f0;"><strong>{"INDICATION" if is_en else "KATEGORI"}</strong><br>{p_cat}</td>
      <td width="18%" style="border:1px solid #e2e8f0;"><strong>{"AGE / SEX" if is_en else "UMUR / JANTINA"}</strong><br>{p_ag}</td>
      <td width="20%" style="border:1px solid #e2e8f0;"><strong>{"DATE / TIME" if is_en else "TARIKH / MASA"}</strong><br>{date_esc}</td>
      <td width="16%" style="border:1px solid #e2e8f0;"><strong>{"REF. NO." if is_en else "NO. RUJUKAN"}</strong><br><span style="color:#005BAC; font-weight:bold;">{ref_esc}</span></td>
    </tr>
  </table>
  {lhi_profile_row}

  <table width="100%" cellspacing="0" cellpadding="0" style="width:100%; margin-top:5px;">
    <tr>
      <td width="35%" valign="top" style="padding-right:7px;">
        {cxr_img_tag}
        <div style="font-size:6.6pt; color:#475569; margin-top:3px; line-height:1.22;">{cad_cap}</div>
      </td>
      <td width="65%" valign="top">
        <table width="100%" cellspacing="0" cellpadding="5" style="width:100%; background-color:#f8fafc; border:1.5px solid {color}; border-collapse:collapse;">
          <tr>
            <td width="73%" valign="middle">
              <div style="font-size:6.5pt; font-weight:bold; color:#475569;">{"AI TRIAGE CATEGORY" if is_en else "KLASIFIKASI SARINGAN AI"}</div>
              <div style="font-size:9.2pt; font-weight:bold; color:{color};">{headline}</div>
              {sub_note_pdf_html}
            </td>
            <td width="27%" align="right" valign="middle" style="border-left:1px solid #cbd5e1;">
              <div style="font-size:6pt; font-weight:bold; color:#475569;">{score_lbl}</div>
              <div style="font-size:14pt; font-weight:bold; color:{color};">{score_disp}</div>
            </td>
          </tr>
        </table>

        <div style="font-size:7.3pt; color:#334155; background-color:#f8fafc; border:1px solid #e2e8f0; padding:4px 5px; margin-top:4px;">
          {desc_html}
        </div>

        <table width="100%" cellspacing="2" cellpadding="3" style="width:100%; margin-top:4px; border-collapse:separate;">
          <tr>
            <td width="34%" style="background-color:{ctr_bg}; border:1px solid #cbd5e1;" valign="top">
              <div style="font-size:6pt; font-weight:bold; color:#475569;">{"CTR BIOMETRY" if is_en else "NISBAH JANTUNG (CTR)"}</div>
              <div style="font-size:8pt; font-weight:bold; color:{ctr_col};">{ctr_disp} ({ctr_pct_str})</div>
              <div style="font-size:6pt; color:#64748b;">{ctr_sub}</div>
            </td>
            <td width="33%" style="background-color:#f8fafc; border:1px solid #cbd5e1;" valign="top">
              <div style="font-size:6pt; font-weight:bold; color:#475569;">{"BAYES POST-TEST PPV" if is_en else "ANGGARAN PPV TB"}</div>
              <div style="font-size:8pt; font-weight:bold; color:#005BAC;">{ppv_disp}</div>
              <div style="font-size:6pt; color:#64748b;">{"Prior" if is_en else "Prevalens"} {prev_disp} | {bayes_prof}</div>
            </td>
            <td width="33%" style="background-color:#f8fafc; border:1px solid #cbd5e1;" valign="top">
              <div style="font-size:6pt; font-weight:bold; color:#475569;">{platt_lbl}</div>
              <div style="font-size:8pt; font-weight:bold; color:#0f172a;">{platt_disp}</div>
              <div style="font-size:6pt; color:#64748b;">{mshort_esc}</div>
            </td>
          </tr>
        </table>

        <table width="100%" cellspacing="2" cellpadding="2" style="width:100%; margin-top:4px; border-collapse:separate;">
          <tr>{core_cells}</tr>
        </table>

        {mp_table_html}

        <div style="margin-top:4px; padding:4px 5px; background-color:#eff6ff; border:1px solid #bfdbfe; font-size:6.5pt; color:#1e3a8a;">
          {pilot_scope}<br>
          <strong>[!] {"CDSS DISCLAIMER" if is_en else "PENAFIAN CDSS"}:</strong> {disc_txt}
        </div>
      </td>
    </tr>
  </table>

  <div style="margin-top:6px; border-top:1.5px solid #005BAC; padding-top:4px;">
    <div style="font-size:7.8pt; font-weight:bold; color:#005BAC; margin-bottom:2px;">{"CLINICAL IMPRESSION & IMAGE QA" if is_en else "RUMUSAN KLINIKAL & KUALITI IMEJ"}</div>
    <div style="font-size:7.3pt;"><strong>{"CXR Image Quality" if is_en else "Status Kualiti CXR"}:</strong> <em>{val_status}</em>. {imp_html}</div>
    {qw_html}
    {safety_html}
  </div>
</body>
</html>"""

    page2_html = f"""<!DOCTYPE html>
<html lang="{lang_code}">
<head><meta charset="UTF-8" />{common_css}</head>
<body>
  <table width="100%" cellspacing="0" cellpadding="4" style="width:100%; border-bottom:2px solid #005BAC; background-color:#f8fafc; margin-bottom:6px; font-size:7.3pt;">
    <tr>
      <td width="55%" style="font-weight:bold; color:#005BAC;">SPECTRA AI-TB · {mshort_esc} · {"CONTINUATION PAGE 2/2" if is_en else "SAMBUNGAN HALAMAN 2/2"}</td>
      <td width="45%" align="right"><strong>{p_name}</strong> | <strong>{ref_esc}</strong> | {date_esc}</td>
    </tr>
  </table>

  <table width="100%" cellspacing="0" cellpadding="0" style="width:100%;">
    <tr>
      <td width="52%" valign="top" style="padding-right:8px;">
        <div style="font-size:8pt; font-weight:bold; color:#005BAC; border-bottom:1px solid #cbd5e1; padding-bottom:2px; margin-bottom:4px;">
          {"RADIOLOGICAL FINDINGS (CXR)" if is_en else "PENEMUAN RADIOLOGI (X-RAY DADA)"}
        </div>
        <div style="font-size:7.2pt; color:#1e293b;">{findings_raw}</div>
      </td>
      <td width="48%" valign="top">
        <div style="font-size:8pt; font-weight:bold; color:#005BAC; border-bottom:1px solid #cbd5e1; padding-bottom:2px; margin-bottom:4px;">
          {"CLINICAL MANAGEMENT RECOMMENDATION" if is_en else "CADANGAN TINDAKAN KLINIKAL"}
        </div>
        <div style="background-color:#f0f7ff; border:1px solid #bfdbfe; padding:5px 7px; font-size:7.2pt; color:#1e40af;">{cad_html}</div>
        <div style="font-size:7.8pt; font-weight:bold; color:#005BAC; border-bottom:1px solid #cbd5e1; padding-bottom:2px; margin:6px 0 3px 0;">
          {"CLINICAL GOVERNANCE NOTE" if is_en else "NOTA RUJUKAN KLINIKAL"}
        </div>
        <div style="font-size:7.2pt; font-style:italic; color:#475569;">{nota_html}</div>
      </td>
    </tr>
  </table>

  <div style="margin-top:7px; border:1px solid #0d9488; background-color:#f0fdfa; padding:5px 7px;">
    <div style="font-size:7.6pt; font-weight:bold; color:#0f766e; margin-bottom:3px;">
      {"INTEGRATED 3-TIER LHI CARE PATHWAY (MALAYSIA 2025-2030 | WHA78.5)" if is_en else "LALUAN INTEGRASI & SARINGAN 3 PERINGKAT (LHI MALAYSIA 2025-2030 | WHA78.5)"}
    </div>
    <table width="100%" cellspacing="3" cellpadding="4" style="width:100%; border-collapse:separate;">
      <tr>
        <td width="33%" style="background-color:#ffffff; border:1px solid #99f6e4; font-size:6.8pt;" valign="top">
          <div style="font-weight:bold; color:#0f766e; margin-bottom:2px;">{"TIER 1: SCREENING & PREVENTION" if is_en else "FASA 1: SARINGAN & PENCEGAHAN"}</div>
          {lhi1}
        </td>
        <td width="33%" style="background-color:#ffffff; border:1px solid #99f6e4; font-size:6.8pt;" valign="top">
          <div style="font-weight:bold; color:#0f766e; margin-bottom:2px;">{"TIER 2-3: MOLECULAR TRIAGE" if is_en else "FASA 2: UJIAN PENGESAHAN"}</div>
          {lhi2}
        </td>
        <td width="34%" style="background-color:#ffffff; border:1px solid #99f6e4; font-size:6.8pt;" valign="top">
          <div style="font-weight:bold; color:#0f766e; margin-bottom:2px;">{"MANAGEMENT & ESCALATION" if is_en else "FASA 3: RAWATAN & RUJUKAN"}</div>
          {lhi3}
        </td>
      </tr>
    </table>
  </div>

  <div style="margin-top:7px; border:1.5px solid #94a3b8; background-color:#ffffff; padding:5px 7px;">
    <div style="font-size:7.6pt; font-weight:bold; color:#0f172a; margin-bottom:3px;">
      {"MEDICAL OFFICER (MO) CLINICAL VERIFICATION & SIGN-OFF" if is_en else "PENGESAHAN & TINDAKAN KLINIKAL PEGAWAI PERUBATAN (MO SIGN-OFF)"}
    </div>
    <table width="100%" cellspacing="0" cellpadding="0" style="width:100%;">
      <tr>
        <td width="62%" valign="top" style="padding-right:8px;">
          {mo_grid}
          <div style="font-size:6.8pt; font-weight:bold; color:#64748b; margin-top:4px;">{"MEDICAL OFFICER CLINICAL NOTES:" if is_en else "CATATAN KLINIKAL PEGAWAI PERUBATAN:"}</div>
          <div style="border-bottom:1px dotted #94a3b8; height:12px;"></div>
          <div style="border-bottom:1px dotted #94a3b8; height:12px;"></div>
        </td>
        <td width="38%" valign="top" style="border:1px dashed #94a3b8; background-color:#f8fafc; padding:5px;">
          <div style="font-size:6.8pt; font-weight:bold; color:#475569;">{"SIGNATURE, NAME, MMC REG. NO. & OFFICIAL STAMP:" if is_en else "TANDATANGAN, NAMA, NO. MMC & COP RASMI KKM:"}</div>
          <div style="height:36px;"></div>
          <div style="border-top:1px solid #cbd5e1; padding-top:3px; font-size:6.8pt; color:#64748b;">
            {"Date & Time Reviewed: ______________________" if is_en else "Tarikh & Masa Semakan: ______________________"}
          </div>
        </td>
      </tr>
    </table>
  </div>

  <table width="100%" cellspacing="0" cellpadding="0" style="width:100%; margin-top:7px; border-top:1.5px solid #cbd5e1; padding-top:4px; font-size:6.8pt; color:#475569;">
    <tr>
      <td width="68%">
        {"Generated by" if is_en else "Dijana oleh"} <strong>SPECTRA AI-TB</strong> · {mv_esc}<br>
        {"Document ID" if is_en else "ID Dokumen"}: {doc_esc} | {"Ref No." if is_en else "No. Rujukan"}: {ref_esc}
      </td>
      <td width="32%" align="right" style="font-weight:bold; color:#005BAC;">
        DIGITALLY VERIFIED · PKDKN
      </td>
    </tr>
  </table>
  <div style="margin-top:3px; font-size:6.6pt; color:#64748b; text-align:center;">
    <strong>[!]</strong> {disc_txt}<br>
    [KKM] {"TB & LEPROSY CONTROL UNIT, KUALA NERUS DISTRICT HEALTH OFFICE · MINISTRY OF HEALTH MALAYSIA" if is_en else "UNIT TIBI & KUSTA, PEJABAT KESIHATAN DAERAH KUALA NERUS · KEMENTERIAN KESIHATAN MALAYSIA"}<br>
    <span style="color:#005BAC; font-style:italic;">"{MOTTO_PKDKN}"</span>
  </div>
</body>
</html>"""

    return page1_html, page2_html


def render_official_report_pdf_bytes(
    report_html: str = "",
    ref_id: str = "",
    lang: str = "en",
) -> bytes:
    """Render official SPECTRA-LHI clinical report directly into A4 PDF bytes (`%PDF-`) via WeasyPrint."""
    lang_code = _norm_lang(lang)
    wp_html = ""
    pages_html: Optional[Tuple[str, str]] = None
    if ref_id and str(ref_id).strip():
        rec = REPORT_STORE.get(ref_id)
        if isinstance(rec, dict) and isinstance(rec.get("pdf_fields"), dict):
            wp_html = _build_weasyprint_report_html(lang_code, rec["pdf_fields"])
    if not wp_html:
        stripped = _strip_report_lang_html(report_html, lang=lang_code, ref_id=ref_id)
        wp_html = stripped.replace(
            "</head>",
            "<style>@page { size: A4 portrait; margin: 7mm 9mm; } .no-print { display: none !important; }</style></head>",
            1,
        ) if "</head>" in stripped else stripped

    try:
        _ensure_weasyprint_dlls()
        import weasyprint  # type: ignore

        with _PDF_RENDER_LOCK:
            pdf_bytes = weasyprint.HTML(string=wp_html).write_pdf()
        if isinstance(pdf_bytes, (bytes, bytearray)) and bytes(pdf_bytes).startswith(b"%PDF-"):
            return bytes(pdf_bytes)
    except Exception as pdf_err:
        logger.warning("WeasyPrint rendering fallback triggered: %s", pdf_err)

    # Pure-Python %PDF-1.4 emergency fallback only if WeasyPrint is unavailable
    raw_fallback_html = wp_html or ("\n".join(pages_html) if pages_html else "")
    clean_fallback_parser = _ReportHtmlStripper(
        drop_cls="i18n-ms" if lang_code == "en" else "i18n-en",
        drop_styles=True,
    )
    try:
        clean_fallback_parser.feed(raw_fallback_html)
        clean_fallback_parser.close()
        body_only = clean_fallback_parser.get_html()
    except Exception:
        body_only = re.sub(r"<(head|style|script)\b[^>]*>.*?</\1>", " ", raw_fallback_html, flags=re.IGNORECASE | re.DOTALL)
    plain_txt = re.sub(r"<[^>]+>", " ", body_only)
    plain_txt = _html.unescape(re.sub(r"\s+", " ", plain_txt)).strip()
    safe_ref = re.sub(r"[^A-Za-z0-9_-]", "", ref_id or "REF-00000000") or "REF-00000000"
    lines = [f"SPECTRA AI-TB Official Clinical Report ({safe_ref})"]
    for i in range(0, min(len(plain_txt), 2400), 88):
        lines.append(plain_txt[i : i + 88])
    esc_cmds = ["BT", "/F1 10 Tf", "50 780 Td", "14 TL"]
    for ln in lines[:42]:
        esc = ln.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        esc = esc.encode("latin-1", "replace").decode("latin-1")
        esc_cmds.append(f"({esc}) Tj T*")
    esc_cmds.append("ET")
    stream = "\n".join(esc_cmds).encode("latin-1")
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream)} >> stream\n".encode("ascii") + stream + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
    return bytes(out)



def _get_logo_src(filename: str, fallback_url: str, target_height: int = 140) -> str:
    """
    Memuatkan fail logo dari frontend/src/assets sebagai Data URL Base64 supaya
    laporan HTML yang dibuka melalui blob: URL atau disimpan secara luar talian
    tetap memaparkan logo rasmi dengan jelas. Jika tiada, gunakan URL Imgur.
    """
    if filename in _LOGO_CACHE:
        return _LOGO_CACHE[filename]

    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(base_dir, "frontend", "src", "assets", filename),
        os.path.join(base_dir, "..", "frontend", "src", "assets", filename),
    ]
    for path in candidates:
        if os.path.isfile(path):
            try:
                if Image is not None:
                    with Image.open(path) as im:
                        w = int(im.width * (target_height / max(1, im.height)))
                        im_small = im.resize((w, target_height), Image.Resampling.LANCZOS)
                        buf = io.BytesIO()
                        im_small.save(buf, format="PNG", optimize=True)
                        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                        data_url = f"data:image/png;base64,{b64}"
                        _LOGO_CACHE[filename] = data_url
                        return data_url
                with open(path, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode("ascii")
                    data_url = f"data:image/png;base64,{b64}"
                    _LOGO_CACHE[filename] = data_url
                    return data_url
            except Exception:
                pass

    return fallback_url


def _bi(ms_html: str, en_html: str) -> str:
    """Membungkus kandungan dwibahasa (.i18n-ms / .i18n-en) dalam satu nod DOM."""
    return f'<span class="i18n-ms">{ms_html}</span><span class="i18n-en">{en_html}</span>'


def _html_math(text: str) -> str:
    """Menukar pengendali perbandingan ASCII/Unicode kepada entiti HTML kalis-PDF (.math-op)."""
    out = str(text or "")
    out = out.replace("≤", '<span class="math-op">&le;</span>').replace("<=", '<span class="math-op">&le;</span>')
    out = out.replace("≥", '<span class="math-op">&gt;=</span>').replace(">=", '<span class="math-op">&gt;=</span>')
    return out


def _norm_lang(lang: Optional[str]) -> str:
    return "en" if str(lang or "ms").strip().lower().startswith("en") else "ms"


def _tr_gender(val: str) -> tuple[str, str]:
    v = (val or "—").strip()
    low = v.lower()
    if low in ("—", "", "-", "tidak dinyatakan", "not specified"):
        return ("—", "—")
    if "perempuan" in low or low == "female" or low == "f":
        return ("Perempuan", "Female")
    if "lelaki" in low or low == "male" or low == "m":
        return ("Lelaki", "Male")
    return (v, v)


def _tr_age(val: str) -> tuple[str, str]:
    v = (val or "—").strip()
    if v in ("—", "", "-"):
        return ("—", "—")
    ms_v = v.replace("Years", "Tahun").replace("years", "Tahun")
    en_v = v.replace("Tahun", "Years").replace("tahun", "Years")
    return (ms_v, en_v)


def _parse_age_years(val: Optional[str]) -> Optional[float]:
    """Menguraikan rentetan umur pesakit (tahun/bulan/minggu/hari) kepada nilai angka tahun."""
    s = str(val or "").strip().lower()
    if not s or s in ("—", "-", "n/a", "tiada"):
        return None
    m = re.search(r"(\d+(?:\.\d+)?)", s)
    if not m:
        return None
    num = float(m.group(1))
    if num < 0:
        return None
    if any(tok in s for tok in ("hari", "day")):
        return num / 365.0
    if any(tok in s for tok in ("minggu", "week", "wk")):
        return num / 52.0
    if any(tok in s for tok in ("bulan", "bln", "month", "mo", "mth")) or (re.search(r"^\d+\s*m$", s) and num <= 24):
        return num / 12.0
    return num


def _tr_category(val: str) -> tuple[str, str]:
    v = (val or "").strip()
    low = v.lower()
    if not v or "contact" in low:
        return ("Saringan Kontak Rapat TB (Contact Tracing)", "Close TB Contact Tracing")
    if "acd" in low or "symptomatic" in low or "bergejala" in low:
        return ("Pengesanan Kes Aktif (ACD) / Kes Bergejala", "Active Case Detection (ACD) / Symptomatic")
    if "nhsi" in low:
        return ("Saringan Kesihatan Kebangsaan (NHSI)", "NHSI Routine Health Screening")
    if "ltbi" in low or "rentan" in low:
        return ("Saringan Tibi Laten (LTBI) / Berisiko Tinggi", "LTBI / High-Risk Screening")
    if "occupational" in low or "pekerjaan" in low or "perokok" in low or "smoker" in low:
        return ("Saringan Pekerjaan Berisiko / Perokok", "Occupational / Smoker Screening")
    return (v, v)


def _tr_lhi_setting(val: str) -> tuple[str, str]:
    v = (val or "").strip()
    low = v.lower()
    if "workplace" in low or "kerja" in low or "industri" in low or "perkeso" in low:
        return ("Tempat Kerja Berisiko Tinggi (Industri / Swasta)", "High-Risk Workplace (Industrial / Occupational)")
    if "outreach" in low or "komuniti" in low or "rural" in low or "mobile" in low:
        return ("Program Komuniti / Lapangan (Outreach / B40)", "Community Outreach (Mobile / Rural)")
    if "contact" in low or "kontak" in low:
        return ("Pengesanan Kontak Tibi Rapat", "Close TB Contact Tracing")
    return ("Fasiliti Kesihatan (Klinik Kesihatan / Hospital / NHSI)", "Health Facility (Clinic / Hospital / NHSI)")


def _tr_spirometry(val: str) -> tuple[str, str]:
    v = (val or "").strip()
    low = v.lower()
    if "obstruk" in low:
        return ("Corak Obstruktif (COPD / Asma)", "Obstructive Pattern (COPD / Asthma)")
    if "restrik" in low or "restrict" in low or "lain" in low:
        return ("Corak Restriktif / Lain-lain", "Restrictive / Mixed Pattern")
    if "normal" in low:
        return ("Normal (FEV1/FVC >= 0.70)", "Normal (FEV1/FVC >= 0.70)")
    return ("Belum Dijalankan (Saringan Disyorkan)", "Not Performed (Screening Indicated)")


def _tr_risk_factor(val: str) -> tuple[str, str]:
    low = val.lower()
    if "merokok" in low or "vape" in low or "smok" in low or "tobacco" in low:
        return ("Merokok / Vape (Akta 852)", "Tobacco / Vape Use (Act 852)")
    if "pekerjaan" in low or "silika" in low or "occupational" in low:
        return ("Pendedahan Pekerjaan (Silika / Asbestos / Kimia / Diesel)", "Occupational Exposure (Silica / Asbestos / Fumes)")
    if "alam" in low or "udara" in low or "biomass" in low or "environmental" in low:
        return ("Pendedahan Pencemaran Udara / Asap Dapur (Biomass)", "Environmental Pollution / Biomass Smoke Exposure")
    if "komorbid" in low or "rentan" in low or "warga emas" in low or "comorbid" in low:
        return ("Pesakit Komorbid / Berisiko Tinggi (Warga Emas / DM / COPD / Asma)", "Vulnerable / Comorbid Host (Elderly / DM / COPD / Asthma)")
    return (val, val)


def _tr_symptom(val: str) -> tuple[str, str]:
    low = val.lower()
    if "batuk" in low or "cough" in low:
        if "darah" in low or "hemoptisis" in low or "haemoptysis" in low:
            return ("Batuk Berdarah (Hemoptisis)", "Haemoptysis")
        return ("Batuk >= 2 Minggu", "Persistent Cough >= 2 Weeks")
    if "hemoptisis" in low or "haemoptysis" in low or "darah" in low:
        return ("Batuk Berdarah (Hemoptisis)", "Haemoptysis")
    if "demam" in low or "peluh" in low or "susut" in low or "night" in low or "weight" in low:
        return ("Demam / Berpeluh Malam / Susut Berat Badan", "Night Sweats / Unexplained Weight Loss")
    if "sesak" in low or "wheez" in low or "dyspnoea" in low:
        return ("Sesak Nafas / Nafas Berbunyi (Wheezing)", "Dyspnoea / Wheezing")
    return (val, val)


def _tr_validation(val: str) -> tuple[str, str]:
    v = (val or "").strip()
    low = v.lower()
    if not v or low in ("sah", "valid", "valid cxr") or "memuaskan" in low or "adequate" in low:
        return ("CXR Sah — Kualiti Memuaskan", "Valid Thoracic Radiograph — Adequate Quality")
    if "moir" in low and ("ecg" in low or "wayar" in low):
        return ("Kualiti Kurang Jelas / Perlu Ulang (Foto Skrin & Wayar ECG)", "Suboptimal / Repeat Advised (Monitor Photo & ECG Leads)")
    if "moir" in low or "monitor" in low or "skrin" in low:
        return ("Kualiti Kurang Jelas / Perlu Ulang (Foto Skrin Monitor)", "Suboptimal / Repeat Advised (Monitor Photo / Moire)")
    if "ecg" in low or "wayar" in low or "artifak" in low or "artifact" in low:
        return ("Kualiti Kurang Jelas (Wayar / Elektrod ECG Dikesan)", "Suboptimal Quality (External ECG Leads Detected)")
    return (v, v)


def generate_tb_report(
    patient_name: str = "Tidak Dinyatakan",
    patient_age: str = "—",
    patient_gender: str = "—",
    patient_category: str = "Contact Tracing",
    validation_result: str = "Valid CXR",
    tb_prediction_percentage: float = 0.0,
    xray_image_b64: Optional[str] = None,
    original_xray_b64: Optional[str] = None,
    detail_scores: Optional[Dict[str, float]] = None,
    lhi_setting: str = "Health Facility (Klinik Kesihatan / Hospital / NHSI)",
    risk_factors: Optional[list] = None,
    symptoms: Optional[list] = None,
    spirometry_status: str = "Belum Dilakukan (Saringan Disyorkan)",
    quality_warning: str = "",
    model_version: str = "SPECTRA-LHI v2.1.1 (ConvNeXt-Tiny 512px)",
    ctr_value: Optional[float] = None,
    bayes_info: Optional[Dict[str, Any]] = None,
    spectra_v2: Optional[Dict[str, Any]] = None,
    lang: str = "ms",
    quality_warning_en: str = "",
    safety_warning: str = "",
    safety_warning_en: str = "",
    detected_zones: Optional[list] = None,
    safety_eval: Optional[Dict[str, Any]] = None,
    ref_id_override: Optional[str] = None,
    owner_user_id: Optional[str] = None,
) -> str:
    """
    Menjana laporan saringan Chest X-Ray (CXR) dwibahasa (BM Rasmi KKM & Medical English)
    dalam format HTML rasmi Unit Tibi/Kusta, Pejabat Kesihatan Daerah Kuala Nerus (KKM),
    selaras dengan National Strategic Plan for Lung Health Initiative (LHI) Malaysia 2025–2030
    (MOH/K/EPI/88.26(BP)-e · WHA78.5).
    """
    lang_code = _norm_lang(lang)
    current_date = datetime.datetime.now(_MY_TZ).strftime("%d/%m/%Y | %I:%M %p MYT")

    report_uuid, gen_ref_id = _generate_unique_ref_id()
    ref_id = str(ref_id_override).strip() if (ref_id_override and str(ref_id_override).strip()) else gen_ref_id
    if ref_id_override:
        with _REF_LOCK:
            _ISSUED_REF_IDS.add(ref_id)

    score_val = max(0.0, min(100.0, round(float(tb_prediction_percentage), 1)))
    score = max(0.0, min(100.0, score_val))

    _name_raw = str(patient_name or "").strip()
    if _name_raw.upper() in (
        "",
        "TBA",
        "N/A",
        "NONE",
        "-",
        "—",
        "NOT PROVIDED",
        "TIADA MAKLUMAT",
        "TIDAK DINYATAKAN",
        "NOT SPECIFIED",
    ):
        patient_name_ms = "Tidak Dinyatakan"
        patient_name_en = "Not Provided"
    else:
        patient_name_ms = _name_raw
        patient_name_en = _name_raw

    if not patient_category or patient_category.strip().lower() == "contact":
        patient_category = "Contact Tracing"
    if not patient_age or not str(patient_age).strip():
        patient_age = "—"
    if not patient_gender or not str(patient_gender).strip():
        patient_gender = "—"

    cat_ms, cat_en = _tr_category(patient_category)
    age_ms, age_en = _tr_age(str(patient_age))
    gen_ms, gen_en = _tr_gender(str(patient_gender))

    # ─── Paparan demografi ────────────────────────────────────────────────────
    if age_ms != "—" and gen_ms != "—":
        age_gender_ms = f"{age_ms} / {gen_ms}"
        age_gender_en = f"{age_en} / {gen_en}"
    elif age_ms != "—":
        age_gender_ms = age_ms
        age_gender_en = age_en
    elif gen_ms != "—":
        age_gender_ms = gen_ms
        age_gender_en = gen_en
    else:
        age_gender_ms = "—"
        age_gender_en = "—"

    # ─── Single Source of Truth (tiada override buatan ke atas skor AI pelayan) ───
    _sv2 = spectra_v2 if isinstance(spectra_v2, dict) else {}
    _suppressed_rep = _resolve_suppressed_classes(_sv2, model_version=model_version)
    _is_v2_2_rep = _is_v2_2_context(_sv2, model_version=model_version) or ("suppressed_uncalibrated_classes" in _sv2)
    _is_v2_6_rep_early = _is_v2_6_context(_sv2, model_version=model_version)
    active_pneumo_thr_rep = float(
        _sv2.get("banner_threshold_pneumo_pct")
        if _sv2.get("banner_threshold_pneumo_pct") is not None
        else (_LOCKED_PNEUMO_BANNER_V2_6 if _is_v2_6_rep_early else (BANNER_THRESHOLD_PNEUMO if _is_v2_2_rep else 20.0))
    )

    _supported_pct_raw = _sv2.get("supported_classes_pct") if isinstance(_sv2.get("supported_classes_pct"), dict) else {}
    _supported_pct = {k: v for k, v in _supported_pct_raw.items() if k not in _suppressed_rep}
    _cal_canon = _sv2.get("calibrated_scores_pct") if isinstance(_sv2.get("calibrated_scores_pct"), dict) else {}
    _ds_init = dict(detail_scores or {})
    if "TB_ACT_CAVITATION" in _suppressed_rep:
        _ds_init["cavitation"] = None
    if "TB_ACT_MILIARY" in _suppressed_rep:
        _ds_init["miliary"] = None
    if _is_v2_6_rep_early:
        _fib_canon_raw = float(_cal_canon.get("TB_INACT_FIBROSIS", _supported_pct.get("TB_INACT_FIBROSIS", _ds_init.get("fibrosis", 0.0))) or 0.0)
        _ild_canon_raw = 0.0 if "ILD_RETICULAR" in _suppressed_rep else float(_supported_pct.get("ILD_RETICULAR", 0.0) or 0.0)
        _fib_unified_init = 0.0 if "TB_INACT_FIBROSIS" in _suppressed_rep else round(max(_fib_canon_raw, _ild_canon_raw), 1)
        _ds_init["fibrosis"] = _fib_unified_init
        if "TB_INACT_FIBROSIS" in _supported_pct:
            _supported_pct["TB_INACT_FIBROSIS"] = _fib_unified_init
        if "TB_ACT_CONSOLIDATION" in _cal_canon and "TB_ACT_CONSOLIDATION" not in _suppressed_rep:
            _ds_init["consolidation"] = round(float(_cal_canon["TB_ACT_CONSOLIDATION"] or 0.0), 1)
        if "CA_SPN_NODULE" in _cal_canon and "CA_SPN_NODULE" not in _suppressed_rep:
            _ds_init["nodules"] = round(float(_cal_canon["CA_SPN_NODULE"] or 0.0), 1)
        if "PLEURA_EFFUSION" in _cal_canon:
            _ds_init["effusion"] = round(float(_cal_canon["PLEURA_EFFUSION"] or 0.0), 1)
    eff_score = float(_ds_init.get("effusion", 0.0) or 0.0)
    con_score = 0.0 if "TB_ACT_CONSOLIDATION" in _suppressed_rep else float(_ds_init.get("consolidation", 0.0) or 0.0)
    cav_score = 0.0 if "TB_ACT_CAVITATION" in _suppressed_rep else float(_ds_init.get("cavitation", 0.0) or 0.0)
    score_str = f"{score:.1f}%"

    _nod_score = 0.0 if "CA_SPN_NODULE" in _suppressed_rep else float(_ds_init.get("nodules", 0.0) or 0.0)
    _fib_score = 0.0 if "TB_INACT_FIBROSIS" in _suppressed_rep else float(_ds_init.get("fibrosis", 0.0) or 0.0)
    _rps = _sv2.get("raw_pathology_summary") if isinstance(_sv2.get("raw_pathology_summary"), dict) else {}
    _bi_map = bayes_info if isinstance(bayes_info, dict) else {}
    _ppv_raw = _bi_map.get("posterior_ppv_pct")
    _platt_raw = _bi_map.get("platt_balanced_pct")
    _prev_raw = _bi_map.get("assumed_prevalence_pct")

    _pneumo_pct = 0.0 if "CRIT_PNEUMOTHORAX" in _suppressed_rep else float(_supported_pct.get("CRIT_PNEUMOTHORAX", 0.0) or 0.0)
    _spn_pct = 0.0 if "CA_SPN_NODULE" in _suppressed_rep else float(_supported_pct.get("CA_SPN_NODULE", 0.0) or 0.0)
    _mass_pct = 0.0 if "CA_MASS" in _suppressed_rep else float(_supported_pct.get("CA_MASS", 0.0) or 0.0)
    _mass_sig_pct = 0.0 if "CA_MASS" in _suppressed_rep else float((_rps.get("CA_MASS") or {}).get("sigmoid", 0.0) or 0.0) * 100.0
    _hyper_pct = 0.0 if "AIR_HYPERINFLATION" in _suppressed_rep else float(_supported_pct.get("AIR_HYPERINFLATION", 0.0) or 0.0)
    _infiltrate_pct = 0.0 if "TB_ACT_INFILTRATE" in _suppressed_rep else float(_supported_pct.get("TB_ACT_INFILTRATE", 0.0) or 0.0)
    _miliary_pct = 0.0 if "TB_ACT_MILIARY" in _suppressed_rep else float(_supported_pct.get("TB_ACT_MILIARY", _sv2.get("miliary_pct", _ds_init.get("miliary", 0.0))) or 0.0)
    _med_pct = 0.0 if "CA_MEDIASTINAL_WIDENING" in _suppressed_rep else float(_supported_pct.get("CA_MEDIASTINAL_WIDENING", 0.0) or 0.0)
    _hilar_pct = 0.0 if "TB_ACT_HILAR_ADENOPATHY" in _suppressed_rep else float(_supported_pct.get("TB_ACT_HILAR_ADENOPATHY", 0.0) or 0.0)
    _ild_pct = 0.0 if "ILD_RETICULAR" in _suppressed_rep else float(_supported_pct.get("ILD_RETICULAR", 0.0) or 0.0)
    _calc_pct = 0.0 if "TB_INACT_CALCIFICATION" in _suppressed_rep else float(_supported_pct.get("TB_INACT_CALCIFICATION", 0.0) or 0.0)
    _eff_r_raw = _sv2.get("right_effusion_pct", _supported_pct.get("PLEURA_EFFUSION_RIGHT", _ds_init.get("right_effusion")))
    _eff_l_raw = _sv2.get("left_effusion_pct", _supported_pct.get("PLEURA_EFFUSION_LEFT", _ds_init.get("left_effusion")))
    _eff_r_pct = float(_eff_r_raw or 0.0)
    _eff_l_pct = float(_eff_l_raw or 0.0)

    # Task 1 (KL-1 / ZK-3): Sekat penjanaan laporan serta-merta jika skor efusi bercanggah > 2.0 mata
    if _eff_r_raw is not None or _eff_l_raw is not None:
        validate_effusion_consistency(eff_score, _eff_r_raw, _eff_l_raw)

    _rule_eval = safety_eval if isinstance(safety_eval, dict) else evaluate_clinical_safety_rules(
        tb_prediction_percentage=score,
        detail_scores=_ds_init,
        spectra_v2=_sv2,
        ctr_value=ctr_value,
        validation_result=validation_result,
        detected_zones=detected_zones,
        patient_age=patient_age,
        risk_factors=risk_factors,
        symptoms=symptoms,
        quality_warning=quality_warning,
        quality_warning_en=quality_warning_en,
    )
    if _rule_eval.get("report_blocked"):
        raise EffusionConsistencyError(_rule_eval.get("block_reason") or "Report blocked due to KL-1 effusion contradiction.")

    _safety_banners = list(_rule_eval.get("safety_banners") or [])
    _triggered_rules = list(_rule_eval.get("triggered_rules") or [])
    _has_emergency_banner = bool(_rule_eval.get("has_emergency_banner"))
    _has_rule_banner = bool(_rule_eval.get("has_safety_banner"))
    _mass_compartment = str(_rule_eval.get("mass_anatomical_compartment") or ANATOMICAL_COMPARTMENT_PARENCHYMAL)
    _is_mediastinal_mass = _mass_compartment == ANATOMICAL_COMPARTMENT_MEDIASTINAL_HILAR
    _asym_flag = bool(
        _sv2.get("hemithorax_asymmetry_detected")
        or ("BS-2b" in _triggered_rules)
        or ("BS-2" in _triggered_rules)
    )

    has_cardio_cls = "CARDIO_CARDIOMEGALY" in _supported_pct
    _cardio_pct = float(_supported_pct.get("CARDIO_CARDIOMEGALY", _sv2.get("cardiomegaly_pct", 0.0)) or 0.0)
    _neural_prob_pct = (
        float(_sv2.get("neural_tb_prob")) * 100.0
        if _sv2.get("neural_tb_prob") is not None
        else None
    )
    _inf_rep_fallback = _infiltrate_pct if ("TB_ACT_INFILTRATE" in _supported_pct) else None
    _tb_cal_pct = _first_num(_sv2.get("neural_tb_pct"), _neural_prob_pct, _platt_raw, _inf_rep_fallback, score)

    age_years = _parse_age_years(str(patient_age))
    is_infant = bool(age_years is not None and age_years < 1.0)
    is_pediatric = bool(age_years is not None and age_years < 18.0)
    is_young_child = bool(age_years is not None and age_years < 5.0)
    ctr_limit = 0.60 if is_infant else (0.55 if is_pediatric else 0.50)

    rf_raw_list = [str(x).strip() for x in (risk_factors or []) if str(x).strip()]
    sym_raw_list = [str(x).strip() for x in (symptoms or []) if str(x).strip()]
    _has_smoke_occ = any(any(k in r.lower() for k in ("merokok", "pekerjaan", "smok", "occupational", "tobacco")) for r in rf_raw_list)
    _has_symptoms = bool(sym_raw_list)

    if ctr_value is None:
        ctr_value = _sv2.get("ctr")
    try:
        ctr_num: Optional[float] = float(ctr_value) if ctr_value is not None else None
    except (TypeError, ValueError):
        ctr_num = None
    if ctr_num is not None and ctr_num <= 0.0:
        ctr_num = None
    ctr_valid_flag = bool(_sv2.get("ctr_valid", ctr_num is not None and 0.25 <= ctr_num <= 0.80))

    # Fix 4: Guardrail CTR pada efusi pleura >= 50% atau asimetri kontur paru-paru unilateral
    _seg_cov = _sv2.get("seg_coverage") if isinstance(_sv2.get("seg_coverage"), dict) else {}
    _r_cov = float(_seg_cov.get("right_lung", 0.0) or 0.0)
    _l_cov = float(_seg_cov.get("left_lung", 0.0) or 0.0)
    _sym_cov = (min(_r_cov, _l_cov) / max(_r_cov, _l_cov, 1e-4)) if (_r_cov > 0.0 and _l_cov > 0.0) else 1.0
    if max(_eff_r_pct, _eff_l_pct) >= 50.0 or (_r_cov > 0.0 and _l_cov > 0.0 and (_sym_cov < 0.55 or (eff_score >= 50.0 and _sym_cov < 0.65))):
        ctr_valid_flag = False
        ctr_num = None

    ap_ctr_caveat = bool(
        ctr_num is not None and ctr_valid_flag and round(ctr_num, 2) > ctr_limit and has_cardio_cls and _cardio_pct < 25.0
    )

    has_safety_warning = bool(
        (safety_warning and safety_warning.strip())
        or (safety_warning_en and safety_warning_en.strip())
        or _has_rule_banner
    )
    cardiomegaly_flag = bool(_sv2.get("cardiomegaly_flag")) or (
        _tb_cal_pct < 30.0 and _cardio_pct >= 70.0 and (ctr_num is None or (ctr_valid_flag and ctr_num >= 0.55))
    )
    _perihilar_mass_flag = (_mass_pct >= 20.0) or (_mass_pct >= 10.0 and _mass_sig_pct >= 70.0 and _nod_score >= 14.0)
    _med_flag = (_med_pct >= 45.0) and (not cardiomegaly_flag)
    _hilar_flag = _hilar_pct >= 25.0
    _ild_flag = (_ild_pct >= 30.0) or (_ild_pct >= 20.0 and _nod_score >= 15.0)

    hyper_flag = bool(_sv2.get("hyperinflation_flag")) or (_hyper_pct >= 20.0) or (
        _hyper_pct >= 15.0 and (_has_smoke_occ or _has_symptoms)
    )
    non_tb_safety_net = (
        bool(_sv2.get("non_tb_safety_net"))
        or _has_rule_banner
        or (_fib_score >= 35.0)
        or _perihilar_mass_flag
        or (_pneumo_pct >= 40.0)
        or (_nod_score >= 22.0 and (age_years is None or age_years >= 40.0 or _has_smoke_occ))
        or (_nod_score >= 28.0)
        or _med_flag
        or _hilar_flag
        or _ild_flag
    )
    has_qa_suboptimal = bool(
        (quality_warning and quality_warning.strip())
        or (quality_warning_en and quality_warning_en.strip())
        or "suboptim" in str(validation_result or "").lower()
        or "kurang jelas" in str(validation_result or "").lower()
    )
    has_high_risk_profile = bool(
        rf_raw_list
        or sym_raw_list
        or any(
            k in str(patient_category or "").lower()
            for k in ("high-risk", "berisiko", "ltbi", "acd", "symptomatic", "bergejala", "smoker", "perokok", "occupational", "pekerjaan")
        )
    )

    _is_v2_6_rep = _is_v2_6_context(_sv2, model_version=model_version)
    _ctr_reason_low = str(_sv2.get("ctr_reason") or "").strip().lower()
    _is_raddino_ctr_na = _ctr_reason_low == "not_applicable_raddino"
    _is_partial_ctr = _ctr_reason_low == "partial_view"
    _active_tb_thr_rep = float(_sv2.get("tb_threshold_pct") if _sv2.get("tb_threshold_pct") is not None else _LOCKED_TB_THRESHOLD_V2_6)
    _tb_flag_rep = bool(_sv2.get("tb_flag")) or (_is_v2_6_rep and _tb_cal_pct >= _active_tb_thr_rep)
    _wo_detected_rep = bool(_sv2.get("unilateral_whiteout_detected"))
    _ptx_defer_spiro = bool(
        _pneumo_pct >= 40.0
        or _has_emergency_banner
        or bool(_sv2.get("ptx_banner"))
        or ("BS-1" in _triggered_rules)
        or ("BS-2" in _triggered_rules)
        or ("BS-2b" in _triggered_rules)
        or _wo_detected_rep
    )
    _hl_res = resolve_v2_6_headline(_sv2, _ds_init, _rule_eval, score) if _is_v2_6_rep else {}
    _v26_tier = int(_hl_res.get("priority_tier") or 5) if _hl_res else 5
    _v26_subtier = str(_hl_res.get("priority_subtier") or "") if _hl_res else ""
    _v26_nontb_dom = bool(_is_v2_6_rep and ((_v26_tier == 3) or (_v26_tier == 5 and _v26_subtier == "nontb_high")))

    if ctr_num is not None and ctr_valid_flag:
        ctr_display_ms = f"{ctr_num:.2f}"
        ctr_display_en = f"{ctr_num:.2f}"
        ctr_pct_str = f"{ctr_num * 100.0:.1f}%"
        if round(ctr_num, 2) > ctr_limit:
            ctr_status_ms = f"Melebihi Julat Pediatrik (> {ctr_limit:.2f})" if is_pediatric else "Membesar / Kardiomegali (> 0.50)"
            ctr_status_en = f"Above Pediatric Range (> {ctr_limit:.2f})" if is_pediatric else "Cardiomegaly (> 0.50)"
            ctr_color = "#dc2626"
            ctr_bg = "#fef2f2"
        else:
            if is_infant:
                ctr_status_ms = "Normal Bayi (<= 0.60)"
                ctr_status_en = "Normal Infant (<= 0.60)"
            elif is_pediatric:
                ctr_status_ms = "Normal Pediatrik (<= 0.55)"
                ctr_status_en = "Normal Pediatric (<= 0.55)"
            else:
                ctr_status_ms = "Normal (<= 0.50)"
                ctr_status_en = "Normal (<= 0.50)"
            ctr_color = "#15803d"
            ctr_bg = "#f0fdf4"
    elif _is_partial_ctr:
        ctr_display_ms = "Tidak Dapat Diukur"
        ctr_display_en = "Not Measurable"
        ctr_pct_str = "Separa" if lang_code != "en" else "Partial"
        ctr_status_ms = "Pandangan Separa / Tidak Piawai"
        ctr_status_en = "Partial / Non-Standard View"
        ctr_inline_ms = "Tidak Dapat Diukur (Pandangan Separa / Tidak Piawai)"
        ctr_inline_en = "Not Measurable (Partial / Non-Standard View)"
        ctr_color = "#b45309"
        ctr_bg = "#fffbeb"
    elif _is_raddino_ctr_na:
        ctr_display_ms = "Tidak Dikira"
        ctr_display_en = "Not Computed"
        ctr_pct_str = "RAD-DINO"
        ctr_status_ms = "Mod RAD-DINO — Semakan Visual MO"
        ctr_status_en = "RAD-DINO Mode — Visual MO Check"
        ctr_inline_ms = "Tidak Dikira (Mod RAD-DINO — Semakan Visual MO)"
        ctr_inline_en = "Not Computed (RAD-DINO Mode — Visual MO Check)"
        ctr_color = "#475569"
        ctr_bg = "#f8fafc"
    else:
        ctr_display_ms = "Tidak Dapat Diukur"
        ctr_display_en = "Not Measurable"
        ctr_pct_str = "—"
        ctr_status_ms = "Siluet Jantung Kabur — Semakan MO"
        ctr_status_en = "Cardiac Silhouette Obscured — MO Review"
        ctr_inline_ms = f"{ctr_display_ms} ({ctr_status_ms})"
        ctr_inline_en = f"{ctr_display_en} ({ctr_status_en})"
        ctr_color = "#475569"
        ctr_bg = "#f8fafc"
    if ctr_num is not None and ctr_valid_flag:
        ctr_inline_ms = f"{ctr_display_ms} ({ctr_pct_str} — {ctr_status_ms})"
        ctr_inline_en = f"{ctr_display_en} ({ctr_pct_str} — {ctr_status_en})"

    ppv_display = f"{float(_ppv_raw):.1f}%" if isinstance(_ppv_raw, (int, float)) else score_str
    platt_display = f"{float(_platt_raw):.1f}%" if isinstance(_platt_raw, (int, float)) else score_str
    prev_display = f"{float(_prev_raw):.1f}%" if isinstance(_prev_raw, (int, float)) else "8.0%"
    bayes_profile_ms, bayes_profile_en = _tr_lhi_setting(str(_bi_map.get("setting_profile") or lhi_setting))
    bayes_profile_ms = bayes_profile_ms.split(" (")[0]
    bayes_profile_en = bayes_profile_en.split(" (")[0]
    model_version_clean = str(model_version or "SPECTRA-LHI v2.1.1 (ConvNeXt-Tiny 512px)").strip()
    model_version_esc = _html.escape(model_version_clean)
    _mv_low = model_version_clean.lower()
    _app_v_low = str(_sv2.get("app_version") or "").lower()
    if "v2.6.5" in _mv_low or "v2_6_5" in _mv_low or "v2.6.5" in _app_v_low:
        model_short_tag = "SPECTRA-LHI v2.6.5"
    elif "v2.6.4" in _mv_low or "v2_6_4" in _mv_low or "v2.6.4" in _app_v_low:
        model_short_tag = "SPECTRA-LHI v2.6.4"
    elif "v2.6.3" in _mv_low or "v2_6_3" in _mv_low or "v2.6.3" in _app_v_low:
        model_short_tag = "SPECTRA-LHI v2.6.3"
    elif "v2.6.2" in _mv_low or "v2_6_2" in _mv_low or "v2.6.2" in _app_v_low:
        model_short_tag = "SPECTRA-LHI v2.6.2"
    elif _is_v2_6_rep or "v2.6" in _mv_low or "v2_6" in _mv_low or "raddino" in _mv_low:
        model_short_tag = "SPECTRA-LHI v2.6.1"
    elif "v2.2" in _mv_low or "v2_2" in _mv_low:
        model_short_tag = "SPECTRA-LHI v2.2"
    elif "v2.1.1" in _mv_low:
        model_short_tag = "SPECTRA-LHI v2.1.1"
    elif "v2.1" in _mv_low:
        model_short_tag = "SPECTRA-LHI v2.1.1"
    elif "v2" in _mv_low:
        model_short_tag = "SPECTRA-LHI v2"
    else:
        model_short_tag = model_version_clean.split("(")[0].strip() or "SPECTRA-LHI"
    model_short_tag_esc = _html.escape(model_short_tag)

    def _ctr_finding_li() -> str:
        ped_note_ms = " Julat normal CTR kanak-kanak lebih tinggi daripada dewasa; sahkan mengikut umur." if is_pediatric else ""
        ped_note_en = " Normal pediatric CTR ranges are higher than adult thresholds; correlate with patient age." if is_pediatric else ""
        ap_note_ms = " Nilai CTR mungkin meningkat jika filem diambil secara pandangan AP atau kurang tarik nafas — sila sahkan secara klinikal." if ap_ctr_caveat else ""
        ap_note_en = " CTR may appear elevated on AP projections or with suboptimal inspiration — correlate clinically." if ap_ctr_caveat else ""

        if ctr_num is not None and ctr_valid_flag:
            if round(ctr_num, 2) > ctr_limit:
                ms_txt = (
                    f"<strong>Saiz Jantung (Nisbah CTR):</strong> CTR diukur pada <strong>{ctr_display_ms} ({ctr_pct_str})</strong> "
                    f"&mdash; melebihi paras rujukan {ctr_limit:.2f}. "
                    f"Disyorkan penilaian klinikal lanjut oleh Pegawai Perubatan (MO).{ped_note_ms}{ap_note_ms}"
                )
                en_txt = (
                    f"<strong>Cardiothoracic Biometrics (Automated CTR):</strong> Cardiothoracic Ratio measured at "
                    f"<strong>CTR = {ctr_display_en} ({ctr_pct_str})</strong>, exceeding the {ctr_limit:.2f} upper threshold. "
                    f"Clinical correlation and evaluation are advised.{ped_note_en}{ap_note_en}"
                )
                return f"                    <li>{_bi(ms_txt, en_txt)}</li>"
            ms_txt = (
                f"<strong>Saiz Jantung (Nisbah CTR):</strong> Nisbah Kardiotorasik berada dalam paras normal iaitu "
                f"<strong>CTR = {ctr_display_ms} ({ctr_pct_str}, <span class=\"math-op\">&le;</span> {ctr_limit:.2f})</strong>.{ped_note_ms}{ap_note_ms}"
            )
            en_txt = (
                f"<strong>Cardiothoracic Biometrics (Automated CTR):</strong> Cardiothoracic Ratio is within normal age-adjusted range at "
                f"<strong>CTR = {ctr_display_en} ({ctr_pct_str}, <span class=\"math-op\">&le;</span> {ctr_limit:.2f})</strong>.{ped_note_en}{ap_note_en}"
            )
            return f"                    <li>{_bi(ms_txt, en_txt)}</li>"
        if _is_partial_ctr:
            ms_txt = (
                "<strong>Saiz Jantung (Nisbah CTR):</strong> <strong>Tidak Dapat Diukur (Pandangan Separa / Tidak Piawai)</strong> "
                "&mdash; hanya sebahagian medan toraks dikesan; pengukuran CTR ditangguhkan bagi mengelakkan ralat."
            )
            en_txt = (
                "<strong>Cardiothoracic Assessment (CTR):</strong> <strong>Not Measurable (Partial / Non-Standard View)</strong> "
                "&mdash; incomplete thoracic coverage detected; automated CTR biometry is withheld."
            )
            return f"                    <li>{_bi(ms_txt, en_txt)}</li>"
        if _is_raddino_ctr_na:
            ms_txt = (
                "<strong>Saiz Jantung (Nisbah CTR):</strong> <strong>Tidak Dikira (Mod RAD-DINO &mdash; Semakan Visual MO)</strong> "
                "&mdash; ukuran biometrik CTR automatik tidak dijana bagi enjin RAD-DINO; semakan visual siluet jantung oleh Pegawai Perubatan (MO) disyorkan."
            )
            en_txt = (
                "<strong>Cardiothoracic Assessment (CTR):</strong> <strong>Not Computed (RAD-DINO Mode &mdash; Visual MO Check)</strong> "
                "&mdash; automated CTR biometry is excluded on RAD-DINO; visual Medical Officer check of the cardiac silhouette is advised."
            )
            return f"                    <li>{_bi(ms_txt, en_txt)}</li>"
        ms_txt = (
            "<strong>Saiz Jantung (Nisbah CTR):</strong> <strong>CTR: Tidak Dapat Diukur (Sempadan Jantung Terlindung)</strong> "
            "&mdash; garisan sempadan jantung atau hemidiafragma terlindung oleh kelegapan hemitoraks / projeksi AP; "
            "sila rujuk Pegawai Perubatan (MO) untuk penilaian manual."
        )
        en_txt = (
            "<strong>Cardiothoracic Assessment (CTR):</strong> <strong>CTR: Not Measurable (Cardiac Silhouette Obscured)</strong> "
            "&mdash; cardiac or hemidiaphragmatic borders are obscured by hemithorax opacity or AP projection; "
            "direct Medical Officer review is required."
        )
        return f"                    <li>{_bi(ms_txt, en_txt)}</li>"

    def _hyperinflation_li() -> str:
        ms_h = (
            f"Tanda kemungkinan hiperinflasi paru-paru / diafragma mendatar (<strong>Hyperinflation: {_hyper_pct:.1f}%</strong>) dikesan &mdash; "
            "selaras penilaian awal COPD/Asma di bawah LHI 2025&ndash;2030; disyorkan ujian Spirometri (Tier 1) dan penilaian klinikal MO."
        )
        en_h = (
            f"Features suggestive of pulmonary hyperinflation / flattened hemidiaphragms (<strong>Hyperinflation: {_hyper_pct:.1f}%</strong>) noted &mdash; "
            "correlate clinically for COPD/Asthma under LHI 2025&ndash;2030; baseline Tier 1 Spirometry and MO review advised."
        )
        return f"                    <li>{_bi(ms_h, en_h)}</li>"

    def _build_dynamic_findings(is_high: bool) -> str:
        bullets = []
        if _infiltrate_pct >= 70.0:
            ms_txt = (
                f"Terdapat tanda ketara <strong>Tompokan Infiltrat TB (<em>Active Parenchymal Infiltrate</em>: {_infiltrate_pct:.1f}%)</strong> "
                "pada medan paru-paru &mdash; selari dengan klasifikasi <strong>Risiko Tinggi PTB</strong> yang memerlukan pengesahan kahak segera."
            )
            en_txt = (
                f"Prominent <strong>Active Parenchymal TB Infiltrate ({_infiltrate_pct:.1f}%)</strong> detected across the lung fields "
                "&mdash; matching high-risk active PTB classification and warranting urgent microbiological confirmation."
            )
            bullets.append(f"                    <li>{_bi(ms_txt, en_txt)}</li>")
        elif _infiltrate_pct >= (_active_tb_thr_rep if _is_v2_6_rep else 30.0):
            ms_txt = (
                f"Terdapat tanda <strong>Tompokan Infiltrat TB (<em>Parenchymal Infiltrate</em>: {_infiltrate_pct:.1f}%)</strong> "
                "pada medan paru-paru yang memerlukan semakan Pegawai Perubatan (MO) dan ujian pengesahan TB."
            )
            en_txt = (
                f"Focal <strong>Parenchymal TB Infiltrate ({_infiltrate_pct:.1f}%)</strong> signal detected "
                "&mdash; Medical Officer review and microbiological TB workup are advised."
            )
            bullets.append(f"                    <li>{_bi(ms_txt, en_txt)}</li>")
        if eff_score >= 20.0:
            _eff_side_raw = str(_sv2.get("v2_effusion_side") or "None")
            if "Right" in _eff_side_raw or "Kanan" in _eff_side_raw or (_eff_side_raw == "None" and _eff_r_pct >= 20.0 and _eff_r_pct >= _eff_l_pct):
                _side_tag_ms, _side_tag_en = " <strong>Kanan</strong>", "<strong>Right</strong> "
            elif "Left" in _eff_side_raw or "Kiri" in _eff_side_raw or (_eff_side_raw == "None" and _eff_l_pct >= 20.0 and _eff_l_pct > _eff_r_pct):
                _side_tag_ms, _side_tag_en = " <strong>Kiri</strong>", "<strong>Left</strong> "
            else:
                _side_tag_ms, _side_tag_en = "", ""
            ms_txt = (
                f"Terdapat tompokan pada bahagian bawah paru-paru{_side_tag_ms} dan sudut kostofrenik yang tumpul, selari dengan tanda "
                f"<strong>Efusi Pleura (<em>Pleural Effusion</em>: {eff_score:.1f}%)</strong> &mdash; sila nilai kemungkinan jangkitan paru-paru "
                f"(<em>Parapneumonic Effusion / Pneumonia</em>) atau <em>Tuberculous Pleurisy</em> mengikut pemeriksaan klinikal."
            )
            en_txt = (
                f"{_side_tag_en}Basal meniscus opacification and costophrenic angle blunting consistent with <strong>Pleural Effusion ({eff_score:.1f}%)</strong> "
                "&mdash; clinical correlation is required to differentiate parapneumonic effusion / pneumonia from tuberculous pleurisy."
            )
            bullets.append(f"                    <li>{_bi(ms_txt, en_txt)}</li>")
        if con_score >= 25.0:
            ms_txt = f"Terdapat tanda tompokan / <strong>Konsolidasi Paru-paru (<em>Consolidation</em>: {con_score:.1f}%)</strong> yang dikesan oleh AI."
            en_txt = f"Focal or confluent airspace opacification consistent with <strong>Parenchymal Consolidation ({con_score:.1f}%)</strong> identified within the lung fields."
            bullets.append(f"                    <li>{_bi(ms_txt, en_txt)}</li>")
        if cav_score >= 50.0:
            ms_txt = f"Terdapat tanda <strong>Rongga Paru-paru / Kavitas (<em>Cavitation</em>: {cav_score:.1f}%)</strong> yang memerlukan ujian pengesahan Tibi aktif dengan segera."
            en_txt = f"Lucent thick-walled or cavitating parenchymal focus suggestive of <strong>Cavitation ({cav_score:.1f}%)</strong>, warranting urgent exclusion of active PTB."
            bullets.append(f"                    <li>{_bi(ms_txt, en_txt)}</li>")
        if (_nod_score >= 25.0) or (_nod_score >= 22.0 and (age_years is None or age_years >= 40.0 or _has_smoke_occ)):
            nod_action_ms = "sila rujuk Pakar Pediatrik untuk korelasi klinikal dan pengimejan yang bersesuaian mengikut umur." if is_pediatric else "sila pertimbangkan keperluan imbasan Low-Dose CT (LDCT)."
            nod_action_en = "refer to a Paediatrician for clinical correlation and age-appropriate imaging." if is_pediatric else "evaluate clinical indication for Low-Dose CT (LDCT)."
            _nod_warn_ms = "" if _is_v2_6_rep else f" [{EXPERIMENTAL_WARNING_MS}]"
            _nod_warn_en = "" if _is_v2_6_rep else f" [<strong>{EXPERIMENTAL_WARNING_EN}</strong>]"
            ms_txt = f"Terdapat tanda <strong>Bintik / Nodul Paru-paru (<em>SPN / Nodules</em>: {_nod_score:.1f}%)</strong>{_nod_warn_ms} &mdash; {nod_action_ms}"
            en_txt = f"Focal nodular opacity (<strong>Pulmonary Nodules / SPN: {_nod_score:.1f}%</strong>){_nod_warn_en} &mdash; {nod_action_en}"
            bullets.append(f"                    <li>{_bi(ms_txt, en_txt)}</li>")
        if _perihilar_mass_flag:
            mass_disp_pct = _mass_pct if _mass_pct >= 20.0 else max(_mass_pct, _calc_pct)
            if _is_mediastinal_mass:
                mass_lbl_ms = "Massa Mediastinum / Hilar — Semakan MO"
                mass_lbl_en = "Mediastinal / Hilar Mass — MO Review"
                comp_note_ms = "pada ruang mediastinum / hilum"
                comp_note_en = "within the mediastinal / hilar compartment"
            else:
                mass_lbl_ms = "Ketulan / Massa Parenkim Paru-paru"
                mass_lbl_en = "Parenchymal Lung Mass"
                comp_note_ms = "pada parenkim paru-paru"
                comp_note_en = "within the pulmonary parenchyma"
            mass_action_ms = "sila rujuk Pakar Pediatrik / Respiratori Kanak-kanak dengan segera." if is_pediatric else "sila pertimbangkan imbasan Low-Dose CT (LDCT) dengan segera."
            mass_action_en = "refer urgently to a Paediatric / Paediatric Respiratory specialist." if is_pediatric else "evaluate urgently for Low-Dose CT (LDCT)."
            ms_txt = f"Terdapat tanda <strong>{mass_lbl_ms} ({mass_disp_pct:.1f}%)</strong> {comp_note_ms} &mdash; {mass_action_ms}"
            en_txt = f"Focal thoracic mass signal (<strong>{mass_lbl_en}: {mass_disp_pct:.1f}%</strong>) {comp_note_en} &mdash; {mass_action_en}"
            bullets.append(f"                    <li>{_bi(ms_txt, en_txt)}</li>")
        if _med_pct >= 45.0:
            ms_txt = (
                f"Terdapat tanda <strong>Pelebaran Mediastinum (<em>Mediastinal Widening</em>: {_med_pct:.1f}%)</strong> &mdash; "
                "semakan Pegawai Perubatan (MO) diperlukan bagi menilai kontur aorta, mediastinum atau limfadenopati."
            )
            en_txt = (
                f"<strong>Mediastinal Widening Signal ({_med_pct:.1f}%)</strong> detected &mdash; "
                "Medical Officer review advised to evaluate aortic/mediastinal contour or paratracheal widening."
            )
            bullets.append(f"                    <li>{_bi(ms_txt, en_txt)}</li>")
        if _hilar_pct >= 25.0 and _infiltrate_pct < 70.0:
            ms_txt = (
                f"Terdapat tanda <strong>Pembesaran / Adenopati Hilar (<em>Hilar Adenopathy</em>: {_hilar_pct:.1f}%)</strong> &mdash; "
                "perlukan penilaian klinikal MO serta pertimbangan pengimejan lanjutan bagi menolak limfadenopati hilar/TB."
            )
            en_txt = (
                f"<strong>Hilar Enlargement / Adenopathy Signal ({_hilar_pct:.1f}%)</strong> detected &mdash; "
                "correlate clinically and consider further thoracic imaging to evaluate hilar lymphadenopathy."
            )
            bullets.append(f"                    <li>{_bi(ms_txt, en_txt)}</li>")
        if (not _is_v2_6_rep) and _ild_pct >= 20.0 and _infiltrate_pct < 70.0:
            ms_txt = (
                f"Terdapat corak <strong>Retikular / Interstisial Paru-paru (<em>ILD / Reticular</em>: {_ild_pct:.1f}%)</strong> &mdash; "
                "semakan MO disyorkan bagi menilai penyakit paru-paru interstisial (ILD) atau jangkitan atipikal."
            )
            en_txt = (
                f"Diffuse <strong>Reticular / Interstitial Pattern ({_ild_pct:.1f}%)</strong> noted &mdash; "
                "Medical Officer review advised to exclude interstitial lung disease (ILD) or atypical infection."
            )
            bullets.append(f"                    <li>{_bi(ms_txt, en_txt)}</li>")
        if _cardio_pct >= 40.0:
            _cardio_sev_ms = "ketara" if _cardio_pct >= 70.0 else "sederhana-tinggi"
            _cardio_sev_en = "significant" if _cardio_pct >= 70.0 else "elevated"
            ms_txt = (
                f"Terdapat isyarat pembesaran siluet jantung {_cardio_sev_ms} (<strong>Kardiomegali: {_cardio_pct:.1f}%</strong>) &mdash; "
                "disyorkan semakan MO untuk penilaian kardiovaskular (tekanan darah, ECG &amp; ekokardiografi mengikut keperluan)."
            )
            en_txt = (
                f"Cardiac silhouette enlargement signal (<strong>Cardiomegaly: {_cardio_pct:.1f}%</strong>, {_cardio_sev_en}) noted &mdash; "
                "clinical cardiovascular assessment (BP, 12-lead ECG, echocardiography as indicated) advised."
            )
            bullets.append(f"                    <li>{_bi(ms_txt, en_txt)}</li>")
        _fib_or_ild = _fib_score
        if _fib_or_ild >= (20.0 if _is_v2_6_rep else 30.0):
            _fib_lbl_ms = "Fibrosis / Parut Retikular" if _is_v2_6_rep else "Parut Paru-paru / Fibrosis"
            _fib_lbl_en = "Fibrosis / Reticular Scarring" if _is_v2_6_rep else "Fibrotic Scarring"
            ms_txt = f"Terdapat tanda <strong>{_fib_lbl_ms} ({_fib_or_ild:.1f}%)</strong>, sama ada kesan jangkitan lama, penyakit interstisial, atau jangkitan aktif."
            en_txt = f"Reticular-linear architectural distortion suggestive of <strong>{_fib_lbl_en} ({_fib_or_ild:.1f}%)</strong> (consider chronic post-infective sequelae, ILD, vs active fibrocavitary disease)."
            bullets.append(f"                    <li>{_bi(ms_txt, en_txt)}</li>")
        if _pneumo_pct >= active_pneumo_thr_rep:
            _ptx_warn_ms = "" if _is_v2_6_rep else f" ({EXPERIMENTAL_WARNING_MS})"
            _ptx_warn_en = "" if _is_v2_6_rep else f" ({EXPERIMENTAL_WARNING_EN})"
            ms_txt = (
                f"<strong>AMARAN KECEMASAN [BS-1] (Disyaki Pneumotoraks: {_pneumo_pct:.1f}%):</strong> "
                f"Semak pesakit dan garisan pleura dengan segera; <strong>tangguhkan Spirometri</strong>.{_ptx_warn_ms}"
            )
            en_txt = (
                f"<strong>EMERGENCY ALERT [BS-1] (Suspected Pneumothorax: {_pneumo_pct:.1f}%):</strong> "
                f"Inspect visceral pleural margin and lung apices immediately; <strong>DEFER Spirometry</strong>.{_ptx_warn_en}"
            )
            bullets.append(f"                    <li>{_bi(ms_txt, en_txt)}</li>")
        elif _pneumo_pct >= 40.0:
            ms_txt = (
                f"<strong>ISYARAT PNEUMOTORAKS ({_pneumo_pct:.1f}%):</strong> "
                "Semakan segera Pegawai Perubatan (MO) ke atas apeks &amp; garisan pleura; <strong>tangguhkan ujian Spirometri</strong> sehingga pneumotoraks disingkirkan."
            )
            en_txt = (
                f"<strong>ELEVATED PNEUMOTHORAX SIGNAL ({_pneumo_pct:.1f}%):</strong> "
                "Prompt Medical Officer review of the visceral pleural margin and apices advised; <strong>DEFER Spirometry</strong> until pneumothorax is excluded."
            )
            bullets.append(f"                    <li>{_bi(ms_txt, en_txt)}</li>")
        if hyper_flag and not _ptx_defer_spiro:
            bullets.append(_hyperinflation_li())
        elif _hyper_pct >= 40.0:
            ms_h2 = f"Tanda hiperinflasi paru-paru (<strong>Hyperinflation: {_hyper_pct:.1f}%</strong>) dicatat; tangguhkan Spirometri sehingga kecemasan/pneumotoraks disingkirkan."
            en_h2 = f"Pulmonary hyperinflation signal (<strong>Hyperinflation: {_hyper_pct:.1f}%</strong>) noted; defer Spirometry until acute emergency/pneumothorax is excluded."
            bullets.append(f"                    <li>{_bi(ms_h2, en_h2)}</li>")
        if not bullets:
            tag_ms = "ketara" if is_high else "sederhana atau tidak spesifik"
            tag_en = "significant" if is_high else "moderate or non-specific"
            ms_txt = f"Saringan AI mengesan perubahan radiologi {tag_ms} (Skor Risiko: {score:.1f}%) pada paru-paru yang memerlukan semakan Pegawai Perubatan (MO)."
            en_txt = f"AI triage identified {tag_en} thoracic radiological changes (Risk Score: {score:.1f}%) requiring direct Medical Officer review."
            bullets.append(f"                    <li>{_bi(ms_txt, en_txt)}</li>")
        if eff_score >= 45.0 and cav_score < 50.0 and _miliary_pct < 25.0 and "TB_ACT_CAVITATION" not in _suppressed_rep and "TB_ACT_MILIARY" not in _suppressed_rep:
            ms_txt = f"Tiada tanda jelas bagi rongga (<em>cavitation</em>) di bahagian atas paru-paru ({cav_score:.1f}%) atau bintik nodul tibi miliar ({_miliary_pct:.1f}%)."
            en_txt = f"No dominant apical cavitary lesion ({cav_score:.1f}%) or prominent diffuse miliary nodular pattern ({_miliary_pct:.1f}%) identified."
            bullets.append(f"                    <li>{_bi(ms_txt, en_txt)}</li>")
        if _wo_detected_rep:
            _wo_side_b = _html.escape(str(_sv2.get("unilateral_whiteout_side") or "Hemitoraks Unilateral"))
            _wo_pct_b = float(_sv2.get("unilateral_whiteout_pct") or 0.0)
            ms_wo = (
                f"<strong>AMARAN KESELAMATAN [JS-5] (Kelegapan Penuh Hemitoraks Unilateral &mdash; {_wo_side_b}):</strong> "
                f"Indeks asimetri toraks dikesan pada {_wo_pct_b:.1f}%; sahkan segera oleh MO bagi menyingkirkan efusi pleura masif atau kolaps penuh paru-paru."
            )
            en_wo = (
                f"<strong>SAFETY ALERT [JS-5] (Massive Unilateral Hemithorax White-Out &mdash; {_wo_side_b}):</strong> "
                f"Thoracic asymmetry index {_wo_pct_b:.1f}%; urgent MO assessment mandatory to exclude massive pleural effusion or total lung collapse."
            )
            bullets.append(f"                    <li>{_bi(ms_wo, en_wo)}</li>")
        bullets.append(_ctr_finding_li())
        _scope_ctr_ms = "serta penilaian visual siluet jantung oleh MO" if _is_raddino_ctr_na else "dan anggaran saiz jantung (CTR)"
        _scope_ctr_en = "with visual cardiac silhouette review" if _is_raddino_ctr_na else "and automated CTR biometrics"
        ms_scope = (
            f"<strong>Had Saringan AI ({model_version_esc}):</strong> Sistem ini menumpukan kepada tanda utama pada paru-paru, cecair pleura {_scope_ctr_ms}. "
            "Semakan Pegawai Perubatan (MO) tetap diperlukan bagi menilai saluran darah utama (aorta/mediastinum), pneumotoraks kecil serta struktur tulang dada."
        )
        en_scope = (
            f"<strong>AI Diagnostic Scope ({model_version_esc}):</strong> Evaluates core parenchymal/pleural pathologies {_scope_ctr_en}; "
            "direct Medical Officer inspection remains mandatory for subtle mediastinal/aortic contour abnormalities, small apical pneumothoraces, and the bony thorax."
        )
        bullets.append(f"                    <li>{_bi(ms_scope, en_scope)}</li>")
        return "\n".join(bullets)

    # Fix 1: Pastikan kes PTB tinggi (>= 50% atau >= efusi) kekal sebagai klasifikasi utama PTB aktif
    _tb_is_high = (_tb_cal_pct >= 50.0) or (_infiltrate_pct >= 50.0) or (_tb_cal_pct >= eff_score)
    if _tb_is_high:
        primary_risk_driver = "tb"
        is_effusion_dominant = False
    else:
        primary_risk_driver = str(
            _sv2.get("primary_risk_driver")
            or ("non_tb_effusion" if (eff_score >= 45.0 and cav_score < 50.0 and _nod_score < 25.0) else "tb")
        )
        is_effusion_dominant = (score > 30.0) and (
            (primary_risk_driver == "non_tb_effusion")
            or (eff_score >= 45.0 and cav_score < 50.0 and _nod_score < 25.0)
        )
    _neural_tb_pct = _first_num(_sv2.get("neural_tb_pct"), _neural_prob_pct, _platt_raw, _inf_rep_fallback, score)
    is_mixed_tb_effusion = (
        (not is_effusion_dominant)
        and (primary_risk_driver == "tb")
        and (eff_score >= 45.0)
        and (score > _neural_tb_pct + 1.0)
    )
    if _is_v2_6_rep and _hl_res:
        if _v26_tier == 1:
            if _pneumo_pct >= active_pneumo_thr_rep:
                primary_score_label_ms = "ISYARAT PNEUMOTORAKS (KECEMASAN)"
                primary_score_label_en = "EMERGENCY PNEUMOTHORAX SIGNAL"
                sbar_score_label_ms = "Isyarat Pneumotoraks (Kecemasan)"
                sbar_score_label_en = "Emergency Pneumothorax Signal"
                score_str = f"{_pneumo_pct:.1f}%"
            else:
                primary_score_label_ms = "AMARAN KECEMASAN CXR"
                primary_score_label_en = "EMERGENCY CXR ALERT"
                sbar_score_label_ms = "Amaran Kecemasan CXR"
                sbar_score_label_en = "Emergency CXR Alert"
        elif _v26_tier == 2:
            primary_score_label_ms = "SKOR KEBARANGKALIAN TB"
            primary_score_label_en = "TB TRIAGE PROBABILITY"
            sbar_score_label_ms = "Skor Risiko TB"
            sbar_score_label_en = "TB Triage Score"
            score_str = f"{_tb_cal_pct:.1f}%"
        elif _v26_nontb_dom:
            _t_ms = str(_hl_res.get("top_class_ms") or "Bukan-TB").upper()
            _t_en = str(_hl_res.get("top_class_en") or "Non-TB").upper()
            primary_score_label_ms = f"KEABNORMALAN CXR ({_t_ms})"
            primary_score_label_en = f"CXR ABNORMALITY ({_t_en})"
            sbar_score_label_ms = f"Keabnormalan CXR ({_hl_res.get('top_class_ms')})"
            sbar_score_label_en = f"CXR Abnormality ({_hl_res.get('top_class_en')})"
            score_str = f"{float(_hl_res.get('top_class_pct') or score):.1f}%"
        else:
            primary_score_label_ms = "SKOR KEBARANGKALIAN TB"
            primary_score_label_en = "TB TRIAGE PROBABILITY"
            sbar_score_label_ms = "Skor Risiko TB"
            sbar_score_label_en = "TB Triage Score"
            score_str = f"{_tb_cal_pct:.1f}%"
    elif is_effusion_dominant:
        primary_score_label_ms = "SKOR KEABNORMALAN CXR (BUKAN-TB)"
        primary_score_label_en = "CXR ABNORMALITY SCORE (NON-TB)"
        sbar_score_label_ms = "Skor Keabnormalan CXR (Bukan-TB)"
        sbar_score_label_en = "CXR Abnormality Score (Non-TB)"
    elif is_mixed_tb_effusion:
        primary_score_label_ms = "SKOR RISIKO GABUNGAN (PTB + EFUSI)"
        primary_score_label_en = "COMBINED RISK SCORE (PTB + EFFUSION)"
        sbar_score_label_ms = "Skor Risiko Gabungan (PTB + Efusi)"
        sbar_score_label_en = "Combined Risk Score (PTB + Effusion)"
    else:
        primary_score_label_ms = "SKOR KEBARANGKALIAN TB"
        primary_score_label_en = "TB TRIAGE PROBABILITY"
        sbar_score_label_ms = "Skor Risiko TB"
        sbar_score_label_en = "TB Triage Score"

    _sub_note_ms = str(_hl_res.get("sub_note_ms") or "") if (_is_v2_6_rep and _hl_res) else ""
    _sub_note_en = str(_hl_res.get("sub_note_en") or "") if (_is_v2_6_rep and _hl_res) else ""

    # ─── Klasifikasi tahap risiko (Bahasa Melayu Standard KKM & Medical English) ───
    if _is_v2_6_rep and _hl_res:
        _top_en = str(_hl_res.get("top_class_en") or "Thoracic Abnormality")
        _top_ms = str(_hl_res.get("top_class_ms") or "Keabnormalan Toraks")
        _top_pct = float(_hl_res.get("top_class_pct") or score)
        _rule_tag_str = ", ".join(_triggered_rules) if _triggered_rules else "SAFETY-NET"
        klas_ms = _hl_res["headline_ms"]
        klas_en = _hl_res["headline_en"]
        color = _hl_res["color"]

        if _v26_tier == 1:
            desc_ms = (
                f"AMARAN KECEMASAN KLINIKAL [{_rule_tag_str}]: Isyarat Pneumotoraks dikesan pada {_pneumo_pct:.1f}% "
                "atau ketegangan pleura akut. Rujuk dan nilai pesakit secara serta-merta oleh Pegawai Perubatan (MO) — "
                "TANGGUHKAN Spirometri."
                + (f" (Turut dicatat: Efusi Pleura {eff_score:.1f}%)." if eff_score >= 35.0 else "")
                + (f" (Isyarat TB Sempadan {_tb_cal_pct:.1f}% >= {_active_tb_thr_rep:.1f}%)." if _tb_flag_rep else "")
            )
            desc_en = (
                f"CLINICAL EMERGENCY ALERT [{_rule_tag_str}]: Acute Pneumothorax signal detected at {_pneumo_pct:.1f}% "
                "or acute pleural tension pattern. Immediate bedside Medical Officer (MO) assessment required — "
                "DEFER Spirometry."
                + (f" (Coexisting Pleural Effusion {eff_score:.1f}% noted)." if eff_score >= 35.0 else "")
                + (f" (Borderline TB Signal {_tb_cal_pct:.1f}% >= {_active_tb_thr_rep:.1f}%)." if _tb_flag_rep else "")
            )
            findings_li = _build_dynamic_findings(is_high=True)
            imp_ms = (
                f"Amaran kecemasan <strong>Disyaki Pneumotoraks ({_pneumo_pct:.1f}%)</strong> memerlukan pengecualian klinikal serta-merta oleh MO.<br>"
                "Nilai garisan pleura viseral, sesak nafas, SpO2, dan tanda deviasi trakea / ketegangan hemodinamik sebelum sebarang prosedur elektif."
            )
            imp_en = (
                f"Critical alert for <strong>Suspected Pneumothorax ({_pneumo_pct:.1f}%)</strong> requiring immediate bedside clinical exclusion.<br>"
                "Inspect visceral pleural margin, SpO2, vital signs, and tension physiology immediately prior to any elective diagnostic steps."
            )
            _coexist_ms = (
                " Selepas kestabilan kecemasan dipastikan, pertimbangkan siasatan lanjut bagi efusi pleura / Tibi aktif mengikut CPG KKM."
                if (_tb_flag_rep or eff_score >= 35.0)
                else ""
            )
            _coexist_en = (
                " Once acute respiratory/pleural stability is secured, pursue secondary workup for coexisting pleural effusion / active PTB per MOH CPG."
                if (_tb_flag_rep or eff_score >= 35.0)
                else ""
            )
            cad_ms = (
                '<p style="margin: 0 0 6px; color: #dc2626;"><strong>Tindakan Kecemasan Segera (MO / Kecemasan):</strong> Penilaian katil serta-merta (ABCDE, SpO2, tekanan darah, tanda pneumotoraks ketegangan), bekalan oksigen, dan dekompresi / tiub dada kecemasan mengikut garis panduan BTS 2023.</p>'
                f'<p style="margin: 0; color: #b91c1c;"><strong>Amaran Keselamatan:</strong> <strong>TANGGUHKAN ujian Spirometri</strong> dan jangan tangguhkan rujukan sebagai susulan rutin.{_coexist_ms}</p>'
            )
            cad_en = (
                '<p style="margin: 0 0 6px; color: #dc2626;"><strong>Immediate Emergency Action (MO / ED):</strong> Urgent bedside assessment (ABCDE, SpO2, vitals, tension signs), supplemental oxygen, and emergency needle decompression / intercostal chest drain per BTS 2023 Pleural Disease Guideline.</p>'
                f'<p style="margin: 0; color: #b91c1c;"><strong>Contraindication Guard:</strong> <strong>DEFER Spirometry</strong> strictly and do NOT discharge on routine outpatient follow-up until pneumothorax is excluded/stabilised.{_coexist_en}</p>'
            )
            nota_ms = f"AMARAN KECEMASAN [{_rule_tag_str}] (Pneumotoraks: {_pneumo_pct:.1f}%, PTB: {_tb_cal_pct:.1f}%) — semakan kecemasan MO wajib serta-merta; Spirometri ditangguhkan."
            nota_en = f"EMERGENCY ALERT [{_rule_tag_str}] (Pneumothorax: {_pneumo_pct:.1f}%, PTB: {_tb_cal_pct:.1f}%) — immediate bedside MO exclusion mandatory; Spirometry deferred."
        elif _v26_tier == 2:
            desc_ms = (
                f"Tanda X-Ray menunjukkan risiko tinggi ke arah Tibi Paru-paru (PTB) aktif ({_tb_cal_pct:.1f}%)"
                + (" berserta tanda sekunder Efusi Pleura / Pleuritis TB" if eff_score >= 35.0 else "")
                + ". Sila rujuk Pegawai Perubatan (MO) dengan segera untuk pemeriksaan klinikal dan ujian pengesahan kahak."
            )
            desc_en = (
                f"High-risk radiographic features suspicious for active Pulmonary Tuberculosis (PTB) detected ({_tb_cal_pct:.1f}%)"
                + (" with associated pleural effusion / tuberculous pleurisy features" if eff_score >= 35.0 else "")
                + ". Urgent Medical Officer (MO) evaluation and microbiological confirmation (Sputum AFB ×3 &amp; GeneXpert MTB/RIF) are required."
            )
            imp_ms = (
                f"Perubahan radiologi berisiko tinggi Tibi Paru-paru Aktif disyaki (PTB: {_tb_cal_pct:.1f}%).<br>"
                "Penemuan X-Ray menyokong kemungkinan <em>Tibi Paru-paru Aktif (PTB)</em> yang memerlukan pengesahan kahak dan penilaian MO."
            )
            imp_en = (
                f"High-risk radiological abnormality suspicious for Active Pulmonary Tuberculosis ({_tb_cal_pct:.1f}%).<br>"
                "Urgent clinical correlation and microbiological confirmation (Sputum AFB &amp; GeneXpert MTB/RIF) are indicated."
            )
            _ptx_guard_cad_ms = " <strong>(Tangguhkan Spirometri sehingga kes berjangkit / pneumotoraks disingkirkan.)</strong>" if _ptx_defer_spiro else ""
            _ptx_guard_cad_en = " <strong>(Defer Spirometry while infectious risk or pneumothorax signal persists.)</strong>" if _ptx_defer_spiro else ""
            cad_ms = (
                '<p style="margin: 0 0 6px; color: #c0392b;"><strong>Rujukan Segera Pegawai Perubatan (MO):</strong> Pemeriksaan klinikal lengkap dan saringan gejala TB.</p>'
                f'<p style="margin: 0; color: #c0392b;"><strong>Ujian Pengesahan Kahak:</strong> Hantar sampel <strong>Sputum AFB (x3)</strong> dan <strong>GeneXpert MTB/RIF</strong> mengikut garis panduan CPG TB KKM. Amalkan kawalan jangkitan udara jika pesakit bergejala.{_ptx_guard_cad_ms}</p>'
            )
            cad_en = (
                '<p style="margin: 0 0 6px; color: #c0392b;"><strong>Urgent Medical Officer (MO) Referral:</strong> Conduct full clinical evaluation, TB symptom review, and contact history.</p>'
                f'<p style="margin: 0; color: #c0392b;"><strong>Microbiological Confirmation:</strong> Order <strong>Sputum AFB smear (×3)</strong> and <strong>GeneXpert MTB/RIF</strong> per MOH TB CPG; maintain respiratory precautions if symptomatic.{_ptx_guard_cad_en}</p>'
            )
            nota_ms = f"Risiko tinggi TB aktif disyaki (Skor TB: {_tb_cal_pct:.1f}% &gt;= 50.0%) — semakan MO, Sputum AFB x3 dan GeneXpert MTB/RIF wajib mengikut CPG KKM."
            nota_en = f"High-risk Active PTB suspected (Calibrated TB: {_tb_cal_pct:.1f}% &gt;= 50.0%) — urgent MO correlation, Sputum AFB ×3, and GeneXpert MTB/RIF required per MOH TB CPG."
            findings_li = _build_dynamic_findings(is_high=True)
        elif _v26_nontb_dom:
            _is_ptx_t3 = (_pneumo_pct >= 40.0) and (_top_en == "Pneumothorax")
            _tb_border_ms = f" berserta <strong>Isyarat TB Sempadan ({_tb_cal_pct:.1f}% &gt;= ambang {_active_tb_thr_rep:.1f}%)</strong>" if _v26_tier == 3 else f" (Skor TB rendah {_tb_cal_pct:.1f}%)"
            _tb_border_en = f" alongside a <strong>Borderline TB Signal ({_tb_cal_pct:.1f}% &gt;= {_active_tb_thr_rep:.1f}% floor)</strong>" if _v26_tier == 3 else f" (Calibrated PTB low at {_tb_cal_pct:.1f}%)"
            _top_code_dom = str(_hl_res.get("top_class_code") or "")
            if is_effusion_dominant and (_top_en == "Pleural Effusion"):
                desc_ms = (
                    f"Keabnormalan bukan-TB dominan dikesan: <strong>Efusi Pleura ({eff_score:.1f}%)</strong>{_tb_border_ms}. "
                    "Rujuk Pegawai Perubatan (MO) untuk ultrasound dada serta korelasi klinikal bagi membezakan efusi parapneumonik daripada Tibi Pleura."
                )
                desc_en = (
                    f"Dominant non-TB finding detected: <strong>Pleural Effusion ({eff_score:.1f}%)</strong>{_tb_border_en}. "
                    "Refer to Medical Officer (MO) for thoracic ultrasound and clinical correlation to exclude coexisting PTB / tuberculous pleurisy."
                )
                imp_ms = (
                    f"Keabnormalan pleura bukan-TB dominan (<strong>Efusi Pleura: {eff_score:.1f}%</strong>{_tb_border_ms}).<br>"
                    "Pertimbangkan <em>Parapneumonic Effusion</em>, <em>Tuberculous Pleurisy</em>, atau efusi eksudatif/transudatif lain mengikut klinikal."
                )
                imp_en = (
                    f"Dominant non-TB pleural abnormality (<strong>Pleural Effusion: {eff_score:.1f}%</strong>{_tb_border_en}).<br>"
                    "Primary differentials include <em>Parapneumonic Effusion</em>, <em>Tuberculous Pleurisy</em>, or systemic fluid overload pending workup."
                )
                cad_ms = (
                    '<p style="margin: 0 0 6px; color: #b45309;"><strong>Penilaian Pegawai Perubatan (MO):</strong> Semak tanda vital/SpO2 dan pertimbangkan ultrasound dada / <em>thoracentesis diagnostik</em> jika bergejala atau saiz efusi ketara.</p>'
                    '<p style="margin: 0; color: #b45309;"><strong>Pengecualian Tibi Serentak:</strong> Jalankan ujian cecair pleura (<em>ADA, AFB, Kultur</em>) serta Sputum AFB / GeneXpert bagi menyingkirkan TB aktif/pleura.</p>'
                )
                cad_en = (
                    '<p style="margin: 0 0 6px; color: #b45309;"><strong>Medical Officer (MO) Evaluation:</strong> Perform bedside clinical/SpO2 review and consider thoracic ultrasound / <em>diagnostic thoracentesis</em> as clinically indicated.</p>'
                    '<p style="margin: 0; color: #b45309;"><strong>Coexisting TB Exclusion:</strong> Correlate clinically and obtain pleural fluid analysis (<em>ADA, AFB, MTB culture</em>) / sputum microbiology to exclude PTB.</p>'
                )
            elif _is_ptx_t3 or _ptx_defer_spiro:
                desc_ms = (
                    f"Keabnormalan bukan-TB dominan dikesan: <strong>{_top_ms} ({_top_pct:.1f}%)</strong> dengan isyarat pneumotoraks ({_pneumo_pct:.1f}%){_tb_border_ms}. "
                    "Semakan segera Pegawai Perubatan (MO) diperlukan; <strong>TANGGUHKAN ujian Spirometri</strong>."
                )
                desc_en = (
                    f"Dominant non-TB finding detected: <strong>{_top_en} ({_top_pct:.1f}%)</strong> with elevated pneumothorax signal ({_pneumo_pct:.1f}%){_tb_border_en}. "
                    "Prompt Medical Officer pleural-line evaluation is required; <strong>DEFER Spirometry</strong>."
                )
                imp_ms = (
                    f"Keabnormalan bukan-TB dominan yang memerlukan pengesahan klinikal segera: <strong>{_top_ms} ({_top_pct:.1f}%)</strong> (Pneumotoraks: {_pneumo_pct:.1f}%).<br>"
                    "Sahkan garisan pleura secara klinikal dan radiografik sebelum sebarang ujian fungsi paru-paru, sambil menolak Tibi serentak jika bergejala."
                )
                imp_en = (
                    f"Dominant non-TB radiographic finding requiring urgent clinical verification: <strong>{_top_en} ({_top_pct:.1f}%)</strong> (Pneumothorax signal: {_pneumo_pct:.1f}%).<br>"
                    "Exclude pneumothorax directly before pulmonary function testing, while correlating clinically to exclude coexisting PTB."
                )
                cad_ms = (
                    '<p style="margin: 0 0 6px; color: #c0392b;"><strong>Semakan Segera Pegawai Perubatan (MO):</strong> Periksa SpO2, sesak nafas, bunyi nafas asimetrik, dan teliti pinggir pleura pada CXR asal.</p>'
                    '<p style="margin: 0; color: #b91c1c;"><strong>Amaran Kontraindikasi:</strong> <strong>TANGGUHKAN Spirometri</strong>; lakukan ujian kahak AFB / GeneXpert jika terdapat gejala PTB.</p>'
                )
                cad_en = (
                    '<p style="margin: 0 0 6px; color: #c0392b;"><strong>Prompt Medical Officer Review:</strong> Check SpO2, dyspnoea, asymmetric breath sounds, and closely inspect apical/lateral pleural lines on the native CXR.</p>'
                    '<p style="margin: 0; color: #b91c1c;"><strong>Safety Guard:</strong> <strong>DEFER Spirometry</strong> until pneumothorax is excluded; perform sputum AFB / GeneXpert if TB symptoms coexist.</p>'
                )
            else:
                desc_ms = (
                    f"Keabnormalan bukan-TB dominan dikesan: <strong>{_top_ms} ({_top_pct:.1f}%)</strong>{_tb_border_ms}. "
                    "Keutamaan klinikal ialah menilai lesi bukan-TB dominan di samping korelasi klinikal untuk menyingkirkan PTB serentak."
                )
                desc_en = (
                    f"Dominant non-TB thoracic finding detected: <strong>{_top_en} ({_top_pct:.1f}%)</strong>{_tb_border_en}. "
                    "Clinical priority is targeted evaluation of the leading non-TB abnormality alongside clinical correlation to exclude coexisting PTB."
                )
                imp_ms = (
                    f"Keabnormalan toraks bukan-TB dominan dikesan: <strong>{_top_ms} ({_top_pct:.1f}%)</strong>{_tb_border_ms}.<br>"
                    "Penilaian klinikal MO ke atas radiograf asal serta korelasi gejala diperlukan bagi menentukan keutamaan siasatan LHI dan pengecualian PTB."
                )
                imp_en = (
                    f"Dominant non-TB thoracic abnormality detected: <strong>{_top_en} ({_top_pct:.1f}%)</strong>{_tb_border_en}.<br>"
                    "Direct Medical Officer review of the native radiograph is required to prioritise targeted non-TB workup alongside TB exclusion."
                )
                if _top_code_dom in ("CA_SPN_NODULE", "CA_MASS") or "Mass" in _top_en or "Nodule" in _top_en:
                    _co_con_ms = " Nilai juga jangkitan pneumonia/konsolidasi sekiranya demam atau batuk produktif." if con_score >= 25.0 else ""
                    _co_con_en = " Also correlate clinically for coexisting pneumonia/consolidation if febrile or symptomatic." if con_score >= 25.0 else ""
                    cad_ms = (
                        f'<p style="margin: 0 0 6px; color: #b45309;"><strong>Keutamaan MO &amp; Pengimejan Lanjutan (LHI Tier 2):</strong> Utamakan semakan lesi nodul/massa serta pertimbangkan imbasan <strong>Low-Dose CT (LDCT) / CT Toraks</strong> dan rujukan Respiratori.{_co_con_ms}</p>'
                        '<p style="margin: 0; color: #b45309;"><strong>Pengecualian TB Serentak:</strong> Padankan gejala klinikal &amp; jalankan ujian kahak (Sputum AFB / GeneXpert MTB/RIF) jika perlu untuk menyingkirkan PTB serentak.</p>'
                    )
                    cad_en = (
                        f'<p style="margin: 0 0 6px; color: #b45309;"><strong>Priority MO Review &amp; Tier 2 Imaging:</strong> Prioritise evaluation of the focal nodule/mass signal via <strong>Low-Dose CT (LDCT) / Chest CT</strong> and Respiratory referral.{_co_con_en}</p>'
                        '<p style="margin: 0; color: #b45309;"><strong>Coexisting PTB Exclusion:</strong> Correlate clinically and obtain Sputum AFB / GeneXpert MTB/RIF if symptomatic to exclude concurrent TB.</p>'
                    )
                elif _top_code_dom == "TB_ACT_CONSOLIDATION":
                    cad_ms = (
                        '<p style="margin: 0 0 6px; color: #b45309;"><strong>Keutamaan Penilaian MO (Pneumonia / Konsolidasi):</strong> Semak gejala klinikal, SpO2, dan mulakan rawatan pneumonia / antibiotik mengikut indikasi klinikal serta ulang CXR susulan.</p>'
                        '<p style="margin: 0; color: #b45309;"><strong>Pengecualian TB Serentak:</strong> Laksanakan ujian kahak (Sputum AFB / GeneXpert MTB/RIF) jika bergejala TB atau tidak sembuh.</p>'
                    )
                    cad_en = (
                        '<p style="margin: 0 0 6px; color: #b45309;"><strong>Priority MO Assessment (Pneumonia / Consolidation):</strong> Correlate clinically with fever/cough/SpO2, initiate guideline-directed pneumonia management as indicated, and arrange follow-up CXR.</p>'
                        '<p style="margin: 0; color: #b45309;"><strong>Coexisting PTB Exclusion:</strong> Order Sputum AFB / GeneXpert MTB/RIF alongside clinical assessment to exclude concurrent PTB.</p>'
                    )
                elif _top_en == "Cardiomegaly":
                    cad_ms = (
                        '<p style="margin: 0 0 6px; color: #b45309;"><strong>Semakan Kardiovaskular MO:</strong> Periksa tekanan darah, tanda kegagalan jantung / kongesi paru-paru, dan jalankan ujian <strong>ECG 12-saluran</strong> serta pertimbangkan <strong>Ekokardiografi</strong>.</p>'
                        '<p style="margin: 0; color: #b45309;"><strong>Nota Klinikal:</strong> Tiada indikasi rawatan anti-TB empirik tanpa bukti mikrobiologi/klinikal TB.</p>'
                    )
                    cad_en = (
                        '<p style="margin: 0 0 6px; color: #b45309;"><strong>MO Cardiovascular Review:</strong> Check blood pressure, fluid overload signs, obtain a <strong>12-lead ECG</strong>, and consider <strong>Echocardiography</strong> referral.</p>'
                        '<p style="margin: 0; color: #b45309;"><strong>Clinical Note:</strong> Anti-TB therapy is NOT indicated for isolated cardiomegaly without TB evidence.</p>'
                    )
                elif _top_en == "Pulmonary Hyperinflation":
                    cad_ms = (
                        '<p style="margin: 0 0 6px; color: #b45309;"><strong>Penilaian Saluran Pernafasan (COPD / Asma — LHI Tier 1):</strong> Rujuk Pegawai Perubatan (MO), jalankan ujian <strong>Spirometri (Tier 1)</strong>, dan tawarkan khidmat berhenti merokok <strong>mQuit (Akta 852)</strong>.</p>'
                    )
                    cad_en = (
                        '<p style="margin: 0 0 6px; color: #b45309;"><strong>Airway Evaluation (COPD / Asthma — LHI Tier 1):</strong> Refer for Medical Officer assessment, arrange baseline <strong>Tier 1 Spirometry</strong>, and offer <strong>mQuit cessation (Act 852)</strong>.</p>'
                    )
                else:
                    cad_ms = (
                        f'<p style="margin: 0 0 6px; color: #b45309;"><strong>Penilaian Pegawai Perubatan (MO):</strong> Utamakan semakan <strong>{_top_ms} ({_top_pct:.1f}%)</strong>; pertimbangkan LDCT, Spirometri atau rawatan berkaitan di samping ujian mikrobiologi TB (AFB / GeneXpert) jika bergejala.</p>'
                    )
                    cad_en = (
                        f'<p style="margin: 0 0 6px; color: #b45309;"><strong>Medical Officer (MO) Correlation:</strong> Prioritise investigation of <strong>{_top_en} ({_top_pct:.1f}%)</strong> via LDCT, Tier 1 Spirometry, or clinical management alongside sputum TB exclusion.</p>'
                    )
            nota_ms = f"Keabnormalan bukan-TB dominan ({_top_ms}: {_top_pct:.1f}%; TB Sempadan: {_tb_cal_pct:.1f}%) — semakan klinikal MO dan pengecualian PTB serentak diperlukan."
            nota_en = f"Dominant non-TB abnormality ({_top_en}: {_top_pct:.1f}%; Calibrated TB: {_tb_cal_pct:.1f}%) — direct Medical Officer correlation required to prioritise non-TB workup and exclude coexisting PTB."
            findings_li = _build_dynamic_findings(is_high=(_top_pct >= 70.0))
        elif _v26_tier == 4:
            desc_ms = (
                f"Skor TB terkalibrasi berada dalam julat sempadan/tidak pasti ({_tb_cal_pct:.1f}% &gt;= ambang sensitif {_active_tb_thr_rep:.1f}%, tanpa keabnormalan bukan-TB dominan &gt;= 20%). "
                "Oleh kerana PPV klinikal dalam julat ini adalah rendah, semakan Pegawai Perubatan (MO) dan korelasi gejala diperlukan sebelum sebarang diagnosis atau rawatan TB."
            )
            desc_en = (
                f"Calibrated TB probability lies in the borderline/indeterminate zone ({_tb_cal_pct:.1f}% &gt;= sensitive {_active_tb_thr_rep:.1f}% floor, no dominant non-TB finding &gt;= 20%). "
                "Given modest post-test PPV in this band, Medical Officer (MO) clinical correlation and targeted sputum microbiology if symptomatic are required."
            )
            findings_li = _build_dynamic_findings(is_high=False)
            imp_ms = (
                f"Keputusan saringan TB tidak pasti / sempadan ({_tb_cal_pct:.1f}% &gt;= {_active_tb_thr_rep:.1f}%).<br>"
                "Bukan bukti kukuh TB aktif secara bersendirian; perlukan semakan radiograf asal oleh MO dan penilaian gejala klinikal."
            )
            imp_en = (
                f"Indeterminate / Borderline TB triage result ({_tb_cal_pct:.1f}% &gt;= {_active_tb_thr_rep:.1f}% floor).<br>"
                "Not diagnostic of active PTB in isolation; requires Medical Officer radiographic correlation and symptom assessment."
            )
            _ptx_guard_cad_ms = " <strong>(Tangguhkan Spirometri sehingga pneumotoraks disingkirkan.)</strong>" if _ptx_defer_spiro else ""
            _ptx_guard_cad_en = " <strong>(Defer Spirometry until pneumothorax is excluded.)</strong>" if _ptx_defer_spiro else ""
            cad_ms = (
                '<p style="margin: 0 0 6px; color: #b45309;"><strong>Semakan Pegawai Perubatan (MO):</strong> Padankan X-Ray asal dengan sejarah gejala TB (batuk &gt;= 2 minggu, demam, susut berat badan) dan faktor risiko.</p>'
                f'<p style="margin: 0; color: #b45309;"><strong>Ujian Pengesahan Bersasar:</strong> Jalankan ujian <strong>Sputum AFB / GeneXpert MTB/RIF</strong> jika pesakit bergejala atau berisiko tinggi mengikut CPG TB KKM.{_ptx_guard_cad_ms}</p>'
            )
            cad_en = (
                '<p style="margin: 0 0 6px; color: #b45309;"><strong>Medical Officer (MO) Correlation:</strong> Review the native radiograph against TB symptom history (cough &gt;= 2 weeks, fever, weight loss) and contact risk.</p>'
                f'<p style="margin: 0; color: #b45309;"><strong>Targeted Microbiology:</strong> Obtain <strong>Sputum AFB / GeneXpert MTB/RIF</strong> when clinically symptomatic or in high-risk contacts per MOH TB CPG.{_ptx_guard_cad_en}</p>'
            )
            nota_ms = f"Saringan TB sempadan/tidak pasti ({_tb_cal_pct:.1f}% &gt;= {_active_tb_thr_rep:.1f}%) — korelasi klinikal MO diperlukan sebelum pelepasan atau siasatan kahak."
            nota_en = f"Indeterminate / Borderline TB triage ({_tb_cal_pct:.1f}% &gt;= {_active_tb_thr_rep:.1f}%) — direct MO clinical correlation required prior to sign-off or sputum testing."
        elif _v26_subtier == "safety_net":
            _trig_ms = []
            _trig_en = []
            if _fib_score >= 35.0:
                _trig_ms.append(f"Fibrosis / Parut Retikular: {_fib_score:.1f}%")
                _trig_en.append(f"Fibrosis / Reticular Scarring: {_fib_score:.1f}%")
            if (_nod_score >= 22.0 and (age_years is None or age_years >= 40.0 or _has_smoke_occ)) or _nod_score >= 28.0:
                _trig_ms.append(f"Nodul: {_nod_score:.1f}%")
                _trig_en.append(f"Nodule: {_nod_score:.1f}%")
            if _perihilar_mass_flag:
                _trig_ms.append(f"{'Massa Mediastinum / Hilar' if _is_mediastinal_mass else 'Massa Parenkim'}: {_mass_pct:.1f}%")
                _trig_en.append(f"{'Mediastinal / Hilar Mass' if _is_mediastinal_mass else 'Parenchymal Mass'}: {_mass_pct:.1f}%")
            if eff_score >= 20.0:
                _trig_ms.append(f"Efusi Pleura: {eff_score:.1f}%")
                _trig_en.append(f"Pleural Effusion: {eff_score:.1f}%")
            if _cardio_pct >= 40.0:
                _trig_ms.append(f"Kardiomegali: {_cardio_pct:.1f}%")
                _trig_en.append(f"Cardiomegaly: {_cardio_pct:.1f}%")
            if _pneumo_pct >= 40.0:
                _trig_ms.append(f"Pneumotoraks: {_pneumo_pct:.1f}%")
                _trig_en.append(f"Pneumothorax: {_pneumo_pct:.1f}%")
            if _hyper_pct >= 20.0:
                _trig_ms.append(f"Hiperinflasi: {_hyper_pct:.1f}%")
                _trig_en.append(f"Hyperinflation: {_hyper_pct:.1f}%")
            if _wo_detected_rep:
                _wo_side_t = str(_sv2.get("unilateral_whiteout_side") or "Hemithorax")
                _wo_pct_t = float(_sv2.get("unilateral_whiteout_pct") or 0.0)
                _trig_ms.append(f"Kelegapan Penuh Hemitoraks ({_wo_side_t}: {_wo_pct_t:.1f}%)")
                _trig_en.append(f"Massive Hemithorax White-Out ({_wo_side_t}: {_wo_pct_t:.1f}%)")
            if not _trig_ms:
                _trig_ms.append(f"Semakan Keselamatan [{_rule_tag_str}]")
                _trig_en.append(f"Safety Rule Review [{_rule_tag_str}]")
            desc_ms = (
                f"Skor PTB aktif rendah ({_tb_cal_pct:.1f}%), namun jaring keselamatan klinikal [{_rule_tag_str}] mengesan petunjuk yang memerlukan tindakan "
                f"({', '.join(_trig_ms)}). Semak Peta Perhatian Ruang RAD-DINO dan jalankan penilaian segera Pegawai Perubatan (MO)."
            )
            desc_en = (
                f"Active PTB probability is low ({_tb_cal_pct:.1f}%), however clinical safety net [{_rule_tag_str}] flagged significant features "
                f"({', '.join(_trig_en)}). Inspect the RAD-DINO Spatial Attention map and perform prompt Medical Officer (MO) clinical correlation."
            )
            findings_li = _build_dynamic_findings(is_high=False)
            imp_ms = (
                f"Amaran keselamatan klinikal [{_rule_tag_str}] diaktifkan walaupun skor PTB terkalibrasi rendah ({_tb_cal_pct:.1f}%).<br>"
                "Semakan terus radiograf asal dan Peta Perhatian Ruang RAD-DINO oleh MO adalah wajib sebelum menamatkan kes."
            )
            imp_en = (
                f"Clinical safety alert [{_rule_tag_str}] triggered despite low calibrated PTB score ({_tb_cal_pct:.1f}%).<br>"
                "Direct Medical Officer review of the native radiograph and RAD-DINO Spatial Attention map is mandatory prior to clinical sign-off."
            )
            if _wo_detected_rep or _ptx_defer_spiro:
                cad_ms = (
                    '<p style="margin: 0 0 6px; color: #c0392b;"><strong>Semakan Keselamatan MO Segera (Wajib):</strong> Teliti radiograf asal bagi menolak efusi pleura masif, kolaps penuh paru-paru, atau pneumotoraks. Susun penilaian klinikal dan ultrasound dada mengikut keperluan.</p>'
                    '<p style="margin: 0; color: #b91c1c;"><strong>Amaran Keselamatan:</strong> <strong>TANGGUHKAN ujian Spirometri</strong> dan elakkan kelewatan susulan rutin sehingga punca hemitoraks akut disingkirkan.</p>'
                )
                cad_en = (
                    '<p style="margin: 0 0 6px; color: #c0392b;"><strong>Urgent Mandatory MO Review:</strong> Inspect the native CXR urgently to exclude massive pleural effusion, total lung collapse, or pneumothorax; consider immediate thoracic ultrasound.</p>'
                    '<p style="margin: 0; color: #b91c1c;"><strong>Contraindication Guard:</strong> <strong>DEFER Spirometry</strong> and do NOT schedule routine delayed interval CXR until acute hemithorax pathology is excluded.</p>'
                )
            else:
                followup_target_ms = "rujukan Pakar Pediatrik / pengimejan sesuai umur" if is_pediatric else "imbasan Low-Dose CT (LDCT), ekokardiografi/ECG (jika kardiomegali), Spirometri (Tier 1), atau ulangan X-Ray Dada"
                followup_target_en = "paediatric specialist review / age-appropriate imaging" if is_pediatric else "Low-Dose CT (LDCT), ECG/echocardiography (if cardiomegaly), Tier 1 Spirometry, or interval follow-up CXR"
                cad_ms = (
                    '<p style="margin: 0 0 6px; color: #d35400;"><strong>Semakan Keselamatan MO (Wajib):</strong> Teliti imej X-Ray asal serta Peta Perhatian Ruang RAD-DINO dan padankan dengan sejarah penyakit terdahulu atau faktor risiko (batuk <span class="math-op">&gt;=</span> 2 minggu).</p>'
                    f'<p style="margin: 0; color: #d35400;"><strong>Pertimbangan LHI:</strong> Pertimbangkan {followup_target_ms} dan ujian mikrobiologi (AFB / GeneXpert) jika terdapat gejala klinikal aktif.</p>'
                )
                cad_en = (
                    '<p style="margin: 0 0 6px; color: #d35400;"><strong>Mandatory MO Review:</strong> Inspect the native CXR and RAD-DINO Spatial Attention focus, and correlate with prior history and symptoms (cough <span class="math-op">&gt;=</span> 2 weeks).</p>'
                    f'<p style="margin: 0; color: #d35400;"><strong>LHI Management:</strong> Consider {followup_target_en}, and microbiological exclusion (AFB / GeneXpert) if clinically warranted.</p>'
                )
            nota_ms = f"Jaring keselamatan klinikal [{_rule_tag_str}] diaktifkan (CTR: {ctr_inline_ms}); penilaian MO wajib sebelum menamatkan kes."
            nota_en = f"Clinical safety net [{_rule_tag_str}] triggered (CTR: {ctr_inline_en}); direct Medical Officer review mandatory prior to sign-off."
        else:
            desc_ms = (
                f"Tiada tanda Tibi Paru-paru aktif (PTB: {_tb_cal_pct:.1f}% < {_active_tb_thr_rep:.1f}%) atau keabnormalan toraks ketara dikesan oleh {model_version_esc}. "
                + ("Semakan Pegawai Perubatan (MO) tetap diperlukan bagi menilai jantung, mediastinum, ruang pleura dan tulang dada." if _is_raddino_ctr_na else f"Anggaran saiz jantung (CTR) ialah {ctr_display_ms}. Semakan MO tetap diperlukan.")
            )
            desc_en = (
                f"No active Pulmonary TB signal (PTB: {_tb_cal_pct:.1f}% < {_active_tb_thr_rep:.1f}%) or major thoracic abnormality detected by {model_version_esc}. "
                + "Formal Medical Officer review of the cardiac silhouette, mediastinum, pleura, and bony thorax remains mandatory."
            )
            low_bullets = [
                f"                    <li>{_bi('<strong>Skop Paru-paru &amp; Pleura (AI):</strong> Tiada tanda jelas konsolidasi, tompokan infiltrat PTB aktif, pneumotoraks atau cecair pleura ketara dikesan dalam kelas terkalibrasi AI.', '<strong>Lung Fields &amp; Pleura (AI Scope):</strong> No focal airspace consolidation, active PTB infiltrate, significant pleural effusion, or pneumothorax detected across calibrated AI classes.')}</li>",
                _ctr_finding_li(),
                f"                    <li>{_bi(f'<strong>Had Saringan AI ({model_version_esc}):</strong> Semakan Pegawai Perubatan tetap diperlukan bagi siluet jantung/mediastinum, pneumotoraks kecil, kelas yang dikecualikan, dan struktur tulang dada.', f'<strong>AI Diagnostic Scope ({model_version_esc}):</strong> Clinician inspection remains mandatory for cardiac/mediastinal contours, subtle apical pneumothoraces, withheld classes, and the bony thorax.')}</li>",
                f"                    <li>{_bi('<strong>Penting:</strong> Keputusan saringan AI ini tidak menggantikan pembacaan penuh X-Ray oleh Pegawai Perubatan (MO), terutamanya jika pesakit bergejala atau kualiti imej kurang memuaskan.', '<strong>Governance Note:</strong> This screening summary does not replace full radiographic interpretation by a Medical Officer, especially if cardiopulmonary symptoms persist or image quality is suboptimal.')}</li>",
            ]
            findings_li = "\n".join(low_bullets)
            imp_ms = (
                f"Risiko saringan AI rendah bagi PTB aktif ({_tb_cal_pct:.1f}%) &mdash; tiada tanda jangkitan <em>Tibi Paru-paru Aktif</em> dikesan dalam skop AI "
                f"(CTR: <strong>{ctr_inline_ms}</strong>; penilaian visual MO ke atas jantung, pleura dan tulang dada tetap diperlukan)."
            )
            imp_en = (
                f"Low AI probability for active PTB ({_tb_cal_pct:.1f}%) &mdash; no radiological signs of active <em>Pulmonary Tuberculosis</em> detected within AI scope "
                f"(CTR: <strong>{ctr_inline_en}</strong>; visual clinician review of the cardiac silhouette, pleura, and ribs remains mandatory)."
            )
            if has_qa_suboptimal or has_high_risk_profile:
                lhi_opt_ms = "Spirometri" if is_pediatric else "Spirometri / LDCT"
                lhi_opt_en = "Spirometry" if is_pediatric else "Spirometry / LDCT"
                cad_ms = f'<p style="margin: 0;">Kualiti imej terjejas oleh artifak atau pesakit mempunyai faktor risiko klinikal &mdash; penilaian penuh Pegawai Perubatan (MO), ulangan CXR bebas artifak, dan/atau pertimbangan ujian lanjutan LHI ({lhi_opt_ms}) disyorkan mengikut gejala klinikal.</p>'
                cad_en = f'<p style="margin: 0;">Image quality is affected by external artifacts or the patient carries clinical risk factors &mdash; comprehensive Medical Officer (MO) assessment, artifact-free repeat CXR, and/or LHI diagnostic evaluation ({lhi_opt_en}) are advised per clinical symptoms.</p>'
            else:
                cad_ms = (
                    '<p style="margin: 0 0 6px;">Teruskan pemantauan mengikut protokol saringan kesihatan rutin KKM.</p>'
                    '<p style="margin: 0;">Tiada susulan X-Ray segera diperlukan melainkan pesakit mempunyai gejala berterusan (seperti batuk <span class="math-op">&gt;=</span> 2 minggu).</p>'
                )
                cad_en = (
                    '<p style="margin: 0 0 6px;">Continue routine primary care surveillance in accordance with MOH screening protocols.</p>'
                    '<p style="margin: 0;">No urgent repeat chest radiograph is indicated unless persistent respiratory symptoms (e.g., cough <span class="math-op">&gt;=</span> 2 weeks) are present.</p>'
                )
            nota_ms = f"Tiada tanda Tibi Paru-paru aktif dalam skop AI (CTR: {ctr_inline_ms}); semakan rasmi oleh Pegawai Perubatan tetap diperlukan."
            nota_en = f"No active PTB parenchymal signs within AI screening scope (CTR: {ctr_inline_en}); formal clinician review remains mandatory."
    elif score > 70:
        if is_effusion_dominant:
            klas_ms = "ABNORMALITY DETECTED — DISYAKI EFUSI PLEURA / KONSOLIDASI KETARA (RISIKO TINGGI)"
            klas_en = "SIGNIFICANT PLEURAL EFFUSION / BASAL CONSOLIDATION (HIGH RISK)"
            desc_ms = (
                "Tanda efusi pleura (cecair pleura) atau konsolidasi yang jelas dikesan pada bahagian bawah paru-paru. "
                "Rujuk segera kepada Pegawai Perubatan (MO) untuk pemeriksaan klinikal dan membezakan punca jangkitan paru-paru atau Tibi Pleura."
            )
            desc_en = (
                "Prominent basal or costophrenic opacification consistent with pleural effusion and/or airspace consolidation detected. "
                "Urgent Medical Officer (MO) assessment is required to differentiate parapneumonic effusion from tuberculous pleurisy."
            )
            imp_ms = (
                "Tanda efusi pleura / konsolidasi bawah paru-paru yang ketara dikesan.<br>"
                "Kemungkinan punca klinikal termasuk <em>Parapneumonic Effusion / Pneumonia</em>, <em>Tuberculous Pleurisy</em>, atau punca cecair pleura lain mengikut pemeriksaan klinikal."
            )
            imp_en = (
                "Significant pleural/basal abnormality detected (Pleural Effusion / Airspace Consolidation).<br>"
                "Primary differentials include <em>Parapneumonic Effusion / Bacterial Pneumonia</em>, <em>Tuberculous Pleurisy</em>, or other exudative effusions pending clinical workup."
            )
            cad_ms = (
                '<p style="margin: 0 0 6px; color: #c0392b;"><strong>Rujukan Segera Pegawai Perubatan (MO) / Kecemasan:</strong> Pemeriksaan klinikal lengkap, semak paras oksigen (SpO2), serta pertimbangkan ultrasound dada / <em>thoracentesis</em> mengikut keperluan klinikal.</p>'
                '<p style="margin: 0; color: #c0392b;"><strong>Ujian Pengesahan Makmal:</strong> Hantar sampel kahak (<strong>Sputum AFB x3 / GeneXpert MTB/RIF</strong>) serta ujian cecair pleura (<em>ADA, AFB, Culture</em>) jika disyaki Tibi Pleura mengikut CPG KKM.</p>'
            )
            cad_en = (
                '<p style="margin: 0 0 6px; color: #c0392b;"><strong>Urgent Medical Officer (MO) Review:</strong> Perform immediate clinical assessment, oxygenation check, and consider thoracic ultrasound / <em>diagnostic thoracentesis</em> as indicated.</p>'
                '<p style="margin: 0; color: #c0392b;"><strong>Microbiological Confirmation:</strong> Submit sputum specimens (<strong>Sputum AFB ×3 &amp; GeneXpert MTB/RIF</strong>) and pleural fluid analysis (<em>ADA, AFB smear &amp; MTB culture</em>) per MOH TB CPG.</p>'
            )
            nota_ms = (
                "Tompokan ketara pada bahagian bawah paru-paru selari dengan Efusi Pleura / Konsolidasi. "
                "Sila rujuk segera untuk penilaian klinikal, ultrasound dada, dan ujian pengesahan Tibi atau jangkitan paru-paru."
            )
            nota_en = (
                "Significant basal opacity consistent with pleural effusion / airspace consolidation detected. "
                "Urgent clinical evaluation, thoracic ultrasound, and targeted pleural/microbiological workup are advised."
            )
        else:
            klas_ms = "RISIKO TINGGI TIBI PARU-PARU (PTB)"
            klas_en = "HIGH PROBABILITY OF ACTIVE PULMONARY TB (HIGH RISK)"
            desc_ms = (
                "Tanda X-Ray menunjukkan risiko tinggi ke arah Tibi Paru-paru (PTB) aktif"
                + (" berserta tanda sekunder Efusi Pleura / Pleuritis TB" if eff_score >= 35.0 else "")
                + ". Sila rujuk Pegawai Perubatan (MO) dengan segera untuk pemeriksaan klinikal dan ujian pengesahan."
            )
            desc_en = (
                "High-probability radiographic features suspicious for active Pulmonary Tuberculosis (PTB) detected"
                + (" with associated pleural effusion / tuberculous pleurisy features" if eff_score >= 35.0 else "")
                + ". Immediate Medical Officer (MO) evaluation and microbiological confirmation are advised."
            )
            imp_ms = (
                "Perubahan radiologi berisiko tinggi dikesan oleh saringan AI.<br>"
                "Penemuan X-Ray menyokong kemungkinan <em>Tibi Paru-paru Aktif (PTB)</em> atau tompokan paru-paru"
                + (" (berserta penglibatan efusi pleura)" if eff_score >= 35.0 else "")
                + " yang memerlukan pengesahan Pegawai Perubatan."
            )
            imp_en = (
                "Significant radiological abnormality flagged within AI lung screening scope.<br>"
                "Findings support suspected <em>Active Pulmonary Tuberculosis (PTB)</em> or substantial parenchymal/pleural pathology requiring clinical confirmation."
            )
            cad_ms = (
                '<p style="margin: 0 0 6px; color: #c0392b;"><strong>Rujukan Segera Pegawai Perubatan (MO):</strong> Pemeriksaan klinikal lengkap dan saringan gejala TB.</p>'
                '<p style="margin: 0; color: #c0392b;"><strong>Ujian Pengesahan Kahak:</strong> Hantar sampel <strong>Sputum AFB (x3)</strong> dan <strong>GeneXpert MTB/RIF</strong> mengikut garis panduan CPG TB KKM. Amalkan kawalan jangkitan (pelitup muka / pengasingan) jika pesakit bergejala.</p>'
            )
            cad_en = (
                '<p style="margin: 0 0 6px; color: #c0392b;"><strong>Immediate Medical Officer (MO) Referral:</strong> Conduct full clinical evaluation and respiratory symptom review.</p>'
                '<p style="margin: 0; color: #c0392b;"><strong>Microbiological Confirmation:</strong> Order <strong>Sputum AFB smear (×3)</strong> and <strong>GeneXpert MTB/RIF</strong> per MOH TB CPG; enforce airborne infection control precautions if symptomatic.</p>'
            )
            nota_ms = (
                "Saringan AI mengesan tanda berisiko tinggi (disyaki Tibi Paru-paru aktif atau keabnormalan ketara). "
                "Rujukan segera ke MO dan ujian kahak (Sputum AFB, GeneXpert MTB/RIF & Kultur MTB) disyorkan mengikut CPG KKM."
            )
            nota_en = (
                "High-risk radiographic findings flagged (possible active Pulmonary Tuberculosis or significant parenchymal/pleural disease). "
                "Immediate clinical correlation and microbiological confirmation (Sputum AFB, GeneXpert MTB/RIF, and MTB Culture) are recommended."
            )
        color = "#e74c3c"
        findings_li = _build_dynamic_findings(is_high=True)
    elif score > 30:
        if is_effusion_dominant:
            klas_ms = "KEABNORMALAN SEDERHANA — DISYAKI EFUSI PLEURA / KONSOLIDASI (PERLU SEMAKAN MO)"
            klas_en = "MODERATE PLEURAL / BASAL OPACITY (MO REVIEW INDICATED)"
            desc_ms = (
                "Tanda sederhana efusi pleura (cecair pleura) atau konsolidasi dikesan pada bahagian bawah paru-paru. "
                "Sila nilai gejala klinikal pesakit dan rujuk Pegawai Perubatan (MO)."
            )
            desc_en = (
                "Moderate basal or pleural opacification (pleural effusion / airspace consolidation) noted. "
                "Clinical correlation and direct Medical Officer review are recommended."
            )
        else:
            klas_ms = "RISIKO SEDERHANA / PERUBAHAN PARU-PARU SEDERHANA"
            klas_en = "INDETERMINATE / MODERATE PROBABILITY OF ABNORMALITY"
            desc_ms = (
                "Terdapat perubahan sederhana atau tidak spesifik pada paru-paru. "
                "Sila nilai gejala pesakit dan dapatkan semakan Pegawai Perubatan (MO)."
            )
            desc_en = (
                "Equivocal or non-specific parenchymal/pleural changes detected within the AI screening scope. "
                "Correlate clinically with presenting symptoms and refer for Medical Officer review."
            )
        color = "#f39c12"
        findings_li = _build_dynamic_findings(is_high=False)
        imp_ms = (
            "Perubahan radiologi sederhana atau tidak spesifik dikesan oleh AI.<br>"
            "Penemuan perlu disemak oleh Pegawai Perubatan bagi menyingkirkan kemungkinan PTB peringkat awal, jangkitan saluran pernafasan (LRTI), atau efusi pleura."
        )
        imp_en = (
            "Moderate or non-specific radiographic abnormality detected within AI scope.<br>"
            "Direct clinician review is required; early PTB, lower respiratory tract infection (LRTI), or mild effusion cannot be excluded."
        )
        cad_ms = (
            '<p style="margin: 0 0 6px; color: #d35400;"><strong>Penilaian Klinikal:</strong> Semak gejala pesakit (batuk <span class="math-op">&gt;=</span> 2 minggu, batuk berdarah, demam malam, sakit dada, susut berat badan) serta sejarah kontak rapat TB.</p>'
            '<p style="margin: 0; color: #d35400;"><strong>Tindakan Susulan:</strong> Pertimbangkan ujian kahak (<strong>Sputum AFB / GeneXpert MTB/RIF</strong>) atau ulangan <strong>X-Ray Dada susulan</strong> mengikut arahan MO.</p>'
        )
        cad_en = (
            '<p style="margin: 0 0 6px; color: #d35400;"><strong>Clinical Correlation:</strong> Review respiratory symptoms (cough <span class="math-op">&gt;=</span> 2 weeks, haemoptysis, night sweats, pleuritic pain, weight loss) and TB contact history.</p>'
            '<p style="margin: 0; color: #d35400;"><strong>Follow-Up:</strong> Consider <strong>Sputum AFB smear / GeneXpert MTB/RIF</strong>, clinical review of extraparenchymal structures, or interval follow-up CXR.</p>'
        )
        nota_ms = (
            "Terdapat perubahan sederhana pada paru-paru atau pleura. PTB aktif atau masalah paru-paru lain tidak dapat dikecualikan tanpa penilaian lanjut MO."
        )
        nota_en = (
            "Moderate parenchymal or pleural signal noted within AI screening scope. Active PTB or non-TB pulmonary pathology cannot be excluded without direct MO review."
        )
    elif non_tb_safety_net or has_safety_warning or _has_rule_banner:
        _trig_ms = []
        _trig_en = []
        if _fib_score >= 35.0:
            _trig_ms.append(f"Fibrosis: {_fib_score:.1f}%")
            _trig_en.append(f"Fibrosis: {_fib_score:.1f}%")
        if (_nod_score >= 22.0 and (age_years is None or age_years >= 40.0 or _has_smoke_occ)) or _nod_score >= 28.0:
            _trig_ms.append(f"Nodul: {_nod_score:.1f}%")
            _trig_en.append(f"Nodule: {_nod_score:.1f}%")
        if _perihilar_mass_flag:
            mass_trig_pct = _mass_pct if _mass_pct >= 20.0 else max(_mass_pct, _calc_pct)
            if _is_mediastinal_mass:
                _trig_ms.append(f"Massa Mediastinum / Hilar: {mass_trig_pct:.1f}%")
                _trig_en.append(f"Mediastinal / Hilar Mass: {mass_trig_pct:.1f}%")
            else:
                _trig_ms.append(f"Massa Parenkim: {mass_trig_pct:.1f}%")
                _trig_en.append(f"Parenchymal Mass: {mass_trig_pct:.1f}%")
        if _med_pct >= 45.0:
            _trig_ms.append(f"Pelebaran Mediastinum: {_med_pct:.1f}%")
            _trig_en.append(f"Mediastinal Widening: {_med_pct:.1f}%")
        if _hilar_pct >= 25.0:
            _trig_ms.append(f"Adenopati Hilar: {_hilar_pct:.1f}%")
            _trig_en.append(f"Hilar Adenopathy: {_hilar_pct:.1f}%")
        if _ild_flag:
            _trig_ms.append(f"Corak Retikular/ILD: {_ild_pct:.1f}%")
            _trig_en.append(f"Reticular/ILD: {_ild_pct:.1f}%")
        if eff_score >= 20.0:
            _trig_ms.append(f"Efusi Pleura: {eff_score:.1f}%")
            _trig_en.append(f"Pleural Effusion: {eff_score:.1f}%")
        if cardiomegaly_flag:
            _trig_ms.append(f"Kardiomegali: {_cardio_pct:.1f}% (CTR {ctr_display_ms})")
            _trig_en.append(f"Cardiomegaly: {_cardio_pct:.1f}% (CTR {ctr_display_en})")
        if _pneumo_pct >= active_pneumo_thr_rep:
            _trig_ms.append(f"Pneumotoraks: {_pneumo_pct:.1f}%")
            _trig_en.append(f"Pneumothorax: {_pneumo_pct:.1f}%")
        if _asym_flag and not _trig_ms:
            _trig_ms.append(f"Asimetri Hemitoraks Ketara (Efusi: {eff_score:.1f}%)")
            _trig_en.append(f"Marked Hemithorax Asymmetry (Effusion: {eff_score:.1f}%)")
        if bool(_sv2.get("unilateral_whiteout_detected")):
            _wo_side_t = str(_sv2.get("unilateral_whiteout_side") or "Hemithorax")
            _wo_pct_t = float(_sv2.get("unilateral_whiteout_pct") or 0.0)
            _trig_ms.append(f"Kelegapan Penuh Hemitoraks ({_wo_side_t}: {_wo_pct_t:.1f}%)")
            _trig_en.append(f"Massive Hemithorax White-Out ({_wo_side_t}: {_wo_pct_t:.1f}%)")
        if not _trig_ms:
            if con_score >= 25.0:
                _trig_ms.append(f"Konsolidasi: {con_score:.1f}%")
                _trig_en.append(f"Consolidation: {con_score:.1f}%")
            else:
                _trig_ms.append("Semakan Keselamatan / MO")
                _trig_en.append("Safety Rule / MO Review")

        if _has_emergency_banner:
            klas_ms = "AMARAN KECEMASAN — PENILAIAN SEGERA PEGAWAI PERUBATAN (MO)"
            klas_en = "EMERGENCY ALERT — URGENT MEDICAL OFFICER (MO) REVIEW REQUIRED"
            color = "#dc2626"
        elif has_safety_warning and cardiomegaly_flag:
            klas_ms = "INDETERMINATE / SEMAKAN MO DIPERLUKAN — TANDA KARDIOMEGALI KETARA & PENEMUAN BUKAN-TB"
            klas_en = "INDETERMINATE / MO REVIEW REQUIRED — SIGNIFICANT CARDIOMEGALY & NON-TB FINDING"
            color = "#f39c12"
        elif has_safety_warning and not non_tb_safety_net:
            klas_ms = "INDETERMINATE / SEMAKAN MO DIPERLUKAN"
            klas_en = "INDETERMINATE / MO REVIEW REQUIRED"
            color = "#f39c12"
        else:
            klas_ms = "INDETERMINATE / PERUBAHAN RADIOLOGI BUKAN-TB DIKESAN — SEMAKAN MO DIPERLUKAN"
            klas_en = "INDETERMINATE / NON-TB RADIOGRAPHIC CHANGE DETECTED — MO REVIEW REQUIRED"
            color = "#f39c12"

        _attn_ref_ms = "Peta Perhatian Ruang RAD-DINO" if _is_v2_6_rep else "peta haba Grad-CAM"
        _attn_focus_ms = "kawasan bertanda Peta Perhatian Ruang RAD-DINO" if _is_v2_6_rep else "kawasan bertanda Grad-CAM"
        _attn_ref_en = "RAD-DINO Spatial Attention map" if _is_v2_6_rep else "active Grad-CAM localisation"
        _attn_focus_en = "highlighted RAD-DINO Spatial Attention" if _is_v2_6_rep else "highlighted Grad-CAM"
        _rule_tag_str = ", ".join(_triggered_rules) if _triggered_rules else "SAFETY-NET"
        desc_ms = (
            f"Skor PTB aktif ialah rendah ({score:.1f}%), namun enjin keselamatan klinikal [{_rule_tag_str}] mengesan petunjuk yang memerlukan tindakan "
            f"({', '.join(_trig_ms)}). "
            f"Sila semak {_attn_ref_ms} dan lakukan penilaian lanjut Pegawai Perubatan (MO)."
        )
        desc_en = (
            f"Although active PTB score is low ({score:.1f}%), the clinical safety rule engine [{_rule_tag_str}] flagged significant features "
            f"({', '.join(_trig_en)}). "
            f"Inspect the {_attn_ref_en} and perform Medical Officer (MO) clinical correlation."
        )
        findings_li = _build_dynamic_findings(is_high=False)
        if _asym_flag and max(_eff_r_pct, _eff_l_pct) < 20.0:
            _asym_li = (
                f"                    <li>{_bi('<strong>[BS-2b] Amaran Asimetri Hemitoraks Ketara:</strong> Asimetri struktur / kolaps dikesan dengan skor efusi model rendah (' + f'{eff_score:.1f}%' + '). Sahkan kemungkinan pneumotoraks, efusi pleura tersembunyi atau kolaps paru-paru dengan segera.', '<strong>[BS-2b] Marked Hemithorax Asymmetry Alert:</strong> Structural lung asymmetry/collapse detected with low calibrated effusion (' + f'{eff_score:.1f}%' + '). Urgent MO assessment required for possible pneumothorax, effusion, or collapse.')}</li>"
            )
            findings_li = f"{_asym_li}\n{findings_li}"
        imp_ms = (
            "Perubahan radiologi bukan-TB atau amaran keselamatan klinikal dikesan oleh AI walaupun skor kebarangkalian PTB aktif rendah.<br>"
            f"Semakan terperinci Pegawai Perubatan ke atas {_attn_focus_ms} dan radiograf asal disyorkan bagi menilai parut/fibrosis, nodul/ketulan hilar, pelebaran mediastinum, corak ILD, efusi atau pembesaran jantung."
        )
        imp_en = (
            "Significant non-TB abnormality or safety-net discrepancy flagged despite a low active PTB score.<br>"
            f"Direct Medical Officer review of the native CXR and {_attn_focus_en} regions is mandatory prior to clinical sign-off."
        )
        followup_target_ms = "rujukan Pakar Pediatrik / pengimejan sesuai umur" if is_pediatric else "imbasan Low-Dose CT (LDCT), ekokardiografi/ECG (jika kardiomegali), Spirometri (Tier 1), atau ulangan X-Ray Dada"
        followup_target_en = "paediatric specialist review / age-appropriate imaging" if is_pediatric else "Low-Dose CT (LDCT), ECG/echocardiography (if cardiomegaly), Tier 1 Spirometry, or interval follow-up CXR"
        cad_ms = (
            f'<p style="margin: 0 0 6px; color: #d35400;"><strong>Semakan Keselamatan MO (Wajib):</strong> Teliti imej X-Ray asal serta {_attn_focus_ms} dan padankan dengan sejarah penyakit terdahulu atau faktor risiko (batuk <span class="math-op">&gt;=</span> 2 minggu).</p>'
            f'<p style="margin: 0; color: #d35400;"><strong>Pertimbangan LHI:</strong> Pertimbangkan {followup_target_ms} dan ujian mikrobiologi (AFB / GeneXpert) jika terdapat gejala klinikal aktif.</p>'
        )
        cad_en = (
            f'<p style="margin: 0 0 6px; color: #d35400;"><strong>Mandatory MO Review:</strong> Inspect the native CXR and {_attn_focus_en} focus, and correlate with prior history and symptoms (cough <span class="math-op">&gt;=</span> 2 weeks).</p>'
            f'<p style="margin: 0; color: #d35400;"><strong>LHI Management:</strong> Consider {followup_target_en}, and microbiological exclusion (AFB / GeneXpert) if clinically warranted.</p>'
        )
        nota_ms = (
            f"Jaring keselamatan klinikal bukan-TB diaktifkan (CTR: {ctr_inline_ms}); "
            "penilaian Pegawai Perubatan (MO) diperlukan sebelum menamatkan kes."
        )
        nota_en = (
            f"Non-TB clinical safety net triggered (CTR: {ctr_inline_en}); "
            "direct Medical Officer evaluation is required prior to clinical sign-off."
        )
    elif cardiomegaly_flag:
        klas_ms = "RISIKO PTB AKTIF RENDAH — TANDA KARDIOMEGALI KETARA (SEMAKAN MO DISYORKAN)"
        klas_en = "LOW ACTIVE PTB RISK — SIGNIFICANT CARDIOMEGALY DETECTED (MO REVIEW ADVISED)"
        desc_ms = (
            f"Kebarangkalian Tibi Paru-paru aktif adalah rendah ({score:.1f}%), namun CTR: {ctr_inline_ms} "
            f"berserta isyarat pembesaran jantung ketara (<strong>Cardiomegaly: {_cardio_pct:.1f}%</strong>). "
            "Disyorkan penilaian kardiovaskular oleh Pegawai Perubatan (MO)."
        )
        desc_en = (
            f"Active PTB probability is low ({score:.1f}%), however CTR is {ctr_inline_en} "
            f"with a high cardiomegaly signal (<strong>Cardiomegaly: {_cardio_pct:.1f}%</strong>). "
            "Cardiovascular evaluation by a Medical Officer (MO) is advised."
        )
        color = "#d97706"
        findings_li = _build_dynamic_findings(is_high=False)
        imp_ms = (
            f"Risiko saringan AI rendah bagi PTB aktif, namun terdapat tanda <strong>Kardiomegali ketara</strong> "
            f"(Nisbah CTR: <strong>{ctr_inline_ms}</strong>; Kardiomegali AI: {_cardio_pct:.1f}%). "
            "Penilaian klinikal kardiovaskular oleh MO disyorkan bagi menyingkirkan kegagalan jantung, hipertensi tidak terkawal atau efusi perikardium."
        )
        imp_en = (
            f"Low AI probability for active PTB, however <strong>significant cardiomegaly</strong> is detected "
            f"(CTR: <strong>{ctr_inline_en}</strong>; Cardiomegaly AI: {_cardio_pct:.1f}%). "
            "Medical Officer cardiovascular correlation (ECG, BP, echocardiography) is recommended."
        )
        cad_ms = (
            '<p style="margin: 0 0 6px; color: #b45309;"><strong>Semakan Kardiovaskular MO Disyorkan:</strong> Sahkan tanda pembesaran jantung (CTR), periksa tekanan darah, tanda sesak nafas / edema, serta jalankan ujian <strong>ECG 12-saluran</strong>.</p>'
            '<p style="margin: 0; color: #b45309;"><strong>Tindakan Lanjut:</strong> Pertimbangkan rujukan <strong>Ekokardiografi</strong> atau klinik kesihatan kardiovaskular; sahkan tiada kongesi paru-paru atau efusi pleura kecil.</p>'
        )
        cad_en = (
            '<p style="margin: 0 0 6px; color: #b45309;"><strong>Medical Officer Cardiovascular Review Advised:</strong> Correlate elevated CTR clinically, check blood pressure and heart failure signs, and obtain a <strong>12-lead ECG</strong>.</p>'
            '<p style="margin: 0; color: #b45309;"><strong>Further Workup:</strong> Consider <strong>Echocardiography</strong> referral and cardiovascular risk management; visually confirm lung bases and aortic/mediastinal silhouette.</p>'
        )
        nota_ms = (
            f"Tiada tanda Tibi Paru-paru aktif dalam skop AI, namun tanda kardiomegali ketara dikesan (CTR: {ctr_inline_ms}, AI: {_cardio_pct:.1f}%); "
            "semakan Pegawai Perubatan (MO) untuk penilaian kardiovaskular disyorkan."
        )
        nota_en = (
            f"No active PTB parenchymal signs within AI scope, however significant cardiomegaly noted (CTR: {ctr_inline_en}, AI: {_cardio_pct:.1f}%); "
            "Medical Officer cardiovascular review is recommended."
        )
    else:
        if hyper_flag and _hyper_pct >= 20.0:
            klas_ms = "RISIKO PTB AKTIF RENDAH — TANDA HIPERINFLASI / PENILAIAN SALURAN PERNAFASAN (COPD/ASMA)"
            klas_en = "LOW ACTIVE PTB RISK — HYPERINFLATION / AIRWAY EVALUATION ADVISED (COPD/ASTHMA)"
            desc_ms = (
                f"Kebarangkalian Tibi Paru-paru aktif adalah rendah ({score:.1f}%), namun model mengesan tanda hiperinflasi paru-paru "
                f"(<strong>Hyperinflation: {_hyper_pct:.1f}%</strong>). "
                + (f"Anggaran CTR ialah {ctr_display_ms} ({_html_math(ctr_status_ms)}). " if ctr_num is not None and ctr_valid_flag else "")
                + "Disyorkan penilaian awal COPD/Asma (Spirometri Tier 1) serta semakan Pegawai Perubatan (MO)."
            )
            desc_en = (
                f"Active PTB probability is low ({score:.1f}%), however pulmonary hyperinflation features "
                f"(<strong>Hyperinflation: {_hyper_pct:.1f}%</strong>) are detected. "
                + (f"Automated CTR is {ctr_display_en} ({_html_math(ctr_status_en)}). " if ctr_num is not None and ctr_valid_flag else "")
                + "Tier 1 Spirometry and clinical assessment for COPD/Asthma under LHI 2025&ndash;2030 are recommended."
            )
            color = "#d97706"
        else:
            _eff_desc_ok = (eff_score < 20.0) and (not any("effusion" in (b.get("text_en", "").lower()) or "efusi" in (b.get("text_ms", "").lower()) for b in _safety_banners))
            klas_ms = "LOW RISK / TIADA TANDA AKTIF PTB (DALAM SKOP AI)"
            klas_en = "LOW RISK / NO ACTIVE PTB DETECTED (AI SCOPE)"
            desc_ms = (
                (
                    f"Tiada tanda Tibi Paru-paru aktif atau efusi pleura ketara dikesan oleh {model_version_esc}. "
                    if _eff_desc_ok
                    else f"Tiada tanda Tibi Paru-paru aktif dominan dikesan oleh {model_version_esc} (Efusi Pleura: {eff_score:.1f}% — semakan MO disyorkan). "
                )
                + (
                    f"Anggaran saiz jantung (CTR) ialah {ctr_display_ms} ({_html_math(ctr_status_ms)}). "
                    if ctr_num is not None and ctr_valid_flag
                    else ""
                )
                + "Semakan Pegawai Perubatan (MO) tetap diperlukan bagi menilai jantung, ruang pleura dan tulang dada."
            )
            desc_en = (
                (
                    f"No active parenchymal infiltrate, cavitary lesion, or significant basal pleural effusion detected by {model_version_esc}. "
                    if _eff_desc_ok
                    else f"No dominant active parenchymal infiltrate detected by {model_version_esc} (Pleural Effusion: {eff_score:.1f}% — MO review advised). "
                )
                + (
                    f"Automated cardiothoracic ratio (CTR) is {ctr_display_en} ({_html_math(ctr_status_en)}). "
                    if ctr_num is not None and ctr_valid_flag
                    else ""
                )
                + "Formal Medical Officer review of the mediastinum, apices, and bony thorax remains mandatory."
            )
            color = "#2ecc71"

        if hyper_flag:
            low_bullets = [_hyperinflation_li()]
        elif eff_score >= 20.0:
            low_bullets = [
                f"                    <li>{_bi(f'<strong>Efusi Pleura ({eff_score:.1f}%):</strong> Terdapat petunjuk cecair pleura yang memerlukan semakan Pegawai Perubatan (MO).', f'<strong>Pleural Effusion ({eff_score:.1f}%):</strong> Elevated pleural effusion score requiring Medical Officer correlation.')}</li>",
            ]
        else:
            low_bullets = [
                f"                    <li>{_bi('<strong>Skop Paru-paru &amp; Pleura (AI):</strong> Tiada tanda jelas konsolidasi, rongga (<em>cavitation</em>), bintik nodul PTB aktif, atau cecair pleura yang ketara dikesan oleh AI.', '<strong>Lung Fields &amp; Pleura (AI Scope):</strong> No focal airspace consolidation, cavitary lesion, active PTB infiltrate, or significant basal pleural effusion detected.')}</li>",
            ]
        low_bullets.extend([
            _ctr_finding_li(),
            f"                    <li>{_bi(f'<strong>Had Saringan AI ({model_version_esc}):</strong> Sistem ini memberi tumpuan kepada tanda TB paru-paru, efusi pleura, nodul serta anggaran saiz jantung (CTR); semakan Pegawai Perubatan tetap diperlukan bagi saluran darah utama (aorta/mediastinum), pneumotoraks kecil, dan struktur tulang dada.', f'<strong>AI Diagnostic Scope ({model_version_esc}):</strong> Prioritises TB-related parenchymal disease, major pleural effusion, nodules/mass, and automated CTR; clinician inspection remains mandatory for the aortic/mediastinal silhouette, small apical pneumothoraces, and bony thorax.')}</li>",
            f"                    <li>{_bi('<strong>Penting:</strong> Keputusan saringan AI ini tidak menggantikan pembacaan penuh X-Ray oleh Pegawai Perubatan (MO), terutamanya jika pesakit bergejala atau kualiti imej kurang memuaskan.', '<strong>Governance Note:</strong> This screening summary does not replace full radiographic interpretation by a Medical Officer, especially if cardiopulmonary symptoms persist or image quality is suboptimal.')}</li>",
        ])
        findings_li = "\n".join(low_bullets)

        if hyper_flag and _hyper_pct >= 20.0:
            imp_ms = (
                f"Risiko saringan AI bagi PTB aktif adalah rendah, namun terdapat petunjuk radiologi hiperinflasi / paru-paru mengembang (<strong>Hyperinflation: {_hyper_pct:.1f}%</strong>) yang memerlukan penilaian saluran pernafasan (COPD / Asma) oleh MO "
                f"(Nisbah CTR: <strong>{ctr_inline_ms}</strong>)."
            )
            imp_en = (
                f"Low AI probability for active PTB, but radiographic features of pulmonary hyperinflation (<strong>Hyperinflation: {_hyper_pct:.1f}%</strong>) warrant clinical evaluation for COPD / Asthma "
                f"(CTR: <strong>{ctr_inline_en}</strong>; clinician review of mediastinum, pleura, and ribs remains mandatory)."
            )
        else:
            imp_ms = (
                f"Risiko saringan AI rendah bagi PTB aktif &mdash; tiada tanda jangkitan <em>Tibi Paru-paru Aktif</em> dikesan dalam skop AI "
                f"(Nisbah CTR: <strong>{ctr_inline_ms}</strong>; penilaian jantung, ruang pleura dan tulang dada memerlukan semakan oleh MO)."
            )
            imp_en = (
                f"Low AI probability for active PTB &mdash; no radiological signs of active <em>Pulmonary Tuberculosis</em> detected within AI scope "
                f"(CTR: <strong>{ctr_inline_en}</strong>; visual clinician review of mediastinum, pleura, and ribs remains mandatory)."
            )

        if hyper_flag and not has_qa_suboptimal:
            cad_ms = (
                '<p style="margin: 0 0 6px; color: #b45309;"><strong>Penilaian Saluran Pernafasan (COPD / Asma — LHI Tier 1):</strong> Rujuk Pegawai Perubatan (MO) untuk pemeriksaan klinikal pernafasan dan jalankan ujian <strong>Spirometri (Tier 1)</strong>.</p>'
                '<p style="margin: 0; color: #b45309;"><strong>Pengurusan &amp; Pencegahan LHI:</strong> Semak keperluan serta teknik alat penyedut (<em>inhaler</em>) mengikut CPG KKM, dan tawarkan sokongan berhenti merokok <strong>mQuit (Akta 852)</strong> jika berkenaan.</p>'
            )
            cad_en = (
                '<p style="margin: 0 0 6px; color: #b45309;"><strong>Airway Evaluation (COPD / Asthma — LHI Tier 1):</strong> Refer for Medical Officer respiratory assessment and arrange baseline <strong>Tier 1 Spirometry</strong>.</p>'
                '<p style="margin: 0; color: #b45309;"><strong>Integrated Care:</strong> Review inhaler technique / controller therapy per MOH CPG, and enrol in <strong>mQuit smoking cessation (Act 852)</strong> if applicable.</p>'
            )
        elif has_qa_suboptimal or has_high_risk_profile:
            lhi_opt_ms = "Spirometri" if is_pediatric else "Spirometri / LDCT"
            lhi_opt_en = "Spirometry" if is_pediatric else "Spirometry / LDCT"
            cad_ms = (
                f'<p style="margin: 0;">Kualiti imej terjejas oleh artifak atau pesakit mempunyai faktor risiko klinikal &mdash; penilaian penuh Pegawai Perubatan (MO), ulangan CXR bebas artifak, dan/atau pertimbangan ujian lanjutan LHI ({lhi_opt_ms}) disyorkan mengikut gejala klinikal.</p>'
            )
            cad_en = (
                f'<p style="margin: 0;">Image quality is affected by external artifacts or the patient carries clinical risk factors &mdash; comprehensive Medical Officer (MO) assessment, artifact-free repeat CXR, and/or LHI diagnostic evaluation ({lhi_opt_en}) are advised per clinical symptoms.</p>'
            )
        else:
            cad_ms = (
                '<p style="margin: 0 0 6px;">Teruskan pemantauan mengikut protokol saringan kesihatan rutin KKM.</p>'
                '<p style="margin: 0;">Tiada susulan X-Ray segera diperlukan melainkan pesakit mempunyai gejala berterusan (seperti batuk <span class="math-op">&gt;=</span> 2 minggu).</p>'
            )
            cad_en = (
                '<p style="margin: 0 0 6px;">Continue routine primary care surveillance in accordance with MOH screening protocols.</p>'
                '<p style="margin: 0;">No urgent repeat chest radiograph is indicated unless persistent respiratory symptoms (e.g., cough <span class="math-op">&gt;=</span> 2 weeks) are present.</p>'
            )
        _eff_phrase_ok = (eff_score < 20.0) and (not any("effusion" in (b.get("text_en", "").lower()) or "efusi" in (b.get("text_ms", "").lower()) for b in _safety_banners))
        _low_clear_ms = (
            "Tiada tanda Tibi Paru-paru aktif atau cecair pleura ketara dikesan dalam skop AI"
            if _eff_phrase_ok
            else f"Tiada tanda Tibi Paru-paru aktif dominan (Efusi Pleura dicatat pada {eff_score:.1f}%)"
        )
        _low_clear_en = (
            "No active PTB parenchymal infiltrate or significant basal pleural effusion detected within AI screening scope"
            if _eff_phrase_ok
            else f"No dominant active PTB parenchymal infiltrate (Pleural Effusion noted at {eff_score:.1f}%)"
        )
        nota_ms = (
            f"{'Tanda hiperinflasi dikesan namun skor PTB rendah' if (hyper_flag and _hyper_pct >= 20.0) else _low_clear_ms} "
            f"(Nisbah CTR: {ctr_inline_ms}); semakan rasmi oleh Pegawai Perubatan ke atas mediastinum, pleura dan tulang dada tetap diperlukan."
        )
        nota_en = (
            f"{'Pulmonary hyperinflation features flagged with low active PTB score' if (hyper_flag and _hyper_pct >= 20.0) else _low_clear_en} "
            f"(CTR: {ctr_inline_en}); formal clinician review of the mediastinum, pleura, and bony thorax remains mandatory."
        )

    klasifikasi = _bi(klas_ms, klas_en)
    desc = _bi(desc_ms, desc_en)
    impression_p = f'<div class="i18n-ms">{imp_ms}</div><div class="i18n-en">{imp_en}</div>'
    cadangan_p = f'<div class="i18n-ms">{cad_ms}</div><div class="i18n-en">{cad_en}</div>'
    nota_rujukan_p = f'<p style="margin: 0;">{_bi(nota_ms, nota_en)}</p>'

    val_ms, val_en = _tr_validation(validation_result)
    validation_status_html = _bi(_html.escape(val_ms), _html.escape(val_en))

    if (quality_warning and quality_warning.strip()) or (quality_warning_en and quality_warning_en.strip()):
        qw_ms = _html.escape((quality_warning or quality_warning_en).strip())
        qw_en = _html.escape((quality_warning_en or quality_warning).strip())
        qw_body = _bi(qw_ms, qw_en)
        quality_alert_html = (
            '<div style="margin-top: 8px; padding: 10px 12px; background: #fffbeb; border: 1px solid #f59e0b; '
            'border-left: 4px solid #d97706; border-radius: 6px; color: #92400e; font-size: 12px; font-weight: 600;">'
            f'&#9888;&#65039; <strong>{_bi("Amaran Kualiti Imej (Objek Luaran / Artifak):", "Image Quality Warning (Artifacts / Foreign Body):")}</strong> {qw_body}</div>'
        )
    else:
        quality_alert_html = ""

    _banner_blocks = []
    for _b in _safety_banners:
        _rid = _html.escape(_b["rule_id"])
        _is_emg = _b.get("severity") == "EMERGENCY"
        _bg = "#fef2f2" if _is_emg else "#fffbeb"
        _bd = "#ef4444" if _is_emg else "#f59e0b"
        _bl = "#dc2626" if _is_emg else "#d97706"
        _fg = "#991b1b" if _is_emg else "#92400e"
        _ico = "&#128680;" if _is_emg else "&#9888;&#65039;"
        _b_title = _bi(_html.escape(_b["title_ms"]), _html.escape(_b["title_en"]))
        _b_text = _bi(_html.escape(_b["text_ms"]), _html.escape(_b["text_en"]))
        _banner_blocks.append(
            f'<div class="safety-banner-item" data-rule-id="{_rid}" '
            f'style="margin-top: 6px; padding: 7px 10px; background: {_bg}; border: 1px solid {_bd}; '
            f'border-left: 4px solid {_bl}; border-radius: 6px; color: {_fg}; font-size: 11px; font-weight: 600;">'
            f'{_ico} <strong>[{_rid}] {_b_title}:</strong> {_b_text}</div>'
        )
    if (safety_warning and safety_warning.strip()) or (safety_warning_en and safety_warning_en.strip()):
        _sw_ms_raw = re.sub(r"^\s*\[(?:FS-1|JS-1)\]\s*", "", (safety_warning or safety_warning_en).strip(), flags=re.IGNORECASE)
        _sw_en_raw = re.sub(r"^\s*\[(?:FS-1|JS-1)\]\s*", "", (safety_warning_en or safety_warning).strip(), flags=re.IGNORECASE)
        if not any(_sw_ms_raw in _b["text_ms"] or _b["text_ms"] in _sw_ms_raw for _b in _safety_banners):
            sw_ms = _html.escape(_sw_ms_raw)
            sw_en = _html.escape(_sw_en_raw)
            _banner_blocks.append(
                '<div class="safety-banner-item" data-rule-id="JS-1" '
                'style="margin-top: 6px; padding: 7px 10px; background: #fef2f2; border: 1px solid #ef4444; '
                'border-left: 4px solid #dc2626; border-radius: 6px; color: #991b1b; font-size: 11px; font-weight: 600;">'
                f'&#128680; <strong>[JS-1] {_bi("Amaran Semakan Keselamatan (Semakan MO Wajib):", "Clinical Safety Alert (MO Review Required):")}</strong> {_bi(sw_ms, sw_en)}</div>'
            )
    safety_alert_html = (
        f'<div class="spectra-safety-banners" data-testid="pdf-safety-banners">{"".join(_banner_blocks)}</div>'
        if _banner_blocks
        else ""
    )

    # ─── Logo Rasmi ───────────────────────────────────────────────────────────
    logo_kkm_src     = _get_logo_src("logo-kkm.png", LOGO_URL_KKM)
    logo_pkdkn_src   = _get_logo_src("logo-pkdkn.png", LOGO_URL_PKDKN)
    logo_spectra_src = _get_logo_src("logo-spectra.png", LOGO_URL_SPECTRA)

    # ─── Blok imej X-Ray (dengan suis 3-Mod: Saringan AI / Asal / Bersebelahan) ─
    clean_b64 = ""
    cad_cap_ms = "Paparan Saringan AI: Kedua-dua belah paru-paru kelihatan bersih tanpa tanda jangkitan aktif."
    cad_cap_en = "AI CAD View: Both lung fields show no focal active parenchymal lesion within AI screening scope."
    if xray_image_b64 and xray_image_b64.strip():
        clean_b64 = xray_image_b64.strip()
        if not clean_b64.startswith("data:"):
            clean_b64 = f"data:image/png;base64,{clean_b64}"

        clean_orig = ""
        if original_xray_b64 and original_xray_b64.strip():
            clean_orig = original_xray_b64.strip()
            if not clean_orig.startswith("data:"):
                clean_orig = f"data:image/png;base64,{clean_orig}"

        _has_active_zones = any(
            isinstance(z, dict)
            and "bersih" not in str(z.get("zone", "")).lower()
            and "clear" not in str(z.get("zone", "")).lower()
            for z in (detected_zones or [])
        )
        if _is_v2_6_rep and _v26_tier == 5 and _v26_subtier == "low_risk" and (not _has_active_zones) and (not has_safety_warning):
            cad_cap_ms = "Paparan Saringan AI: Kedua-dua belah paru-paru tiada lesi aktif fokal dalam skop saringan AI."
            cad_cap_en = "AI CAD View: Both lung fields show no focal active lesion within AI screening scope."
        elif (_is_v2_6_rep and (_v26_tier <= 4 or _v26_nontb_dom or _v26_subtier == "safety_net")) or score > 30 or non_tb_safety_net or has_safety_warning:
            cad_cap_ms = "Saringan AI (CAD): Kawasan berwarna (peta haba) &amp; kotak penanda menunjukkan bahagian paru-paru yang mencurigakan."
            cad_cap_en = "AI CAD Overlay: Spatial saliency heatmap &amp; ROI brackets highlight areas of suspected parenchymal or pleural abnormality."
        elif cardiomegaly_flag:
            cad_cap_ms = "Paparan Saringan AI: Tanda kardiomegali ketara dikesan; penilaian kardiovaskular dan semakan MO disyorkan."
            cad_cap_en = "AI CAD View: Significant cardiomegaly detected — cardiovascular evaluation and clinician review advised."
        elif _hyper_pct >= 20.0:
            cad_cap_ms = "Paparan Saringan AI: Isyarat hiperinflasi paru-paru dikesan; semakan saluran pernafasan (COPD/Asma) dan pengesahan MO disyorkan."
            cad_cap_en = "AI CAD View: Pulmonary hyperinflation signal noted — evaluate airways (COPD/Asthma) and perform full clinician review."
        elif score >= 25.0 or _infiltrate_pct >= 25.0 or _ild_pct >= 20.0 or eff_score >= 20.0 or _med_pct >= 35.0 or _hilar_pct >= 20.0:
            cad_cap_ms = "Paparan Saringan AI: Perubahan radiologi sempadan atau tidak spesifik dikesan; semakan manual imej asal oleh Pegawai Perubatan (MO) disyorkan."
            cad_cap_en = "AI CAD View: Borderline or non-specific radiographic signal noted — manual Medical Officer review of the native radiograph is advised."
        else:
            cad_cap_ms = "Paparan Saringan AI: Kedua-dua belah paru-paru kelihatan bersih tanpa tanda jangkitan aktif."
            cad_cap_en = "AI CAD View: Both lung fields show no focal active parenchymal lesion within AI screening scope."

        _split_cap_ms = (
            "Paparan Bersebelahan: Membandingkan imej X-Ray asal secara terus dengan peta perhatian ruang RAD-DINO (CAD)."
            if _is_v2_6_rep
            else "Paparan Bersebelahan: Membandingkan imej X-Ray asal secara terus dengan peta haba &amp; kontur AI (CAD)."
        )
        _split_cap_en = (
            "Side-by-Side View: Synchronised comparison of the native CXR against the RAD-DINO Spatial Attention overlay."
            if _is_v2_6_rep
            else "Side-by-Side View: Synchronised comparison of the native CXR against the AI CAD saliency and U-Net contours."
        )

        if clean_orig:
            xray_block = f"""
            <div class="xray-viewer-wrap">
                <div class="xray-toggle-bar no-print">
                    <button type="button" id="btn-cad" class="xray-tab active" onclick="switchXrayView('cad')">{_bi("Saringan AI (CAD)", "AI CAD Overlay")}</button>
                    <button type="button" id="btn-orig" class="xray-tab" onclick="switchXrayView('orig')">{_bi("Imej Asal", "Native CXR")}</button>
                    <button type="button" id="btn-split" class="xray-tab" onclick="switchXrayView('split')">{_bi("Bersebelahan", "Side-by-Side")}</button>
                </div>
                <div id="cxr-single-wrap">
                    <img id="cxr-report-img" src="{clean_b64}" data-cad="{clean_b64}" data-orig="{clean_orig}" alt="Chest X-Ray (CXR)" style="width:100%; height:400px; object-fit:contain; border-radius:8px; background:#0d1b2a;">
                </div>
                <div id="cxr-split-wrap" class="xray-split-grid" style="display:none;">
                    <div class="xray-split-pane">
                        <span class="xray-split-badge">{_bi("X-RAY ASAL", "NATIVE RADIOGRAPH")}</span>
                        <img src="{clean_orig}" alt="Original Chest X-Ray">
                    </div>
                    <div class="xray-split-pane">
                        <span class="xray-split-badge xray-split-badge--cad">{_bi("SARINGAN AI (CAD)", "AI CAD OVERLAY")}</span>
                        <img src="{clean_b64}" alt="AI CAD Chest X-Ray">
                    </div>
                </div>
                <div class="xray-caption">
                    <span id="cxr-cap-cad">{_bi(cad_cap_ms, cad_cap_en)}</span>
                    <span id="cxr-cap-orig" style="display:none;">{_bi("Imej X-Ray Asal &mdash; Paparan radiograf dada tanpa penanda AI.", "Native Radiograph &mdash; Unannotated chest X-ray without AI overlays.")}</span>
                    <span id="cxr-cap-split" style="display:none;">{_bi(_split_cap_ms, _split_cap_en)}</span>
                </div>
            </div>
            <script>
                function switchXrayView(mode) {{
                    var singleWrap = document.getElementById('cxr-single-wrap');
                    var splitWrap = document.getElementById('cxr-split-wrap');
                    var img = document.getElementById('cxr-report-img');
                    var bCad = document.getElementById('btn-cad');
                    var bOrig = document.getElementById('btn-orig');
                    var bSplit = document.getElementById('btn-split');
                    var cCad = document.getElementById('cxr-cap-cad');
                    var cOrig = document.getElementById('cxr-cap-orig');
                    var cSplit = document.getElementById('cxr-cap-split');
                    if (bCad) bCad.className = 'xray-tab' + (mode === 'cad' ? ' active' : '');
                    if (bOrig) bOrig.className = 'xray-tab' + (mode === 'orig' ? ' active' : '');
                    if (bSplit) bSplit.className = 'xray-tab' + (mode === 'split' ? ' active' : '');
                    if (cCad) cCad.style.display = mode === 'cad' ? '' : 'none';
                    if (cOrig) cOrig.style.display = mode === 'orig' ? '' : 'none';
                    if (cSplit) cSplit.style.display = mode === 'split' ? '' : 'none';
                    if (mode === 'split') {{
                        if (singleWrap) singleWrap.style.display = 'none';
                        if (splitWrap) splitWrap.style.display = 'grid';
                        return;
                    }}
                    if (splitWrap) splitWrap.style.display = 'none';
                    if (singleWrap) singleWrap.style.display = 'block';
                    if (!img) return;
                    if (mode === 'orig') {{
                        img.src = img.getAttribute('data-orig');
                    }} else {{
                        img.src = img.getAttribute('data-cad');
                    }}
                }}
            </script>
            """
        else:
            xray_block = f'<img src="{clean_b64}" alt="Chest X-Ray (CXR)" style="width:100%; height:400px; object-fit:contain; border-radius:8px; background:#0d1b2a;">'
    else:
        xray_block = '<div class="img-placeholder">[CHEST X-RAY IMAGE]</div>'

    # ─── Kotak metrik radiologi ───────────────────────────────────────────────
    if detail_scores is None:
        p_norm = max(0.0, min(1.0, tb_prediction_percentage / 100.0))
        detail_scores = {
            "cavitation": round(min(100.0, p_norm * 45.0), 1),
            "consolidation": round(min(100.0, p_norm * 72.0), 1),
            "fibrosis": round(min(100.0, p_norm * 50.0), 1),
            "effusion": round(min(100.0, p_norm * 32.0), 1),
            "nodules": round(min(100.0, p_norm * 60.0), 1),
        }

    _ds = dict(_ds_init)
    if "TB_ACT_CAVITATION" in _suppressed_rep:
        _ds["cavitation"] = None
    if "TB_ACT_MILIARY" in _suppressed_rep:
        _ds["miliary"] = None
    if "TB_ACT_CONSOLIDATION" in _suppressed_rep:
        _ds["consolidation"] = None
    if "TB_INACT_FIBROSIS" in _suppressed_rep:
        _ds["fibrosis"] = None
    elif _is_v2_6_rep:
        _ds["fibrosis"] = _fib_score
    if "CA_SPN_NODULE" in _suppressed_rep:
        _ds["nodules"] = None

    def _fmt(key: str) -> str:
        val = _ds.get(key)
        return f"{val:.1f}%" if val is not None else "—"

    cavitation_val    = _fmt("cavitation")
    consolidation_val = _fmt("consolidation")
    fibrosis_val      = _fmt("fibrosis")
    effusion_val      = _fmt("effusion")
    nodules_val       = _fmt("nodules")

    # ─── Profil & Laluan Integrasi LHI Malaysia 2025–2030 (WHA78.5) ───────────
    lhi_set_ms, lhi_set_en = _tr_lhi_setting(lhi_setting)
    spiro_ms, spiro_en = _tr_spirometry(spirometry_status)

    rf_ms_list = [_tr_risk_factor(x)[0] for x in rf_raw_list]
    rf_en_list = [_tr_risk_factor(x)[1] for x in rf_raw_list]
    sym_ms_list = [_tr_symptom(x)[0] for x in sym_raw_list]
    sym_en_list = [_tr_symptom(x)[1] for x in sym_raw_list]

    rf_str_ms = ", ".join(rf_ms_list) if rf_ms_list else "Tiada faktor risiko khusus direkodkan"
    rf_str_en = ", ".join(rf_en_list) if rf_en_list else "No specific respiratory risk factors recorded"
    sym_str_ms = ", ".join(sym_ms_list) if sym_ms_list else "Tiada gejala aktif direkodkan (Rutin)"
    sym_str_en = ", ".join(sym_en_list) if sym_en_list else "Asymptomatic / Routine Screening"

    has_custom_lhi_profile = bool(rf_raw_list or sym_raw_list or ("belum" not in (spirometry_status or "").lower() and "not performed" not in (spirometry_status or "").lower()))
    if has_custom_lhi_profile:
        lhi_profile_block = f"""
    <div class="lhi-profile-bar">
        <div class="lhi-profile-item">
            <strong>{_bi("LOKASI SARINGAN LHI", "LHI CARE SETTING")}</strong>
            <span>{_bi(_html.escape(lhi_set_ms), _html.escape(lhi_set_en))}</span>
        </div>
        <div class="lhi-profile-item">
            <strong>{_bi("STATUS UJIAN SPIROMETRI", "BASELINE SPIROMETRY (TIER 1)")}</strong>
            <span>{_bi(_html.escape(spiro_ms), _html.escape(spiro_en))}</span>
        </div>
        <div class="lhi-profile-item">
            <strong>{_bi("FAKTOR RISIKO PESAKIT", "SHARED RISK EXPOSURES")}</strong>
            <span>{_bi(_html.escape(rf_str_ms), _html.escape(rf_str_en))}</span>
        </div>
        <div class="lhi-profile-item">
            <strong>{_bi("GEJALA KLINIKAL", "PRESENTING SYMPTOMS")}</strong>
            <span>{_bi(_html_math(_html.escape(sym_str_ms)), _html_math(_html.escape(sym_str_en)))}</span>
        </div>
    </div>"""
    else:
        lhi_profile_block = ""

    nodules_num = float(_ds.get("nodules", 0.0) or 0.0)
    fibrosis_num = float(_ds.get("fibrosis", 0.0) or 0.0)
    _age_n = age_years
    _high_risk_cancer = bool((_age_n is not None and _age_n >= 45.0) or (_has_smoke_occ and not is_pediatric))

    ldct_flag = (not is_pediatric) and (not _ptx_defer_spiro) and (
        (nodules_num >= 22.0 and (_age_n is None or _age_n >= 40.0 or _has_smoke_occ))
        or nodules_num >= 28.0
        or _mass_pct >= 20.0
        or (((_tb_cal_pct > 50.0) if _is_v2_6_rep else (score > 50)) and _high_risk_cancer)
    )
    spiro_flag = (not is_young_child) and (not _ptx_defer_spiro) and (
        (not is_pediatric and ("belum" in (spirometry_status or "").lower() or "not performed" in (spirometry_status or "").lower()))
        or "obstruk" in (spirometry_status or "").lower()
        or fibrosis_num >= 35.0
        or hyper_flag
        or (_has_smoke_occ and not is_pediatric)
    )

    if is_pediatric:
        lhi_stage1_ms = (
            f"<strong>Lokasi Saringan (Pediatrik):</strong> {_html.escape(lhi_set_ms)}.<br>"
            "• Saringan <strong>X-Ray Dada AI Pediatrik</strong>, semakan kadar pernafasan/SpO2 &amp; sejarah kontak isi rumah.<br>"
            "• Pastikan pesakit jauh daripada <strong>asap rokok sekunder</strong> serta pencemaran udara dalaman.<br>"
            "• Semak status <strong>Imunisasi Kebangsaan Kanak-kanak (NIP)</strong> (BCG, Pneumococcal &amp; Influenza)."
        )
        lhi_stage1_en = (
            f"<strong>Care Setting (Paediatric):</strong> {_html.escape(lhi_set_en)}.<br>"
            "• Integrated <strong>Paediatric AI-Assisted CXR</strong>, respiratory rate/SpO2 check &amp; household TB contact tracing.<br>"
            "• Protect against <strong>secondhand smoke</strong> and indoor air pollution.<br>"
            "• Verify <strong>National Childhood Immunisation Schedule (NIP)</strong> status (BCG, Pneumococcal &amp; Influenza)."
        )

        if _ptx_defer_spiro or (_is_v2_6_rep and _v26_tier == 1):
            lhi_stage2_ms = (
                "• <strong>Tindakan Kecemasan Pediatrik:</strong> Penilaian segera Pegawai Perubatan / Pakar Pediatrik (ABCDE, SpO2, garisan pleura) — <strong>TANGGUHKAN Spirometri</strong>.<br>"
                "• Rekodkan episod kecemasan dalam <strong>National Lung Health Registry</strong>; jalankan ujian pengesahan TB hanya selepas pesakit stabil."
            )
            lhi_stage2_en = (
                "• <strong>Paediatric Emergency Stabilisation:</strong> Immediate bedside MO / Paediatric evaluation (ABCDE, SpO2, pleural line) — <strong>DEFER Spirometry</strong>.<br>"
                "• Log episode in the <strong>National Lung Health Registry</strong>; defer elective TB/airway workup until acute pleural status is stabilised."
            )
            lhi_stage3_ms = (
                "• <strong>Rujukan Kecemasan / Pakar Pediatrik Segera:</strong> Dekompresi / tiub dada mengikut indikasi klinikal; jangan lepaskan kes sebagai susulan rutin."
            )
            lhi_stage3_en = (
                "• <strong>Immediate Paediatric Emergency Escalation:</strong> Pleural decompression / intercostal drainage as clinically indicated; do NOT delay as routine outpatient follow-up."
            )
        elif (_is_v2_6_rep and _v26_tier == 2) or ((not _is_v2_6_rep) and score > 70):
            lhi_stage2_ms = (
                "• <strong>Ujian Pengesahan Pediatrik:</strong> Rujuk untuk <strong>GeneXpert MTB/RIF</strong>, kultur/kahak teraruh atau aspirasi gastrik bagi kanak-kanak kecil.<br>"
                "• <strong>Saringan Kontak Rapat:</strong> Laksanakan ujian <strong>IGRA / Mantoux (TST)</strong> terhadap ahli keluarga &amp; daftar dalam <strong>National Lung Health Registry</strong>."
            )
            lhi_stage2_en = (
                "• <strong>Paediatric Confirmation:</strong> Arrange <strong>GeneXpert MTB/RIF</strong>, induced sputum or gastric aspirate culture (in young children).<br>"
                "• <strong>Contact &amp; Registry:</strong> Perform family <strong>IGRA / Mantoux (TST)</strong> screening and log case in the <strong>National Lung Health Registry</strong>."
            )
            lhi_stage3_ms = (
                "• <strong>Rujukan Pakar Pediatrik:</strong> Mulakan penilaian rawatan TB kanak-kanak atau antibiotik mengikut CPG Pediatrik KKM.<br>"
                "• <strong>Pemantauan Klinikal:</strong> Pantau tumbesaran, berat badan, dan semak kelayakan sokongan <strong>OTA / PFET</strong> jika layak."
            )
            lhi_stage3_en = (
                "• <strong>Paediatric Specialist Referral:</strong> Initiate age-appropriate anti-TB therapy (DOT/VOT) or pneumonia management per MOH Paediatric CPG.<br>"
                "• <strong>Clinical Follow-up:</strong> Monitor growth, hydration, and assess <strong>OTA &amp; PFET</strong> support eligibility."
            )
        elif (_is_v2_6_rep and (_v26_tier in (3, 4) or _v26_nontb_dom or _v26_subtier == "safety_net")) or ((not _is_v2_6_rep) and (score > 30 or non_tb_safety_net or has_safety_warning or cardiomegaly_flag)):
            lhi_stage2_ms = (
                "• <strong>Ujian Mikrobiologi &amp; TB Laten:</strong> Pertimbangkan <strong>GeneXpert MTB/RIF</strong> / aspirasi gastrik / <strong>IGRA atau Mantoux (TST)</strong> mengikut umur.<br>"
                + ("• <strong>Penilaian Saluran Udara:</strong> Pertimbangkan ujian Spirometri pediatrik hanya jika gejala asma berulang." if not is_young_child else "• Rekodkan episod saringan ke dalam <strong>National Lung Health Registry</strong>.")
            )
            lhi_stage2_en = (
                "• <strong>Microbiology &amp; LTBI Workup:</strong> Consider <strong>GeneXpert MTB/RIF</strong> / gastric aspirate / age-appropriate <strong>IGRA or Mantoux (TST)</strong>.<br>"
                + ("• <strong>Airway Evaluation:</strong> Consider paediatric spirometry only if recurrent wheeze/asthma symptoms are present." if not is_young_child else "• Log screening episode in the <strong>National Lung Health Registry</strong>.")
            )
            lhi_stage3_ms = (
                "• <strong>Rujukan Pakar Pediatrik / Klinik Kesihatan:</strong> Semakan penemuan bukan-TB atau kardiomegali, gejala pernafasan, status pemakanan dan ulang X-Ray Dada dalam 2–4 minggu jika gejala berterusan.<br>"
                "• Pantau kesan sampingan ubat &amp; kebersihan persekitaran rumah."
            )
            lhi_stage3_en = (
                "• <strong>Paediatric / Primary Care Review:</strong> Clinical correlation of non-TB or cardiomegaly findings, fever, cough, and growth; repeat CXR in 2–4 weeks if symptoms persist.<br>"
                "• Ensure supportive home respiratory environment and caregiver guidance."
            )
        elif has_qa_suboptimal or has_high_risk_profile:
            lhi_stage2_ms = (
                "• <strong>Saringan Tibi Laten (LTBI):</strong> Pertimbangkan ujian <strong>IGRA / Mantoux (TST)</strong> jika kanak-kanak mempunyai gejala atau kontak rapat TB.<br>"
                "• Rekodkan episod saringan dalam <strong>National Lung Health Registry</strong>."
            )
            lhi_stage2_en = (
                "• <strong>LTBI Workup:</strong> Consider <strong>IGRA / Mantoux (TST)</strong> testing if symptoms or close household TB exposure are present.<br>"
                "• Log screening episode in the <strong>National Lung Health Registry</strong>."
            )
            lhi_stage3_ms = (
                "• Kualiti imej terjejas oleh artifak atau pesakit mempunyai faktor risiko klinikal — penilaian penuh Pegawai Perubatan (MO), ulangan CXR bebas artifak, dan/atau pertimbangan ujian lanjutan LHI (Spirometri) disyorkan mengikut gejala klinikal."
            )
            lhi_stage3_en = (
                "• Image quality is affected by external artifacts or the patient carries clinical risk factors — comprehensive Medical Officer (MO) assessment, artifact-free repeat CXR, and/or LHI diagnostic evaluation (Spirometry) are advised per clinical symptoms."
            )
        else:
            lhi_stage2_ms = (
                "• <strong>Saringan Tibi Laten (LTBI):</strong> Pertimbangkan ujian <strong>IGRA / Mantoux (TST)</strong> jika kanak-kanak merupakan kontak rapat kes TB.<br>"
                "• Rekodkan keputusan saringan asas ke dalam <strong>National Lung Health Registry</strong>."
            )
            lhi_stage2_en = (
                "• <strong>LTBI Workup:</strong> Consider <strong>IGRA / Mantoux (TST)</strong> testing if the child is a close household TB contact.<br>"
                "• Log baseline screening outcome in the <strong>National Lung Health Registry</strong>."
            )
            lhi_stage3_ms = (
                "• Tiada pengimejan lanjutan diperlukan buat masa ini.<br>"
                "• Teruskan pemantauan kesihatan kanak-kanak dan imunisasi berkala di Klinik Kesihatan / KKM."
            )
            lhi_stage3_en = (
                "• No advanced imaging escalation required at this time.<br>"
                "• Continue routine paediatric health surveillance and childhood immunisations at primary care clinics."
            )
    else:
        _spiro_stage1_ms = (
            " &amp; ujian <strong>Spirometri (Tier 1) DITANGGUHKAN sehingga kecemasan/pneumotoraks disingkirkan</strong>"
            if _ptx_defer_spiro
            else " &amp; ujian fungsi paru-paru <strong>Spirometri (Tier 1)</strong>"
        )
        _spiro_stage1_en = (
            " (<strong>DEFER Tier 1 Spirometry</strong> until pneumothorax/acute emergency is excluded)"
            if _ptx_defer_spiro
            else " &amp; baseline <strong>Tier 1 Spirometry</strong> screening"
        )
        lhi_stage1_ms = (
            f"<strong>Lokasi Saringan:</strong> {_html.escape(lhi_set_ms)}.<br>"
            f"• Saringan <strong>X-Ray Dada AI</strong>{_spiro_stage1_ms}.<br>"
            "• Khidmat nasihat berhenti merokok (<strong>Akta 852 / mQuit</strong>) &amp; kawalan pendedahan habuk/kimia.<br>"
            "• Vaksinasi kumpulan berisiko (<strong>Influenza, Pneumococcal, RSV</strong> — sasaran liputan 95%)."
        )
        lhi_stage1_en = (
            f"<strong>Care Setting:</strong> {_html.escape(lhi_set_en)}.<br>"
            f"• Integrated <strong>AI-Assisted CXR</strong>{_spiro_stage1_en}.<br>"
            "• Tobacco/vape cessation intervention (<strong>Act 852 / mQuit</strong>) &amp; occupational/environmental exposure mitigation.<br>"
            "• High-risk adult immunisation (<strong>Influenza, Pneumococcal, RSV</strong> — 95% coverage target)."
        )

        if _is_v2_6_rep and (_v26_tier == 1 or _ptx_defer_spiro):
            _sec_tb_ms = " Pertimbangkan Sputum AFB x3 / GeneXpert MTB/RIF atau ultrasound pleura hanya selepas kestabilan respiratori dicapai." if (_tb_flag_rep or eff_score >= 35.0) else ""
            _sec_tb_en = " Pursue Sputum AFB x3 / GeneXpert MTB/RIF or pleural ultrasound once acute cardiorespiratory stability is secured." if (_tb_flag_rep or eff_score >= 35.0) else ""
            lhi_stage2_ms = (
                "• <strong>Penilaian Kecemasan Segera:</strong> Penilaian katil MO/Kecemasan (ABCDE, SpO2, garisan pleura, ultrasound toraks jika efusi masif).<br>"
                "• <strong>Kontraindikasi Spirometri:</strong> <strong>TANGGUHKAN ujian Spirometri</strong> sehingga pneumotoraks / kolaps akut disingkirkan sepenuhnya.<br>"
                "• Rekodkan episod kes dalam <strong>National Lung Health Registry</strong>."
            )
            lhi_stage2_en = (
                "• <strong>Immediate Emergency Triage:</strong> Bedside MO/ED assessment (ABCDE, SpO2, visceral pleural margin, thoracic ultrasound if massive opacification).<br>"
                "• <strong>Spirometry Contraindication:</strong> <strong>DEFER Spirometry</strong> strictly until pneumothorax or acute hemithorax instability is excluded.<br>"
                "• Log episode in the <strong>National Lung Health Registry</strong>."
            )
            lhi_stage3_ms = (
                "• <strong>Tindakan Pleura / Kecemasan Segera (BTS 2023):</strong> Dekompresi / tiub dada interkostal mengikut indikasi klinikal; jangan tangguhkan kes sebagai susulan pesakit luar biasa."
                + _sec_tb_ms
            )
            lhi_stage3_en = (
                "• <strong>Immediate Pleural / Emergency Management (BTS 2023):</strong> Emergency decompression or intercostal chest drain as clinically indicated; do NOT defer to routine outpatient interval follow-up."
                + _sec_tb_en
            )
        elif (_is_v2_6_rep and _v26_tier == 2) or ((not _is_v2_6_rep) and score > 70 and not is_effusion_dominant):
            lhi_stage2_ms = (
                "• <strong>Ujian Pengesahan (Tier 3):</strong> Hantar sampel segera untuk <strong>GeneXpert MTB/RIF</strong> / <strong>TB-LAMP</strong> serta <strong>Sputum AFB x3</strong>.<br>"
                "• <strong>Fungsi Paru-paru (Tier 1):</strong> Jalankan <strong>Spirometri</strong> hanya selepas pesakit stabil dan tidak lagi berjangkit.<br>"
                "• Daftar kes dalam <strong>National Lung Health Registry</strong> &amp; laksanakan <em>saringan kontak rapat</em>."
            )
            lhi_stage2_en = (
                "• <strong>Tier 3 Rapid Molecular:</strong> Urgent <strong>GeneXpert MTB/RIF</strong> or <strong>TB-LAMP</strong> plus <strong>Sputum AFB smear ×3</strong>.<br>"
                "• <strong>Tier 1 Functional:</strong> Perform baseline <strong>Spirometry</strong> only once non-infectious to screen for comorbid COPD/Asthma.<br>"
                "• Notify via the <strong>National Lung Health Registry</strong> &amp; initiate close-contact <em>IGRA / Mantoux</em> tracing."
            )
            lhi_stage3_ms = (
                "• <strong>Rawatan TB &amp; Pemantauan:</strong> Sahkan secara klinikal/mikrobiologi dan mulakan rawatan anti-TB (<strong>DOT atau VOT</strong>) mengikut CPG KKM.<br>"
                "• <strong>Imbasan Lanjutan (Tier 2):</strong> Pertimbangkan <strong>Low-Dose CT (LDCT)</strong> jika terdapat nodul/ketulan untuk pengesanan awal kanser paru-paru.<br>"
                "• <strong>Sokongan Akses Rawatan:</strong> Semak kelayakan program <strong>OTA &amp; PFET</strong> serta pemulihan pernafasan."
            )
            lhi_stage3_en = (
                "• <strong>Anti-TB Therapy:</strong> Confirm clinically/microbiologically and initiate guideline-directed treatment under <strong>DOT or VOT</strong> supervision.<br>"
                "• <strong>Tier 2 Advanced Imaging:</strong> Evaluate for <strong>Low-Dose CT (LDCT) / CECT Thorax</strong> if nodular/mass lesions coexist (Stage 1–2 downstaging).<br>"
                "• <strong>Care Access:</strong> Assess <strong>On-Time Access (OTA) &amp; PFET</strong> eligibility and refer for <em>Pulmonary Rehabilitation</em>."
            )
        elif (_is_v2_6_rep and (_v26_tier in (3, 4) or _v26_nontb_dom or _v26_subtier == "safety_net")) or score > 30 or non_tb_safety_net or has_safety_warning:
            _cardio_s2_ms = "• <strong>Penilaian Kardiovaskular:</strong> Jalankan ujian <strong>ECG 12-saluran</strong> &amp; semak tekanan darah berserta isyarat kardiomegali.<br>" if _is_raddino_ctr_na else "• <strong>Penilaian Kardiovaskular:</strong> Jalankan ujian <strong>ECG 12-saluran</strong> &amp; semak tekanan darah berserta kardiomegali (CTR).<br>"
            _cardio_s2_en = "• <strong>Cardiovascular Assessment:</strong> Obtain a <strong>12-lead ECG</strong> &amp; blood pressure check for cardiomegaly.<br>" if _is_raddino_ctr_na else "• <strong>Cardiovascular Assessment:</strong> Obtain a <strong>12-lead ECG</strong> &amp; blood pressure check given elevated CTR.<br>"
            lhi_stage2_ms = (
                "• <strong>Ujian Pengesahan &amp; Mikrobiologi:</strong> Pertimbangkan <strong>GeneXpert MTB/RIF, TB-LAMP</strong>, dan <strong>Sputum AFB x3</strong> jika bergejala TB / efusi pleura.<br>"
                + (
                    _cardio_s2_ms
                    if cardiomegaly_flag
                    else f"• <strong>Fungsi Paru-paru (Tier 1):</strong> {'<strong>Ujian Spirometri / FeNO disyorkan</strong> bagi menilai COPD atau Asma.' if spiro_flag else ('<strong>Spirometri ditangguhkan</strong> sehingga kecemasan/pneumotoraks disingkirkan.' if _ptx_defer_spiro else 'Teruskan pemantauan Spirometri berkala.')}<br>"
                )
                + "• Rekodkan keputusan saringan dalam <strong>National Lung Health Registry</strong>."
            )
            lhi_stage2_en = (
                "• <strong>Tier 3 Molecular &amp; Sputum Workup:</strong> Consider <strong>GeneXpert MTB/RIF, TB-LAMP</strong>, and <strong>Sputum AFB ×3</strong> if TB symptoms or pleurisy are suspected.<br>"
                + (
                    _cardio_s2_en
                    if cardiomegaly_flag
                    else f"• <strong>Tier 1 Functional:</strong> {'<strong>Spirometry / FeNO indicated</strong> to exclude obstructive airway disease.' if spiro_flag else ('<strong>DEFER Spirometry</strong> until pneumothorax/acute chest pathology is excluded.' if _ptx_defer_spiro else 'Maintain routine spirometric surveillance.')}<br>"
                )
                + "• Record screening episode in the <strong>National Lung Health Registry</strong>."
            )
            _eff_s3_ms = "<strong>Penilaian Pleura / Ultrasound Dada:</strong> Pertimbangkan ultrasound toraks / thoracentesis diagnostik &amp; pengesahan punca efusi oleh MO." if is_effusion_dominant else "Ulang X-Ray Dada dalam tempoh 2–4 minggu jika gejala masih ada."
            _eff_s3_en = "<strong>Pleural / Ultrasound Workup:</strong> Consider thoracic ultrasound / diagnostic thoracentesis &amp; clinical differentiation prior to therapy." if is_effusion_dominant else "Schedule interval follow-up CXR in 2–4 weeks if clinically indicated."
            lhi_stage3_ms = (
                f"• <strong>Imbasan / Tindakan Lanjutan (Tier 2):</strong> {'<strong>Pertimbangkan rujukan Low-Dose CT (LDCT)</strong> bagi menilai nodul/ketulan/mediastinum/fibrosis ketara.' if ldct_flag else ('<strong>Penilaian Kardiovaskular:</strong> Pertimbangkan Ekokardiografi &amp; rujukan klinik jika kegagalan jantung disyaki.' if cardiomegaly_flag else _eff_s3_ms)}<br>"
                "• <strong>Rawatan Bersepadu:</strong> Semakan klinikal penuh Pegawai Perubatan (MO); pastikan rawatan bukan-TB yang tepat mengikut CPG KKM."
            )
            lhi_stage3_en = (
                f"• <strong>Tier 2 Imaging / Workup:</strong> {'<strong>Consider Low-Dose CT (LDCT)</strong> to characterise persistent nodules, mass, mediastinal, or fibrotic changes.' if ldct_flag else ('<strong>Cardiovascular Follow-Up:</strong> Consider Echocardiography and clinical correlation for cardiomegaly.' if cardiomegaly_flag else _eff_s3_en)}<br>"
                "• <strong>Integrated Management:</strong> Direct Medical Officer correlation; manage non-TB pathology per MOH CPG &amp; evaluate <strong>OTA / PFET</strong> if indicated."
            )
        elif cardiomegaly_flag:
            lhi_stage2_ms = (
                "• <strong>Penilaian Kardiovaskular Asas:</strong> Jalankan ujian <strong>ECG 12-saluran</strong>, pemeriksaan tekanan darah &amp; paras oksigen (SpO2).<br>"
                "• <strong>Saringan Tibi Laten (LTBI):</strong> Pertimbangkan ujian <strong>IGRA / Mantoux</strong> hanya jika pesakit merupakan kontak rapat TB.<br>"
                "• Rekodkan keputusan saringan dalam <strong>National Lung Health Registry (NHSI)</strong>."
            )
            lhi_stage2_en = (
                "• <strong>Cardiovascular Workup:</strong> Perform a <strong>12-lead ECG</strong>, blood pressure check, and clinical oxygenation assessment.<br>"
                "• <strong>LTBI Workup:</strong> Consider <strong>IGRA / Mantoux</strong> testing only if the patient is a close TB contact.<br>"
                "• Log screening metrics into the <strong>National Lung Health Registry (NHSI)</strong>."
            )
            _c_note_ms = "kardiomegali AI" if _is_raddino_ctr_na else "kardiomegali (CTR &gt;= 0.55)"
            _c_note_en = "AI cardiomegaly signal" if _is_raddino_ctr_na else "elevated CTR (&gt;= 0.55)"
            lhi_stage3_ms = (
                f"• <strong>Rujukan Kardiovaskular Pegawai Perubatan (MO):</strong> Sahkan {_c_note_ms} secara klinikal dan pertimbangkan rujukan <strong>Ekokardiografi</strong> bagi menolak kegagalan jantung.<br>"
                "• Pantau faktor risiko kardiorespiratori serta kawalan hipertensi / komorbid mengikut CPG KKM."
            )
            lhi_stage3_en = (
                f"• <strong>Medical Officer Cardiovascular Review:</strong> Correlate {_c_note_en} clinically and consider <strong>Echocardiography</strong> referral to exclude heart failure or structural heart disease.<br>"
                "• Manage comorbid cardiovascular and respiratory risks per MOH guidelines."
            )
        elif hyper_flag and not has_qa_suboptimal:
            lhi_stage2_ms = (
                "• <strong>Fungsi Paru-paru (Tier 1):</strong> Utamakan ujian <strong>Spirometri</strong> bagi menilai COPD/Asma (isyarat hiperinflasi dikesan).<br>"
                "• <strong>Saringan Tibi Laten (LTBI) &amp; mQuit:</strong> Tawarkan sokongan berhenti merokok (<strong>Akta 852 / mQuit</strong>) serta ujian IGRA jika kontak rapat.<br>"
                "• Kemas kini rekod saringan ke dalam <strong>National Lung Health Registry (NHSI)</strong>."
            )
            lhi_stage2_en = (
                "• <strong>Tier 1 Functional:</strong> Prioritise baseline <strong>Spirometry</strong> to evaluate COPD/Asthma (pulmonary hyperinflation noted).<br>"
                "• <strong>Tobacco Cessation &amp; LTBI:</strong> Offer <strong>Act 852 / mQuit</strong> cessation support and IGRA testing if close TB contact.<br>"
                "• Log screening metrics into the <strong>National Lung Health Registry (NHSI)</strong>."
            )
            lhi_stage3_ms = (
                "• <strong>Penilaian Penyakit Saluran Pernafasan (COPD / Asma):</strong> Nilai fungsi saluran pernafasan melalui <strong>Spirometri (Tier 1)</strong>, semak teknik serta pelan rawatan alat penyedut (<em>inhaler</em>) mengikut CPG KKM, dan daftarkan susulan berhenti merokok (mQuit)."
            )
            lhi_stage3_en = (
                "• <strong>COPD / Asthma Management Pathway:</strong> Confirm airflow obstruction with <strong>Tier 1 Spirometry</strong>, review inhaler technique and controller therapy per MOH CPG, and enrol in <strong>mQuit cessation</strong>."
            )
        elif has_qa_suboptimal or has_high_risk_profile:
            lhi_stage2_ms = (
                "• <strong>Fungsi Paru-paru (Tier 1):</strong> Utamakan ujian <strong>Spirometri</strong> bagi menilai COPD/Asma atau faktor risiko pekerjaan / perokok Akta 852.<br>"
                "• <strong>Saringan Tibi Laten (LTBI):</strong> Pertimbangkan ujian <strong>IGRA / Mantoux</strong> jika pesakit merupakan kontak rapat TB atau bergejala.<br>"
                "• Kemas kini rekod saringan ke dalam <strong>National Lung Health Registry (NHSI)</strong>."
            )
            lhi_stage2_en = (
                "• <strong>Tier 1 Functional:</strong> Prioritise baseline <strong>Spirometry</strong> to evaluate COPD/Asthma or Act 852 / occupational risk exposures.<br>"
                "• <strong>LTBI Workup:</strong> Consider <strong>IGRA / Mantoux</strong> testing if close TB contact or respiratory symptoms are present.<br>"
                "• Log screening metrics into the <strong>National Lung Health Registry (NHSI)</strong>."
            )
            lhi_stage3_ms = (
                "• Kualiti imej terjejas oleh artifak atau pesakit mempunyai faktor risiko klinikal &mdash; penilaian penuh Pegawai Perubatan (MO), ulangan CXR bebas artifak, dan/atau pertimbangan ujian lanjutan LHI (Spirometri / LDCT) disyorkan mengikut gejala klinikal."
            )
            lhi_stage3_en = (
                "• Image quality is affected by external artifacts or the patient carries clinical risk factors &mdash; comprehensive Medical Officer (MO) assessment, artifact-free repeat CXR, and/or LHI diagnostic evaluation (Spirometry / LDCT) are advised per clinical symptoms."
            )
        else:
            lhi_stage2_ms = (
                "• <strong>Fungsi Paru-paru (Tier 1):</strong> Ujian <strong>Spirometri</strong> disyorkan bagi perokok, pekerja terdedah habuk, atau pesakit bergejala untuk kesan awal COPD/Asma.<br>"
                "• <strong>Saringan Tibi Laten (LTBI):</strong> Pertimbangkan ujian <strong>IGRA / Mantoux</strong> jika pesakit merupakan kontak rapat TB.<br>"
                "• Kemas kini rekod saringan ke dalam <strong>National Lung Health Registry (NHSI)</strong>."
            )
            lhi_stage2_en = (
                "• <strong>Tier 1 Functional:</strong> Offer baseline <strong>Spirometry</strong> to smokers, exposed workers, or symptomatic patients for early COPD/Asthma detection.<br>"
                "• <strong>LTBI Workup:</strong> Consider <strong>IGRA / Mantoux</strong> testing if the patient is a close TB contact.<br>"
                "• Log baseline screening metrics into the <strong>National Lung Health Registry (NHSI)</strong>."
            )
            lhi_stage3_ms = (
                "• Tiada rujukan imbasan lanjutan (<em>LDCT / Bronkoskopi</em>) diperlukan buat masa ini.<br>"
                "• Teruskan pencegahan awal di bawah <strong>LHI Malaysia 2025–2030</strong>, berhenti merokok (Akta 852), dan rawatan susulan di Klinik Kesihatan jika bergejala."
            )
            lhi_stage3_en = (
                "• No immediate Tier 2 escalation (<em>LDCT / Bronchoscopy</em>) is indicated at this time.<br>"
                "• Continue primary prevention under <strong>LHI Malaysia 2025–2030</strong>, smoking cessation support (Act 852), and routine primary care follow-up."
            )

    lhi_stage1_html = f'<div class="i18n-ms">{lhi_stage1_ms}</div><div class="i18n-en">{lhi_stage1_en}</div>'
    lhi_stage2_html = f'<div class="i18n-ms">{lhi_stage2_ms}</div><div class="i18n-en">{lhi_stage2_en}</div>'
    lhi_stage3_html = f'<div class="i18n-ms">{lhi_stage3_ms}</div><div class="i18n-en">{lhi_stage3_en}</div>'

    # ─── Ringkasan SBAR KKM (BM & EN) & Panel Multi-Patologi SPECTRA-LHI v2.1.1 ─
    _mass_chip_ms = "Massa Mediastinum / Hilar — Semakan MO" if _is_mediastinal_mass else "Ketulan / Massa Parenkim"
    _mass_chip_en = "Mediastinal / Hilar Mass — MO Review" if _is_mediastinal_mass else "Parenchymal Lung Mass"
    _lhi_class_labels = [
        ("TB_ACT_INFILTRATE", "Tompokan Infiltrat TB", "TB Infiltrate"),
        ("TB_ACT_CONSOLIDATION", "Konsolidasi Paru-paru", "Consolidation"),
        ("TB_INACT_FIBROSIS", "Fibrosis / Parut Retikular" if _is_v2_6_rep else "Parut / Fibrosis", "Fibrosis / Reticular Scarring" if _is_v2_6_rep else "Fibrosis"),
        ("CA_SPN_NODULE", "Nodul SPN", "SPN / Nodule"),
        ("CA_MASS", _mass_chip_ms, _mass_chip_en),
        ("CARDIO_CARDIOMEGALY", "Jantung Membesar", "Cardiomegaly"),
        ("CRIT_PNEUMOTHORAX", "Pneumotoraks", "Pneumothorax"),
        ("AIR_HYPERINFLATION", "Hiperinflasi", "Hyperinflation"),
    ]
    _effective_withheld: List[str] = []
    for _wc in (list(WITHHELD_CLASSES) + sorted(_suppressed_rep)):
        if _wc not in _effective_withheld:
            _effective_withheld.append(_wc)
    if _is_v2_6_rep:
        _page1_cdss_box = (
            '<div class="cdss-page1-box" data-testid="page1-cdss-disclaimer">'
            f'<div><strong>{_bi("Skop Pilot Rasmi:", "Official Pilot Scope:")}</strong> '
            f'{_bi("Triage PTB + Pneumotoraks Kecemasan (100% Semakan MO Wajib; kelas sekunder bersifat penasihat sahaja).", "PTB Triage + Emergency Pneumothorax (100% MO Review Required; secondary classes advisory).")}</div>'
            f'<div><strong>{_bi("Kelas Tidak Aktif / Dikecualikan:", "Withheld / Inactive Classes:")}</strong> {", ".join(_effective_withheld)} '
            f'({_bi("Ketiadaan bendera bukan bermakna normal", "Absence of flag does NOT indicate normal")}).</div>'
            f'<div class="cdss-page1-box__disc">&#9888;&#65039; <strong>{_bi("PENAFIAN CDSS:", "CDSS DISCLAIMER:")}</strong> '
            f'{_bi(CDSS_DISCLAIMER_MS, CDSS_DISCLAIMER_EN)}</div>'
            '</div>'
        )
    else:
        _page1_cdss_box = (
            '<div class="cdss-page1-box" data-testid="page1-cdss-disclaimer">'
            f'<div><strong>{_bi("EKSPERIMEN (Pneumotoraks &amp; Nodul SPN):", "EXPERIMENTAL (Pneumothorax &amp; SPN):")}</strong> '
            f'{_bi(EXPERIMENTAL_WARNING_MS, EXPERIMENTAL_WARNING_EN)} '
            f'| <strong>{_bi("Kelas Tidak Aktif / Dikecualikan:", "Withheld / Inactive Classes:")}</strong> {", ".join(_effective_withheld)} '
            f'({_bi("Ketiadaan bendera bukan bermakna normal", "Absence of flag does NOT indicate normal")}).</div>'
            f'<div class="cdss-page1-box__disc">&#9888;&#65039; <strong>{_bi("PENAFIAN CDSS:", "CDSS DISCLAIMER:")}</strong> '
            f'{_bi(CDSS_DISCLAIMER_MS, CDSS_DISCLAIMER_EN)}</div>'
            '</div>'
        )
    if _supported_pct:
        # Papar kelas tersembunyi v2.1 (Mediastinum, Hilar, ILD) secara dinamik apabila >= 25% tanpa melebihi 8 cip (ILD disatukan dlm Fibrosis untuk v2.6+)
        _hidden_candidates = [
            ("CA_MEDIASTINAL_WIDENING", "Pelebaran Mediastinum", "Mediastinal Widening"),
            ("TB_ACT_HILAR_ADENOPATHY", "Adenopati Hilar", "Hilar Adenopathy"),
        ]
        if not _is_v2_6_rep:
            _hidden_candidates.append(("ILD_RETICULAR", "Corak Retikular / ILD", "Reticular / ILD"))
        _active_labels = list(_lhi_class_labels)
        for _h_tuple in _hidden_candidates:
            _h_code = _h_tuple[0]
            if float(_supported_pct.get(_h_code, 0.0) or 0.0) >= 25.0:
                _swap_cands = [
                    (_idx, float(_supported_pct.get(_item[0], 0.0) or 0.0))
                    for _idx, _item in enumerate(_active_labels)
                    if _item[0] not in ("TB_ACT_INFILTRATE", "CARDIO_CARDIOMEGALY", "CRIT_PNEUMOTHORAX", "CA_SPN_NODULE")
                    and _item[0] not in {x[0] for x in _hidden_candidates}
                    and float(_supported_pct.get(_item[0], 0.0) or 0.0) < 15.0
                ]
                if _swap_cands:
                    _rep_idx = min(_swap_cands, key=lambda t: t[1])[0]
                    _active_labels[_rep_idx] = _h_tuple

        _mp_items = []
        _pdf_mp_rows = []
        for _code, _lbl_ms, _lbl_en in _active_labels:
            if _code in _supported_pct:
                if _is_v2_6_rep and _code == "TB_INACT_FIBROSIS":
                    _v = max(float(_supported_pct.get("TB_INACT_FIBROSIS", 0.0) or 0.0), _ild_pct)
                else:
                    _v = float(_supported_pct[_code] or 0.0)
                _mp_cls = "mp-chip--high" if _v >= 45.0 else ("mp-chip--mod" if _v >= 20.0 else "mp-chip--low")
                _exp_tag = (
                    f' <span class="exp-badge">{_bi("EKSPERIMEN", "EXPERIMENTAL")}</span>'
                    if ((not _is_v2_6_rep) and _code in EXPERIMENTAL_CLASSES)
                    else ""
                )
                _mp_items.append(
                    f'<div class="mp-chip {_mp_cls}"><span>{_bi(_lbl_ms, _lbl_en)}{_exp_tag}</span><strong>{_v:.1f}%</strong></div>'
                )
                _pdf_mp_rows.append({"code": _code, "lbl_ms": _lbl_ms, "lbl_en": _lbl_en, "val": _v})
        multi_pathology_block = (
            '<div class="mp-section">'
            f'<div class="mp-section__title">{_bi(f"{model_short_tag_esc} &nbsp;|&nbsp; SARINGAN 8 KEADAAN PARU-PARU &amp; DADA (DIKALIBRASI)", f"{model_short_tag_esc} &nbsp;|&nbsp; 8 CALIBRATED THORACIC PATHOLOGY CLASSES")}</div>'
            f'<div class="mp-grid">{"".join(_mp_items)}</div>'
            f'{_page1_cdss_box}'
            '</div>'
        ) if _mp_items else f'<div class="mp-section">{_page1_cdss_box}</div>'
    else:
        _pdf_mp_rows = []
        multi_pathology_block = f'<div class="mp-section">{_page1_cdss_box}</div>'

    _cal_sbar_lbl_ms = "Skor TB Dikalibrasi (Suhu)" if _is_v2_6_rep else "Skor TB Dikalibrasi Platt"
    _cal_sbar_lbl_en = "Calibrated TB (Temp)" if _is_v2_6_rep else "Platt Calibrated TB"
    _sbar_banners_ms = (
        "\n- Amaran Keselamatan: " + " | ".join(f"[{b['rule_id']}] {b['text_ms']}" for b in _safety_banners)
        if _safety_banners
        else ""
    )
    _sbar_banners_en = (
        "\n- Safety Alerts: " + " | ".join(f"[{b['rule_id']}] {b['text_en']}" for b in _safety_banners)
        if _safety_banners
        else ""
    )
    def _plain_sbar_text(s: str) -> str:
        txt = re.sub(r"<[^>]+>", "", str(s or ""))
        return _html.unescape(txt).strip()

    _sbar_desc_ms = _plain_sbar_text(desc_ms)
    _sbar_desc_en = _plain_sbar_text(desc_en)
    ref_id_esc = _html.escape(ref_id)
    ref_id_js = json.dumps(str(ref_id))

    sbar_plain_ms = (
        f"NOTA RUJUKAN KLINIKAL CXR (FORMAT SBAR KKM) — {ref_id}\n"
        f"Enjin AI: {model_version_clean}\n"
        f"Tarikh/Masa: {current_date}\n"
        f"----------------------------------------\n"
        f"[S] SITUATION (Maklumat Pesakit & Keputusan AI):\n"
        f"Nama: {patient_name_ms} | Umur/Jantina: {age_gender_ms}\n"
        f"Kategori: {cat_ms} | Klasifikasi AI: {klas_ms}\n\n"
        f"[B] BACKGROUND (Profil LHI 2025-2030):\n"
        f"Lokasi Saringan: {lhi_set_ms} | Spirometri: {spiro_ms}\n"
        f"Faktor Risiko: {rf_str_ms}\n"
        f"Gejala Klinikal: {sym_str_ms}\n\n"
        f"[A] ASSESSMENT (Skor X-Ray & Saiz Jantung):\n"
        f"- {sbar_score_label_ms}: {score_str} ({_cal_sbar_lbl_ms}: {platt_display})\n"
        f"- Anggaran Positif Sebenar TB (PPV TB): {ppv_display} (Prevalens Tempatan {prev_display} @ {bayes_profile_ms})\n"
        f"- Nisbah Saiz Jantung (CTR): {ctr_inline_ms}\n"
        f"- 5 Tanda Utama: Kavitas {cavitation_val}, Konsolidasi {consolidation_val}, Fibrosis {fibrosis_val}, Efusi Pleura {effusion_val}, Nodul {nodules_val}\n"
        f"- Status Kualiti Imej: {val_ms}{_sbar_banners_ms}\n\n"
        f"[R] RECOMMENDATION (CPG KKM & LHI WHA78.5):\n"
        f"{_sbar_desc_ms}\n"
        f"Nota: Laporan sokongan saringan awal sahaja; semakan Pegawai Perubatan (MO) kekal wajib."
    )
    sbar_plain_en = (
        f"CLINICAL SBAR HANDOVER NOTE — SPECTRA AI-TB (MOH MALAYSIA) — {ref_id}\n"
        f"AI Engine: {model_version_clean}\n"
        f"Date/Time: {current_date}\n"
        f"------------------------------------------------------------\n"
        f"[S] SITUATION (Patient & AI Triage Classification):\n"
        f"Patient: {patient_name_en} | Age/Sex: {age_gender_en}\n"
        f"Screening Indication: {cat_en} | AI Triage: {klas_en}\n\n"
        f"[B] BACKGROUND (LHI Malaysia 2025-2030 Profile):\n"
        f"Care Setting: {lhi_set_en} | Spirometry: {spiro_en}\n"
        f"Shared Risk Factors: {rf_str_en}\n"
        f"Presenting Symptoms: {sym_str_en}\n\n"
        f"[A] ASSESSMENT (Radiological Scores & Thoracic Biometrics):\n"
        f"- {sbar_score_label_en}: {score_str} ({_cal_sbar_lbl_en}: {platt_display})\n"
        f"- Bayesian Post-Test TB PPV: {ppv_display} (Prior {prev_display} @ {bayes_profile_en})\n"
        f"- Cardiothoracic Ratio (CTR): {ctr_inline_en}\n"
        f"- 5 Core Indicators: Cavitation {cavitation_val}, Consolidation {consolidation_val}, Fibrosis {fibrosis_val}, Effusion {effusion_val}, Nodules {nodules_val}\n"
        f"- Radiograph QA Status: {val_en}{_sbar_banners_en}\n\n"
        f"[R] RECOMMENDATION (MOH TB CPG & LHI WHA78.5):\n"
        f"{_sbar_desc_en}\n"
        f"Governance Note: CDSS triage support only; formal Medical Officer (MO) radiograph review remains mandatory."
    )
    sbar_copy_ms_esc = _html.escape(sbar_plain_ms)
    sbar_copy_en_esc = _html.escape(sbar_plain_en)
    sbar_active_esc = sbar_copy_en_esc if lang_code == "en" else sbar_copy_ms_esc

    # ─── Templat HTML ─────────────────────────────────────────────────────────
    report_html = f"""<!DOCTYPE html>
<html lang="{lang_code}" data-lang="{lang_code}">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{'SPECTRA AI-TB Clinical CXR Triage Report' if lang_code == 'en' else 'Laporan Saringan CXR SPECTRA AI-TB'} — {ref_id}</title>
    <style>
        html[data-lang="ms"] .i18n-en {{ display: none !important; }}
        html[data-lang="en"] .i18n-ms {{ display: none !important; }}
        .lang-switch-group {{
            display: inline-flex;
            background: #e2e8f0;
            padding: 2px;
            border-radius: 6px;
            gap: 2px;
        }}
        .lang-pill-btn {{
            border: none;
            background: transparent;
            color: #475569;
            font-size: 11.5px;
            font-weight: 700;
            padding: 5px 10px;
            border-radius: 4px;
            cursor: pointer;
            transition: background 0.15s ease, color 0.15s ease;
        }}
        .lang-pill-btn.active {{
            background: #005BAC;
            color: #ffffff;
        }}
        body {{
            font-family: 'Segoe UI', 'Calibri', 'Arial', 'DejaVu Sans', sans-serif;
            color: #333;
            line-height: 1.5;
            max-width: 920px;
            margin: 0 auto;
            padding: 20px;
            background: #fff;
        }}
        .math-op {{
            font-family: 'Segoe UI', 'DejaVu Sans', 'Noto Sans', Arial, sans-serif;
            font-weight: 700;
        }}
        .top-actions {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 8px;
            margin-bottom: 16px;
            padding: 10px 14px;
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
        }}
        .top-actions__brand {{
            font-size: 11px;
            font-weight: 700;
            color: #475569;
            letter-spacing: 0.4px;
        }}
        .top-actions__btns {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }}
        .btn-print, .btn-action {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            border: none;
            border-radius: 6px;
            padding: 8px 14px;
            font-size: 12.5px;
            font-weight: 600;
            cursor: pointer;
            transition: background 0.15s ease, transform 0.15s ease;
        }}
        .btn-print {{
            background: #005BAC;
            color: #fff;
            box-shadow: 0 2px 6px rgba(0,91,172,0.22);
        }}
        .btn-print:hover {{
            background: #004A8F;
            transform: translateY(-1px);
        }}
        .btn-action {{
            background: #ffffff;
            color: #1e293b;
            border: 1px solid #cbd5e1;
        }}
        .btn-action:hover {{
            background: #f1f5f9;
            border-color: #94a3b8;
        }}
        .btn-action--teal {{
            background: #0d9488;
            color: #ffffff;
            border-color: #0d9488;
        }}
        .btn-action--teal:hover {{
            background: #0f766e;
        }}
        #report-toast {{
            position: fixed;
            bottom: 20px;
            right: 20px;
            background: #0f172a;
            color: #ffffff;
            padding: 10px 16px;
            border-radius: 8px;
            font-size: 12.5px;
            font-weight: 600;
            box-shadow: 0 10px 25px rgba(15, 23, 42, 0.25);
            opacity: 0;
            pointer-events: none;
            transform: translateY(8px);
            transition: opacity 0.2s ease, transform 0.2s ease;
            z-index: 9999;
        }}
        #report-toast.visible {{
            opacity: 1;
            transform: translateY(0);
        }}
        .xray-split-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 8px;
            background: #0d1b2a;
            padding: 8px;
            border-radius: 8px;
        }}
        .xray-split-pane {{
            display: flex;
            flex-direction: column;
            gap: 4px;
            text-align: center;
        }}
        .xray-split-pane img {{
            width: 100%;
            height: 360px;
            object-fit: contain;
            background: #070a0f;
            border-radius: 6px;
        }}
        .xray-split-badge {{
            font-size: 9.5px;
            font-weight: 700;
            letter-spacing: 0.5px;
            color: #e2e8f0;
            background: rgba(255,255,255,0.12);
            padding: 3px 6px;
            border-radius: 4px;
        }}
        .xray-split-badge--cad {{
            background: rgba(0, 166, 166, 0.28);
            color: #5eead4;
        }}
        .header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 2px solid #e9ecef;
            padding-bottom: 14px;
            gap: 16px;
        }}
        .logos {{
            display: flex;
            align-items: center;
            gap: 12px;
            flex-shrink: 0;
        }}
        .logo-img-kkm {{
            height: 54px;
            width: auto;
            object-fit: contain;
        }}
        .logo-img-pkdkn {{
            height: 48px;
            width: auto;
            max-width: none;
            padding-right: 4px;
            object-fit: contain;
        }}
        .logo-img-spectra {{
            height: 54px;
            width: auto;
            object-fit: contain;
            border-radius: 10px;
        }}
        .header-text {{
            text-align: right;
        }}
        .header-text h4 {{
            margin: 0;
            color: #64748b;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 1px;
        }}
        .header-text h1 {{
            margin: 4px 0 0 0;
            font-size: 20px;
            color: #1e293b;
            letter-spacing: 0.4px;
        }}
        .header-text h2 {{
            margin: 0;
            font-size: 20px;
            color: #005BAC;
        }}
        .header-text p {{
            margin: 4px 0 0 0;
            font-size: 11px;
            color: #64748b;
            font-weight: 600;
            display: flex;
            align-items: center;
            justify-content: flex-end;
            gap: 5px;
        }}
        .motto-bar {{
            background: linear-gradient(90deg, #f0f7ff 0%, #e6f4f1 100%);
            border-left: 4px solid #005BAC;
            padding: 6px 14px;
            margin-top: 10px;
            border-radius: 4px;
            font-size: 11px;
            font-weight: 600;
            color: #004A8F;
            font-style: italic;
            text-align: center;
            letter-spacing: 0.2px;
        }}

        .info-row {{
            display: flex;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
            background: #f8f9fa;
            padding: 14px 20px;
            margin: 14px 0 22px 0;
            border-radius: 8px;
            border: 1px solid #eef2f6;
        }}
        .info-item h5 {{
            margin: 0;
            font-size: 10px;
            color: #64748b;
            text-transform: uppercase;
            letter-spacing: 0.8px;
        }}
        .info-item p {{
            margin: 4px 0 0 0;
            font-size: 13.5px;
            font-weight: 700;
            color: #1e293b;
        }}

        .content-row {{
            display: flex;
            gap: 20px;
            margin-bottom: 28px;
        }}
        .image-col {{
            flex: 0 0 45%;
        }}
        .xray-viewer-wrap {{
            display: flex;
            flex-direction: column;
            gap: 6px;
        }}
        .xray-toggle-bar {{
            display: flex;
            gap: 6px;
            background: #f1f5f9;
            padding: 4px;
            border-radius: 8px;
        }}
        .xray-tab {{
            flex: 1;
            border: none;
            background: transparent;
            color: #475569;
            font-size: 11px;
            font-weight: 700;
            padding: 6px 10px;
            border-radius: 6px;
            cursor: pointer;
        }}
        .xray-tab.active {{
            background: #005BAC;
            color: #ffffff;
            box-shadow: 0 1px 4px rgba(0, 91, 172, 0.25);
        }}
        .xray-caption {{
            font-size: 10px;
            color: #64748b;
            text-align: center;
            font-weight: 600;
        }}
        .image-col div.img-placeholder {{
            width: 100%;
            height: 400px;
            background: #1e293b;
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            color: #fff;
            font-size: 14px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        }}

        .data-col {{
            flex: 1;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 20px;
            display: flex;
            flex-direction: column;
        }}
        .classification-box {{
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 16px;
            margin-bottom: 8px;
        }}
        .classification-main {{
            flex: 1;
        }}
        .score-main {{
            text-align: right;
            flex-shrink: 0;
        }}
        .sub-label {{
            display: block;
            font-size: 10px;
            color: #64748b;
            font-weight: 700;
            letter-spacing: 0.8px;
            text-transform: uppercase;
            margin-bottom: 4px;
        }}
        .score {{
            font-size: 32px;
            font-weight: 800;
            color: {color};
            line-height: 1;
            margin-top: 2px;
        }}
        .score span {{
            font-size: 14px;
            color: #94a3b8;
            font-weight: 700;
        }}
        .klasifikasi {{
            font-size: 15px;
            font-weight: 800;
            color: {color};
            line-height: 1.3;
        }}
        .progress-bar {{
            background: #f1f5f9;
            height: 10px;
            border-radius: 5px;
            margin: 15px 0;
            overflow: hidden;
        }}
        .progress {{
            background: {color};
            height: 100%;
            border-radius: 5px;
            width: {score}%;
        }}
        .desc {{
            font-size: 13px;
            color: #475569;
            flex-grow: 1;
        }}

        .boxes {{
            display: flex;
            gap: 8px;
            justify-content: space-between;
            margin-top: 20px;
        }}
        .box {{
            border: 1px solid #e2e8f0;
            background: #f8fafc;
            border-radius: 6px;
            padding: 12px 4px;
            text-align: center;
            flex: 1;
        }}
        .box h6 {{
            margin: 0;
            font-size: 8.5px;
            color: #64748b;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            font-weight: 700;
        }}
        .box p {{
            margin: 8px 0 0 0;
            font-size: 15px;
            font-weight: 700;
            color: #1e293b;
        }}

        .findings-row {{
            display: flex;
            gap: 30px;
            border-top: 2px solid #e9ecef;
            padding-top: 22px;
        }}
        .findings-col {{
            flex: 1;
        }}
        .section-title {{
            font-size: 11px;
            color: #475569;
            font-weight: 700;
            text-transform: uppercase;
            margin-bottom: 12px;
            border-bottom: 1px solid #e9ecef;
            padding-bottom: 5px;
            letter-spacing: 0.8px;
        }}
        .findings-text {{
            font-size: 13px;
            color: #334155;
        }}
        .findings-text ul {{
            padding-left: 20px;
            margin: 0;
        }}
        .findings-text li {{
            margin-bottom: 8px;
        }}

        .lhi-profile-bar {{
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 10px 18px;
            background: #f0fdfa;
            border: 1px solid #ccfbf1;
            border-left: 4px solid #0d9488;
            border-radius: 8px;
            padding: 10px 16px;
            margin: -10px 0 20px 0;
            font-size: 11.5px;
            color: #1e293b;
        }}
        .lhi-profile-item strong {{
            color: #0f766e;
            text-transform: uppercase;
            font-size: 10px;
            letter-spacing: 0.5px;
            display: block;
            margin-bottom: 2px;
        }}
        .lhi-engine-section {{
            margin-top: 22px;
            border: 1px solid #bae6fd;
            background: linear-gradient(180deg, #f8fafc 0%, #f0f9ff 100%);
            border-radius: 8px;
            padding: 16px 18px;
            break-inside: avoid;
            page-break-inside: avoid;
        }}
        .lhi-engine-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid #cbd5e1;
            padding-bottom: 8px;
            margin-bottom: 12px;
        }}
        .lhi-engine-header h3 {{
            margin: 0;
            font-size: 12px;
            color: #005BAC;
            text-transform: uppercase;
            letter-spacing: 0.7px;
        }}
        .lhi-engine-badge {{
            background: #005BAC;
            color: #fff;
            font-size: 9.5px;
            font-weight: 700;
            padding: 3px 8px;
            border-radius: 999px;
            letter-spacing: 0.4px;
        }}
        .lhi-engine-grid {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 12px;
        }}
        .lhi-stage-box {{
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-top: 3px solid #005BAC;
            border-radius: 6px;
            padding: 10px 12px;
            font-size: 11.5px;
            color: #334155;
            line-height: 1.45;
        }}
        .lhi-stage-box h5 {{
            margin: 0 0 6px 0;
            font-size: 10.5px;
            color: #0f172a;
            text-transform: uppercase;
            letter-spacing: 0.4px;
        }}

        .bio-box,
        .bio-box__sub,
        .box,
        .findings-text,
        .mp-section__title,
        .mp-chip {{
            font-family: 'Segoe UI', 'Calibri', 'Arial', 'DejaVu Sans', sans-serif;
        }}
        .biometric-strip {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 8px;
            margin: 12px 0 4px 0;
        }}
        .bio-box {{
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 6px;
            padding: 8px 10px;
        }}
        .bio-box__label {{
            font-size: 9px;
            font-weight: 700;
            color: #64748b;
            text-transform: uppercase;
            letter-spacing: 0.4px;
            display: block;
        }}
        .bio-box__val {{
            font-size: 13px;
            font-weight: 800;
            color: #0f172a;
            margin-top: 2px;
        }}
        .bio-box__sub {{
            font-size: 10px;
            color: #475569;
            margin-top: 1px;
        }}
        .mp-section {{
            margin-top: 12px;
            padding-top: 10px;
            border-top: 1px dashed #cbd5e1;
        }}
        .mp-section__title {{
            font-size: 9.5px;
            font-weight: 700;
            color: #475569;
            letter-spacing: 0.45px;
            margin-bottom: 6px;
        }}
        .mp-grid {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 5px 8px;
        }}
        .mp-chip {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 4px 10px 4px 8px;
            gap: 6px;
            border-radius: 5px;
            font-size: 10px;
            border: 1px solid #e2e8f0;
            background: #f8fafc;
            color: #334155;
        }}
        .mp-chip strong {{
            font-weight: 800;
            white-space: nowrap;
            min-width: 44px;
            text-align: right;
        }}
        .mp-chip--high {{
            background: #fef2f2;
            border-color: #fecaca;
            color: #b91c1c;
        }}
        .mp-chip--mod {{
            background: #fffbeb;
            border-color: #fde68a;
            color: #b45309;
        }}
        .mo-verification-box {{
            margin-top: 20px;
            border: 1.5px solid #cbd5e1;
            border-radius: 8px;
            background: #fcfdff;
            padding: 14px 16px;
            break-inside: avoid;
            page-break-inside: avoid;
        }}
        .mo-verification-box__title {{
            font-size: 11px;
            font-weight: 800;
            color: #0f172a;
            text-transform: uppercase;
            letter-spacing: 0.6px;
            border-bottom: 1px solid #e2e8f0;
            padding-bottom: 6px;
            margin-bottom: 10px;
        }}
        .mo-verification-grid {{
            display: grid;
            grid-template-columns: 1.2fr 0.8fr;
            gap: 16px;
            font-size: 11.5px;
            color: #334155;
        }}
        .mo-checks {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 6px 10px;
            margin-bottom: 10px;
        }}
        .mo-check-item {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
        }}
        .mo-cb {{
            display: inline-block;
            width: 11px;
            height: 11px;
            border: 1.5px solid #334155;
            border-radius: 2px;
            background: #ffffff;
            flex-shrink: 0;
        }}
        .mo-notes-line {{
            border-bottom: 1px dashed #94a3b8;
            height: 20px;
            margin-top: 4px;
        }}
        .mo-stamp-box {{
            border: 1px dashed #94a3b8;
            border-radius: 6px;
            padding: 10px 12px;
            min-height: 92px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            background: #ffffff;
        }}

        .footer {{
            margin-top: 28px;
            border-top: 2px solid #e9ecef;
            padding-top: 16px;
            font-size: 11px;
            color: #64748b;
        }}
        .footer-top {{
            display: flex;
            justify-content: space-between;
            margin-bottom: 14px;
        }}
        .footer-bottom {{
            text-align: center;
            color: #64748b;
            font-size: 10px;
        }}
        .footer-bottom p {{
            margin: 4px 0;
        }}
        .dev-footer {{
            margin-top: 8px;
            padding-top: 6px;
            border-top: 1px solid #e2e8f0;
            text-align: center;
            color: #64748b;
            font-size: 9.5px;
            line-height: 1.35;
        }}
        .dev-footer p {{
            margin: 1px 0;
        }}
        .dev-footer__quote {{
            font-style: italic;
        }}
        .dev-footer a {{
            color: #005BAC;
            text-decoration: underline;
            font-weight: 600;
        }}
        .exp-badge {{
            display: inline-block;
            font-size: 7.5px;
            font-weight: 800;
            color: #92400e;
            background: #fef3c7;
            border: 1px solid #f59e0b;
            border-radius: 3px;
            padding: 0 3px;
            margin-left: 3px;
            vertical-align: middle;
            letter-spacing: 0.2px;
        }}
        .cdss-page1-box {{
            margin-top: 7px;
            padding: 6px 8px;
            background: #fffbeb;
            border: 1px solid #fde68a;
            border-left: 3px solid #d97706;
            border-radius: 5px;
            font-size: 8.5px;
            line-height: 1.3;
            color: #475569;
        }}
        .cdss-page1-box__disc {{
            margin-top: 3px;
            color: #92400e;
            font-weight: 700;
        }}
        .warning {{
            color: #d97706;
            font-weight: 700;
        }}

        /* ── Gaya Cetakan / PDF (Ketat 2 Halaman A4) ── */
        @page {{
            size: A4 portrait;
            margin: 8mm 10mm;
        }}
        @media print {{
            .no-print {{
                display: none !important;
            }}
            body {{
                padding: 0;
                margin: 0 auto;
                max-width: 100%;
                line-height: 1.34;
            }}
            .header {{
                padding-bottom: 6px;
                gap: 10px;
            }}
            .logos {{
                gap: 8px;
                flex-shrink: 0;
            }}
            .logo-img-kkm, .logo-img-spectra {{
                height: 42px;
            }}
            .logo-img-pkdkn {{
                height: 38px;
                max-width: none;
                padding-right: 4px;
            }}
            .header-text h4 {{
                font-size: 9.5px;
            }}
            .header-text h1, .header-text h2 {{
                font-size: 15px;
                line-height: 1.2;
            }}
            .header-text p {{
                font-size: 9.5px;
                margin-top: 2px;
            }}
            .motto-bar {{
                padding: 4px 10px;
                margin-top: 5px;
                font-size: 9.5px;
            }}
            .info-row {{
                flex-wrap: nowrap;
                padding: 6px 12px;
                margin: 6px 0 8px 0;
                gap: 8px;
            }}
            .info-item p {{
                font-size: 11px;
                margin-top: 2px;
            }}
            .lhi-profile-bar {{
                padding: 5px 10px;
                margin: 0 0 8px 0;
                gap: 4px 10px;
                font-size: 9.8px;
            }}
            .content-row {{
                gap: 12px;
                margin-bottom: 0;
            }}
            #cxr-report-img, .xray-viewer-wrap img, .xray-split-pane img, .image-col div.img-placeholder {{
                height: 255px !important;
                max-height: 255px !important;
            }}
            .data-col {{
                padding: 8px 10px;
            }}
            .progress-bar {{
                margin: 5px 0;
            }}
            .exp-badge {{
                font-size: 6.5px;
                padding: 0 2px;
            }}
            .cdss-page1-box {{
                margin-top: 5px;
                padding: 4px 7px;
                font-size: 7.4px;
                line-height: 1.24;
            }}
            .bio-box,
        .bio-box__sub,
        .box,
        .findings-text,
        .mp-section__title,
        .mp-chip {{
            font-family: 'Segoe UI', 'Calibri', 'Arial', 'DejaVu Sans', sans-serif;
        }}
        .biometric-strip {{
                margin: 7px 0 2px 0;
                gap: 6px;
            }}
            .bio-box {{
                padding: 5px 7px;
            }}
            .boxes {{
                margin-top: 8px;
                gap: 6px;
            }}
            .box {{
                padding: 6px 3px;
            }}
            .box p {{
                margin-top: 3px;
                font-size: 12.5px;
            }}
            .mp-section {{
                margin-top: 7px;
                padding-top: 5px;
            }}
            .mp-chip {{
                padding: 2.5px 8px 2.5px 6px;
                font-size: 9px;
            }}
            .findings-row {{
                page-break-before: always;
                break-before: page;
                border-top: none;
                gap: 12px;
                padding-top: 0;
            }}
            .section-title {{
                font-size: 10px;
                margin-bottom: 4px;
                padding-bottom: 2px;
            }}
            .findings-col .section-title[style] {{
                margin-top: 7px !important;
            }}
            .findings-text {{
                font-size: 8.8px;
                line-height: 1.20;
            }}
            .findings-text ul {{
                padding-left: 14px;
            }}
            .findings-text li {{
                margin-bottom: 1.5px;
            }}
            .findings-text[style] {{
                padding: 5px 8px !important;
                -webkit-print-color-adjust: exact;
                print-color-adjust: exact;
            }}
            .safety-banner-item[style] {{
                margin-top: 3px !important;
                padding: 4px 8px !important;
                font-size: 8.4px !important;
                line-height: 1.20 !important;
                -webkit-print-color-adjust: exact;
                print-color-adjust: exact;
            }}
            .info-row, .motto-bar, .box, .bio-box, .mp-chip, .mo-verification-box {{
                -webkit-print-color-adjust: exact;
                print-color-adjust: exact;
            }}
            .progress-bar, .progress {{
                -webkit-print-color-adjust: exact;
                print-color-adjust: exact;
            }}
            .score, .klasifikasi {{
                -webkit-print-color-adjust: exact;
                print-color-adjust: exact;
                color: {color} !important;
            }}
            .footer-bottom .warning {{
                -webkit-print-color-adjust: exact;
                print-color-adjust: exact;
            }}
            .content-row, .lhi-engine-section, .mo-verification-box, .footer {{
                break-inside: avoid;
                page-break-inside: avoid;
            }}
            .lhi-engine-section {{
                margin-top: 4px;
                padding: 5px 8px;
            }}
            .lhi-engine-header {{
                padding-bottom: 3px;
                margin-bottom: 4px;
            }}
            .lhi-engine-header h3 {{
                font-size: 10.2px;
            }}
            .lhi-engine-badge {{
                font-size: 8px;
                padding: 2px 6px;
            }}
            .lhi-engine-grid {{
                gap: 6px;
            }}
            .lhi-stage-box {{
                padding: 4px 6px;
                font-size: 8.4px;
                line-height: 1.18;
            }}
            .lhi-stage-box h5 {{
                font-size: 8.8px;
                margin-bottom: 2px;
            }}
            .mo-verification-box {{
                margin-top: 4px;
                padding: 5px 8px;
            }}
            .mo-verification-box__title {{
                font-size: 9.4px;
                padding-bottom: 2px;
                margin-bottom: 4px;
            }}
            .mo-verification-grid {{
                gap: 8px;
                font-size: 8.8px;
            }}
            .mo-checks {{
                gap: 2px 6px;
                margin-bottom: 3px;
            }}
            .mo-notes-line {{
                height: 11px;
                margin-top: 2px;
            }}
            .mo-stamp-box {{
                min-height: 44px;
                padding: 4px 7px;
            }}
            .footer {{
                margin-top: 4px;
                padding-top: 3px;
                font-size: 8px;
            }}
            .footer-top {{
                margin-bottom: 3px;
            }}
            .footer-bottom {{
                font-size: 8px;
            }}
            .footer-bottom p {{
                margin: 1.5px 0;
            }}
            .dev-footer {{
                margin-top: 3px;
                padding-top: 3px;
                font-size: 7.8px;
                line-height: 1.22;
            }}
        }}
    </style>
</head>
<body>
    <div class="top-actions no-print">
        <span class="top-actions__brand">SPECTRA AI-TB · {model_version_esc} · {ref_id}</span>
        <div class="top-actions__btns">
            <div class="lang-switch-group" role="group" aria-label="Report Language">
                <button type="button" id="btn-lang-ms" class="lang-pill-btn{' active' if lang_code == 'ms' else ''}" onclick="switchReportLang('ms')">BM (KKM)</button>
                <button type="button" id="btn-lang-en" class="lang-pill-btn{' active' if lang_code == 'en' else ''}" onclick="switchReportLang('en')">EN (Medical)</button>
            </div>
            <button type="button" class="btn-print" onclick="window.print()">
                {_bi("🖨️ Cetak / Simpan PDF", "🖨️ Print / Save PDF")}
            </button>
            <button type="button" class="btn-action" onclick="downloadReportFile()">
                {_bi("📥 Muat Turun HTML", "📥 Download HTML")}
            </button>
            <button type="button" class="btn-action btn-action--teal" onclick="shareClinicalSummary()">
                {_bi("📤 Kongsi Ringkasan", "📤 Share Summary")}
            </button>
            <button type="button" class="btn-action" onclick="copyClinicalSummary()">
                {_bi("📋 Salin Nota Rujukan MO (SBAR)", "📋 Copy SBAR Referral Note")}
            </button>
        </div>
    </div>
    <textarea id="sbar-copy-source" readonly style="position:absolute;left:-9999px;top:-9999px;opacity:0;" aria-hidden="true">{sbar_active_esc}</textarea>
    <textarea id="sbar-copy-source-ms" readonly style="position:absolute;left:-9999px;top:-9999px;opacity:0;" aria-hidden="true">{sbar_copy_ms_esc}</textarea>
    <textarea id="sbar-copy-source-en" readonly style="position:absolute;left:-9999px;top:-9999px;opacity:0;" aria-hidden="true">{sbar_copy_en_esc}</textarea>
    <div id="report-toast" class="no-print" role="status" aria-live="polite"></div>

    <div class="header">
        <div class="logos">
            <img src="{logo_kkm_src}" onerror="this.onerror=null;this.src='{LOGO_URL_KKM}';" referrerpolicy="no-referrer" alt="Logo KKM" class="logo-img-kkm">
            <img src="{logo_pkdkn_src}" onerror="this.onerror=null;this.src='{LOGO_URL_PKDKN}';" referrerpolicy="no-referrer" alt="Logo PKD Kuala Nerus" class="logo-img-pkdkn">
            <img src="{logo_spectra_src}" onerror="this.onerror=null;this.src='{LOGO_URL_SPECTRA}';" referrerpolicy="no-referrer" alt="Logo SPECTRA AI-TB" class="logo-img-spectra">
        </div>
        <div class="header-text">
            <h4>{_bi("KEMENTERIAN KESIHATAN MALAYSIA &nbsp;|&nbsp; WHA78.5", "MINISTRY OF HEALTH MALAYSIA &nbsp;|&nbsp; WHA78.5")}</h4>
            <h1>{_bi("LAPORAN SARINGAN X-RAY DADA (CXR) AI", "CHEST RADIOGRAPH (CXR) AI TRIAGE REPORT")}</h1>
            <h2>{_bi("SARINGAN KESIHATAN PARU-PARU &amp; TB (LHI 2025–2030)", "LUNG HEALTH INITIATIVE &amp; TB SCREENING (2025–2030)")}</h2>
            <p>
                <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 10c0 7-9 13-9 13s-9-6-9-13a9 9 0 0 1 18 0z"></path><circle cx="12" cy="10" r="3"></circle></svg>
                {_bi("UNIT TIBI &amp; KUSTA, PKD KUALA NERUS &nbsp;|&nbsp; MOH/K/EPI/88.26(BP)-e", "TB &amp; LEPROSY CONTROL UNIT, KUALA NERUS DHO &nbsp;|&nbsp; MOH/K/EPI/88.26(BP)-e")}
            </p>
        </div>
    </div>

    <div class="motto-bar">
        "{MOTTO_PKDKN}" &nbsp;|&nbsp; {_bi("Inisiatif Kesihatan Paru-paru Malaysia 2025–2030", "Lung Health Initiative Malaysia 2025–2030: Breathing Life into the Future")}
    </div>

    <div class="info-row">
        <div class="info-item">
            <h5>{_bi("NAMA PESAKIT", "PATIENT NAME")}</h5>
            <p>{_bi(_html.escape(patient_name_ms), _html.escape(patient_name_en))}</p>
        </div>
        <div class="info-item">
            <h5>{_bi("KATEGORI SARINGAN", "SCREENING INDICATION")}</h5>
            <p>{_bi(_html.escape(cat_ms), _html.escape(cat_en))}</p>
        </div>
        <div class="info-item">
            <h5>{_bi("UMUR / JANTINA", "AGE / SEX")}</h5>
            <p>{_bi(_html.escape(age_gender_ms), _html.escape(age_gender_en))}</p>
        </div>
        <div class="info-item">
            <h5>{_bi("TARIKH / MASA", "DATE / TIME")}</h5>
            <p>{current_date}</p>
        </div>
        <div class="info-item">
            <h5>{_bi("NO. RUJUKAN", "REFERENCE NO.")}</h5>
            <p>{ref_id_esc}</p>
        </div>
    </div>
{lhi_profile_block}

    <div class="content-row">
        <div class="image-col">
            {xray_block}
        </div>
        <div class="data-col">
            <div class="classification-box">
                <div class="classification-main">
                    <span class="sub-label">{_bi("KLASIFIKASI AI", "AI TRIAGE CATEGORY")}</span>
                    <div class="klasifikasi">{klasifikasi}</div>
                    {(f'<div style="margin-top:4px; padding:4px 8px; background:#fef3c7; border-left:3px solid #d97706; color:#92400e; font-size:11px; font-weight:700; border-radius:4px;">{_bi(_html.escape(_sub_note_ms), _html.escape(_sub_note_en))}</div>' if (_sub_note_en or _sub_note_ms) else "")}
                </div>
                <div class="score-main">
                    <span class="sub-label">{_bi(primary_score_label_ms, primary_score_label_en)}</span>
                    <div class="score">{score_str}</div>
                </div>
            </div>
            <div class="progress-bar"><div class="progress"></div></div>
            <div class="desc">{desc}</div>

            <div class="biometric-strip">
                <div class="bio-box" style="background:{ctr_bg}; border-color:{ctr_color}33;">
                    <span class="bio-box__label">{_bi("NISBAH SAIZ JANTUNG (CTR)", "CARDIOTHORACIC RATIO (CTR)")}</span>
                    <div class="bio-box__val" style="color:{ctr_color};">{_bi(ctr_display_ms, ctr_display_en)} <span style="font-size:10px;font-weight:600;">({ctr_pct_str})</span></div>
                    <div class="bio-box__sub">{_bi(_html_math(ctr_status_ms), _html_math(ctr_status_en))}</div>
                </div>
                <div class="bio-box">
                    <span class="bio-box__label">{_bi("ANGGARAN POSITIF SEBENAR TB (PPV TB)", "BAYES POST-TEST TB PPV")}</span>
                    <div class="bio-box__val" style="color:#005BAC;">{ppv_display}</div>
                    <div class="bio-box__sub">{_bi(f"Prevalens {prev_display} | {bayes_profile_ms}", f"Prior {prev_display} | {bayes_profile_en}")}</div>
                </div>
                <div class="bio-box">
                    <span class="bio-box__label">{_bi("SKOR TB DIKALIBRASI (SUHU)" if _is_v2_6_rep else "SKOR TB DIKALIBRASI (PLATT)", "CALIBRATED TB (TEMP)" if _is_v2_6_rep else "PLATT CALIBRATED TB")}</span>
                    <div class="bio-box__val">{platt_display}</div>
                    <div class="bio-box__sub">{model_version_esc}</div>
                </div>
            </div>

            <div class="boxes">
                <div class="box"><h6>{_bi("RONGGA (CAVITATION)", "CAVITATION")}</h6><p>{cavitation_val}</p></div>
                <div class="box"><h6>{_bi("TOMPOKAN (CONSOLIDATION)", "CONSOLIDATION")}</h6><p>{consolidation_val}</p></div>
                <div class="box"><h6>{_bi("PARUT PARU (FIBROSIS)", "FIBROTIC SCARRING")}</h6><p>{fibrosis_val}</p></div>
                <div class="box"><h6>{_bi("CECAIR PLEURA (EFFUSION)", "PLEURAL EFFUSION")}</h6><p>{effusion_val}</p></div>
                <div class="box"><h6>{_bi("BINTIK / NODUL (SPN)", "SPN / NODULES")}{"" if _is_v2_6_rep else f' <span class="exp-badge">{_bi("EKSPERIMEN", "EXP")}</span>'}</h6><p>{nodules_val}</p></div>
            </div>
            {multi_pathology_block}
        </div>
    </div>

    <div class="findings-row">
        <div class="findings-col">
            <div class="section-title">{_bi("PENEMUAN RADIOLOGI (X-RAY DADA)", "RADIOLOGICAL FINDINGS (CXR)")}</div>
            <div class="findings-text">
                <ul>
{findings_li}
                </ul>
            </div>

            <div class="section-title" style="margin-top: 25px;">{_bi("RUMUSAN KLINIKAL &amp; KUALITI IMEJ", "CLINICAL IMPRESSION &amp; IMAGE QA")}</div>
            <div class="findings-text" style="font-weight: 700;">
                <p style="margin: 0 0 4px 0;">{_bi("Status Kualiti CXR", "CXR Image Quality Status")}: <em>{validation_status_html}</em>.</p>
{impression_p}
{quality_alert_html}
{safety_alert_html}
            </div>
        </div>

        <div class="findings-col">
            <div class="section-title">{_bi("CADANGAN TINDAKAN KLINIKAL", "CLINICAL MANAGEMENT RECOMMENDATION")}</div>
            <div class="findings-text" style="background: #f0f7ff; padding: 15px; border-radius: 6px; color: #1e40af;">
{cadangan_p}
            </div>

            <div class="section-title" style="margin-top: 25px;">{_bi("NOTA RUJUKAN KLINIKAL", "CLINICAL GOVERNANCE NOTE")}</div>
            <div class="findings-text" style="font-style: italic; color: #64748b;">
{nota_rujukan_p}
            </div>
        </div>
    </div>

    <div class="lhi-engine-section">
        <div class="lhi-engine-header">
            <h3>{_bi("LALUAN INTEGRASI &amp; SARINGAN 3 PERINGKAT (LHI MALAYSIA 2025–2030)", "INTEGRATED 3-TIER LHI CARE PATHWAY (MALAYSIA 2025–2030)")}</h3>
            <span class="lhi-engine-badge">WHA78.5 &nbsp;|&nbsp; TB &nbsp;|&nbsp; LUNG CANCER &nbsp;|&nbsp; COPD &nbsp;|&nbsp; ASTHMA</span>
        </div>
        <div class="lhi-engine-grid">
            <div class="lhi-stage-box">
                <h5>{_bi("FASA 1: SARINGAN AWAL &amp; PENCEGAHAN", "TIER 1: PRIMARY SCREENING &amp; PREVENTION")}</h5>
                <div>{lhi_stage1_html}</div>
            </div>
            <div class="lhi-stage-box">
                <h5>{_bi("FASA 2: UJIAN PENGESAHAN &amp; PENDAFTARAN KES", "TIER 2–3: MOLECULAR TRIAGE &amp; REGISTRY")}</h5>
                <div>{lhi_stage2_html}</div>
            </div>
            <div class="lhi-stage-box">
                <h5>{_bi("FASA 3: RAWATAN SUSULAN &amp; RUJUKAN PAKAR", "MANAGEMENT, DOT/VOT &amp; SPECIALIST ESCALATION")}</h5>
                <div>{lhi_stage3_html}</div>
            </div>
        </div>
    </div>

    <div class="mo-verification-box">
        <div class="mo-verification-box__title">{_bi("PENGESAHAN &amp; TINDAKAN KLINIKAL PEGAWAI PERUBATAN (MO SIGN-OFF)", "MEDICAL OFFICER (MO) CLINICAL VERIFICATION &amp; SIGN-OFF")}</div>
        <div class="mo-verification-grid">
            <div>
                <div class="mo-checks">
                    <span class="mo-check-item"><span class="mo-cb" aria-hidden="true"></span><span>{_bi("Setuju dengan Saringan AI", "Concur with AI Triage")}</span></span>
                    <span class="mo-check-item"><span class="mo-cb" aria-hidden="true"></span><span>{_bi("Pindaan Klinikal MO", "MO Clinical Amendment")}</span></span>
                    <span class="mo-check-item"><span class="mo-cb" aria-hidden="true"></span><span>{_bi("Ujian GeneXpert / Kahak AFB x3", "Order GeneXpert / Sputum AFB ×3")}</span></span>
                    <span class="mo-check-item"><span class="mo-cb" aria-hidden="true"></span><span>{_bi("Rujuk Pakar Perubatan / Respiratori", "Refer Physician / Respiratory Specialist")}</span></span>
                    <span class="mo-check-item"><span class="mo-cb" aria-hidden="true"></span><span>{_bi("Rujuk Pakar Pediatrik / Penilaian Lanjut", "Refer Pediatric Specialist / Further Assessment") if is_pediatric else _bi("Ujian Spirometri / Imbasan LDCT", "Order Tier 1 Spirometry / LDCT")}</span></span>
                    <span class="mo-check-item"><span class="mo-cb" aria-hidden="true"></span><span>{_bi("Tiada Tanda Tibi Aktif — Pantau Gejala", "No Active TB Evidence — Clinical Follow-up")}</span></span>
                </div>
                <div style="font-weight:700; font-size:10px; color:#64748b;">{_bi("CATATAN KLINIKAL PEGAWAI PERUBATAN:", "MEDICAL OFFICER CLINICAL NOTES:")}</div>
                <div class="mo-notes-line"></div>
                <div class="mo-notes-line"></div>
            </div>
            <div class="mo-stamp-box">
                <div style="font-weight:700; font-size:10px; color:#64748b;">{_bi("TANDATANGAN, NAMA, NO. MMC &amp; COP RASMI KKM:", "SIGNATURE, NAME, MMC REG. NO. &amp; OFFICIAL STAMP:")}</div>
                <div style="border-top:1px solid #cbd5e1; padding-top:4px; font-size:10px; color:#64748b;">
                    {_bi("Tarikh &amp; Masa Semakan: ___________________________", "Date &amp; Time Reviewed: ___________________________")}
                </div>
            </div>
        </div>
    </div>

    <div class="footer">
        <div class="footer-top">
            <div>
                <div style="margin-bottom: 3px;">{_bi(f"Dijana oleh <strong>SPECTRA AI-TB</strong> · Model: <strong>{model_version_esc}</strong>", f"Generated by <strong>SPECTRA AI-TB</strong> · Engine: <strong>{model_version_esc}</strong>")}</div>
                <div>{_bi("ID Dokumen", "Document ID")}: {report_uuid} &nbsp;|&nbsp; {_bi("No. Rujukan", "Ref No.")}: {ref_id}</div>
            </div>
            <div style="font-weight: 700; letter-spacing: 0.8px;">DIGITALLY VERIFIED · PKDKN</div>
        </div>
        <div class="footer-bottom">
            <p class="warning">&#9888;&#65039; {_bi(_html.escape(CDSS_DISCLAIMER_MS), _html.escape(CDSS_DISCLAIMER_EN))}</p>
            <p>{_bi("🏛️ UNIT TIBI &amp; KUSTA, PEJABAT KESIHATAN DAERAH KUALA NERUS · KEMENTERIAN KESIHATAN MALAYSIA", "🏛️ TB &amp; LEPROSY CONTROL UNIT, KUALA NERUS DISTRICT HEALTH OFFICE · MINISTRY OF HEALTH MALAYSIA")}</p>
            <p style="font-style: italic; color: #005BAC; font-weight: 600;">"{MOTTO_PKDKN}"</p>
        </div>
        <div class="dev-footer">
            <p class="dev-footer__quote">"Chance favors the prepared mind." — Louis Pasteur (1854) | SPECTRA AI TB LHI</p>
            <p class="dev-footer__contact">For any technical issues, please contact dev: <a href="https://g.dev/syrzy" target="_blank" rel="noopener noreferrer">g.dev/syrzy</a></p>
        </div>
    </div>

    <script class="no-print">
        function getActiveLang() {{
            return document.documentElement.getAttribute('data-lang') === 'en' ? 'en' : 'ms';
        }}
        function switchReportLang(lang) {{
            var code = lang === 'en' ? 'en' : 'ms';
            document.documentElement.setAttribute('data-lang', code);
            document.documentElement.lang = code;
            var bMs = document.getElementById('btn-lang-ms');
            var bEn = document.getElementById('btn-lang-en');
            if (bMs) bMs.className = 'lang-pill-btn' + (code === 'ms' ? ' active' : '');
            if (bEn) bEn.className = 'lang-pill-btn' + (code === 'en' ? ' active' : '');
            var srcId = code === 'en' ? 'sbar-copy-source-en' : 'sbar-copy-source-ms';
            var srcEl = document.getElementById(srcId);
            var activeEl = document.getElementById('sbar-copy-source');
            if (srcEl && activeEl) activeEl.value = srcEl.value;
            document.title = (code === 'en'
                ? 'SPECTRA AI-TB Clinical CXR Triage Report'
                : 'Laporan Saringan CXR SPECTRA AI-TB') + ' — ' + {ref_id_js};
            showReportToast(code === 'en'
                ? 'Report switched to Medical English.'
                : 'Paparan laporan ditukar ke Bahasa Melayu (Standard KKM).');
        }}
        function showReportToast(msg) {{
            var t = document.getElementById('report-toast');
            if (!t) return;
            t.textContent = msg;
            t.className = 'no-print visible';
            clearTimeout(window._reportToastTimer);
            window._reportToastTimer = setTimeout(function() {{
                t.className = 'no-print';
            }}, 3200);
        }}
        function getSbarText() {{
            var code = getActiveLang();
            var el = document.getElementById(code === 'en' ? 'sbar-copy-source-en' : 'sbar-copy-source-ms')
                || document.getElementById('sbar-copy-source');
            return el ? el.value : '';
        }}
        function copyClinicalSummary() {{
            var txt = getSbarText();
            if (!txt) return;
            var code = getActiveLang();
            if (navigator.clipboard && navigator.clipboard.writeText) {{
                navigator.clipboard.writeText(txt).then(function() {{
                    showReportToast(code === 'en'
                        ? 'SBAR clinical referral note copied to clipboard.'
                        : 'Nota Rujukan MO (SBAR KKM) berjaya disalin.');
                }}).catch(function() {{
                    _fallbackCopy(txt);
                }});
            }} else {{
                _fallbackCopy(txt);
            }}
        }}
        function _fallbackCopy(txt) {{
            var code = getActiveLang();
            var ta = document.createElement('textarea');
            ta.value = txt;
            ta.style.position = 'fixed';
            ta.style.opacity = '0';
            document.body.appendChild(ta);
            ta.select();
            try {{
                document.execCommand('copy');
                showReportToast(code === 'en'
                    ? 'SBAR clinical referral note copied.'
                    : 'Nota Rujukan MO (SBAR KKM) berjaya disalin.');
            }} catch (e) {{
                showReportToast(code === 'en'
                    ? 'Unable to access clipboard; copy manually from report.'
                    : 'Sila salin teks secara manual daripada laporan.');
            }}
            document.body.removeChild(ta);
        }}
        function downloadReportFile() {{
            var code = getActiveLang();
            var htmlStr = '<!DOCTYPE html>\\n' + document.documentElement.outerHTML;
            var blob = new Blob([htmlStr], {{ type: 'text/html;charset=utf-8' }});
            var url = URL.createObjectURL(blob);
            var a = document.createElement('a');
            a.href = url;
            a.download = code === 'en'
                ? 'SPECTRA_CXR_Report_' + {ref_id_js} + '.html'
                : 'Laporan_Saringan_CXR_SPECTRA_' + {ref_id_js} + '.html';
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
            setTimeout(function() {{ URL.revokeObjectURL(url); }}, 5000);
            showReportToast(code === 'en'
                ? 'Official HTML report downloaded.'
                : 'Fail laporan HTML rasmi telah dimuat turun.');
        }}
        function shareClinicalSummary() {{
            var txt = getSbarText();
            var code = getActiveLang();
            if (navigator.share) {{
                navigator.share({{
                    title: (code === 'en'
                        ? 'SPECTRA AI-TB Clinical CXR Report (' + {ref_id_js} + ')'
                        : 'Laporan Saringan CXR SPECTRA AI-TB (' + {ref_id_js} + ')'),
                    text: txt
                }}).then(function() {{
                    showReportToast(code === 'en'
                        ? 'Clinical summary shared.'
                        : 'Ringkasan klinikal berjaya dikongsi.');
                }}).catch(function() {{}});
            }} else {{
                copyClinicalSummary();
            }}
        }}
    </script>
</body>
</html>"""
    REPORT_STORE.save(
        ref_id,
        {
            "ref_id": ref_id,
            "document_id": report_uuid,
            "owner_user_id": str(owner_user_id or "").strip() or None,
            "generated_at": current_date,
            "lang": lang_code,
            "patient_name": patient_name_en if lang_code == "en" else patient_name_ms,
            "probability": score,
            "detail_scores": dict(_ds),
            "triggered_rules": _triggered_rules,
            "safety_banners": _safety_banners,
            "model_version": model_version_clean,
            "report_html": report_html,
            "pdf_fields": {
                "ref_id": ref_id,
                "document_id": report_uuid,
                "current_date": current_date,
                "model_version_clean": model_version_clean,
                "model_short_tag": model_short_tag,
                "patient_name_ms": patient_name_ms,
                "patient_name_en": patient_name_en,
                "cat_ms": cat_ms,
                "cat_en": cat_en,
                "age_gender_ms": age_gender_ms,
                "age_gender_en": age_gender_en,
                "has_custom_lhi_profile": has_custom_lhi_profile,
                "lhi_set_ms": lhi_set_ms,
                "lhi_set_en": lhi_set_en,
                "spiro_ms": spiro_ms,
                "spiro_en": spiro_en,
                "rf_str_ms": rf_str_ms,
                "rf_str_en": rf_str_en,
                "sym_str_ms": sym_str_ms,
                "sym_str_en": sym_str_en,
                "klas_ms": klas_ms,
                "klas_en": klas_en,
                "sub_note_ms": _sub_note_ms,
                "sub_note_en": _sub_note_en,
                "color": color,
                "primary_score_label_ms": primary_score_label_ms,
                "primary_score_label_en": primary_score_label_en,
                "score_disp": score_str,
                "score_str": score_str,
                "desc_ms": desc_ms,
                "desc_en": desc_en,
                "ctr_display_ms": ctr_display_ms,
                "ctr_display_en": ctr_display_en,
                "ctr_pct_str": ctr_pct_str,
                "ctr_status_ms": ctr_status_ms,
                "ctr_status_en": ctr_status_en,
                "ctr_color": ctr_color,
                "ctr_bg": ctr_bg,
                "ppv_display": ppv_display,
                "prev_display": prev_display,
                "bayes_profile_ms": bayes_profile_ms,
                "bayes_profile_en": bayes_profile_en,
                "cal_sbar_lbl_ms": "SKOR TB DIKALIBRASI (SUHU)" if _is_v2_6_rep else "SKOR TB DIKALIBRASI (PLATT)",
                "cal_sbar_lbl_en": "CALIBRATED TB (TEMP)" if _is_v2_6_rep else "PLATT CALIBRATED TB",
                "platt_display": platt_display,
                "cavitation_val": cavitation_val,
                "consolidation_val": consolidation_val,
                "fibrosis_val": fibrosis_val,
                "effusion_val": effusion_val,
                "nodules_val": nodules_val,
                "mp_rows": _pdf_mp_rows,
                "effective_withheld": _effective_withheld,
                "logo_kkm_src": logo_kkm_src,
                "logo_pkdkn_src": logo_pkdkn_src,
                "logo_spectra_src": logo_spectra_src,
                "clean_b64": clean_b64,
                "cad_cap_ms": cad_cap_ms,
                "cad_cap_en": cad_cap_en,
                "findings_li": findings_li,
                "val_ms": val_ms,
                "val_en": val_en,
                "imp_ms": imp_ms,
                "imp_en": imp_en,
                "nota_ms": nota_ms,
                "nota_en": nota_en,
                "cad_ms": cad_ms,
                "cad_en": cad_en,
                "quality_alert_html": quality_alert_html,
                "safety_banners": _safety_banners,
                "safety_warning": safety_warning,
                "safety_warning_en": safety_warning_en,
                "lhi_stage1_ms": lhi_stage1_ms,
                "lhi_stage1_en": lhi_stage1_en,
                "lhi_stage2_ms": lhi_stage2_ms,
                "lhi_stage2_en": lhi_stage2_en,
                "lhi_stage3_ms": lhi_stage3_ms,
                "lhi_stage3_en": lhi_stage3_en,
                "is_pediatric": is_pediatric,
            },
        },
    )
    return report_html


if __name__ == "__main__":
    test_cases = [
        ("Low Risk / Normal (8%)",   8.0),
        ("Moderate Risk (50%)",     50.0),
        ("High Risk (85%)",         85.0),
    ]

    for label, pct in test_cases:
        print("\n" + "=" * 60)
        print(f"Menjana laporan: {label}")
        html = generate_tb_report(
            patient_name="Ahmad bin Ali",
            patient_age="49 Tahun",
            patient_gender="Lelaki",
            patient_category="Contact Tracing",
            validation_result="Valid CXR",
            tb_prediction_percentage=pct,
            detail_scores={
                "cavitation":    round(pct * 0.6, 1),
                "consolidation": round(pct * 0.75, 1),
                "fibrosis":      round(pct * 0.5, 1),
                "effusion":      round(pct * 0.3, 1),
                "nodules":       round(pct * 0.65, 1),
            },
        )
        out_file = f"test_report_{int(pct)}.html"
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(html)
        print(f"  OK - Disimpan: {out_file}  ({len(html)} bait)")

    print("\nSelesai. Buka fail HTML dalam pelayar untuk menyemak laporan.")
