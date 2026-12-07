"""
SPECTRA-LHI v2 Runtime Inference Engine (ConvNeXt-Tiny 384 + Vector Platt Calibration + 6-Mask Seg/CTR + CAM).

Menghubungkan checkpoint GPU Colab Pro (`spectra_lhi_v2.ts`, `calibrator_v2.npz`, `training_report_v2.json`)
terus ke pelayan Flask `backend-cnn` dengan pengawal selia keselamatan klinikal:
- Menyaring kelas tanpa label (`n_pos == 0`) supaya tidak mengeluarkan skor berhalusinasi.
- Pengecutan prior (`prior shrinkage`) pada kelas sokongan terhad (`1 <= n_pos < 15`, cth. Cavitation n=4,
  Effusion Right n=2) supaya garis dasar normal tidak terangkat oleh Platt bias.
- Penggabungan fail-safe dengan pengesan fizikal `_detect_basal_pleural_effusion` dan semakan wayar ECG.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from scipy.ndimage import binary_fill_holes
from scipy.special import logsumexp

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
_V2_PKG_DIR = os.path.join(_REPO_ROOT, "deep-learning", "spectra-lhi-v2")
if _V2_PKG_DIR not in sys.path:
    sys.path.insert(0, _V2_PKG_DIR)

from dicom_windowing_and_cr_restore import (
    build_3ch_radiological_tensor,
    letterbox_1to1,
    trim_dark_borders_safe,
)
from ontology_v2 import (
    LHI_PREVALENCE_PRESETS,
    PATHOLOGY_LABELS,
    QA_LABELS,
    SEG_ANATOMICAL_MASKS,
)

DEFAULT_V2_ARTIFACT_DIR = os.path.join(_V2_PKG_DIR, "artifacts_v2_384_convnext_tiny")
DEFAULT_V2_1_ARTIFACT_DIR = os.path.join(_V2_PKG_DIR, "artifacts_v2_1_512_convnext_tiny")
DEFAULT_V2_2_ARTIFACT_DIR = os.path.join(_REPO_ROOT, "deep-learning", "spectra-lhi-v2_2", "artifacts_v2_2")
DEFAULT_ARTIFACT_DIR = DEFAULT_V2_1_ARTIFACT_DIR
DEFAULT_MODEL_VERSION = "v2_1"

_VERSION_FILES = {
    "v2_2": {
        "ts": "spectra_lhi_v2_2.ts",
        "cal": "calibrator_v2_2.npz",
        "report": "training_report_v2_2.json",
        "gate": "gate_report_v2_2.json",
        "env_dir": "SPECTRA_V2_2_DIR",
        "default_dir": DEFAULT_V2_2_ARTIFACT_DIR,
    },
    "v2_1": {
        "ts": "spectra_lhi_v2_1.ts",
        "cal": "calibrator_v2_1.npz",
        "report": "training_report_v2_1.json",
        "gate": "gate_report_v2_1.json",
        "env_dir": "SPECTRA_V2_1_DIR",
        "default_dir": DEFAULT_V2_1_ARTIFACT_DIR,
    },
    "v2": {
        "ts": "spectra_lhi_v2.ts",
        "cal": "calibrator_v2.npz",
        "report": "training_report_v2.json",
        "gate": None,
        "env_dir": "SPECTRA_V2_DIR",
        "default_dir": DEFAULT_V2_ARTIFACT_DIR,
    },
}


def _normalize_model_version(raw: Optional[str]) -> str:
    """Normalize SPECTRA_MODEL_VERSION string to 'v2_2', 'v2_1', or 'v2'."""
    val = (raw or "").strip().lower()
    if val in {"v2_2", "v2.2", "2.2", "2_2"}:
        return "v2_2"
    if not val or val in {"v2_1", "v2.1", "2.1", "2_1", "v2_1_ft2", "v2.1-ft2", "v2_1_1", "v2.1.1", "2.1.1"}:
        return "v2_1"
    if val in {"v2", "v2.0", "2.0", "2", "v2_0"}:
        return "v2"
    raise ValueError(f"Unsupported SPECTRA_MODEL_VERSION: {raw!r} (expected 'v2_2', 'v2_1', or 'v2')")
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
MIN_CALIBRATED_SUPPORT = 15


def _load_banner_threshold_pneumo() -> float:
    candidates = [
        os.environ.get("SPECTRA_THRESHOLDS_V2_2_PATH"),
        os.path.join(_REPO_ROOT, "config", "thresholds_v2.2.yaml"),
    ]
    for cand in candidates:
        if not cand or not os.path.isfile(cand):
            continue
        try:
            import yaml  # type: ignore

            with open(cand, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            if isinstance(cfg, dict) and str(cfg.get("status") or "").startswith("LOCKED_VALIDATION_V2_"):
                val = (cfg.get("safety_banners") or {}).get("banner_threshold_pneumo_pct")
                if val is not None:
                    return float(val)
        except Exception:
            pass
    return 20.0


BANNER_THRESHOLD_PNEUMO = _load_banner_threshold_pneumo()  # Uses locked v2.2 threshold once available; 20.0 interim fallback

# Kelas parenkim paru-paru yang menggunakan pooling LSE bertopeng (menyingkirkan kawasan jantung/mediastinum)
PARENCHYMAL_CLASSES = {
    "TB_ACT_INFILTRATE",
    "TB_ACT_CONSOLIDATION",
    "TB_ACT_CAVITATION",
    "TB_ACT_MILIARY",
    "TB_INACT_FIBROSIS",
    "TB_INACT_CALCIFICATION",
    "CA_SPN_NODULE",
    "CA_MASS",
    "AIR_BRONCHIECTASIS",
    "AIR_HYPERINFLATION",
    "ILD_RETICULAR",
}

LHI_DISPLAY_DEFAULTS = {
    "health_facility": ("Klinik Kesihatan / Hospital (NHSI)", 0.080),
    "workplace": ("Saringan Pekerjaan (PERKESO / Tempat Kerja)", 0.015),
    "outreach": ("Saringan Komuniti / Outreach Bergerak", 0.008),
    "contact": ("Pengesanan Kontak Tibi Rapat", 0.050),
}


def _logit_np(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(p, eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _sigmoid_np(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def _bgr_to_png_data_url(bgr: np.ndarray) -> str:
    ok, enc = cv2.imencode(".png", bgr)
    if not ok:
        raise ValueError("Gagal mengekod imej PNG anotasi v2")
    return "data:image/png;base64," + base64.b64encode(enc.tobytes()).decode("ascii")


def _rgb_to_png_data_url(rgb: np.ndarray) -> str:
    return _bgr_to_png_data_url(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def _resolve_lhi_profile(lhi_setting: str) -> Tuple[str, float, str]:
    s = (lhi_setting or "").lower()
    if "workplace" in s or "pekerjaan" in s or "perkeso" in s:
        label, prev = LHI_DISPLAY_DEFAULTS["workplace"]
        return label, float(LHI_PREVALENCE_PRESETS.get("workplace_screening", prev)), "workplace_screening"
    if "outreach" in s or "komuniti" in s or "mobile" in s:
        label, prev = LHI_DISPLAY_DEFAULTS["outreach"]
        return label, float(LHI_PREVALENCE_PRESETS.get("community_outreach", prev)), "community_outreach"
    if "contact" in s or "kontak" in s:
        label, prev = LHI_DISPLAY_DEFAULTS["contact"]
        return label, 0.050, "contact_tracing"
    label, prev = LHI_DISPLAY_DEFAULTS["health_facility"]
    return label, float(LHI_PREVALENCE_PRESETS.get("health_facility", prev)), "health_facility"


def clean_organ_mask(prob_2d: np.ndarray, thr: float = 0.50, fill_holes: bool = True) -> np.ndarray:
    """Kekalkan komponen berkait terbesar (LCC) & tampal lubang dalaman mask segmentasi organ."""
    bw = (prob_2d >= thr).astype(np.uint8)
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(bw)
    if num_l <= 1:
        return np.zeros_like(bw, dtype=bool)
    best_id = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = labels == best_id
    if fill_holes:
        mask = binary_fill_holes(mask)
    return mask.astype(bool)


def _split_anatomical_lungs(m0: np.ndarray, m1: np.ndarray, width: int) -> Tuple[np.ndarray, np.ndarray]:
    """Pastikan paru-paru kanan pesakit (kiri skrin, cx lebih kecil) vs kiri pesakit (kanan skrin)."""
    cx0 = float(np.where(m0)[1].mean()) if np.any(m0) else float(width)
    cx1 = float(np.where(m1)[1].mean()) if np.any(m1) else 0.0
    if cx0 <= cx1:
        return m0, m1
    return m1, m0


def compute_validated_ctr(
    seg_probs: np.ndarray,
    thr: float = 0.50,
) -> Tuple[Optional[float], bool, str, Dict[str, float]]:
    """Kira CTR daripada mask bersih + pengesahan anatomi (elak ralat whiteout/kontur terapung)."""
    _, h_s, w_s = seg_probs.shape
    m0 = clean_organ_mask(seg_probs[0], thr=thr)
    m1 = clean_organ_mask(seg_probs[1], thr=thr)
    hm = clean_organ_mask(seg_probs[2], thr=thr)
    pat_r, pat_l = _split_anatomical_lungs(m0, m1, w_s)

    total_px = float(max(1, h_s * w_s))
    r_area = int(np.sum(pat_r))
    l_area = int(np.sum(pat_l))
    h_area = int(np.sum(hm))
    cov = {
        "right_lung": round(r_area / total_px, 3),
        "left_lung": round(l_area / total_px, 3),
        "heart": round(h_area / total_px, 3),
    }

    if cov["right_lung"] < 0.04 or cov["left_lung"] < 0.04 or cov["heart"] < 0.02:
        return None, False, "obscured_silhouette", cov

    sym_ratio = min(r_area, l_area) / float(max(r_area, l_area, 1))
    if sym_ratio < 0.38:
        return None, False, "obscured_silhouette", cov

    hx = np.where(hm)[1]
    tx = np.where(pat_r | pat_l)[1]
    if hx.size == 0 or tx.size == 0:
        return None, False, "obscured_silhouette", cov

    r_cx = float(np.mean(np.where(pat_r)[1]))
    l_cx = float(np.mean(np.where(pat_l)[1]))
    h_cx = float(np.mean(hx))
    tx_min, tx_max = int(tx.min()), int(tx.max())
    hx_min, hx_max = int(hx.min()), int(hx.max())
    w_thorax = tx_max - tx_min + 1
    w_heart = hx_max - hx_min + 1
    ctr_val = float(w_heart) / float(max(1, w_thorax))

    if (
        w_thorax < int(w_s * 0.38)
        or (l_cx - r_cx) < (w_s * 0.12)
        or h_cx < r_cx
        or h_cx > (l_cx + w_s * 0.06)
        or not (0.25 <= ctr_val <= 0.80)
    ):
        return None, False, "obscured_silhouette", cov

    return round(ctr_val, 3), True, "valid", cov


def detect_pleural_effusion_v2(gray_lb01: np.ndarray, seg_probs: np.ndarray) -> Tuple[float, str]:
    """Pengesan efusi pleura berasaskan kontur paru-paru U-Net & cerminan basal kontralateral."""
    m0 = clean_organ_mask(seg_probs[0], thr=0.50)
    m1 = clean_organ_mask(seg_probs[1], thr=0.50)
    hm = clean_organ_mask(seg_probs[2], thr=0.50)
    if not np.any(m0) or not np.any(m1):
        return 0.0, "None"

    _, h_s, w_s = seg_probs.shape
    pat_r, pat_l = _split_anatomical_lungs(m0, m1, w_s)
    g96 = (
        cv2.resize(
            np.clip(gray_lb01 * 255.0, 0, 255).astype(np.uint8),
            (w_s, h_s),
            interpolation=cv2.INTER_AREA,
        ).astype(np.float32)
        / 255.0
    )

    union = pat_r | pat_l
    if int(np.sum(union)) < 40:
        return 0.0, "None"
    p5, p95 = np.percentile(g96[union], [5, 95])
    gn = np.clip((g96 - float(p5)) / max(float(p95 - p5), 1e-4), 0.0, 1.5)

    r_area = int(np.sum(pat_r))
    l_area = int(np.sum(pat_l))
    r_med = float(np.percentile(np.where(pat_r)[1], 92))
    l_med = float(np.percentile(np.where(pat_l)[1], 8))
    if r_area > 1.5 * l_area:
        xmid = float(np.clip(r_med + 0.05 * w_s, 0.44 * w_s, 0.56 * w_s))
    elif l_area > 1.5 * r_area:
        xmid = float(np.clip(l_med - 0.05 * w_s, 0.44 * w_s, 0.56 * w_s))
    else:
        xmid = float(np.clip(0.5 * (r_med + l_med), 0.43 * w_s, 0.57 * w_s))
    y_grid = np.arange(h_s)[:, None]

    def _side_effusion(own: np.ndarray, opp: np.ndarray) -> float:
        # Elak melabel paru-paru sihat yang lebih besar sebagai efusi akibat cerminan asimetri white-out atau hati
        if float(np.sum(own)) / float(max(int(np.sum(opp)), 1)) > 0.98:
            return 0.0
        oy, ox = np.where(opp)
        if oy.size < 25:
            return 0.0
        oy0, oy1 = int(oy.min()), int(oy.max())
        oh = max(1, oy1 - oy0)
        mir = np.zeros_like(opp)
        mx = np.clip(np.round(2.0 * xmid - ox).astype(int), 0, w_s - 1)
        mir[oy, mx] = True

        opp_lo = opp & (~hm) & (y_grid >= oy0 + 0.55 * oh)
        mir_lo = mir & (~hm) & (y_grid >= oy0 + 0.55 * oh)
        if int(np.sum(mir_lo)) < 25 or int(np.sum(opp_lo)) < 25:
            return 0.0

        missing_lo = mir_lo & (~own)
        miss_px = int(np.sum(missing_lo))
        miss_frac = float(miss_px) / float(np.sum(mir_lo))
        area_ratio = float(np.sum(own)) / float(max(int(np.sum(opp)), 1))

        opp_lo_mean = float(np.mean(gn[opp_lo]))
        mir_lo_mean = float(np.mean(gn[mir_lo]))
        miss_mean = float(np.mean(gn[missing_lo])) if miss_px >= 10 else opp_lo_mean
        own_up = own & (y_grid <= oy0 + 0.40 * oh)
        own_up_mean = float(np.mean(gn[own_up])) if np.any(own_up) else opp_lo_mean

        if area_ratio < 0.45 and miss_mean >= 0.65 and (mir_lo_mean - opp_lo_mean) >= 0.22:
            raw_wo = 55.0 + 70.0 * (0.45 - area_ratio) + 35.0 * max(0.0, mir_lo_mean - opp_lo_mean - 0.22)
            return float(np.clip(raw_wo, 0.0, 100.0))
        if area_ratio < 0.30 and miss_frac >= 0.85 and miss_mean >= 0.55 and (miss_mean - own_up_mean) >= 0.20:
            raw_wo = 65.0 + 80.0 * (0.30 - area_ratio) + 30.0 * max(0.0, miss_mean - own_up_mean - 0.20)
            return float(np.clip(raw_wo, 0.0, 100.0))

        asym_miss = max(0.0, miss_frac - 0.22)
        dense_gain = max(0.0, (miss_mean - opp_lo_mean) - 0.20)
        vert_gain = max(0.0, (miss_mean - own_up_mean) - 0.25)
        area_def = max(0.0, 0.72 - area_ratio)
        if miss_mean < 0.62 or dense_gain <= 0.0 or asym_miss <= 0.05 or (mir_lo_mean - opp_lo_mean) < 0.30:
            return 0.0

        score = 85.0 * asym_miss + 90.0 * dense_gain + 35.0 * vert_gain + 45.0 * area_def
        return float(np.clip(score, 0.0, 100.0))

    r_score = _side_effusion(pat_r, pat_l)
    l_score = _side_effusion(pat_l, pat_r)
    best = max(r_score, l_score)
    if best < 5.0:
        return round(best, 1), "None"
    if r_score >= l_score:
        return round(r_score, 1), "Right (Kanan)"
    return round(l_score, 1), "Left (Kiri)"


def _parse_bool_flag(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    return str(raw or "").strip().lower() in {"1", "true", "yes"}


def load_v2_2_calibration_policy(
    artifact_dir: str,
    thresholds_yaml_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Load v2.2 per-class calibration report & locked thresholds YAML to identify valid vs suppressed heads."""
    art_abs = os.path.abspath(str(artifact_dir))
    cal_csv_path = os.path.join(art_abs, "calibration_report_v2.2.csv")
    cal_rows: Dict[str, Dict[str, Any]] = {}
    if os.path.isfile(cal_csv_path):
        import csv

        with open(cal_csv_path, "r", encoding="utf-8", newline="") as cf:
            for row in csv.DictReader(cf):
                cls_name = str(row.get("class") or "").strip()
                if cls_name:
                    cal_rows[cls_name] = dict(row)

    local_yaml = os.path.join(art_abs, "thresholds_v2.2.yaml")
    repo_yaml = os.path.join(_REPO_ROOT, "config", "thresholds_v2.2.yaml")
    resolved_yaml = None
    for cand in (
        thresholds_yaml_path,
        local_yaml,
        repo_yaml if (not os.path.isfile(cal_csv_path) or art_abs == os.path.abspath(DEFAULT_V2_2_ARTIFACT_DIR)) else None,
    ):
        if cand and os.path.isfile(cand):
            resolved_yaml = cand
            break

    th_cfg: Dict[str, Any] = {}
    if resolved_yaml:
        try:
            import yaml  # type: ignore

            with open(resolved_yaml, "r", encoding="utf-8") as yf:
                loaded = yaml.safe_load(yf) or {}
            if isinstance(loaded, dict):
                th_cfg = loaded
        except Exception:
            th_cfg = {}

    yaml_locked = isinstance(th_cfg, dict) and str(th_cfg.get("status") or "").startswith("LOCKED_VALIDATION_V2_")
    yaml_classes = (th_cfg.get("classes") or {}) if yaml_locked else {}

    calibrated_classes: List[str] = []
    suppressed_classes: List[str] = []
    for lbl in PATHOLOGY_LABELS:
        csv_ok = True
        if cal_rows:
            row = cal_rows.get(lbl)
            csv_ok = bool(row is not None and _parse_bool_flag(row.get("meets_ece_lt_0_05")))
        yaml_ok = True
        if yaml_locked:
            c_info = yaml_classes.get(lbl) if isinstance(yaml_classes, dict) else None
            yaml_ok = bool(
                isinstance(c_info, dict)
                and c_info.get("sensitivity") is not None
                and c_info.get("rule") != "default_unannotated"
            )
        if csv_ok and yaml_ok:
            calibrated_classes.append(lbl)
        else:
            suppressed_classes.append(lbl)

    banner_thr = float(BANNER_THRESHOLD_PNEUMO)
    if yaml_locked:
        b_val = (th_cfg.get("safety_banners") or {}).get("banner_threshold_pneumo_pct")
        if b_val is not None:
            banner_thr = float(b_val)

    return {
        "calibrated_classes": calibrated_classes,
        "suppressed_classes": suppressed_classes,
        "cal_rows": cal_rows,
        "thresholds_cfg": th_cfg,
        "banner_threshold_pneumo_pct": banner_thr,
        "cal_csv_path": cal_csv_path if os.path.isfile(cal_csv_path) else None,
        "thresholds_yaml_path": resolved_yaml,
    }


class SpectraV2Engine:
    """Enjin inferens tempatan SPECTRA-LHI v2 / v2.1 berteras TorchScript + Vector Platt Calibration."""

    def __init__(
        self,
        artifact_dir: Optional[str] = None,
        model_version: Optional[str] = None,
    ) -> None:
        requested_version = _normalize_model_version(
            model_version if model_version is not None else os.getenv("SPECTRA_MODEL_VERSION", DEFAULT_MODEL_VERSION)
        )
        explicit_dir = artifact_dir is not None

        if explicit_dir:
            cand_dir = os.path.abspath(str(artifact_dir))
            if os.path.isfile(os.path.join(cand_dir, "spectra_lhi_v2_2.ts")):
                active_version = "v2_2"
            elif os.path.isfile(os.path.join(cand_dir, "spectra_lhi_v2_1.ts")):
                active_version = "v2_1"
            elif os.path.isfile(os.path.join(cand_dir, "spectra_lhi_v2.ts")):
                active_version = "v2"
            else:
                active_version = requested_version
            resolved_dir = cand_dir
        else:
            spec = _VERSION_FILES[requested_version]
            resolved_dir = os.path.abspath(os.getenv(spec["env_dir"]) or spec["default_dir"])
            active_version = requested_version
            req_paths = [os.path.join(resolved_dir, spec[k]) for k in ("ts", "cal", "report")]
            if requested_version == "v2_1" and not all(os.path.isfile(p) for p in req_paths):
                if os.getenv("SPECTRA_DISABLE_V2_FALLBACK", "0") != "1":
                    fb_spec = _VERSION_FILES["v2"]
                    fb_dir = os.path.abspath(os.getenv(fb_spec["env_dir"]) or fb_spec["default_dir"])
                    fb_paths = [os.path.join(fb_dir, fb_spec[k]) for k in ("ts", "cal", "report")]
                    if all(os.path.isfile(p) for p in fb_paths):
                        print(
                            f"[AMARAN] Artifak v2.1 tidak lengkap di {resolved_dir}; "
                            f"sandaran ke v2 di {fb_dir}"
                        )
                        active_version = "v2"
                        resolved_dir = fb_dir

        spec = _VERSION_FILES[active_version]
        self.model_version = active_version
        self.is_v2_2 = bool(active_version == "v2_2")
        self.is_v2_1 = bool(active_version in ("v2_1", "v2_2"))
        self.artifact_dir = resolved_dir
        self.ts_path = os.path.join(self.artifact_dir, spec["ts"])
        self.cal_path = os.path.join(self.artifact_dir, spec["cal"])
        self.report_path = os.path.join(self.artifact_dir, spec["report"])
        if self.is_v2_2 and not os.path.isfile(self.report_path):
            exp_log_fallback = os.path.join(self.artifact_dir, "experiment_log.json")
            if os.path.isfile(exp_log_fallback):
                self.report_path = exp_log_fallback
        self.gate_report_path = (
            os.path.join(self.artifact_dir, spec["gate"]) if spec["gate"] else None
        )

        for req in (self.ts_path, self.cal_path, self.report_path):
            if not os.path.isfile(req):
                raise FileNotFoundError(f"Artifak SPECTRA-LHI {active_version} tidak ditemui: {req}")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = torch.jit.load(self.ts_path, map_location=self.device).eval()
        self._lock = threading.Lock()
        self._mean = IMAGENET_MEAN.to(self.device)
        self._std = IMAGENET_STD.to(self.device)

        with np.load(self.cal_path, allow_pickle=False) as cal:
            self.scales = np.asarray(cal["scales"], dtype=np.float32)
            self.biases = np.asarray(cal["biases"], dtype=np.float32)
            self.cal_methods: List[str] = (
                [str(x) for x in cal["method_per_class"].tolist()]
                if "method_per_class" in cal
                else ["platt"] * len(PATHOLOGY_LABELS)
            )
            self.iso_x: Optional[np.ndarray] = (
                np.asarray(cal["iso_x"], dtype=np.float32) if "iso_x" in cal else None
            )
            self.iso_y: Optional[np.ndarray] = (
                np.asarray(cal["iso_y"], dtype=np.float32) if "iso_y" in cal else None
            )
            self.iso_lengths: Optional[np.ndarray] = (
                np.asarray(cal["iso_lengths"], dtype=np.int32) if "iso_lengths" in cal else None
            )
            if "labels" in cal:
                cal_labels = [str(x) for x in cal["labels"].tolist()]
                if cal_labels != list(PATHOLOGY_LABELS):
                    raise ValueError(
                        f"Calibrator label order mismatch: {cal_labels} != {list(PATHOLOGY_LABELS)}"
                    )
        if self.scales.shape != (len(PATHOLOGY_LABELS),) or self.biases.shape != (len(PATHOLOGY_LABELS),):
            raise ValueError(
                f"Calibrator shape mismatch: scales={self.scales.shape}, biases={self.biases.shape}"
            )

        with open(self.report_path, "r", encoding="utf-8") as f:
            report = json.load(f)

        self.gate_report: Dict[str, Any] = {}
        if self.gate_report_path and os.path.isfile(self.gate_report_path):
            with open(self.gate_report_path, "r", encoding="utf-8") as f:
                self.gate_report = json.load(f)

        hw = report.get("hardware") or report.get("config") or {}
        self.input_size = int(hw.get("image_size", 512 if self.is_v2_1 else 384))
        self.trim_dark_borders = bool(hw.get("trim_dark_borders", False))
        self.backbone_name = str(hw.get("backbone") or hw.get("backbone_name") or "convnext_tiny")
        self.engine_id = "spectra-lhi-v2.2" if self.is_v2_2 else ("spectra-lhi-v2.1.1" if self.is_v2_1 else "spectra-lhi-v2")
        self.schema_version = (
            "spectra-v2.2"
            if self.is_v2_2
            else ("spectra-v2.1.1" if self.is_v2_1 else str(report.get("schema_version") or "spectra-v2.0"))
        )
        backbone_disp = (
            "ConvNeXt-Small"
            if self.backbone_name == "convnext_small"
            else ("ConvNeXt-Tiny" if self.backbone_name == "convnext_tiny" else self.backbone_name)
        )
        if self.is_v2_2:
            self.model_display_name = f"SPECTRA-LHI v2.2 ({backbone_disp} {self.input_size}px)"
        elif self.is_v2_1:
            self.model_display_name = f"SPECTRA-LHI v2.1.1 ({backbone_disp} {self.input_size}px)"
        else:
            self.model_display_name = f"SPECTRA-LHI v2 ({self.backbone_name}-{self.input_size})"

        self.id_val_metrics = report.get("id_val_metrics", {})
        self.local_test_metrics = report.get("local_test_metrics", {})

        per_cls = self.id_val_metrics.get("per_class", {})
        self.n_pos_map: Dict[str, int] = {
            lbl: int(per_cls.get(lbl, {}).get("n_pos", 0)) for lbl in PATHOLOGY_LABELS
        }
        self.calibrated_classes: set[str] = set(PATHOLOGY_LABELS)
        self.suppressed_classes: List[str] = []
        self.v2_2_thresholds: Dict[str, Any] = {}
        self.banner_threshold_pneumo_pct: float = 20.0
        if self.is_v2_2:
            pol = load_v2_2_calibration_policy(self.artifact_dir)
            self.calibrated_classes = set(pol["calibrated_classes"])
            self.suppressed_classes = list(pol["suppressed_classes"])
            self.v2_2_thresholds = dict(pol["thresholds_cfg"])
            self.banner_threshold_pneumo_pct = float(pol["banner_threshold_pneumo_pct"])
            cal_rows = pol.get("cal_rows") or {}
            if not per_cls and cal_rows:
                for lbl in PATHOLOGY_LABELS:
                    try:
                        self.n_pos_map[lbl] = int((cal_rows.get(lbl) or {}).get("n_pos") or 0)
                    except (TypeError, ValueError):
                        self.n_pos_map[lbl] = 0
            for sup_lbl in self.suppressed_classes:
                self.n_pos_map[sup_lbl] = 0
        val_n = int(report.get("dataset_splits", {}).get("val", 2945))
        tb_inf_pos = max(1, self.n_pos_map.get("TB_ACT_INFILTRATE", 1135))
        default_prev = tb_inf_pos / float(max(1, val_n))
        bayes_pi = report.get("bayes_prior_odds_shift_tb", {}).get("pi_val", default_prev)
        self.val_tb_prevalence = float(np.clip(float(bayes_pi), 0.05, 0.90))

        focus_cls = (
            self.gate_report.get("checks", {})
            .get("3_lhi_focus_and_calibration", {})
            .get("focus_classes", {})
        )
        focus_passed = sum(1 for v in focus_cls.values() if isinstance(v, dict) and v.get("passed"))
        cal_cmp = report.get("calibration_comparison_val", {}).get("vector_platt_scaling", {})
        self.benchmark_metrics: Dict[str, Any] = {
            "local_tb_auroc": (
                self.local_test_metrics.get("per_class", {}).get("TB_ACT_INFILTRATE", {}).get("auroc")
                or self.local_test_metrics.get("macro_auroc")
            ),
            "val_macro_auroc": self.id_val_metrics.get("macro_auroc"),
            "seg_mean_dice": self.id_val_metrics.get("seg_mean_dice"),
            "ctr_mae": self.id_val_metrics.get("ctr_mae"),
            "val_ece10": cal_cmp.get("ece10"),
            "lhi_focus_classes_passed": f"{focus_passed}/{len(focus_cls)}" if focus_cls else None,
        }

    def preprocess_rgb(self, rgb_u8: np.ndarray, is_monitor_photo: bool = False) -> Tuple[torch.Tensor, np.ndarray]:
        """Prapemprosesan deterministik sejajar v2/v2.1 validation (letterbox -> 3ch radiol -> ImageNet norm)."""
        if is_monitor_photo:
            gray = (
                cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY) if rgb_u8.ndim == 3 else rgb_u8
            ).astype(np.float32) / 255.0
            ten_3ch = build_3ch_radiological_tensor(
                gray,
                target_size=self.input_size,
                is_monitor_photo=True,
            )
        else:
            # Pariti prapemprosesan latihan/pengesahan: letterbox_1to1 -> build_3ch_radiological_tensor
            gray_u8 = (
                cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
                if rgb_u8.ndim == 3
                else rgb_u8.astype(np.uint8)
            )
            if getattr(self, "trim_dark_borders", False):
                gray_u8 = trim_dark_borders_safe(gray_u8)
            gray_lb = letterbox_1to1(gray_u8, target_size=self.input_size, pad_value=0)
            ten_3ch = build_3ch_radiological_tensor(
                gray_lb.astype(np.float32),
                target_size=self.input_size,
                is_monitor_photo=False,
            )
        x = (torch.from_numpy(ten_3ch).unsqueeze(0).to(self.device) - self._mean) / self._std
        return x, ten_3ch

    def _forward_tensor(
        self,
        x: torch.Tensor,
        gray_lb01: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Jalankan TorchScript forward pada tensor `[1, 3, H, W]` (sokong 4-tuple logits v2.1 & 5-tuple probs v2)."""
        with self._lock, torch.inference_mode():
            raw_out = self.model(x.to(self.device))

        if not isinstance(raw_out, tuple):
            raise ValueError(f"Expected TorchScript tuple output, got {type(raw_out)}")

        output_shapes = [list(t.shape) for t in raw_out]

        if len(raw_out) == 4:
            # SPECTRA-LHI v2.1 FT2 signature: 4-tuple of raw logits (MaskedLogSumExpPool2d baked in)
            path_logits_t, qa_logits_t, seg_logits_t, cam_t = raw_out
            logits = path_logits_t.squeeze(0).detach().cpu().numpy().astype(np.float32)
            p_raw = _sigmoid_np(logits).astype(np.float32)
            qa_probs = _sigmoid_np(qa_logits_t.squeeze(0).detach().cpu().numpy().astype(np.float32)).astype(np.float32)
            seg_probs = _sigmoid_np(seg_logits_t.squeeze(0).detach().cpu().numpy().astype(np.float32)).astype(np.float32)
            cam_maps = cam_t.squeeze(0).detach().cpu().numpy().astype(np.float32)

            r_clean = clean_organ_mask(seg_probs[0], thr=0.50)
            l_clean = clean_organ_mask(seg_probs[1], thr=0.50)
            h_clean = clean_organ_mask(seg_probs[2], thr=0.50)
            ctr_val, ctr_valid, _, _ = compute_validated_ctr(seg_probs, thr=0.50)
            ctr = float(ctr_val) if (ctr_valid and ctr_val is not None) else 0.0

            # Pooling perihilar inklusif untuk CA_MASS supaya ketulan di tepi hilum tidak dipotong oleh topeng jantung
            cam_h, cam_w = cam_maps.shape[1], cam_maps.shape[2]
            thorax_96 = ((seg_probs[0] >= 0.30) | (seg_probs[1] >= 0.30) | (seg_probs[2] >= 0.30)).astype(np.uint8)
            union_thorax = cv2.resize(thorax_96, (cam_w, cam_h), interpolation=cv2.INTER_NEAREST) > 0
            if int(np.sum(union_thorax)) >= 50:
                mass_idx = PATHOLOGY_LABELS.index("CA_MASS")
                m_vals = cam_maps[mass_idx][union_thorax]
                lse_thorax = float((logsumexp(m_vals * 5.0) - np.log(int(np.sum(union_thorax)))) / 5.0)
                if lse_thorax > float(logits[mass_idx]):
                    logits[mass_idx] = lse_thorax
                    p_raw[mass_idx] = float(_sigmoid_np(np.asarray(lse_thorax, dtype=np.float32)))
        elif len(raw_out) == 5:
            # Legacy SPECTRA-LHI v2 signature: 5-tuple of post-sigmoid probabilities
            p_raw_t, qa_t, seg_t, cam_t, ctr_t = raw_out
            p_raw = p_raw_t.squeeze(0).detach().cpu().numpy().astype(np.float32)
            logits = _logit_np(p_raw).astype(np.float32)
            qa_probs = qa_t.squeeze(0).detach().cpu().numpy().astype(np.float32)
            seg_probs = seg_t.squeeze(0).detach().cpu().numpy().astype(np.float32)
            cam_maps = cam_t.squeeze(0).detach().cpu().numpy().astype(np.float32)
            ctr = float(ctr_t.squeeze(0).detach().cpu().item())

            # Pooling LSE bertopeng parenkim (hanya untuk v2 legasi; v2.1 sudah terbina dalam graf TorchScript)
            cam_h, cam_w = cam_maps.shape[1], cam_maps.shape[2]
            r_clean = clean_organ_mask(seg_probs[0], thr=0.50)
            l_clean = clean_organ_mask(seg_probs[1], thr=0.50)
            h_clean = clean_organ_mask(seg_probs[2], thr=0.50)
            r_cam = cv2.resize(r_clean.astype(np.uint8), (cam_w, cam_h), interpolation=cv2.INTER_NEAREST) > 0
            l_cam = cv2.resize(l_clean.astype(np.uint8), (cam_w, cam_h), interpolation=cv2.INTER_NEAREST) > 0
            h_cam = cv2.resize(h_clean.astype(np.uint8), (cam_w, cam_h), interpolation=cv2.INTER_NEAREST) > 0
            h_dil = cv2.dilate(h_cam.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
            pure_lung = (r_cam | l_cam) & (~h_dil)
            if int(np.sum(pure_lung)) < 150:
                pure_lung = r_cam | l_cam

            if int(np.sum(pure_lung)) >= 50:
                log_n = float(np.log(int(np.sum(pure_lung))))
                for idx, lbl in enumerate(PATHOLOGY_LABELS):
                    if lbl in PARENCHYMAL_CLASSES:
                        vals = cam_maps[idx][pure_lung]
                        logits[idx] = float((logsumexp(vals * 5.0) - log_n) / 5.0)
                        p_raw[idx] = float(_sigmoid_np(np.asarray(logits[idx], dtype=np.float32)))
        else:
            raise ValueError(f"Unsupported TorchScript output tuple length: {len(raw_out)}")

        p_cal = _sigmoid_np(logits * self.scales + self.biases).astype(np.float32)
        if self.iso_x is not None and self.iso_y is not None and len(self.cal_methods) == len(PATHOLOGY_LABELS):
            for c_idx, m_name in enumerate(self.cal_methods):
                if m_name == "isotonic":
                    n_pts = int(self.iso_lengths[c_idx]) if self.iso_lengths is not None else self.iso_x.shape[1]
                    if n_pts >= 2:
                        xp = self.iso_x[c_idx, :n_pts]
                        yp = self.iso_y[c_idx, :n_pts]
                        p_cal[c_idx] = float(np.interp(float(p_raw[c_idx]), xp, yp))

        r_cov = float(np.mean(r_clean))
        l_cov = float(np.mean(l_clean))
        h_cov = float(np.mean(h_clean))

        return {
            "p_raw": p_raw,
            "raw_logits": logits,
            "p_cal": p_cal,
            "qa_probs": qa_probs,
            "seg_probs": seg_probs,
            "cam_maps": cam_maps,
            "ctr": ctr,
            "seg_cov": (r_cov, l_cov, h_cov),
            "gray_lb01": gray_lb01 if gray_lb01 is not None else np.zeros((self.input_size, self.input_size), dtype=np.float32),
            "output_shapes": output_shapes,
        }

    def _forward_single(self, rgb_u8: np.ndarray, is_monitor_photo: bool = False) -> Dict[str, Any]:
        x, ten_3ch = self.preprocess_rgb(rgb_u8, is_monitor_photo=is_monitor_photo)
        return self._forward_tensor(x, gray_lb01=ten_3ch[2].astype(np.float32))

    def _guard_calibrated_probs(self, p_raw: np.ndarray, p_cal: np.ndarray) -> Dict[str, float]:
        """Lindungi kelas tidak terkalibrasi / n_pos==0 daripada mengeluarkan skor pseudo atau 0.5."""
        if self.is_v2_2:
            safe_v22: Dict[str, float] = {}
            sup_set = set(self.suppressed_classes)
            for idx, lbl in enumerate(PATHOLOGY_LABELS):
                if lbl in sup_set or lbl not in self.calibrated_classes:
                    safe_v22[lbl] = 0.0
                else:
                    safe_v22[lbl] = round(float(np.clip(p_cal[idx], 0.0, 1.0)), 6)
            return safe_v22

        safe: Dict[str, float] = {}
        inf_idx = PATHOLOGY_LABELS.index("TB_ACT_INFILTRATE")
        p_inf = float(p_cal[inf_idx])

        for idx, lbl in enumerate(PATHOLOGY_LABELS):
            n_pos = self.n_pos_map.get(lbl, 0)
            if n_pos <= 0:
                safe[lbl] = 0.0
            elif n_pos < MIN_CALIBRATED_SUPPORT:
                alpha = n_pos / 30.0
                damped = float(
                    min(float(p_cal[idx]), (1.0 - alpha) * (float(p_raw[idx]) ** 2.2) + alpha * float(p_cal[idx]))
                )
                if lbl == "TB_ACT_CAVITATION" and p_inf < 0.35:
                    damped = min(damped, 0.45 * p_inf)
                safe[lbl] = round(float(np.clip(damped, 0.0, 1.0)), 6)
            else:
                safe[lbl] = round(float(np.clip(p_cal[idx], 0.0, 1.0)), 6)
        return safe

    def compute_bayes_post_test(self, p_cal_tb: float, lhi_setting: str) -> Dict[str, Any]:
        """Penukaran nisbah odds Bayes dari prevalens pengesahan L4 kepada setting LHI KKM."""
        label, pi_deploy, setting_key = _resolve_lhi_profile(lhi_setting)
        p = float(np.clip(p_cal_tb, 1e-5, 1.0 - 1e-5))
        pi_v = self.val_tb_prevalence
        lr = (p / (1.0 - p)) * ((1.0 - pi_v) / pi_v)
        post_odds = lr * (pi_deploy / (1.0 - pi_deploy))
        post_p = post_odds / (1.0 + post_odds)
        return {
            "calibration_method": f"Vector Platt Scaling + Bayes Prior Shift (val_prev={pi_v:.1%})",
            "setting_profile": label,
            "setting_key": setting_key,
            "assumed_prevalence_pct": round(pi_deploy * 100.0, 2),
            "platt_balanced_pct": round(p * 100.0, 1),
            "posterior_ppv_pct": round(post_p * 100.0, 1),
        }

    def infer_probabilities(
        self,
        clean_thorax_rgb: np.ndarray,
        clean_full_rgb: Optional[np.ndarray] = None,
        crop_did: bool = False,
        is_monitor_photo: bool = False,
        basal_eff_pct: float = 0.0,
        patient_age_years: Optional[float] = None,
        has_smoke_or_occ: bool = False,
        has_symptoms: bool = False,
    ) -> Dict[str, Any]:
        """Jalankan inferens lengkap SPECTRA-LHI v2 dan kembalikan skor terkalibrasi + peta seg/CAM."""
        res = self._forward_single(clean_thorax_rgb, is_monitor_photo=False)
        if is_monitor_photo:
            res_mon = self._forward_single(clean_thorax_rgb, is_monitor_photo=True)
            res["p_raw"] = 0.5 * res["p_raw"] + 0.5 * res_mon["p_raw"]
            res["raw_logits"] = 0.5 * res["raw_logits"] + 0.5 * res_mon["raw_logits"]
            res["p_cal"] = 0.5 * res["p_cal"] + 0.5 * res_mon["p_cal"]
            if sum(res_mon["seg_cov"][:2]) > sum(res["seg_cov"][:2]):
                res["seg_probs"] = res_mon["seg_probs"]
                res["cam_maps"] = res_mon["cam_maps"]
                res["ctr"] = res_mon["ctr"]
                res["seg_cov"] = res_mon["seg_cov"]
                res["gray_lb01"] = res_mon["gray_lb01"]

        # Jika pangkas kamera mudah alih menyebabkan kontur paru-paru terpotong (<5% setiap sisi),
        # semak imej penuh yang dibersihkan untuk mengelak ralat tangkapan skrin sempit.
        r_cov, l_cov, _ = res["seg_cov"]
        if crop_did and clean_full_rgb is not None and min(r_cov, l_cov) < 0.05:
            res_full = self._forward_single(clean_full_rgb, is_monitor_photo=is_monitor_photo)
            res["p_raw"] = 0.5 * res["p_raw"] + 0.5 * res_full["p_raw"]
            res["raw_logits"] = 0.5 * res["raw_logits"] + 0.5 * res_full["raw_logits"]
            res["p_cal"] = 0.5 * res["p_cal"] + 0.5 * res_full["p_cal"]
            res["qa_probs"] = np.maximum(res["qa_probs"], res_full["qa_probs"])
            if sum(res_full["seg_cov"][:2]) > sum(res["seg_cov"][:2]):
                res["seg_probs"] = res_full["seg_probs"]
                res["cam_maps"] = res_full["cam_maps"]
                res["ctr"] = res_full["ctr"]
                res["seg_cov"] = res_full["seg_cov"]
                res["gray_lb01"] = res_full["gray_lb01"]

        safe = self._guard_calibrated_probs(res["p_raw"], res["p_cal"])
        p_inf = safe["TB_ACT_INFILTRATE"]
        p_con = safe["TB_ACT_CONSOLIDATION"]
        p_cav = safe["TB_ACT_CAVITATION"]

        # TASK 1 (KL-1): Single Source of Truth — skor Efusi 5-Sign sentiasa max(Right Effusion, Left Effusion).
        # Pengesan asimetri kontur U-Net (detect_pleural_effusion_v2) dipisah secara eksklusif ke telemetri asimetri
        # struktur hemitoraks untuk amaran keselamatan BS-2 / BS-2b (tidak boleh menyuntik skor efusi palsu seperti RM-16).
        asym_pct, asym_side = detect_pleural_effusion_v2(res["gray_lb01"], res["seg_probs"])
        eff_r_pct = round(float(np.clip(safe["PLEURA_EFFUSION_RIGHT"] * 100.0, 0.0, 100.0)), 1)
        eff_l_pct = round(float(np.clip(safe["PLEURA_EFFUSION_LEFT"] * 100.0, 0.0, 100.0)), 1)
        eff_neural_pct = round(max(eff_r_pct, eff_l_pct), 1)
        eff_pct = eff_neural_pct

        ctr_val, ctr_valid, ctr_reason, seg_cov_clean = compute_validated_ctr(res["seg_probs"], thr=0.50)
        r_c = seg_cov_clean["right_lung"]
        l_c = seg_cov_clean["left_lung"]
        sym_ratio_clean = min(r_c, l_c) / float(max(r_c, l_c, 1e-4))
        if eff_pct >= 20.0:
            eff_v2_side = "Right (Kanan)" if eff_r_pct >= eff_l_pct else "Left (Kiri)"
        else:
            eff_v2_side = "None"

        # Fix 4: Guardrail CTR — sekat CTR secara automatik jika efusi pleura >= 50% atau asimetri unilateral ketara
        if (
            max(safe["PLEURA_EFFUSION_RIGHT"], safe["PLEURA_EFFUSION_LEFT"]) >= 0.50
            or sym_ratio_clean < 0.55
            or (eff_pct >= 50.0 and sym_ratio_clean < 0.65)
        ):
            ctr_val = None
            ctr_valid = False
            ctr_reason = "obscured_silhouette"

        # Fix 1: Keutamaan triaj TB vs Efusi Pleura (hanya menggunakan skor efusi terkalibrasi sebenar)
        neural_tb = 1.0 - (1.0 - p_inf) * (1.0 - 0.55 * p_con) * (1.0 - 0.35 * p_cav)
        if neural_tb >= 0.50 or (neural_tb * 100.0) >= eff_pct:
            overall_prob = (
                float(max(neural_tb, eff_pct / 100.0))
                if (neural_tb >= 0.50 and eff_pct >= 45.0)
                else float(neural_tb)
            )
            primary_risk_driver = "tb"
        elif eff_pct >= 35.0 and (eff_pct / 100.0) > neural_tb:
            overall_prob = float(max(neural_tb, eff_pct / 100.0))
            primary_risk_driver = "non_tb_effusion"
        else:
            overall_prob = float(neural_tb)
            primary_risk_driver = "tb"

        fib_pct = round(float(np.clip(safe["TB_INACT_FIBROSIS"] * 100.0, 0.0, 100.0)), 1)
        spn_pct = round(float(np.clip(safe["CA_SPN_NODULE"] * 100.0, 0.0, 100.0)), 1)
        mass_pct = round(float(np.clip(safe["CA_MASS"] * 100.0, 0.0, 100.0)), 1)
        pneumo_pct = round(float(np.clip(safe["CRIT_PNEUMOTHORAX"] * 100.0, 0.0, 100.0)), 1)
        hyper_pct = round(float(np.clip(safe["AIR_HYPERINFLATION"] * 100.0, 0.0, 100.0)), 1)
        cardio_pct = round(float(np.clip(safe["CARDIO_CARDIOMEGALY"] * 100.0, 0.0, 100.0)), 1)
        med_pct = round(float(np.clip(safe["CA_MEDIASTINAL_WIDENING"] * 100.0, 0.0, 100.0)), 1)
        hilar_pct = round(float(np.clip(safe["TB_ACT_HILAR_ADENOPATHY"] * 100.0, 0.0, 100.0)), 1)
        ild_pct = round(float(np.clip(safe["ILD_RETICULAR"] * 100.0, 0.0, 100.0)), 1)
        miliary_pct = round(float(np.clip(safe["TB_ACT_MILIARY"] * 100.0, 0.0, 100.0)), 1)

        # TASK 4 (KL-3): Penentuan kompartmen anatomi CA_MASS (Mediastinum/Hilar vs Parenkim Paru-paru)
        mass_idx = PATHOLOGY_LABELS.index("CA_MASS")
        mass_cam = res["cam_maps"][mass_idx]
        mc_h, mc_w = mass_cam.shape
        thor_cam = cv2.resize(
            ((res["seg_probs"][0] >= 0.30) | (res["seg_probs"][1] >= 0.30) | (res["seg_probs"][2] >= 0.30)).astype(np.uint8),
            (mc_w, mc_h),
            interpolation=cv2.INTER_NEAREST,
        ) > 0
        if np.any(thor_cam):
            masked_mass_cam = np.where(thor_cam, mass_cam, -1e9)
            m_py, m_px = np.unravel_index(int(np.argmax(masked_mass_cam)), mass_cam.shape)
        else:
            m_py, m_px = np.unravel_index(int(np.argmax(mass_cam)), mass_cam.shape)
        heart_cam = cv2.resize(
            (res["seg_probs"][2] >= 0.35).astype(np.uint8),
            (mc_w, mc_h),
            interpolation=cv2.INTER_NEAREST,
        ) > 0
        heart_cam_dil = cv2.dilate(heart_cam.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1) > 0
        in_mediastinal_hilar_zone = (
            (0.28 * mc_w <= m_px <= 0.72 * mc_w and 0.20 * mc_h <= m_py <= 0.72 * mc_h)
            or bool(heart_cam_dil[m_py, m_px])
            or hilar_pct >= 20.0
            or med_pct >= 25.0
        )
        mass_anatomical_compartment = (
            "MEDIASTINAL_HILAR" if (mass_pct >= 10.0 and in_mediastinal_hilar_zone) else "PARENCHYMAL"
        )

        cardiomegaly_flag = bool(
            overall_prob < 0.30
            and ctr_valid
            and ctr_val is not None
            and ctr_val >= 0.55
            and cardio_pct >= 70.0
        )

        pneumo_banner_thr = float(getattr(self, "banner_threshold_pneumo_pct", BANNER_THRESHOLD_PNEUMO))
        hemithorax_asymmetry_detected = bool(
            (asym_pct >= 35.0 or sym_ratio_clean < 0.65)
            and eff_pct < pneumo_banner_thr
            and pneumo_pct < pneumo_banner_thr
        )

        suppressed_set = set(getattr(self, "suppressed_classes", []))
        non_tb_safety_reasons: List[str] = []
        if fib_pct >= 35.0 and "TB_INACT_FIBROSIS" not in suppressed_set:
            non_tb_safety_reasons.append("TB_INACT_FIBROSIS")
        if mass_pct >= 20.0 and "CA_MASS" not in suppressed_set:
            non_tb_safety_reasons.append("CA_MASS")
        if (
            (spn_pct >= 22.0 and (patient_age_years is None or patient_age_years >= 40.0 or has_smoke_or_occ))
            or spn_pct >= 28.0
        ) and "CA_SPN_NODULE" not in suppressed_set:
            non_tb_safety_reasons.append("CA_SPN_NODULE")
        if pneumo_pct >= pneumo_banner_thr and "CRIT_PNEUMOTHORAX" not in suppressed_set:
            non_tb_safety_reasons.append("CRIT_PNEUMOTHORAX")
        if med_pct >= 45.0 and not cardiomegaly_flag and "CA_MEDIASTINAL_WIDENING" not in suppressed_set:
            non_tb_safety_reasons.append("CA_MEDIASTINAL_WIDENING")
        if hilar_pct >= 25.0 and "TB_ACT_HILAR_ADENOPATHY" not in suppressed_set:
            non_tb_safety_reasons.append("TB_ACT_HILAR_ADENOPATHY")
        if (ild_pct >= 30.0 or (ild_pct >= 20.0 and spn_pct >= 15.0)) and "ILD_RETICULAR" not in suppressed_set:
            non_tb_safety_reasons.append("ILD_RETICULAR")
        if hemithorax_asymmetry_detected:
            non_tb_safety_reasons.append("HEMITHORAX_STRUCTURAL_ASYMMETRY")
        non_tb_safety_net = len(non_tb_safety_reasons) > 0
        hyperinflation_flag = bool(
            "AIR_HYPERINFLATION" not in suppressed_set
            and (hyper_pct >= 20.0 or (hyper_pct >= 15.0 and (has_smoke_or_occ or has_symptoms)))
        )

        # Single Source of Truth: 5-Sign Effusion = max(Right Effusion, Left Effusion)
        con_pct = round(float(np.clip(p_con * 100.0, 0.0, 100.0)), 1)
        detail_scores: Dict[str, Optional[float]] = {
            "consolidation": None if (self.is_v2_2 and "TB_ACT_CONSOLIDATION" in suppressed_set) else con_pct,
            "effusion": eff_pct,
            "right_effusion": eff_r_pct,
            "left_effusion": eff_l_pct,
            "cavitation": None if (self.is_v2_2 and "TB_ACT_CAVITATION" in suppressed_set) else round(float(np.clip(p_cav * 100.0, 0.0, 100.0)), 1),
            "fibrosis": None if (self.is_v2_2 and "TB_INACT_FIBROSIS" in suppressed_set) else fib_pct,
            "nodules": None if (self.is_v2_2 and "CA_SPN_NODULE" in suppressed_set) else spn_pct,
            "miliary": None if (self.is_v2_2 and "TB_ACT_MILIARY" in suppressed_set) else miliary_pct,
        }

        qa_dict = {
            lbl: round(float(res["qa_probs"][i]) * 100.0, 1) for i, lbl in enumerate(QA_LABELS)
        }

        raw_pathology_summary = {
            lbl: {
                "raw_logit": round(float(res["raw_logits"][i]), 4),
                "sigmoid": round(float(res["p_raw"][i]), 4),
                "platt_prob": round(float(safe[lbl]), 4),
            }
            for i, lbl in enumerate(PATHOLOGY_LABELS)
            if self.n_pos_map.get(lbl, 0) > 0 and lbl not in suppressed_set
        }

        if self.is_v2_2:
            supported_classes_pct = {
                lbl: round(safe[lbl] * 100.0, 1)
                for lbl in PATHOLOGY_LABELS
                if lbl in self.calibrated_classes and lbl not in suppressed_set
            }
        else:
            supported_classes_pct = {
                lbl: round(safe[lbl] * 100.0, 1)
                for lbl in PATHOLOGY_LABELS
                if self.n_pos_map.get(lbl, 0) >= MIN_CALIBRATED_SUPPORT
            }
            supported_classes_pct["PLEURA_EFFUSION_RIGHT"] = eff_r_pct
            supported_classes_pct["PLEURA_EFFUSION_LEFT"] = eff_l_pct

        untrained_base = {lbl for lbl in PATHOLOGY_LABELS if self.n_pos_map.get(lbl, 0) == 0}

        return {
            "model_version": self.model_version,
            "schema_version": self.schema_version,
            "engine_id": self.engine_id,
            "banner_threshold_pneumo_pct": round(pneumo_banner_thr, 2),
            "calibrated_classes": [lbl for lbl in PATHOLOGY_LABELS if lbl in self.calibrated_classes],
            "suppressed_uncalibrated_classes": list(self.suppressed_classes),
            "overall_prob": float(np.clip(overall_prob, 0.0, 1.0)),
            "neural_tb_prob": float(np.clip(neural_tb, 0.0, 1.0)),
            "primary_risk_driver": primary_risk_driver,
            "non_tb_safety_net": non_tb_safety_net,
            "non_tb_safety_reasons": non_tb_safety_reasons,
            "hyperinflation_flag": hyperinflation_flag,
            "hyperinflation_pct": hyper_pct,
            "cardiomegaly_flag": cardiomegaly_flag,
            "cardiomegaly_pct": cardio_pct,
            "miliary_pct": None if (self.is_v2_2 and "TB_ACT_MILIARY" in suppressed_set) else miliary_pct,
            "right_effusion_pct": eff_r_pct,
            "left_effusion_pct": eff_l_pct,
            "v2_effusion_pct": eff_pct,
            "v2_effusion_side": eff_v2_side,
            "hemithorax_asymmetry_detected": hemithorax_asymmetry_detected,
            "hemithorax_asymmetry_pct": asym_pct,
            "hemithorax_asymmetry_side": asym_side,
            "sym_ratio_clean": round(float(sym_ratio_clean), 3),
            "mass_anatomical_compartment": mass_anatomical_compartment,
            "raw_infiltrate_prob": float(res["p_raw"][PATHOLOGY_LABELS.index("TB_ACT_INFILTRATE")]),
            "safe_probs": safe,
            "raw_pathology_summary": raw_pathology_summary,
            "detail_scores": detail_scores,
            "qa_scores": qa_dict,
            "portable_ap_low_insp_pct": qa_dict.get("QA_PORTABLE_AP_LOW_INSP", 0.0),
            "seg_probs": res["seg_probs"],
            "cam_maps": res["cam_maps"],
            "ctr": ctr_val if ctr_valid else None,
            "ctr_valid": ctr_valid,
            "ctr_reason": ctr_reason,
            "seg_coverage": seg_cov_clean,
            "supported_classes_pct": supported_classes_pct,
            "untrained_classes_excluded": sorted(untrained_base | suppressed_set),
        }

    @staticmethod
    def _upscale_smooth_mask(clean_mask: np.ndarray, cw: int, ch: int) -> np.ndarray:
        """Naik taraf resolusi topeng organ dengan interpolasi kubik & kabur Gaussian supaya kontur licin."""
        if not np.any(clean_mask):
            return np.zeros((ch, cw), dtype=bool)
        up = cv2.resize(clean_mask.astype(np.float32), (cw, ch), interpolation=cv2.INTER_CUBIC)
        k_sm = max(13, int(min(ch, cw) * 0.028) | 1)
        smoothed = cv2.GaussianBlur(up, (k_sm, k_sm), 0)
        return smoothed >= 0.50

    def render_annotated_cxr(
        self,
        base_rgb: np.ndarray,
        v2_res: Dict[str, Any],
        quality_info: Dict[str, Any],
        basal_info: Dict[str, Any],
        fallback_seg_fn: Callable[[np.ndarray], Tuple[Any, ...]],
        draw_brackets_fn: Callable[..., None],
        lang: str = "ms",
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """Menjana visual CAD rasmi SPECTRA-LHI v2 menggunakan 6-mask seg + peta spatial ConvNeXt CAM."""
        ch, cw = base_rgb.shape[:2]
        seg = v2_res["seg_probs"]
        cam = v2_res["cam_maps"]
        safe = v2_res["safe_probs"]
        pct = round(v2_res["overall_prob"] * 100.0, 1)
        safety_net_active = bool(v2_res.get("non_tb_safety_net", False))
        show_cam = (pct > 30.0) or safety_net_active
        eff_cam_pct = max(pct, 42.0) if (safety_net_active and pct <= 30.0) else pct

        # 1) Kontur paru-paru & jantung bersih (LCC + tampal lubang + pelicinan) jika liputan anatomi sah
        r_cov, l_cov = v2_res["seg_coverage"]["right_lung"], v2_res["seg_coverage"]["left_lung"]
        use_v2_seg = (max(r_cov, l_cov) >= 0.05)

        if use_v2_seg:
            m0_s = clean_organ_mask(seg[0], thr=0.45)
            m1_s = clean_organ_mask(seg[1], thr=0.45)
            hm_s = clean_organ_mask(seg[2], thr=0.45)
            pat_r_s, pat_l_s = _split_anatomical_lungs(m0_s, m1_s, seg.shape[2])
            right_lung = self._upscale_smooth_mask(pat_r_s, cw, ch)
            left_lung = self._upscale_smooth_mask(pat_l_s, cw, ch)
            heart_mask = self._upscale_smooth_mask(hm_s, cw, ch)
        else:
            right_lung, left_lung, *_ = fallback_seg_fn(base_rgb)
            heart_mask = np.zeros((ch, cw), dtype=bool)

        k_hdil = max(15, int(min(ch, cw) * 0.045) | 1)
        heart_dil = (
            cv2.dilate(heart_mask.astype(np.uint8), np.ones((k_hdil, k_hdil), np.uint8), iterations=1) > 0
            if np.any(heart_mask)
            else np.zeros((ch, cw), dtype=bool)
        )
        parenchyma = (right_lung | left_lung) & (~heart_dil)
        if int(np.sum(parenchyma)) < max(50, int(ch * cw * 0.04)):
            parenchyma = right_lung | left_lung

        reasons_set = set(v2_res.get("non_tb_safety_reasons", []))
        if safety_net_active and reasons_set.intersection({"CA_MASS", "CA_MEDIASTINAL_WIDENING", "TB_ACT_HILAR_ADENOPATHY"}):
            yy_grid = np.arange(ch)[:, None]
            parenchyma = right_lung | left_lung | (heart_dil & (yy_grid < int(ch * 0.68)))

        lung_u8 = (parenchyma.astype(np.uint8)) * 255
        k_blur = max(13, int(min(ch, cw) * 0.04) | 1)
        lung_soft = cv2.GaussianBlur(lung_u8, (k_blur, k_blur), 0).astype(np.float32) / 255.0

        # 2) Gabung spatial CAM sebenar merentasi kepala patologi sokongan kuat
        tb_prob_pct = round(float(v2_res.get("neural_tb_prob", 0.0)) * 100.0, 1)
        is_low_tb_safety_cam = bool(safety_net_active and tb_prob_pct < 25.0 and v2_res.get("primary_risk_driver") != "non_tb_effusion")
        if is_low_tb_safety_cam:
            weight_map: Dict[str, float] = {}
            for r_lbl in reasons_set:
                if r_lbl in PATHOLOGY_LABELS:
                    weight_map[r_lbl] = max(0.55, float(safe.get(r_lbl, 0.50)))
            if safe.get("PLEURA_EFFUSION_LEFT", 0.0) >= 0.25:
                weight_map["PLEURA_EFFUSION_LEFT"] = max(0.45, float(safe["PLEURA_EFFUSION_LEFT"]))
            if safe.get("PLEURA_EFFUSION_RIGHT", 0.0) >= 0.25:
                weight_map["PLEURA_EFFUSION_RIGHT"] = max(0.45, float(safe["PLEURA_EFFUSION_RIGHT"]))
            if not weight_map:
                weight_map["TB_ACT_INFILTRATE"] = max(0.25, float(safe["TB_ACT_INFILTRATE"]))
        else:
            weight_map = {
                "TB_ACT_INFILTRATE": max(0.35, safe["TB_ACT_INFILTRATE"]),
                "TB_ACT_CONSOLIDATION": max(0.20, safe["TB_ACT_CONSOLIDATION"] * 0.8),
                "CA_SPN_NODULE": max(0.15, safe["CA_SPN_NODULE"] * 0.8),
                "CA_MASS": max(0.10, safe["CA_MASS"] * 0.7),
                "TB_INACT_FIBROSIS": max(0.10, safe["TB_INACT_FIBROSIS"] * 0.6),
                "CRIT_PNEUMOTHORAX": max(0.10, safe["CRIT_PNEUMOTHORAX"] * 0.7),
            }
            if self.n_pos_map.get("TB_ACT_CAVITATION", 0) >= MIN_CALIBRATED_SUPPORT:
                weight_map["TB_ACT_CAVITATION"] = safe["TB_ACT_CAVITATION"] * 0.8
            if safety_net_active and pct <= 30.0:
                if safe["TB_INACT_FIBROSIS"] >= 0.35:
                    weight_map["TB_INACT_FIBROSIS"] = max(0.45, safe["TB_INACT_FIBROSIS"])
                if safe["CA_MASS"] >= 0.20:
                    weight_map["CA_MASS"] = max(0.55, safe["CA_MASS"])
                if safe["CA_SPN_NODULE"] >= 0.22:
                    weight_map["CA_SPN_NODULE"] = max(0.45, safe["CA_SPN_NODULE"])
                if safe["CRIT_PNEUMOTHORAX"] >= 0.35:
                    weight_map["CRIT_PNEUMOTHORAX"] = max(0.55, safe["CRIT_PNEUMOTHORAX"])
                if safe["CA_MEDIASTINAL_WIDENING"] >= 0.45:
                    weight_map["CA_MEDIASTINAL_WIDENING"] = max(0.55, safe["CA_MEDIASTINAL_WIDENING"])
                if safe["TB_ACT_HILAR_ADENOPATHY"] >= 0.25:
                    weight_map["TB_ACT_HILAR_ADENOPATHY"] = max(0.55, safe["TB_ACT_HILAR_ADENOPATHY"])
                if safe["ILD_RETICULAR"] >= 0.20:
                    weight_map["ILD_RETICULAR"] = max(0.50, safe["ILD_RETICULAR"])
        suppressed_cam = set(getattr(self, "suppressed_classes", [])) | set(v2_res.get("suppressed_uncalibrated_classes") or [])
        cam_comb = np.zeros((cam.shape[1], cam.shape[2]), dtype=np.float32)
        for lbl, w in weight_map.items():
            if lbl in suppressed_cam:
                continue
            idx = PATHOLOGY_LABELS.index(lbl)
            m = cam[idx]
            if is_low_tb_safety_cam:
                # Hanya kekalkan pengaktifan logit positif sebenar pada kelas bukan-TB tercetus (elak hingar apeks negatif)
                base_thr = max(0.0, float(np.percentile(m, 65.0)))
                m_pos = np.maximum(0.0, m - base_thr)
                m_peak = float(np.max(m_pos))
                if m_peak > 1e-5:
                    m_pos = m_pos / m_peak
            else:
                # Tolak garis dasar persentil ke-45 supaya tisu normal kekal sejuk pada CAM
                m_pos = np.maximum(0.0, m - float(np.percentile(m, 45.0)))
            cam_comb += float(w) * m_pos

        cam_up = cv2.resize(cam_comb, (cw, ch), interpolation=cv2.INTER_CUBIC)
        cam_up = cv2.GaussianBlur(cam_up, (21, 21), 0) * lung_soft
        c_max = float(np.percentile(cam_up, 99.2)) if np.any(lung_soft > 0.2) else 1.0
        norm_cam = np.clip(cam_up / max(c_max, 1e-5), 0.0, 1.0)

        # Fix 4: Elak limpahan Grad-CAM kontralateral pada efusi pleura ketara / white-out hemitoraks
        eff_r = float(safe.get("PLEURA_EFFUSION_RIGHT", 0.0))
        eff_l = float(safe.get("PLEURA_EFFUSION_LEFT", 0.0))
        v2_eff_side = str(v2_res.get("v2_effusion_side", basal_info.get("side", "None")))
        v2_eff_pct = float(v2_res.get("v2_effusion_pct", 0.0))
        sym_ratio = min(r_cov, l_cov) / float(max(r_cov, l_cov, 1e-4))
        is_effusion_cam_mode = (
            (v2_res.get("primary_risk_driver") == "non_tb_effusion")
            or (max(eff_r, eff_l) >= 0.45)
            or (v2_eff_pct >= 45.0 and sym_ratio < 0.65)
        )
        eff_roi_soft = np.zeros((ch, cw), dtype=np.float32)
        xmid_px = 0.5 * float(cw)
        if is_effusion_cam_mode:
            if sym_ratio < 0.65:
                is_right_eff = bool(r_cov < l_cov)
            elif "Right" in v2_eff_side or "Kanan" in v2_eff_side:
                is_right_eff = True
            elif "Left" in v2_eff_side or "Kiri" in v2_eff_side:
                is_right_eff = False
            else:
                is_right_eff = bool(eff_r >= eff_l)

            opp_lung = left_lung if is_right_eff else right_lung
            own_lung = right_lung if is_right_eff else left_lung
            if np.any(opp_lung):
                ox_coords = np.where(opp_lung)[1]
                oy_coords = np.where(opp_lung)[0]
                if is_right_eff:
                    xmid_px = float(np.clip(np.percentile(ox_coords, 8) - 0.04 * cw, 0.44 * cw, 0.56 * cw))
                else:
                    xmid_px = float(np.clip(np.percentile(ox_coords, 92) + 0.04 * cw, 0.44 * cw, 0.56 * cw))
                mir_lung = np.zeros((ch, cw), dtype=bool)
                mx = np.clip(np.round(2.0 * xmid_px - ox_coords).astype(int), 0, cw - 1)
                mir_lung[oy_coords, mx] = True
                mir_lung = cv2.dilate(mir_lung.astype(np.uint8), np.ones((11, 11), np.uint8), iterations=1) > 0
            else:
                mir_lung = np.zeros((ch, cw), dtype=bool)

            xx_grid = np.arange(cw)[None, :]
            ipsi_half = (xx_grid < (xmid_px - 0.02 * cw)) if is_right_eff else (xx_grid >= (xmid_px + 0.02 * cw))
            ipsi_thorax = (mir_lung | own_lung) & ipsi_half
            if int(np.sum(ipsi_thorax)) < max(50, int(ch * cw * 0.02)):
                yy_g = np.arange(ch)[:, None]
                ipsi_thorax = ipsi_half & (yy_g >= int(ch * 0.14)) & (yy_g <= int(ch * 0.88))
            eff_roi_soft = cv2.GaussianBlur((ipsi_thorax.astype(np.uint8) * 255), (k_blur, k_blur), 0).astype(np.float32) / 255.0
            # Kekalkan sisi kontralateral pada 0 dalam ROI efusi supaya tiada limpahan palsu
            eff_roi_soft *= ipsi_half.astype(np.float32)

            eff_idx_own = PATHOLOGY_LABELS.index("PLEURA_EFFUSION_RIGHT" if is_right_eff else "PLEURA_EFFUSION_LEFT")
            eff_idx_oth = PATHOLOGY_LABELS.index("PLEURA_EFFUSION_LEFT" if is_right_eff else "PLEURA_EFFUSION_RIGHT")
            m_own = np.maximum(0.0, cam[eff_idx_own] - float(np.percentile(cam[eff_idx_own], 35.0)))
            m_oth = np.maximum(0.0, cam[eff_idx_oth] - float(np.percentile(cam[eff_idx_oth], 35.0)))
            tb_inf_idx = PATHOLOGY_LABELS.index("TB_ACT_INFILTRATE")
            m_tb = np.maximum(0.0, cam[tb_inf_idx] - float(np.percentile(cam[tb_inf_idx], 45.0)))
            tb_prob_val = float(v2_res.get("neural_tb_prob", 0.0))
            if tb_prob_val >= 0.50:
                eff_cam_raw = 0.65 * m_own + 0.25 * m_tb + 0.10 * m_oth
            else:
                eff_cam_raw = 0.80 * m_own + 0.20 * m_oth

            eff_cam_up = cv2.GaussianBlur(cv2.resize(eff_cam_raw, (cw, ch), interpolation=cv2.INTER_CUBIC), (21, 21), 0) * eff_roi_soft
            eff_vals = eff_cam_up[eff_roi_soft > 0.20]
            eff_cmax = float(np.percentile(eff_vals, 99.0)) if eff_vals.size > 0 else 1.0
            norm_eff_cam = np.clip(eff_cam_up / max(eff_cmax, 1e-5), 0.0, 1.0) * eff_roi_soft

            # Gabungkan zon kelegapan meniskus radiografik dalam hemitoraks terjejas supaya paras efusi/white-out tepat
            if v2_eff_pct >= 45.0:
                gray_base = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
                if np.any(opp_lung):
                    p10_o, p95_o = np.percentile(gray_base[opp_lung], [10, 95])
                    gn_base = np.clip((gray_base - float(p10_o)) / max(float(p95_o - p10_o), 0.08), 0.0, 1.0)
                else:
                    gn_base = gray_base
                yy_b = np.arange(ch, dtype=np.float32)[:, None]
                vert_w = np.clip((yy_b / float(ch) - 0.28) / 0.40, 0.20, 1.0)
                opacity_map = cv2.GaussianBlur(gn_base * vert_w * eff_roi_soft, (25, 25), 0)
                op_vals = opacity_map[eff_roi_soft > 0.20]
                op_max = float(np.percentile(op_vals, 98.5)) if op_vals.size > 0 else 1.0
                opacity_norm = np.clip(opacity_map / max(op_max, 1e-5), 0.0, 1.0) * eff_roi_soft
                norm_eff_cam = np.maximum(norm_eff_cam, opacity_norm * 0.85)

            if tb_prob_val < 0.50:
                norm_cam = norm_eff_cam
                lung_soft = eff_roi_soft
            elif sym_ratio < 0.65:
                # Kes campuran TB + white-out (cth case28): utamakan hemitoraks white-out tanpa limpahan palsu kontralateral
                norm_cam = np.maximum(norm_eff_cam, norm_cam * np.maximum(eff_roi_soft, lung_soft * 0.40))
                lung_soft = np.maximum(eff_roi_soft, lung_soft * 0.45)

        canvas_bgr = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2BGR)

        # Lukis peta haba JET & kotak ROI apabila risiko > 30.0% ATAU jaring keselamatan bukan-TB aktif
        if show_cam:
            pct_scale = max(0.08, min(1.0, eff_cam_pct / 28.0))
            strength = float(np.clip((0.18 + 0.54 * (eff_cam_pct / 100.0)) * pct_scale, 0.04, 0.72))
            heat_bgr = cv2.applyColorMap((norm_cam * 255.0).astype(np.uint8), cv2.COLORMAP_JET)
            alpha = np.where(norm_cam > 0.28, (norm_cam - 0.28) / 0.72 * strength * lung_soft, 0.0)[..., None]
            canvas_bgr = np.clip(
                canvas_bgr.astype(np.float32) * (1.0 - alpha) + heat_bgr.astype(np.float32) * alpha,
                0,
                255,
            ).astype(np.uint8)

        # Lukis kontur paru-paru bersih & licin (hijau lembut) serta jantung (biru muda)
        for m_bool, col in [(right_lung, (120, 215, 145)), (left_lung, (120, 215, 145)), (heart_mask, (235, 185, 110))]:
            if np.any(m_bool):
                contours, _ = cv2.findContours(m_bool.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                smoothed_cnts = [
                    cv2.approxPolyDP(c, 0.0015 * cv2.arcLength(c, True), True)
                    for c in contours
                    if cv2.contourArea(c) >= 25.0
                ]
                if smoothed_cnts:
                    cv2.drawContours(canvas_bgr, smoothed_cnts, -1, col, 1, cv2.LINE_AA)

        # Ekstrak zon ROI berkeaktifan tinggi (> 30.0% atau jaring keselamatan bukan-TB aktif)
        detected_zones: List[Dict[str, Any]] = []
        if show_cam:
            hot_thr = 0.62 if eff_cam_pct < 45.0 else 0.50
            roi_gate = eff_roi_soft if (is_effusion_cam_mode and v2_res.get("neural_tb_prob", 0.0) < 0.50) else lung_soft
            hot_u8 = ((norm_cam >= hot_thr) & (roi_gate >= 0.35)).astype(np.uint8) * 255
            num_l, _, stats, _ = cv2.connectedComponentsWithStats(hot_u8)
            box_color = (60, 75, 255) if pct >= 55.0 else (0, 215, 255)
            comps = []
            for i in range(1, num_l):
                x, y, w, h, area = [int(stats[i, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT, cv2.CC_STAT_AREA)]
                if area >= max(120, int(ch * cw * 0.002)):
                    cx, cy = x + w // 2, y + h // 2
                    compartment = "PARENCHYMAL"
                    is_central_corridor = (0.30 * cw <= cx <= 0.70 * cw) and (0.20 * ch <= cy <= 0.68 * ch)
                    med_hilar_active = bool(
                        reasons_set.intersection({"CA_MASS", "CA_MEDIASTINAL_WIDENING", "TB_ACT_HILAR_ADENOPATHY"})
                        or v2_res.get("mass_anatomical_compartment") == "MEDIASTINAL_HILAR"
                    )
                    if is_central_corridor and med_hilar_active and not is_effusion_cam_mode:
                        side_tag = "Kanan" if cx < (0.5 * cw) else "Kiri"
                        zname = f"Mediastinum / Hilum {side_tag} (Zon Tengah)"
                        compartment = "MEDIASTINAL_HILAR"
                    else:
                        if right_lung[min(ch - 1, cy), min(cw - 1, cx)] or (is_effusion_cam_mode and eff_roi_soft[min(ch - 1, cy), min(cw - 1, cx)] >= 0.35 and cx < xmid_px):
                            side_txt = "Paru-paru Kanan"
                        elif left_lung[min(ch - 1, cy), min(cw - 1, cx)] or (is_effusion_cam_mode and eff_roi_soft[min(ch - 1, cy), min(cw - 1, cx)] >= 0.35 and cx >= xmid_px):
                            side_txt = "Paru-paru Kiri"
                        else:
                            side_txt = "Medan Paru-paru"
                        vert_txt = "Zon Atas/Apikal" if cy < ch * 0.38 else ("Zon Tengah" if cy < ch * 0.68 else "Zon Bawah/Basal")
                        zname = f"{side_txt} ({vert_txt})"
                        if is_effusion_cam_mode:
                            compartment = "PLEURAL"
                    conf = round(float(np.mean(norm_cam[y : y + h, x : x + w]) * 100.0), 1)
                    comps.append((area, x, y, x + w, y + h, zname, conf, compartment))
            comps.sort(reverse=True)
            for _, x0, y0, x1, y1, zname, conf, compartment in comps[:3]:
                draw_brackets_fn(canvas_bgr, x0, y0, x1, y1, box_color, thickness=2, corner_len=16)
                detected_zones.append({"zone": zname, "confidence": conf, "compartment": compartment})

        # Kotak artifak ECG jika dikesan oleh QA geometri sedia ada
        if quality_info.get("has_artifact"):
            for ax0, ay0, ax1, ay1 in quality_info.get("boxes", [])[:2]:
                cv2.rectangle(canvas_bgr, (ax0, ay0), (ax1, ay1), (0, 165, 255), 1, cv2.LINE_AA)

        # HUD Banner Atas SPECTRA-LHI v2 / v2.1.1 (Dwibahasa BM/EN)
        overlay_top = canvas_bgr[:38, :].copy()
        overlay_top[:] = (22, 34, 52)
        canvas_bgr[:38, :] = cv2.addWeighted(canvas_bgr[:38, :], 0.25, overlay_top, 0.75, 0.0)
        is_en = str(lang or "ms").strip().lower().startswith("en")
        ctr_str = f" | CTR: {v2_res['ctr']:.2f}" if v2_res["ctr"] is not None else ""
        ver_tag = "v2.2" if self.is_v2_2 else ("v2.1.1" if self.is_v2_1 else "v2")
        hud_left = f"SPECTRA-LHI {ver_tag} | CONVNEXT-{self.input_size}{ctr_str}"
        hud_right = f"RISK: {pct:.1f}%" if is_en else f"RISIKO: {pct:.1f}%"
        pill_col = (76, 60, 231) if pct > 70 else ((18, 156, 243) if (pct > 30 or safety_net_active) else (113, 204, 46))
        cv2.putText(canvas_bgr, hud_left, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 244, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas_bgr, hud_right, (max(12, cw - (135 if is_en else 155)), 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, pill_col, 2, cv2.LINE_AA)

        return _bgr_to_png_data_url(canvas_bgr), detected_zones
