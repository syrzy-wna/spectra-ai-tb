"""SPECTRA-LHI v2.2 Post-Training Calibration (Platt vs Isotonic), Threshold Locking (YAML) & TorchScript Export.

Strictly operates on VALIDATION outputs ONLY (never Tier-1 Shenzhen/Montgomery, never External Holdouts).
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
import torch
import yaml

if __package__ in (None, ""):
    from pathlib import Path as _P
    import sys as _S
    _S.path.insert(0, str(_P(__file__).resolve().parent))
    import _bootstrap  # noqa: F401
    __package__ = "spectra_lhi_v2_2"

from spectra_lhi_v2.calibrate_bayes import _sigmoid, compute_ece
from spectra_lhi_v2.ontology_v2 import LABEL_NEGATIVE, LABEL_POSITIVE, PATHOLOGY_LABELS
from .model_v2_2 import (
    SpectraLHIV22Net,
    export_v2_2_torchscript,
    verify_v2_2_torchscript_equivalence,
)


def _fit_platt_1d(
    logits: np.ndarray,
    y: np.ndarray,
    l2_reg: float = 1e-3,
    min_slope: float = 0.2,
    max_slope: float = 4.0,
) -> Tuple[float, float]:
    def _loss(ab: np.ndarray) -> float:
        a, b = float(ab[0]), float(ab[1])
        p = np.clip(_sigmoid(a * logits + b), 1e-7, 1.0 - 1e-7)
        nll = -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
        reg = l2_reg * ((a - 1.0) ** 2 + b ** 2)
        return float(nll + reg)

    res = minimize(
        _loss,
        x0=np.array([1.0, 0.0]),
        bounds=[(float(min_slope), float(max_slope)), (-6.0, 6.0)],
        method="L-BFGS-B",
    )
    return float(res.x[0]), float(res.x[1])


def _binary_ece10(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    if len(y) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        in_bin = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(in_bin):
            acc = float(np.mean(y[in_bin]))
            conf = float(np.mean(probs[in_bin]))
            ece += (float(np.sum(in_bin)) / n) * abs(acc - conf)
    return float(ece)


def _binary_nll_brier(probs: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    p = np.clip(probs, 1e-7, 1.0 - 1e-7)
    nll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    brier = float(np.mean((p - y) ** 2))
    return nll, brier


PARAMETRIC_ONLY_TRIAGE_HEADS = frozenset(
    {
        "TB_ACT_INFILTRATE",
        "CRIT_PNEUMOTHORAX",
        "CA_SPN_NODULE",
        "CA_MASS",
        "TB_ACT_CONSOLIDATION",
        "TB_INACT_FIBROSIS",
    }
)


def compute_cross_hospital_tb_diagnostics(
    val_logits: np.ndarray,
    val_targets: np.ndarray,
    val_sources: Sequence[str],
    val_is_hard_neg: Optional[np.ndarray] = None,
    cal_tb_probs: Optional[np.ndarray] = None,
    locked_tb_thr: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute per-hospital TB_ACT_INFILTRATE AUROC, raw logit quantiles, & threshold transfer rates."""
    from sklearn.metrics import roc_auc_score

    tb_idx = PATHOLOGY_LABELS.index("TB_ACT_INFILTRATE")
    z_tb = np.asarray(val_logits[:, tb_idx], dtype=np.float64)
    y_tb = np.asarray(val_targets[:, tb_idx], dtype=np.int64)
    src_arr = np.asarray([str(s) for s in val_sources])
    hn_arr = (
        np.asarray(val_is_hard_neg, dtype=bool)
        if val_is_hard_neg is not None
        else np.zeros(len(z_tb), dtype=bool)
    )
    p_tb = _sigmoid(z_tb) if cal_tb_probs is None else np.asarray(cal_tb_probs, dtype=np.float64)

    valid_all = (y_tb == LABEL_NEGATIVE) | (y_tb == LABEL_POSITIVE)
    overall_auroc: Optional[float] = None
    if int(np.sum(valid_all)) >= 4 and len(np.unique(y_tb[valid_all])) == 2:
        overall_auroc = round(
            float(roc_auc_score((y_tb[valid_all] == LABEL_POSITIVE).astype(np.int64), p_tb[valid_all])),
            5,
        )

    def _quantiles(arr: np.ndarray) -> Optional[Dict[str, float]]:
        if len(arr) == 0:
            return None
        q10, q50, q90 = np.percentile(arr, [10.0, 50.0, 90.0])
        return {"n": int(len(arr)), "p10": round(float(q10), 4), "p50": round(float(q50), 4), "p90": round(float(q90), 4)}

    per_source: Dict[str, Any] = {}
    for src in sorted(set(src_arr.tolist())):
        m_src = src_arr == src
        m_val = m_src & valid_all
        if int(np.sum(m_val)) == 0:
            continue
        ys = (y_tb[m_val] == LABEL_POSITIVE).astype(np.int64)
        auroc_src: Optional[float] = None
        if len(np.unique(ys)) == 2:
            auroc_src = round(float(roc_auc_score(ys, p_tb[m_val])), 5)
        m_pos = m_src & (y_tb == LABEL_POSITIVE)
        m_hn = m_src & (y_tb == LABEL_NEGATIVE) & hn_arr
        m_hlt = m_src & (y_tb == LABEL_NEGATIVE) & (~hn_arr)
        transfer = None
        if locked_tb_thr is not None and len(np.unique(ys)) == 2:
            pred = p_tb[m_val] >= float(locked_tb_thr)
            tp = int(np.sum(pred & (ys == 1)))
            fn = int(np.sum((~pred) & (ys == 1)))
            tn = int(np.sum((~pred) & (ys == 0)))
            fp = int(np.sum(pred & (ys == 0)))
            transfer = {
                "threshold": round(float(locked_tb_thr), 4),
                "sensitivity": round(tp / float(max(1, tp + fn)), 4),
                "specificity": round(tn / float(max(1, tn + fp)), 4),
                "n_pos": int(np.sum(ys == 1)),
                "n_neg": int(np.sum(ys == 0)),
            }
        per_source[src] = {
            "val_tb_auroc": auroc_src,
            "logit_quantiles_tb_pos": _quantiles(z_tb[m_pos]),
            "logit_quantiles_tb_neg_sick_hard": _quantiles(z_tb[m_hn]),
            "logit_quantiles_tb_neg_healthy": _quantiles(z_tb[m_hlt]),
            "threshold_transfer": transfer,
        }

    return {
        "val_tb_auroc_overall": overall_auroc,
        "per_source": per_source,
    }


def fit_per_class_platt_vs_isotonic(
    val_logits: np.ndarray,
    val_targets: np.ndarray,
    output_dir: Optional[Path] = None,
    ece_target: float = 0.05,
    n_cv_folds: int = 5,
    seed: int = 42,
    val_sources: Optional[Sequence[str]] = None,
    val_is_hard_neg: Optional[np.ndarray] = None,
    triage_l2_reg: Optional[float] = None,
    triage_max_slope: Optional[float] = None,
    version: str = "v2.2",
) -> Dict[str, Any]:
    """Compare Platt Scaling vs Isotonic Regression per class using stratified K-fold validation OOF estimates.

    Picks whichever method achieves the lowest validation ECE10 per class, enforces Platt-only on
    `PARAMETRIC_ONLY_TRIAGE_HEADS` (with L2 slope regularization in v2.5 to prevent brittle OOD
    step collapse), and saves `calibration_report_v2.2.csv` + `calibrator_v2_2.npz`.
    """
    is_v25 = str(version).lower().startswith("v2.5")
    eff_triage_reg = float(triage_l2_reg if triage_l2_reg is not None else (0.05 if is_v25 else 1e-3))
    eff_triage_max_slope = float(triage_max_slope if triage_max_slope is not None else (2.0 if is_v25 else 4.0))

    n_samples, n_classes = val_logits.shape
    raw_probs_all = _sigmoid(val_logits)

    scales = np.ones(n_classes, dtype=np.float64)
    biases = np.zeros(n_classes, dtype=np.float64)
    chosen_methods: List[str] = []
    cal_probs = np.zeros_like(raw_probs_all, dtype=np.float64)
    iso_curves_x: List[np.ndarray] = []
    iso_curves_y: List[np.ndarray] = []
    rows_csv: List[Dict[str, Any]] = []

    rng = np.random.default_rng(seed)

    for c, lbl in enumerate(PATHOLOGY_LABELS):
        col_y = val_targets[:, c]
        valid_idx = np.where((col_y == LABEL_NEGATIVE) | (col_y == LABEL_POSITIVE))[0]
        is_triage = lbl in PARAMETRIC_ONLY_TRIAGE_HEADS
        cls_reg = eff_triage_reg if is_triage else 1e-3
        cls_max_slope = eff_triage_max_slope if is_triage else 4.0

        if len(valid_idx) < 10 or len(np.unique(col_y[valid_idx])) < 2:
            chosen_methods.append("platt")
            cal_probs[:, c] = raw_probs_all[:, c]
            iso_curves_x.append(np.array([0.0, 1.0], dtype=np.float32))
            iso_curves_y.append(np.array([0.0, 1.0], dtype=np.float32))
            rows_csv.append(
                {
                    "class": lbl,
                    "n_valid": int(len(valid_idx)),
                    "n_pos": int(np.sum(col_y[valid_idx] == LABEL_POSITIVE)) if len(valid_idx) else 0,
                    "uncal_ece10": None,
                    "platt_ece10": None,
                    "isotonic_ece10": None,
                    "selected_method": "platt",
                    "selected_ece10": None,
                    "meets_ece_lt_0_05": None,
                    "parametric_only_enforced": bool(is_triage),
                    "platt_scale": 1.0,
                    "platt_bias": 0.0,
                }
            )
            continue

        zc = val_logits[valid_idx, c].astype(np.float64)
        pc_raw = raw_probs_all[valid_idx, c].astype(np.float64)
        yc = (col_y[valid_idx] == LABEL_POSITIVE).astype(np.float64)

        # Out-of-fold comparison inside val split so Isotonic does not win via in-sample overfitting
        perm = rng.permutation(len(valid_idx))
        k_folds = min(n_cv_folds, max(2, int(min(np.sum(yc == 1), np.sum(yc == 0)))))
        oof_platt = np.zeros_like(pc_raw)
        oof_iso = np.zeros_like(pc_raw)

        folds = np.array_split(perm, k_folds)
        for fold_idx in folds:
            tr_idx = np.setdiff1d(np.arange(len(valid_idx)), fold_idx)
            if len(np.unique(yc[tr_idx])) < 2:
                oof_platt[fold_idx] = pc_raw[fold_idx]
                oof_iso[fold_idx] = pc_raw[fold_idx]
                continue
            a_f, b_f = _fit_platt_1d(zc[tr_idx], yc[tr_idx], l2_reg=cls_reg, max_slope=cls_max_slope)
            oof_platt[fold_idx] = _sigmoid(a_f * zc[fold_idx] + b_f)

            iso_f = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso_f.fit(pc_raw[tr_idx], yc[tr_idx])
            oof_iso[fold_idx] = iso_f.predict(pc_raw[fold_idx])

        ece_raw = _binary_ece10(pc_raw, yc)
        ece_platt = _binary_ece10(oof_platt, yc)
        ece_iso = _binary_ece10(oof_iso, yc)

        # Fit final full-val calibrators
        a_full, b_full = _fit_platt_1d(zc, yc, l2_reg=cls_reg, max_slope=cls_max_slope)
        scales[c] = a_full
        biases[c] = b_full

        iso_full = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso_full.fit(pc_raw, yc)
        x_knots = np.asarray(iso_full.X_thresholds_, dtype=np.float32)
        y_knots = np.asarray(iso_full.y_thresholds_, dtype=np.float32)
        if len(x_knots) < 2:
            x_knots = np.array([0.0, 1.0], dtype=np.float32)
            y_knots = np.array([float(np.mean(yc)), float(np.mean(yc))], dtype=np.float32)
        iso_curves_x.append(x_knots)
        iso_curves_y.append(y_knots)

        if is_triage:
            # Ban piecewise-constant Isotonic step functions on primary triage & safety heads
            best_method = "platt"
            best_ece = ece_platt
        else:
            best_method = "isotonic" if ece_iso < ece_platt else "platt"
            best_ece = min(ece_iso, ece_platt)
        chosen_methods.append(best_method)
        if best_method == "isotonic":
            cal_probs[:, c] = np.interp(raw_probs_all[:, c], x_knots, y_knots)
        else:
            cal_probs[:, c] = _sigmoid(a_full * val_logits[:, c] + b_full)

        nll_p, brier_p = _binary_nll_brier(oof_platt, yc)
        nll_i, brier_i = _binary_nll_brier(oof_iso, yc)

        rows_csv.append(
            {
                "class": lbl,
                "n_valid": int(len(valid_idx)),
                "n_pos": int(np.sum(yc == 1.0)),
                "uncal_ece10": round(ece_raw, 5),
                "platt_ece10": round(ece_platt, 5),
                "isotonic_ece10": round(ece_iso, 5),
                "platt_brier": round(brier_p, 5),
                "isotonic_brier": round(brier_i, 5),
                "platt_nll": round(nll_p, 5),
                "isotonic_nll": round(nll_i, 5),
                "selected_method": best_method,
                "selected_ece10": round(best_ece, 5),
                "meets_ece_lt_0_05": bool(best_ece < ece_target),
                "parametric_only_enforced": bool(is_triage),
                "platt_scale": round(a_full, 6),
                "platt_bias": round(b_full, 6),
            }
        )

    cross_diag: Optional[Dict[str, Any]] = None
    if val_sources is not None:
        tb_idx = PATHOLOGY_LABELS.index("TB_ACT_INFILTRATE")
        cross_diag = compute_cross_hospital_tb_diagnostics(
            val_logits=val_logits,
            val_targets=val_targets,
            val_sources=val_sources,
            val_is_hard_neg=val_is_hard_neg,
            cal_tb_probs=cal_probs[:, tb_idx],
        )

    max_len = max((len(x) for x in iso_curves_x), default=2)
    iso_x_mat = np.zeros((n_classes, max_len), dtype=np.float32)
    iso_y_mat = np.zeros((n_classes, max_len), dtype=np.float32)
    iso_lengths = np.zeros(n_classes, dtype=np.int32)
    for c in range(n_classes):
        k = len(iso_curves_x[c])
        iso_lengths[c] = k
        iso_x_mat[c, :k] = iso_curves_x[c]
        iso_y_mat[c, :k] = iso_curves_y[c]

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_dir / "calibrator_v2_2.npz",
            scales=scales.astype(np.float32),
            biases=biases.astype(np.float32),
            method_per_class=np.array(chosen_methods),
            iso_x=iso_x_mat,
            iso_y=iso_y_mat,
            iso_lengths=iso_lengths,
            labels=np.array(PATHOLOGY_LABELS),
        )
        all_fieldnames = list(rows_csv[0].keys())
        csv_p = output_dir / "calibration_report_v2.2.csv"
        with open(csv_p, "w", newline="", encoding="utf-8") as cf:
            w = csv.DictWriter(cf, fieldnames=all_fieldnames)
            w.writeheader()
            w.writerows(rows_csv)
        if str(version) != "v2.2":
            rows_ver = [dict(r) for r in rows_csv]
            if cross_diag is not None:
                tb_row = next((r for r in rows_ver if r["class"] == "TB_ACT_INFILTRATE"), None)
                if tb_row is not None:
                    tb_row["val_tb_auroc_overall"] = cross_diag.get("val_tb_auroc_overall")
                    ps = cross_diag.get("per_source") or {}
                    tb_row["val_tb_auroc_tbx11k"] = (ps.get("TBX11K") or {}).get("val_tb_auroc")
                    tb_row["val_tb_auroc_vindr"] = (ps.get("VinDr_CXR") or {}).get("val_tb_auroc")
                    tb_row["val_tb_auroc_india"] = (ps.get("India_NITRD_DADB") or {}).get("val_tb_auroc")
                    for rk in rows_ver:
                        for extra_c in ("val_tb_auroc_overall", "val_tb_auroc_tbx11k", "val_tb_auroc_vindr", "val_tb_auroc_india"):
                            rk.setdefault(extra_c, "")
            ver_csv_p = output_dir / f"calibration_report_{version}.csv"
            with open(ver_csv_p, "w", newline="", encoding="utf-8") as cf_v:
                w_v = csv.DictWriter(cf_v, fieldnames=list(rows_ver[0].keys()))
                w_v.writeheader()
                w_v.writerows(rows_ver)
            if cross_diag is not None:
                (output_dir / f"cross_hospital_tb_diagnostics_{version}.json").write_text(
                    json.dumps(cross_diag, indent=2),
                    encoding="utf-8",
                )

    return {
        "calibrated_probs": cal_probs,
        "scales": scales,
        "biases": biases,
        "method_per_class": chosen_methods,
        "report_rows": rows_csv,
        "overall_ece10": round(compute_ece(cal_probs, val_targets), 5),
        "cross_hospital_tb_diagnostics": cross_diag,
    }


def _select_threshold_for_class(
    probs: np.ndarray,
    y_bin: np.ndarray,
    rule: str,
) -> Dict[str, Any]:
    """Select threshold purely from validation predictions without looking at any holdout data."""
    n_pos = int(np.sum(y_bin == 1))
    n_neg = int(np.sum(y_bin == 0))
    if n_pos < 2 or n_neg < 2:
        return {"threshold": 0.5, "sensitivity": None, "specificity": None, "youden_j": None, "rule": rule}

    grid = np.linspace(0.01, 0.99, 981)
    candidates: List[Tuple[float, float, float, float]] = []
    for thr in grid:
        pred = probs >= thr
        tp = int(np.sum(pred & (y_bin == 1)))
        fn = int(np.sum((~pred) & (y_bin == 1)))
        tn = int(np.sum((~pred) & (y_bin == 0)))
        fp = int(np.sum(pred & (y_bin == 0)))
        sens = tp / float(tp + fn)
        spec = tn / float(tn + fp)
        j = sens + spec - 1.0
        candidates.append((float(thr), float(sens), float(spec), float(j)))

    if rule == "sens_ge_0.90":
        filt = [c for c in candidates if c[1] >= 0.90]
        # Highest specificity (and highest threshold on tie) among thresholds achieving sens >= 0.90
        chosen = max(filt, key=lambda c: (c[2], c[0])) if filt else max(candidates, key=lambda c: (c[1], c[2]))
    elif rule == "sens_ge_0.95":
        filt = [c for c in candidates if c[1] >= 0.95]
        chosen = max(filt, key=lambda c: (c[2], c[0])) if filt else max(candidates, key=lambda c: (c[1], c[2]))
    else:  # "youden_spec_ge_0.80"
        filt = [c for c in candidates if c[2] >= 0.80]
        chosen = max(filt, key=lambda c: (c[3], c[2])) if filt else max(candidates, key=lambda c: c[3])

    return {
        "threshold": round(chosen[0], 4),
        "threshold_pct": round(chosen[0] * 100.0, 2),
        "sensitivity": round(chosen[1], 4),
        "specificity": round(chosen[2], 4),
        "youden_j": round(chosen[3], 4),
        "rule": rule,
    }


def _select_pneumo_banner_with_normal_fp_guard(
    probs_valid: np.ndarray,
    y_valid: np.ndarray,
    probs_normal_only: np.ndarray,
    max_normal_fp: float = 0.005,
    min_floor: float = 0.08,
) -> Dict[str, Any]:
    """Select `banner_threshold_pneumo` enforcing `normal_only_fp <= 0.5%` and `>= 8.0%` floor."""
    n_pos = int(np.sum(y_valid == 1))
    n_neg = int(np.sum(y_valid == 0))
    n_norm = max(1, len(probs_normal_only))
    if n_pos < 2 or n_neg < 2:
        return {
            "threshold": max(0.20, float(min_floor)),
            "threshold_pct": round(max(0.20, float(min_floor)) * 100.0, 2),
            "sensitivity": None,
            "specificity": None,
            "youden_j": None,
            "val_normal_only_fp_rate": 0.0,
            "val_normal_only_n": int(len(probs_normal_only)),
            "normal_fp_guard_enforced": True,
            "rule": "sens_ge_0.95_normal_fp_le_0.005_fallback",
        }

    grid = np.linspace(max(0.01, float(min_floor)), 0.99, 911)
    candidates: List[Tuple[float, float, float, float, float]] = []
    for thr in grid:
        pred = probs_valid >= thr
        tp = int(np.sum(pred & (y_valid == 1)))
        fn = int(np.sum((~pred) & (y_valid == 1)))
        tn = int(np.sum((~pred) & (y_valid == 0)))
        fp = int(np.sum(pred & (y_valid == 0)))
        sens = tp / float(max(1, tp + fn))
        spec = tn / float(max(1, tn + fp))
        j = sens + spec - 1.0
        norm_fp = float(np.sum(probs_normal_only >= thr)) / float(n_norm)
        candidates.append((float(thr), float(sens), float(spec), float(j), float(norm_fp)))

    safe_cands = [c for c in candidates if c[4] <= float(max_normal_fp)]
    if safe_cands:
        sens95 = [c for c in safe_cands if c[1] >= 0.95]
        if sens95:
            # Lowest normal FP (then highest specificity/threshold) meeting sens >= 0.95 and normal FP <= 0.5%
            chosen = min(sens95, key=lambda c: (c[4], -c[2], c[0]))
        else:
            # Maximize sensitivity while strictly holding normal_only_fp <= 0.5%
            chosen = max(safe_cands, key=lambda c: (c[1], -c[4], c[2], c[0]))
    else:
        chosen = min(candidates, key=lambda c: (c[4], -c[1], c[0]))

    return {
        "threshold": round(chosen[0], 4),
        "threshold_pct": round(chosen[0] * 100.0, 2),
        "sensitivity": round(chosen[1], 4),
        "specificity": round(chosen[2], 4),
        "youden_j": round(chosen[3], 4),
        "val_normal_only_fp_rate": round(chosen[4], 5),
        "val_normal_only_n": int(len(probs_normal_only)),
        "normal_fp_guard_enforced": True,
        "rule": "sens_ge_0.95_normal_fp_le_0.005",
    }


def select_locked_thresholds_v2_2(
    val_cal_probs: np.ndarray,
    val_targets: np.ndarray,
    output_yaml_path: Path,
    version: str = "v2.2",
    status: Optional[str] = None,
    val_logits: Optional[np.ndarray] = None,
    val_sources: Optional[Sequence[str]] = None,
    val_is_hard_neg: Optional[np.ndarray] = None,
    enforce_pneumo_normal_fp_guard: Optional[bool] = None,
    max_pneumo_normal_fp: float = 0.005,
    min_pneumo_banner_floor: float = 0.08,
) -> Dict[str, Any]:
    """Lock per-class clinical thresholds & `banner_threshold_pneumo` strictly from validation predictions."""
    class_thresholds: Dict[str, Dict[str, Any]] = {}
    for idx, lbl in enumerate(PATHOLOGY_LABELS):
        col = val_targets[:, idx]
        valid = (col == LABEL_NEGATIVE) | (col == LABEL_POSITIVE)
        if not np.any(valid):
            class_thresholds[lbl] = {"threshold": 0.5, "threshold_pct": 50.0, "rule": "default_unannotated"}
            continue
        probs_v = val_cal_probs[valid, idx]
        y_v = (col[valid] == LABEL_POSITIVE).astype(np.int64)
        rule = "sens_ge_0.90" if lbl in ("TB_ACT_INFILTRATE", "CRIT_PNEUMOTHORAX") else "youden_spec_ge_0.80"
        class_thresholds[lbl] = _select_threshold_for_class(probs_v, y_v, rule=rule)

    # Lock `banner_threshold_pneumo`: v2.5 enforces normal_only_fp <= 0.5% + >= 8% floor
    ptx_idx = PATHOLOGY_LABELS.index("CRIT_PNEUMOTHORAX")
    ptx_col = val_targets[:, ptx_idx]
    ptx_valid = (ptx_col == LABEL_NEGATIVE) | (ptx_col == LABEL_POSITIVE)
    guard_active = (
        bool(str(version).lower().startswith("v2.5"))
        if enforce_pneumo_normal_fp_guard is None
        else bool(enforce_pneumo_normal_fp_guard)
    )
    if np.any(ptx_valid):
        ptx_probs_v = val_cal_probs[ptx_valid, ptx_idx]
        ptx_y_v = (ptx_col[ptx_valid] == LABEL_POSITIVE).astype(np.int64)
        if guard_active:
            no_pos_row = ~np.any(val_targets == LABEL_POSITIVE, axis=1)
            norm_mask = (ptx_col == LABEL_NEGATIVE) & no_pos_row
            if int(np.sum(norm_mask)) < 5:
                norm_mask = ptx_col == LABEL_NEGATIVE
            ptx_banner = _select_pneumo_banner_with_normal_fp_guard(
                probs_valid=ptx_probs_v,
                y_valid=ptx_y_v,
                probs_normal_only=val_cal_probs[norm_mask, ptx_idx],
                max_normal_fp=max_pneumo_normal_fp,
                min_floor=min_pneumo_banner_floor,
            )
        else:
            ptx_banner = _select_threshold_for_class(
                ptx_probs_v,
                ptx_y_v,
                rule="sens_ge_0.95",
            )
    else:
        ptx_banner = {"threshold": 0.20, "threshold_pct": 20.0, "rule": "sens_ge_0.95_fallback"}

    cross_transfer: Optional[Dict[str, Any]] = None
    if val_sources is not None:
        tb_idx = PATHOLOGY_LABELS.index("TB_ACT_INFILTRATE")
        tb_thr = float((class_thresholds.get("TB_ACT_INFILTRATE") or {}).get("threshold") or 0.5)
        diag_logits = val_logits if val_logits is not None else np.log(np.clip(val_cal_probs, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(val_cal_probs, 1e-6, 1.0 - 1e-6)))
        cross_transfer = compute_cross_hospital_tb_diagnostics(
            val_logits=diag_logits,
            val_targets=val_targets,
            val_sources=val_sources,
            val_is_hard_neg=val_is_hard_neg,
            cal_tb_probs=val_cal_probs[:, tb_idx],
            locked_tb_thr=tb_thr,
        )

    resolved_status = status or f"LOCKED_VALIDATION_{str(version).upper().replace('.', '_')}"
    banner_block: Dict[str, Any] = {
        "banner_threshold_pneumo": ptx_banner["threshold"],
        "banner_threshold_pneumo_pct": ptx_banner["threshold_pct"],
        "val_sensitivity": ptx_banner.get("sensitivity"),
        "val_specificity": ptx_banner.get("specificity"),
    }
    if guard_active:
        banner_block["val_normal_only_fp_rate"] = ptx_banner.get("val_normal_only_fp_rate")
        banner_block["val_normal_only_n"] = ptx_banner.get("val_normal_only_n")
        banner_block["normal_fp_guard_enforced"] = True

    payload = {
        "version": str(version),
        "status": resolved_status,
        "locked_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "selection_policy": {
            "ptb_and_pneumothorax_clinical": "validation sensitivity >= 0.90 (max specificity)",
            "banner_threshold_pneumo": (
                f"normal_only_fp <= {max_pneumo_normal_fp:.3f} & thr >= {min_pneumo_banner_floor:.2f} (max sensitivity)"
                if guard_active
                else "validation sensitivity >= 0.95 (replaces v2.1.1 interim 20% constant)"
            ),
            "all_other_classes": "maximize Youden J subject to validation specificity >= 0.80",
        },
        "safety_banners": banner_block,
        "classes": class_thresholds,
    }
    if cross_transfer is not None:
        payload["cross_hospital_tb_transfer"] = cross_transfer["per_source"]
    output_yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_yaml_path, "w", encoding="utf-8") as yf:
        yaml.safe_dump(payload, yf, sort_keys=False, allow_unicode=True)
    return payload


def run_calibration_threshold_and_export(
    ckpt_path: Path,
    val_outputs_npz: Path,
    artifact_dir: Path,
    thresholds_yaml_path: Path,
    backbone_name: str = "convnext_tiny",
    image_size: int = 512,
    use_fpn_multiscale: bool = True,
    version: str = "v2.2",
    status: Optional[str] = None,
) -> Dict[str, Any]:
    """End-to-end Task 3 pipeline: Platt vs Isotonic -> YAML threshold lock -> TorchScript `.ts` export + check."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    with np.load(val_outputs_npz, allow_pickle=False) as z:
        val_logits = np.asarray(z["val_logits"], dtype=np.float64)
        val_targets = np.asarray(z["val_targets"], dtype=np.int64)
        val_sources = [str(s) for s in z["val_sources"].tolist()] if "val_sources" in z else None
        val_is_hard_neg = np.asarray(z["val_is_hard_neg"], dtype=bool) if "val_is_hard_neg" in z else None

    cal_res = fit_per_class_platt_vs_isotonic(
        val_logits,
        val_targets,
        output_dir=artifact_dir,
        val_sources=val_sources,
        val_is_hard_neg=val_is_hard_neg,
        version=version,
    )
    th_cfg = select_locked_thresholds_v2_2(
        cal_res["calibrated_probs"],
        val_targets,
        thresholds_yaml_path,
        version=version,
        status=status,
        val_logits=val_logits,
        val_sources=val_sources,
        val_is_hard_neg=val_is_hard_neg,
    )
    if val_sources is not None and str(version) != "v2.2":
        tb_idx = PATHOLOGY_LABELS.index("TB_ACT_INFILTRATE")
        tb_thr = float((th_cfg.get("classes") or {}).get("TB_ACT_INFILTRATE", {}).get("threshold") or 0.5)
        full_diag = compute_cross_hospital_tb_diagnostics(
            val_logits=val_logits,
            val_targets=val_targets,
            val_sources=val_sources,
            val_is_hard_neg=val_is_hard_neg,
            cal_tb_probs=cal_res["calibrated_probs"][:, tb_idx],
            locked_tb_thr=tb_thr,
        )
        (artifact_dir / f"cross_hospital_tb_diagnostics_{version}.json").write_text(
            json.dumps(full_diag, indent=2),
            encoding="utf-8",
        )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config") or {}
    model = SpectraLHIV22Net(
        backbone_name=str(cfg.get("backbone_name", backbone_name)),
        pretrained=False,
        use_fpn_multiscale=bool(cfg.get("use_fpn_multiscale", use_fpn_multiscale)),
        grad_checkpointing=False,
        dropout=float(cfg.get("dropout", 0.0)),
        num_ms_dropout=int(cfg.get("num_ms_dropout", 1)),
    ).cpu().eval()
    model.load_state_dict(ckpt["model_state_dict"])

    img_sz = int(cfg.get("image_size", image_size))
    ts_path = artifact_dir / "spectra_lhi_v2_2.ts"
    export_v2_2_torchscript(model, image_size=img_sz, output_path=ts_path)
    eq = verify_v2_2_torchscript_equivalence(model, ts_path, torch.randn(2, 3, img_sz, img_sz))
    if not eq.passed:
        raise RuntimeError(f"TorchScript equivalence failed: {eq}")

    ver_csv = artifact_dir / f"calibration_report_{version}.csv"
    return {
        "calibrator_npz": str(artifact_dir / "calibrator_v2_2.npz"),
        "calibration_report_csv": str(ver_csv if (str(version) != "v2.2" and ver_csv.is_file()) else (artifact_dir / "calibration_report_v2.2.csv")),
        "thresholds_yaml": str(thresholds_yaml_path),
        "torchscript_ts": str(ts_path),
        "overall_ece10": cal_res["overall_ece10"],
        "banner_threshold_pneumo_pct": th_cfg["safety_banners"]["banner_threshold_pneumo_pct"],
        "cross_hospital_tb_diagnostics": cal_res.get("cross_hospital_tb_diagnostics"),
        "export_equivalence": {
            "passed": eq.passed,
            "max_abs_logit_diff": eq.max_abs_logit_diff,
            "cam_min_spearman": eq.cam_min_spearman,
            "output_shapes": eq.output_shapes,
        },
    }


def _cli() -> None:
    p = argparse.ArgumentParser(description="Calibrate, lock thresholds, and export SPECTRA-LHI v2.2 TorchScript")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--val-npz", type=Path, required=True)
    p.add_argument("--artifact-dir", type=Path, required=True)
    p.add_argument("--thresholds-yaml", type=Path, default=Path("config/thresholds_v2.2.yaml"))
    args = p.parse_args()
    out = run_calibration_threshold_and_export(
        ckpt_path=args.ckpt,
        val_outputs_npz=args.val_npz,
        artifact_dir=args.artifact_dir,
        thresholds_yaml_path=args.thresholds_yaml,
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    _cli()
