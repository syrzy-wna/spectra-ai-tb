"""SPECTRA-LHI v2 Vector/Platt Calibration, Bayes Prior-Odds Shift, IPW & Subgroup Audits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from .ontology_v2 import LABEL_NEGATIVE, LABEL_POSITIVE, LHI_PREVALENCE_PRESETS


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-zc))


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(p, eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _masked_bce_and_brier(probs: np.ndarray, targets: np.ndarray, eps: float = 1e-7) -> Tuple[float, float]:
    valid = (targets == LABEL_NEGATIVE) | (targets == LABEL_POSITIVE)
    if not np.any(valid):
        return 0.0, 0.0
    p = np.clip(probs[valid], eps, 1.0 - eps)
    y = targets[valid].astype(np.float64)
    logloss = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    brier = float(np.mean((p - y) ** 2))
    return logloss, brier


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    """Compute 10-bin Expected Calibration Error over binary {0, 1} targets."""
    valid = (targets == LABEL_NEGATIVE) | (targets == LABEL_POSITIVE)
    if not np.any(valid):
        return 0.0
    p = np.asarray(probs[valid], dtype=np.float64)
    y = np.asarray(targets[valid], dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(p))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        in_bin = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(in_bin):
            ece += (float(np.sum(in_bin)) / n) * abs(float(np.mean(y[in_bin])) - float(np.mean(p[in_bin])))
    return float(ece)


@dataclass
class VectorPlattCalibrator:
    """2-Parameter per-class Vector/Platt scaler: p_c = sigmoid(a_c * logit_c + b_c)."""

    scales: np.ndarray
    biases: np.ndarray

    def transform_probs(self, logits: np.ndarray) -> np.ndarray:
        z = logits * self.scales[None, :] + self.biases[None, :]
        return _sigmoid(z)


def fit_temperature_scaling(logits: np.ndarray, targets: np.ndarray) -> float:
    """Fit single global Temperature T >= 0.05 minimizing masked NLL."""
    valid = (targets == LABEL_NEGATIVE) | (targets == LABEL_POSITIVE)
    if not np.any(valid):
        return 1.0
    z_v = logits[valid].astype(np.float64)
    y_v = targets[valid].astype(np.float64)

    def _obj(params: np.ndarray) -> float:
        temp = max(0.05, float(params[0]))
        p = np.clip(_sigmoid(z_v / temp), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y_v * np.log(p) + (1.0 - y_v) * np.log(1.0 - p)))

    res = minimize(_obj, x0=np.array([1.0]), bounds=[(0.05, 10.0)], method="L-BFGS-B")
    return float(res.x[0])


def fit_vector_platt_scaling(
    logits: np.ndarray,
    targets: np.ndarray,
    l2_reg: float = 1e-3,
) -> VectorPlattCalibrator:
    """Fit 2-parameter Vector/Platt Scaling `(a_c, b_c)` with L2 prior overcoming Temperature failure."""
    n_classes = logits.shape[1]
    scales = np.ones(n_classes, dtype=np.float64)
    biases = np.zeros(n_classes, dtype=np.float64)

    for c in range(n_classes):
        valid = (targets[:, c] == LABEL_NEGATIVE) | (targets[:, c] == LABEL_POSITIVE)
        if np.sum(valid) < 4 or len(np.unique(targets[valid, c])) < 2:
            continue
        zc = logits[valid, c].astype(np.float64)
        yc = targets[valid, c].astype(np.float64)

        def _loss(ab: np.ndarray, _zc: np.ndarray = zc, _yc: np.ndarray = yc) -> float:
            a, b = float(ab[0]), float(ab[1])
            p = np.clip(_sigmoid(a * _zc + b), 1e-7, 1.0 - 1e-7)
            nll = -np.mean(_yc * np.log(p) + (1.0 - _yc) * np.log(1.0 - p))
            reg = l2_reg * ((a - 1.0) ** 2 + b ** 2)
            return float(nll + reg)

        res = minimize(
            _loss,
            x0=np.array([1.0, 0.0]),
            bounds=[(0.1, 8.0), (-8.0, 8.0)],
            method="L-BFGS-B",
        )
        scales[c] = float(res.x[0])
        biases[c] = float(res.x[1])

    return VectorPlattCalibrator(scales=scales, biases=biases)


def compare_calibration_methods(logits: np.ndarray, targets: np.ndarray) -> Dict[str, object]:
    """Benchmark Uncalibrated vs 1-Param Temp Scaling vs 2-Param Vector/Platt Scaling."""
    raw_probs = _sigmoid(logits)
    temp = fit_temperature_scaling(logits, targets)
    temp_probs = _sigmoid(logits / temp)
    vec_cal = fit_vector_platt_scaling(logits, targets)
    vec_probs = vec_cal.transform_probs(logits)

    raw_nll, raw_brier = _masked_bce_and_brier(raw_probs, targets)
    t_nll, t_brier = _masked_bce_and_brier(temp_probs, targets)
    v_nll, v_brier = _masked_bce_and_brier(vec_probs, targets)

    return {
        "uncalibrated": {"nll": round(raw_nll, 5), "brier": round(raw_brier, 5), "ece10": round(compute_ece(raw_probs, targets), 5)},
        "temperature_scaling": {"T": round(temp, 4), "nll": round(t_nll, 5), "brier": round(t_brier, 5), "ece10": round(compute_ece(temp_probs, targets), 5)},
        "vector_platt_scaling": {"nll": round(v_nll, 5), "brier": round(v_brier, 5), "ece10": round(compute_ece(vec_probs, targets), 5)},
        "calibrator": vec_cal,
    }


def apply_bayes_prior_odds_shift(
    p_calibrated: np.ndarray | float,
    pi_val: float,
    pi_deploy: float,
    clinical_odds_multiplier: float = 1.0,
) -> np.ndarray | float:
    """Shift calibrated likelihood via Bayes Prior-Odds Ratio across LHI deployment settings."""
    if not (0.0 < pi_val < 1.0) or not (0.0 < pi_deploy < 1.0):
        raise ValueError("Prevalences pi_val and pi_deploy must be strictly in (0, 1).")

    is_scalar = np.isscalar(p_calibrated)
    p = np.clip(np.asarray(p_calibrated, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    lr = (p / (1.0 - p)) * ((1.0 - pi_val) / pi_val)
    post_odds = lr * (pi_deploy / (1.0 - pi_deploy)) * max(1e-3, float(clinical_odds_multiplier))
    post_p = post_odds / (1.0 + post_odds)
    return float(post_p) if is_scalar else post_p


def get_lhi_setting_post_test_probs(
    p_calibrated: float,
    pi_val: float = 0.50,
    clinical_odds_multiplier: float = 1.0,
) -> Dict[str, float]:
    """Compute post-test Positive Predictive Probabilities across all 4 KKM LHI tiers."""
    return {
        setting: round(
            float(apply_bayes_prior_odds_shift(p_calibrated, pi_val, pi_dep, clinical_odds_multiplier)),
            4,
        )
        for setting, pi_dep in LHI_PREVALENCE_PRESETS.items()
    }


def estimate_prospective_ipw_metrics(
    ai_scores: np.ndarray,
    verified_mask: np.ndarray,
    confirmed_labels: np.ndarray,
    propensity_scores: np.ndarray,
    decision_threshold: float = 0.35,
) -> Dict[str, float]:
    """Inverse Propensity Weighted (IPW) sensitivity/specificity correcting verification bias.

    Essential for KK prospective validation where mostly screen-positives undergo GeneXpert/CT.
    """
    ver = np.asarray(verified_mask, dtype=bool)
    if not np.any(ver):
        return {"ipw_sensitivity": 0.0, "ipw_specificity": 0.0, "ipw_ppv": 0.0, "effective_n": 0.0}

    ps = np.clip(np.asarray(propensity_scores[ver], dtype=np.float64), 0.02, 1.0)
    w = 1.0 / ps
    y = np.asarray(confirmed_labels[ver], dtype=np.float64)
    yhat = (np.asarray(ai_scores[ver], dtype=np.float64) >= decision_threshold).astype(np.float64)

    tp = float(np.sum(w * yhat * y))
    fn = float(np.sum(w * (1.0 - yhat) * y))
    tn = float(np.sum(w * (1.0 - yhat) * (1.0 - y)))
    fp = float(np.sum(w * yhat * (1.0 - y)))

    return {
        "ipw_sensitivity": round(tp / max(tp + fn, 1e-9), 4),
        "ipw_specificity": round(tn / max(tn + fp, 1e-9), 4),
        "ipw_ppv": round(tp / max(tp + fp, 1e-9), 4),
        "effective_n": round(float(np.sum(w)), 2),
    }


def audit_subgroup_fairness(
    probs: np.ndarray,
    targets: np.ndarray,
    subgroup_labels: Sequence[str],
    threshold: float = 0.35,
) -> Dict[str, object]:
    """Stratify Sensitivity, Specificity, PPV & ECE-10 across demographic/scanner subgroups."""
    p_arr = np.asarray(probs, dtype=np.float64)
    y_arr = np.asarray(targets, dtype=np.int64)
    g_arr = np.asarray([str(s) for s in subgroup_labels])

    table: Dict[str, Dict[str, float]] = {}
    sens_vals: List[float] = []
    spec_vals: List[float] = []

    for grp in sorted(set(g_arr.tolist())):
        idx = g_arr == grp
        valid = idx & ((y_arr == LABEL_NEGATIVE) | (y_arr == LABEL_POSITIVE))
        if not np.any(valid):
            continue
        p_g = p_arr[valid]
        y_g = y_arr[valid].astype(np.float64)
        pred = (p_g >= threshold).astype(np.float64)

        tp = float(np.sum(pred * y_g))
        fn = float(np.sum((1.0 - pred) * y_g))
        tn = float(np.sum((1.0 - pred) * (1.0 - y_g)))
        fp = float(np.sum(pred * (1.0 - y_g)))

        sens = tp / max(tp + fn, 1e-9)
        spec = tn / max(tn + fp, 1e-9)
        ppv = tp / max(tp + fp, 1e-9)
        ece = compute_ece(p_g, y_g.astype(np.int64))

        if (tp + fn) > 0:
            sens_vals.append(sens)
        if (tn + fp) > 0:
            spec_vals.append(spec)

        table[grp] = {
            "n": int(np.sum(valid)),
            "sensitivity": round(sens, 4),
            "specificity": round(spec, 4),
            "ppv": round(ppv, 4),
            "ece10": round(ece, 4),
        }

    return {
        "subgroups": table,
        "max_sensitivity_gap": round(max(sens_vals) - min(sens_vals), 4) if len(sens_vals) >= 2 else 0.0,
        "max_specificity_gap": round(max(spec_vals) - min(spec_vals), 4) if len(spec_vals) >= 2 else 0.0,
    }

