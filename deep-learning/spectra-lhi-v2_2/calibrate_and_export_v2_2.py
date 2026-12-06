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


def _fit_platt_1d(logits: np.ndarray, y: np.ndarray, l2_reg: float = 1e-3) -> Tuple[float, float]:
    def _loss(ab: np.ndarray) -> float:
        a, b = float(ab[0]), float(ab[1])
        p = np.clip(_sigmoid(a * logits + b), 1e-7, 1.0 - 1e-7)
        nll = -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
        reg = l2_reg * ((a - 1.0) ** 2 + b ** 2)
        return float(nll + reg)

    res = minimize(_loss, x0=np.array([1.0, 0.0]), bounds=[(0.2, 4.0), (-6.0, 6.0)], method="L-BFGS-B")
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


def fit_per_class_platt_vs_isotonic(
    val_logits: np.ndarray,
    val_targets: np.ndarray,
    output_dir: Optional[Path] = None,
    ece_target: float = 0.05,
    n_cv_folds: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare Platt Scaling vs Isotonic Regression per class using stratified K-fold validation OOF estimates.

    Picks whichever method achieves the lowest validation ECE10 per class, targets ECE < 0.05,
    and saves `calibration_report_v2.2.csv` + `calibrator_v2_2.npz`.
    """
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
                    "parametric_only_enforced": bool(lbl in PARAMETRIC_ONLY_TRIAGE_HEADS),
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
            a_f, b_f = _fit_platt_1d(zc[tr_idx], yc[tr_idx])
            oof_platt[fold_idx] = _sigmoid(a_f * zc[fold_idx] + b_f)

            iso_f = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso_f.fit(pc_raw[tr_idx], yc[tr_idx])
            oof_iso[fold_idx] = iso_f.predict(pc_raw[fold_idx])

        ece_raw = _binary_ece10(pc_raw, yc)
        ece_platt = _binary_ece10(oof_platt, yc)
        ece_iso = _binary_ece10(oof_iso, yc)

        # Fit final full-val calibrators
        a_full, b_full = _fit_platt_1d(zc, yc)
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

        if lbl in PARAMETRIC_ONLY_TRIAGE_HEADS:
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
                "parametric_only_enforced": bool(lbl in PARAMETRIC_ONLY_TRIAGE_HEADS),
                "platt_scale": round(a_full, 6),
                "platt_bias": round(b_full, 6),
            }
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
        csv_p = output_dir / "calibration_report_v2.2.csv"
        fieldnames = list(rows_csv[0].keys())
        with open(csv_p, "w", newline="", encoding="utf-8") as cf:
            w = csv.DictWriter(cf, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows_csv)

    return {
        "calibrated_probs": cal_probs,
        "scales": scales,
        "biases": biases,
        "method_per_class": chosen_methods,
        "report_rows": rows_csv,
        "overall_ece10": round(compute_ece(cal_probs, val_targets), 5),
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


def select_locked_thresholds_v2_2(
    val_cal_probs: np.ndarray,
    val_targets: np.ndarray,
    output_yaml_path: Path,
    version: str = "v2.2",
    status: Optional[str] = None,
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

    # Lock `banner_threshold_pneumo` at validation sensitivity >= 0.95
    ptx_idx = PATHOLOGY_LABELS.index("CRIT_PNEUMOTHORAX")
    ptx_col = val_targets[:, ptx_idx]
    ptx_valid = (ptx_col == LABEL_NEGATIVE) | (ptx_col == LABEL_POSITIVE)
    if np.any(ptx_valid):
        ptx_banner = _select_threshold_for_class(
            val_cal_probs[ptx_valid, ptx_idx],
            (ptx_col[ptx_valid] == LABEL_POSITIVE).astype(np.int64),
            rule="sens_ge_0.95",
        )
    else:
        ptx_banner = {"threshold": 0.20, "threshold_pct": 20.0, "rule": "sens_ge_0.95_fallback"}

    resolved_status = status or f"LOCKED_VALIDATION_{str(version).upper().replace('.', '_')}"
    payload = {
        "version": str(version),
        "status": resolved_status,
        "locked_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "selection_policy": {
            "ptb_and_pneumothorax_clinical": "validation sensitivity >= 0.90 (max specificity)",
            "banner_threshold_pneumo": "validation sensitivity >= 0.95 (replaces v2.1.1 interim 20% constant)",
            "all_other_classes": "maximize Youden J subject to validation specificity >= 0.80",
        },
        "safety_banners": {
            "banner_threshold_pneumo": ptx_banner["threshold"],
            "banner_threshold_pneumo_pct": ptx_banner["threshold_pct"],
            "val_sensitivity": ptx_banner.get("sensitivity"),
            "val_specificity": ptx_banner.get("specificity"),
        },
        "classes": class_thresholds,
    }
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
    with np.load(val_outputs_npz) as z:
        val_logits = np.asarray(z["val_logits"], dtype=np.float64)
        val_targets = np.asarray(z["val_targets"], dtype=np.int64)

    cal_res = fit_per_class_platt_vs_isotonic(val_logits, val_targets, output_dir=artifact_dir)
    th_cfg = select_locked_thresholds_v2_2(
        cal_res["calibrated_probs"],
        val_targets,
        thresholds_yaml_path,
        version=version,
        status=status,
    )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config") or {}
    model = SpectraLHIV22Net(
        backbone_name=str(cfg.get("backbone_name", backbone_name)),
        pretrained=False,
        use_fpn_multiscale=bool(cfg.get("use_fpn_multiscale", use_fpn_multiscale)),
        grad_checkpointing=False,
        dropout=float(cfg.get("dropout", 0.0)),
    ).cpu().eval()
    model.load_state_dict(ckpt["model_state_dict"])

    img_sz = int(cfg.get("image_size", image_size))
    ts_path = artifact_dir / "spectra_lhi_v2_2.ts"
    export_v2_2_torchscript(model, image_size=img_sz, output_path=ts_path)
    eq = verify_v2_2_torchscript_equivalence(model, ts_path, torch.randn(2, 3, img_sz, img_sz))
    if not eq.passed:
        raise RuntimeError(f"TorchScript equivalence failed: {eq}")

    return {
        "calibrator_npz": str(artifact_dir / "calibrator_v2_2.npz"),
        "calibration_report_csv": str(artifact_dir / "calibration_report_v2.2.csv"),
        "thresholds_yaml": str(thresholds_yaml_path),
        "torchscript_ts": str(ts_path),
        "overall_ece10": cal_res["overall_ece10"],
        "banner_threshold_pneumo_pct": th_cfg["safety_banners"]["banner_threshold_pneumo_pct"],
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
