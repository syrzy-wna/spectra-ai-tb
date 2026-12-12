"""Validation-only per-head Temperature Scaling vs Platt calibration & threshold locking for SPECTRA-LHI v2.6.

Strictly operates on internal validation outputs (ZERO Tier-1 refitting):
- Fits per-head Temperature Scaling (`p_k = sigmoid(z_k / T_k)`, T_k > 0 via L-BFGS-B on validation NLL)
  vs Platt Scaling (`p_k = sigmoid(a_k * z_k + b_k)`) via 5-fold out-of-fold validation CV.
- Picks the lower-ECE10 parametric calibrator per head, restoring `CRIT_PNEUMOTHORAX` and `CA_SPN_NODULE`
  whenever validation ECE10 < 0.05 (keeping runtime 0.0 suppression only for heads still failing < 0.05).
- Locks `banner_threshold_pneumo` enforcing validation normal-only banner FP <= 0.5% (>= 8% floor).
- Exports `calibrator_v2_6.npz`, `calibration_report_v2.6.csv`, `cross_hospital_tb_diagnostics_v2.6.json`,
  and `config/thresholds_v2.6.yaml`.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
import yaml

V26_DIR = Path(__file__).resolve().parent
REPO_ROOT = V26_DIR.parents[1]
DL_ROOT = REPO_ROOT / "deep-learning"
V2_2_DIR = DL_ROOT / "spectra-lhi-v2_2"
APP_MOVIL_DIR = REPO_ROOT / "app-movil"
BACKEND_CNN_DIR = APP_MOVIL_DIR / "backend-cnn"

for _p in (str(V26_DIR), str(DL_ROOT), str(V2_2_DIR), str(BACKEND_CNN_DIR), str(APP_MOVIL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _bootstrap_v2_6 as _v26_boot  # noqa: F401, E402
if __package__ in (None, ""):
    __package__ = "spectra_lhi_v2_6"
from spectra_lhi_v2.calibrate_bayes import _sigmoid, compute_ece  # noqa: E402
from spectra_lhi_v2.ontology_v2 import LABEL_NEGATIVE, LABEL_POSITIVE, PATHOLOGY_LABELS  # noqa: E402
from spectra_lhi_v2_2.calibrate_and_export_v2_2 import (  # noqa: E402
    _binary_ece10,
    _binary_nll_brier,
    _fit_platt_1d,
    compute_cross_hospital_tb_diagnostics,
    select_locked_thresholds_v2_2,
)


def fit_temperature_1d(
    logits: np.ndarray,
    y: np.ndarray,
    min_temp: float = 1.0,
    max_temp: float = 10.0,
) -> float:
    """Fit scalar temperature `T >= 1.0` minimizing validation NLL (`p = sigmoid(z / T)`)."""
    z = np.asarray(logits, dtype=np.float64)
    yt = np.asarray(y, dtype=np.float64)

    def _obj(log_t: np.ndarray) -> float:
        t = float(np.exp(float(log_t[0])))
        p = np.clip(_sigmoid(z / t), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p)))

    eff_min = max(1.0, float(min_temp))
    eff_max = max(eff_min + 1e-6, float(max_temp))
    lo_l = float(np.log(eff_min))
    hi_l = float(np.log(eff_max))
    res = minimize(_obj, x0=np.array([lo_l]), bounds=[(lo_l, hi_l)], method="L-BFGS-B")
    return max(1.0, float(np.exp(float(res.x[0]))))


def select_tb_triage_threshold_v2_6(
    probs_v: np.ndarray,
    y_v: np.ndarray,
    target_sens_tiers: Tuple[float, ...] = (0.96, 0.95, 0.93),
    min_spec: float = 0.80,
    fallback_sens: float = 0.90,
) -> Dict[str, Any]:
    """Select internal-val TB threshold: highest `th` with `sens >= 0.96` and `spec >= 0.80` (graceful fallback)."""
    probs = np.asarray(probs_v, dtype=np.float64)
    y = (np.asarray(y_v, dtype=np.int64) == 1)
    n_pos = int(np.sum(y))
    n_neg = int(np.sum(~y))
    if n_pos == 0 or n_neg == 0:
        return {
            "threshold": 0.5,
            "threshold_pct": 50.0,
            "sensitivity": None,
            "specificity": None,
            "youden_j": None,
            "rule": "default_unannotated",
        }

    candidates = np.round(np.linspace(0.999, 0.001, 999), 3)
    metrics: List[Tuple[float, float, float]] = []
    for th in candidates:
        pred = probs >= float(th)
        sens = float(np.sum(pred & y)) / float(n_pos)
        spec = float(np.sum((~pred) & (~y))) / float(n_neg)
        metrics.append((float(th), sens, spec))

    chosen: Optional[Tuple[float, float, float, str]] = None
    for s_target in target_sens_tiers:
        for th, sens, spec in metrics:
            if sens >= float(s_target) - 1e-9 and spec >= float(min_spec) - 1e-9:
                chosen = (th, sens, spec, f"sens_ge_{s_target:.2f}")
                break
        if chosen is not None:
            break

    if chosen is None:
        for th, sens, spec in metrics:
            if sens >= float(fallback_sens) - 1e-9:
                chosen = (th, sens, spec, f"sens_ge_{fallback_sens:.2f}_fallback")
                break

    if chosen is None:
        th, sens, spec = metrics[-1]
        chosen = (th, sens, spec, "sens_ge_fallback_min")

    th_f, sens_f, spec_f, rule_str = chosen
    return {
        "threshold": round(float(th_f), 3),
        "threshold_pct": round(float(th_f) * 100.0, 1),
        "sensitivity": round(float(sens_f), 4),
        "specificity": round(float(spec_f), 4),
        "youden_j": round(float(sens_f + spec_f - 1.0), 4),
        "rule": rule_str,
    }


def calibrate_v2_6_validation(
    val_logits: np.ndarray,
    val_targets: np.ndarray,
    output_dir: Optional[Path] = None,
    val_sources: Optional[Sequence[str]] = None,
    val_is_hard_neg: Optional[np.ndarray] = None,
    ece_target: float = 0.05,
    n_cv_folds: int = 5,
    platt_l2_reg: float = 0.02,
    platt_max_slope: float = 2.5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare per-head Temperature Scaling vs Platt via OOF CV and export `calibrator_v2_6.npz`."""
    n_samples, n_classes = val_logits.shape
    if n_classes != len(PATHOLOGY_LABELS):
        raise ValueError(f"Expected {len(PATHOLOGY_LABELS)} pathology classes, got {n_classes}")

    raw_probs_all = _sigmoid(val_logits)
    scales = np.ones(n_classes, dtype=np.float32)
    biases = np.zeros(n_classes, dtype=np.float32)
    temps = np.ones(n_classes, dtype=np.float32)
    chosen_methods: List[str] = []
    suppressed_flags = np.ones(n_classes, dtype=bool)
    cal_probs = np.zeros_like(raw_probs_all, dtype=np.float64)
    rows_csv: List[Dict[str, Any]] = []

    rng = np.random.default_rng(seed)

    for c, lbl in enumerate(PATHOLOGY_LABELS):
        col_y = val_targets[:, c]
        valid_idx = np.where((col_y == LABEL_NEGATIVE) | (col_y == LABEL_POSITIVE))[0]
        if len(valid_idx) < 10 or len(np.unique(col_y[valid_idx])) < 2:
            chosen_methods.append("temperature")
            suppressed_flags[c] = True
            cal_probs[:, c] = raw_probs_all[:, c]
            rows_csv.append(
                {
                    "class": lbl,
                    "n_valid": int(len(valid_idx)),
                    "n_pos": int(np.sum(col_y[valid_idx] == LABEL_POSITIVE)) if len(valid_idx) else 0,
                    "uncal_ece10": None,
                    "temp_ece10": None,
                    "platt_ece10": None,
                    "selected_method": "temperature",
                    "selected_ece10": None,
                    "meets_ece_lt_0_05": False,
                    "suppressed_at_runtime": True,
                    "temperature_T": 1.0,
                    "platt_scale": 1.0,
                    "platt_bias": 0.0,
                }
            )
            continue

        zc = val_logits[valid_idx, c].astype(np.float64)
        pc_raw = raw_probs_all[valid_idx, c].astype(np.float64)
        yc = (col_y[valid_idx] == LABEL_POSITIVE).astype(np.float64)

        perm = rng.permutation(len(valid_idx))
        k_folds = min(n_cv_folds, max(2, int(min(np.sum(yc == 1), np.sum(yc == 0)))))
        oof_temp = np.zeros_like(pc_raw)
        oof_platt = np.zeros_like(pc_raw)

        for fold_idx in np.array_split(perm, k_folds):
            tr_idx = np.setdiff1d(np.arange(len(valid_idx)), fold_idx)
            if len(np.unique(yc[tr_idx])) < 2:
                oof_temp[fold_idx] = pc_raw[fold_idx]
                oof_platt[fold_idx] = pc_raw[fold_idx]
                continue
            t_f = fit_temperature_1d(zc[tr_idx], yc[tr_idx])
            oof_temp[fold_idx] = _sigmoid(zc[fold_idx] / t_f)
            a_f, b_f = _fit_platt_1d(zc[tr_idx], yc[tr_idx], l2_reg=platt_l2_reg, max_slope=platt_max_slope)
            oof_platt[fold_idx] = _sigmoid(a_f * zc[fold_idx] + b_f)

        ece_raw = _binary_ece10(pc_raw, yc)
        ece_temp = _binary_ece10(oof_temp, yc)
        ece_platt = _binary_ece10(oof_platt, yc)

        t_full = fit_temperature_1d(zc, yc)
        a_full, b_full = _fit_platt_1d(zc, yc, l2_reg=platt_l2_reg, max_slope=platt_max_slope)

        if ece_temp <= ece_platt:
            best_method = "temperature"
            best_ece = ece_temp
            scales[c] = float(1.0 / t_full)
            biases[c] = 0.0
        else:
            best_method = "platt"
            best_ece = ece_platt
            scales[c] = float(a_full)
            biases[c] = float(b_full)

        temps[c] = float(t_full)
        chosen_methods.append(best_method)
        meets_ece = bool(best_ece < float(ece_target))
        suppressed_flags[c] = not meets_ece
        cal_probs[:, c] = _sigmoid(scales[c] * val_logits[:, c] + biases[c])

        nll_t, brier_t = _binary_nll_brier(oof_temp, yc)
        nll_p, brier_p = _binary_nll_brier(oof_platt, yc)

        rows_csv.append(
            {
                "class": lbl,
                "n_valid": int(len(valid_idx)),
                "n_pos": int(np.sum(yc == 1.0)),
                "uncal_ece10": round(ece_raw, 5),
                "temp_ece10": round(ece_temp, 5),
                "platt_ece10": round(ece_platt, 5),
                "temp_nll": round(nll_t, 5),
                "platt_nll": round(nll_p, 5),
                "temp_brier": round(brier_t, 5),
                "platt_brier": round(brier_p, 5),
                "selected_method": best_method,
                "selected_ece10": round(best_ece, 5),
                "meets_ece_lt_0_05": meets_ece,
                "suppressed_at_runtime": bool(not meets_ece),
                "temperature_T": round(t_full, 6),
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

    calibrated_classes = [lbl for c, lbl in enumerate(PATHOLOGY_LABELS) if not bool(suppressed_flags[c])]
    suppressed_classes = [lbl for c, lbl in enumerate(PATHOLOGY_LABELS) if bool(suppressed_flags[c])]

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_dir / "calibrator_v2_6.npz",
            scales=scales.astype(np.float32),
            biases=biases.astype(np.float32),
            temperatures=temps.astype(np.float32),
            method_per_class=np.array(chosen_methods),
            suppressed=suppressed_flags.astype(bool),
            calibrated_classes=np.array(calibrated_classes),
            suppressed_classes=np.array(suppressed_classes),
            labels=np.array(PATHOLOGY_LABELS),
        )
        csv_p = output_dir / "calibration_report_v2.6.csv"
        fieldnames = list(rows_csv[0].keys())
        if cross_diag is not None:
            ps = cross_diag.get("per_source") or {}
            tb_row = next((r for r in rows_csv if r["class"] == "TB_ACT_INFILTRATE"), None)
            if tb_row is not None:
                tb_row["val_tb_auroc_overall"] = cross_diag.get("val_tb_auroc_overall")
                tb_row["val_tb_auroc_tbx11k"] = (ps.get("TBX11K") or {}).get("val_tb_auroc")
                tb_row["val_tb_auroc_vindr"] = (ps.get("VinDr_CXR") or {}).get("val_tb_auroc")
                tb_row["val_tb_auroc_india"] = (ps.get("India_NITRD_DADB") or {}).get("val_tb_auroc")
            for extra in ("val_tb_auroc_overall", "val_tb_auroc_tbx11k", "val_tb_auroc_vindr", "val_tb_auroc_india"):
                if extra not in fieldnames:
                    fieldnames.append(extra)
                for r in rows_csv:
                    r.setdefault(extra, "")
        with open(csv_p, "w", newline="", encoding="utf-8") as cf:
            w = csv.DictWriter(cf, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows_csv)
        if cross_diag is not None:
            (output_dir / "cross_hospital_tb_diagnostics_v2.6.json").write_text(
                json.dumps(cross_diag, indent=2),
                encoding="utf-8",
            )

    return {
        "calibrated_probs": cal_probs,
        "scales": scales,
        "biases": biases,
        "temperatures": temps,
        "method_per_class": chosen_methods,
        "suppressed_flags": suppressed_flags,
        "calibrated_classes": calibrated_classes,
        "suppressed_classes": suppressed_classes,
        "report_rows": rows_csv,
        "overall_ece10": round(compute_ece(cal_probs, val_targets), 5),
        "cross_hospital_tb_diagnostics": cross_diag,
    }


def run_calibration_and_lock_v2_6(
    val_outputs_npz: Path,
    artifact_dir: Path,
    thresholds_yaml_path: Path,
    ece_target: float = 0.05,
    max_pneumo_normal_fp: float = 0.005,
    min_pneumo_banner_floor: float = 0.08,
) -> Dict[str, Any]:
    """End-to-end validation calibration & threshold locking for v2.6 (`config/thresholds_v2.6.yaml`)."""
    with np.load(val_outputs_npz, allow_pickle=False) as d:
        logits = np.asarray(d["logits"], dtype=np.float64)
        targets = np.asarray(d["targets"], dtype=np.int64)
        sources = [str(s) for s in d["sources"].tolist()] if "sources" in d.files else None
        is_hn = np.asarray(d["is_hard_neg"], dtype=bool) if "is_hard_neg" in d.files else None

    cal_res = calibrate_v2_6_validation(
        val_logits=logits,
        val_targets=targets,
        output_dir=artifact_dir,
        val_sources=sources,
        val_is_hard_neg=is_hn,
        ece_target=ece_target,
    )

    th_res = select_locked_thresholds_v2_2(
        val_cal_probs=cal_res["calibrated_probs"],
        val_targets=targets,
        output_yaml_path=thresholds_yaml_path,
        version="v2.6",
        status="LOCKED_VALIDATION_V2_6",
        val_logits=logits,
        val_sources=sources,
        val_is_hard_neg=is_hn,
        enforce_pneumo_normal_fp_guard=True,
        max_pneumo_normal_fp=max_pneumo_normal_fp,
        min_pneumo_banner_floor=min_pneumo_banner_floor,
    )

    tb_idx = PATHOLOGY_LABELS.index("TB_ACT_INFILTRATE")
    tb_col = targets[:, tb_idx]
    tb_valid = (tb_col == LABEL_NEGATIVE) | (tb_col == LABEL_POSITIVE)
    if np.any(tb_valid) and len(np.unique(tb_col[tb_valid])) >= 2:
        tb_locked = select_tb_triage_threshold_v2_6(
            cal_res["calibrated_probs"][tb_valid, tb_idx],
            (tb_col[tb_valid] == LABEL_POSITIVE).astype(np.int64),
        )
        yaml_payload = yaml.safe_load(Path(thresholds_yaml_path).read_text(encoding="utf-8")) or {}
        sel_pol = yaml_payload.setdefault("selection_policy", {})
        sel_pol["ptb_and_pneumothorax_clinical"] = (
            "TB internal val sens_ge_0.96 (max spec >= 0.80); PTX internal val sens >= 0.96"
        )
        cls_map = yaml_payload.setdefault("classes", {})
        cls_map["TB_ACT_INFILTRATE"] = tb_locked
        Path(thresholds_yaml_path).write_text(
            yaml.safe_dump(yaml_payload, sort_keys=False),
            encoding="utf-8",
        )
        th_res.setdefault("classes", {})["TB_ACT_INFILTRATE"] = tb_locked

    # Persist copy inside artifact_dir too
    artifact_yaml = Path(artifact_dir) / "thresholds_v2.6.yaml"
    if artifact_yaml.resolve() != Path(thresholds_yaml_path).resolve():
        artifact_yaml.write_text(Path(thresholds_yaml_path).read_text(encoding="utf-8"), encoding="utf-8")

    return {
        "overall_ece10": cal_res["overall_ece10"],
        "calibrated_classes": cal_res["calibrated_classes"],
        "suppressed_classes": cal_res["suppressed_classes"],
        "report_rows": cal_res["report_rows"],
        "thresholds_yaml": str(thresholds_yaml_path),
        "safety_banners": th_res.get("safety_banners"),
        "tb_threshold": (th_res.get("classes") or {}).get("TB_ACT_INFILTRATE"),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Validate-only Temperature/Platt calibration for SPECTRA-LHI v2.6")
    p.add_argument("--val-outputs-npz", type=Path, required=True)
    p.add_argument("--artifact-dir", type=Path, required=True)
    p.add_argument("--thresholds-yaml", type=Path, default=REPO_ROOT / "config" / "thresholds_v2.6.yaml")
    p.add_argument("--ece-target", type=float, default=0.05)
    p.add_argument("--max-pneumo-normal-fp", type=float, default=0.005)
    return p


def _cli() -> None:
    args = build_arg_parser().parse_args()

    out = run_calibration_and_lock_v2_6(
        val_outputs_npz=args.val_outputs_npz,
        artifact_dir=args.artifact_dir,
        thresholds_yaml_path=args.thresholds_yaml,
        ece_target=args.ece_target,
        max_pneumo_normal_fp=args.max_pneumo_normal_fp,
    )
    print(json.dumps({
        "overall_ece10": out["overall_ece10"],
        "calibrated_classes": out["calibrated_classes"],
        "suppressed_classes": out["suppressed_classes"],
        "safety_banners": out["safety_banners"],
        "tb_threshold": out["tb_threshold"],
    }, indent=2))


if __name__ == "__main__":
    _cli()
