"""Offline local blind-audit & Cloud Run Zero-PII site-calibration toolkit for SPECTRA-LHI v2.6.1.

Modes:
1. `--mode blind-audit`:
   Scores a local directory of blind-audit CXRs against ground truth CSV using
   `best_v2_6_merged.pt` + `calibrator_v2_6.npz` + `thresholds_v2.6.yaml` and emits
   a Markdown side-by-side comparison report against `v2.1.1` when `v211_tb_prob` is provided.
2. `--mode site-calibrate`:
   Ingests Zero-PII Cloud Run shadow JSONL logs + Medical Officer ground-truth CSV
   (`>= 100` clinic/portable CXRs recommended), fits scalar `T_local >= 1.0` and bias
   `delta_local` via NLL minimization (without retraining model weights), and verifies
   post-calibration ECE10 alongside Sensitivity (`85%–90%` band) & Specificity.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, roc_auc_score

V26_DIR = Path(__file__).resolve().parent
REPO_ROOT = V26_DIR.parents[1]
DL_ROOT = REPO_ROOT / "deep-learning"
V2_2_DIR = DL_ROOT / "spectra-lhi-v2_2"
APP_MOVIL_DIR = REPO_ROOT / "app-movil"
BACKEND_CNN_DIR = APP_MOVIL_DIR / "backend-cnn"

for _p in (str(V26_DIR), str(DL_ROOT), str(V2_2_DIR), str(APP_MOVIL_DIR), str(BACKEND_CNN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from shadow_v2_6_engine import ShadowV26Engine  # noqa: E402


def _sigmoid(x: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(x, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def _binary_ece10(probs: np.ndarray, y_true: np.ndarray) -> float:
    p = np.asarray(probs, dtype=np.float64)
    y = (np.asarray(y_true, dtype=np.int64) == 1).astype(np.float64)
    if len(p) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for i in range(10):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p <= hi if i == 9 else p < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / float(len(p))) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return float(ece)


def _compute_binary_metrics(probs: np.ndarray, y_true: np.ndarray, threshold: float) -> Dict[str, Any]:
    p = np.asarray(probs, dtype=np.float64)
    y = (np.asarray(y_true, dtype=np.int64) == 1)
    n = int(len(y))
    n_pos = int(np.sum(y))
    n_neg = int(np.sum(~y))
    pred = p >= float(threshold)
    tp = int(np.sum(pred & y))
    fp = int(np.sum(pred & (~y)))
    tn = int(np.sum((~pred) & (~y)))
    fn = int(np.sum((~pred) & y))

    sens = float(tp) / float(n_pos) if n_pos > 0 else None
    spec = float(tn) / float(n_neg) if n_neg > 0 else None
    ppv = float(tp) / float(tp + fp) if (tp + fp) > 0 else None
    npv = float(tn) / float(tn + fn) if (tn + fn) > 0 else None
    auroc = float(roc_auc_score(y.astype(np.int64), p)) if (n_pos > 0 and n_neg > 0) else None
    auprc = float(average_precision_score(y.astype(np.int64), p)) if (n_pos > 0 and n_neg > 0) else None

    return {
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "threshold": round(float(threshold), 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "auroc": round(auroc, 4) if auroc is not None else None,
        "auprc": round(auprc, 4) if auprc is not None else None,
        "sensitivity": round(sens, 4) if sens is not None else None,
        "specificity": round(spec, 4) if spec is not None else None,
        "ppv": round(ppv, 4) if ppv is not None else None,
        "npv": round(npv, 4) if npv is not None else None,
        "ece10": round(_binary_ece10(p, y.astype(np.int64)), 5),
    }


def _parse_binary_label(val: Any) -> int:
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "tb", "tb+", "pos", "positive"):
        return 1
    if s in ("0", "false", "no", "normal", "neg", "negative", "tb-"):
        return 0
    return int(round(float(s)))


def _load_gray_image(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".dcm":
        raw_bytes = path.read_bytes()
        try:
            from dicom_utils import decode_dicom_to_gray_u8

            gray_u8, _ = decode_dicom_to_gray_u8(raw_bytes)
            return gray_u8
        except ImportError:
            import pydicom
            from pydicom.pixel_data_handlers.util import apply_windowing

            ds = pydicom.dcmread(str(path), force=True)
            arr = ds.pixel_array
            if hasattr(ds, "WindowCenter") and hasattr(ds, "WindowWidth"):
                try:
                    arr = apply_windowing(arr, ds)
                except Exception:
                    pass
            arr = arr.astype(np.float32)
            slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
            intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
            if abs(slope - 1.0) > 1e-6 or abs(intercept) > 1e-6:
                arr = arr * slope + intercept
            if str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).upper() == "MONOCHROME1":
                arr = float(np.max(arr)) - arr
            lo, hi = np.percentile(arr, [0.5, 99.5])
            denom = max(float(hi - lo), 1e-6)
            return np.clip((arr - float(lo)) / denom * 255.0, 0, 255).astype(np.uint8)

    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Unable to read CXR image: {path}")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def fit_scalar_site_calibration(
    logits: np.ndarray,
    y_true: np.ndarray,
    min_temp: float = 1.0,
    max_temp: float = 10.0,
) -> Tuple[float, float]:
    """Fit scalar site calibration `p = sigmoid(z / T_local + delta_local)` with `T_local >= 1.0`."""
    z = np.asarray(logits, dtype=np.float64)
    y = (np.asarray(y_true, dtype=np.int64) == 1).astype(np.float64)
    lo_t = float(np.log(max(1.0, float(min_temp))))
    hi_t = float(np.log(max(max(1.0, float(min_temp)) + 1e-5, float(max_temp))))

    def _nll(params: np.ndarray) -> float:
        t = float(np.exp(float(params[0])))
        delta = float(params[1])
        p = np.clip(_sigmoid(z / t + delta), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize(_nll, x0=np.array([lo_t, 0.0]), bounds=[(lo_t, hi_t), (-8.0, 8.0)], method="L-BFGS-B")
    return max(1.0, float(np.exp(float(res.x[0])))), float(res.x[1])


def run_blind_audit(
    image_dir: Path,
    ground_truth_csv: Path,
    bundle_dir: Path,
    output_json: Optional[Path] = None,
    output_md: Optional[Path] = None,
    v211_threshold: float = 0.50,
) -> Dict[str, Any]:
    """Evaluate local blind-audit CXRs using `best_v2_6_merged.pt` and compare vs `v2.1.1` if provided."""
    engine = ShadowV26Engine(local_dir=bundle_dir)
    if not engine.ensure_loaded():
        raise RuntimeError(f"Failed to load SHA256-verified v2.6.1 bundle at {bundle_dir}: {engine.disabled_reason}")

    rows: List[Dict[str, str]] = []
    with open(ground_truth_csv, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(dict(row))
    if not rows:
        raise ValueError(f"No rows found in {ground_truth_csv}")

    y_tb: List[int] = []
    v261_probs: List[float] = []
    v261_ptx_banners: List[bool] = []
    outer12_shares: List[float] = []
    v211_probs: List[float] = []
    v211_ptx_banners: List[bool] = []
    has_v211 = all(("v211_tb_prob" in r and str(r["v211_tb_prob"]).strip() != "") for r in rows)
    has_v211_ptx = all(("v211_ptx_banner" in r and str(r["v211_ptx_banner"]).strip() != "") for r in rows)

    for r in rows:
        rel = (r.get("filename") or r.get("image_path") or "").strip()
        if not rel:
            raise ValueError("Ground-truth CSV must contain 'filename' or 'image_path' column")
        img_p = Path(rel) if Path(rel).is_absolute() else (image_dir / rel)
        gray = _load_gray_image(img_p)
        res = engine.infer_shadow(gray)

        lbl_raw = r.get("label") if "label" in r else r.get("tb_label")
        y_tb.append(_parse_binary_label(lbl_raw))
        v261_probs.append(float(res["v261_tb_prob"]))
        v261_ptx_banners.append(bool(res["v261_ptx_banner"]))
        outer12_shares.append(float(res["v261_outer12_attn_share"]))
        if has_v211:
            v211_probs.append(float(r["v211_tb_prob"]))
        if has_v211_ptx:
            v211_ptx_banners.append(str(r["v211_ptx_banner"]).strip().lower() in ("1", "true", "yes"))

    y_arr = np.asarray(y_tb, dtype=np.int64)
    p261_arr = np.asarray(v261_probs, dtype=np.float64)
    ptx261_arr = np.asarray(v261_ptx_banners, dtype=bool)
    neg_mask = y_arr == 0

    m261 = _compute_binary_metrics(p261_arr, y_arr, threshold=engine._tb_threshold)
    m261["normal_only_ptx_banner_fp_rate"] = (
        round(float(np.mean(ptx261_arr[neg_mask])), 5) if np.any(neg_mask) else None
    )
    m261["mean_outer12_attn_share"] = round(float(np.mean(outer12_shares)), 5)

    m211: Optional[Dict[str, Any]] = None
    if has_v211:
        p211_arr = np.asarray(v211_probs, dtype=np.float64)
        m211 = _compute_binary_metrics(p211_arr, y_arr, threshold=v211_threshold)
        if has_v211_ptx:
            ptx211_arr = np.asarray(v211_ptx_banners, dtype=bool)
            m211["normal_only_ptx_banner_fp_rate"] = (
                round(float(np.mean(ptx211_arr[neg_mask])), 5) if np.any(neg_mask) else None
            )

    summary = {
        "mode": "blind-audit",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "bundle_dir": str(bundle_dir),
        "v2_6_1": m261,
        "v2_1_1": m211,
    }

    md_lines = [
        "# SPECTRA-LHI v2.6.1 Local Blind-Audit Report",
        "",
        f"- **Samples:** `{len(rows)}` (`TB+ = {int(np.sum(y_arr == 1))}`, `TB- = {int(np.sum(y_arr == 0))}`)",
        f"- **v2.6.1 Locked TB Threshold:** `{engine._tb_threshold * 100:.1f}%`",
        f"- **Mean Outer-12% Patch Attention Share:** `{m261['mean_outer12_attn_share']}`",
        "",
        "| Metric | v2.6.1 (RAD-DINO Merged) | v2.1.1 Baseline |",
        "| :--- | :---: | :---: |",
    ]
    for k in ("auroc", "auprc", "sensitivity", "specificity", "ppv", "npv", "ece10", "normal_only_ptx_banner_fp_rate"):
        v_new = m261.get(k)
        v_old = m211.get(k) if m211 is not None else "N/A"
        md_lines.append(f"| `{k}` | `{v_new}` | `{v_old}` |")
    md_text = "\n".join(md_lines) + "\n"

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if output_md is not None:
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text(md_text, encoding="utf-8")
    return summary


def run_site_calibration(
    shadow_jsonl: Path,
    mo_labels_csv: Path,
    output_json: Path,
    output_md: Optional[Path] = None,
    locked_tb_threshold: float = 0.036,
    min_samples: int = 100,
    target_sens_min: float = 0.85,
    target_sens_max: float = 0.90,
) -> Dict[str, Any]:
    """Fit scalar `T_local >= 1.0` & `delta_local` from Zero-PII Cloud Run shadow logs + MO ground truth."""
    labels_by_ref: Dict[str, int] = {}
    with open(mo_labels_csv, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            ref = str(row.get("ref_id") or "").strip()
            if not ref:
                continue
            lbl_raw = row.get("tb_label") if "tb_label" in row else row.get("label")
            labels_by_ref[ref] = _parse_binary_label(lbl_raw)

    logits_list: List[float] = []
    pre_probs: List[float] = []
    y_list: List[int] = []
    matched_refs: List[str] = []

    with open(shadow_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ev = rec.get("event")
            if ev and ev not in ("spectra_v26_shadow_eval", "spectra_v26_eval"):
                continue
            ref = str(rec.get("ref_id") or "").strip()
            if ref not in labels_by_ref:
                continue
            raw_logit = rec.get("v261_tb_logit") if "v261_tb_logit" in rec else rec.get("tb_logit")
            raw_prob = rec.get("v261_tb_prob") if "v261_tb_prob" in rec else rec.get("tb_prob")
            logits_list.append(float(raw_logit))
            pre_probs.append(float(raw_prob))
            y_list.append(labels_by_ref[ref])
            matched_refs.append(ref)

    n_matched = len(matched_refs)
    if n_matched < 10:
        raise ValueError(f"Insufficient matched records ({n_matched}) between {shadow_jsonl} and {mo_labels_csv}")

    warning_msg: Optional[str] = None
    if n_matched < int(min_samples):
        warning_msg = (
            f"WARNING: Matched clinic/portable sample count is {n_matched} (< {min_samples}); "
            "collect >= 100 MO-labeled scans before locking final site calibration."
        )
        print(warning_msg, file=sys.stderr)

    logits_arr = np.asarray(logits_list, dtype=np.float64)
    pre_arr = np.asarray(pre_probs, dtype=np.float64)
    y_arr = np.asarray(y_list, dtype=np.int64)
    if len(np.unique(y_arr)) < 2:
        raise ValueError("Matched MO labels must include both TB-positive and TB-negative cases.")

    t_local, delta_local = fit_scalar_site_calibration(logits_arr, y_arr, min_temp=1.0, max_temp=10.0)
    post_arr = _sigmoid(logits_arr / t_local + delta_local)

    pre_metrics = _compute_binary_metrics(pre_arr, y_arr, threshold=locked_tb_threshold)
    post_at_locked = _compute_binary_metrics(post_arr, y_arr, threshold=locked_tb_threshold)

    # Select threshold hitting target sensitivity band [0.85, 0.90] with highest specificity
    grid = np.round(np.linspace(0.999, 0.001, 999), 3)
    best_band_thr = float(locked_tb_threshold)
    best_band_spec = -1.0
    fallback_thr = float(locked_tb_threshold)
    best_dist = 999.0
    for th in grid:
        m = _compute_binary_metrics(post_arr, y_arr, threshold=float(th))
        s = float(m["sensitivity"] or 0.0)
        sp = float(m["specificity"] or 0.0)
        if target_sens_min <= s <= target_sens_max and sp > best_band_spec:
            best_band_spec = sp
            best_band_thr = float(th)
        dist = abs(s - 0.5 * (target_sens_min + target_sens_max))
        if dist < best_dist:
            best_dist = dist
            fallback_thr = float(th)
    chosen_thr = best_band_thr if best_band_spec >= 0.0 else fallback_thr
    post_band_metrics = _compute_binary_metrics(post_arr, y_arr, threshold=chosen_thr)

    payload: Dict[str, Any] = {
        "mode": "site-calibrate",
        "calibrated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_matched": n_matched,
        "min_samples_recommended": int(min_samples),
        "sample_warning": warning_msg,
        "scalar_adjustment": {
            "T_local": round(float(t_local), 6),
            "delta_local": round(float(delta_local), 6),
        },
        "pre_calibration": pre_metrics,
        "post_calibration_at_locked_threshold": post_at_locked,
        "post_calibration_target_band": {
            "target_sensitivity_band": [target_sens_min, target_sens_max],
            "recommended_local_threshold": round(float(chosen_thr), 4),
            "metrics": post_band_metrics,
        },
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_lines = [
        "# SPECTRA-LHI v2.6.1 Site Calibration Report",
        "",
        f"- **Matched Scans (`ref_id`):** `{n_matched}` (Recommended `>= {min_samples}`)",
        f"- **Scalar Shift (`T_local >= 1.0`, zero weight retraining):** `T_local = {t_local:.4f}`, `delta_local = {delta_local:.4f}`",
    ]
    if warning_msg:
        md_lines.append(f"- **Notice:** {warning_msg}")
    md_lines.extend(
        [
            "",
            "| Stage | Threshold | AUROC | Sens | Spec | ECE10 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
            f"| Pre-Calibration | `{locked_tb_threshold:.3f}` | `{pre_metrics['auroc']}` | `{pre_metrics['sensitivity']}` | `{pre_metrics['specificity']}` | `{pre_metrics['ece10']}` |",
            f"| Post-Calibration (Locked) | `{locked_tb_threshold:.3f}` | `{post_at_locked['auroc']}` | `{post_at_locked['sensitivity']}` | `{post_at_locked['specificity']}` | `{post_at_locked['ece10']}` |",
            f"| Post-Calibration (Site Band `{target_sens_min:.2f}-{target_sens_max:.2f}`) | `{chosen_thr:.3f}` | `{post_band_metrics['auroc']}` | `{post_band_metrics['sensitivity']}` | `{post_band_metrics['specificity']}` | `{post_band_metrics['ece10']}` |",
        ]
    )
    if output_md is not None:
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SPECTRA-LHI v2.6.1 Blind-Audit & Site-Calibration CLI")
    p.add_argument("--mode", choices=("blind-audit", "site-calibrate"), required=True)
    p.add_argument("--image-dir", type=Path)
    p.add_argument("--ground-truth-csv", type=Path)
    p.add_argument("--bundle-dir", type=Path, default=V26_DIR / "local_release_v2_6_1")
    p.add_argument("--shadow-jsonl", type=Path)
    p.add_argument("--mo-labels-csv", type=Path)
    p.add_argument("--min-samples", type=int, default=100)
    p.add_argument("--locked-tb-threshold", type=float, default=0.036)
    p.add_argument("--output-json", type=Path, default=V26_DIR / "local_site_calibration_v2.6.1.json")
    p.add_argument("--output-md", type=Path, default=V26_DIR / "local_site_calibration_v2.6.1.md")
    return p


def _cli() -> None:
    args = build_arg_parser().parse_args()
    if args.mode == "blind-audit":
        if not args.image_dir or not args.ground_truth_csv:
            raise SystemExit("--image-dir and --ground-truth-csv are required for --mode blind-audit")
        out = run_blind_audit(
            image_dir=args.image_dir,
            ground_truth_csv=args.ground_truth_csv,
            bundle_dir=args.bundle_dir,
            output_json=args.output_json,
            output_md=args.output_md,
        )
    else:
        if not args.shadow_jsonl or not args.mo_labels_csv:
            raise SystemExit("--shadow-jsonl and --mo-labels-csv are required for --mode site-calibrate")
        out = run_site_calibration(
            shadow_jsonl=args.shadow_jsonl,
            mo_labels_csv=args.mo_labels_csv,
            output_json=args.output_json,
            output_md=args.output_md,
            locked_tb_threshold=args.locked_tb_threshold,
            min_samples=args.min_samples,
        )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    _cli()
