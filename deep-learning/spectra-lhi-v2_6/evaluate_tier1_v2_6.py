"""Locked Zero-Refit Tier-1 External Validation (Montgomery 138 + Shenzhen 662) for SPECTRA-LHI v2.6.

Reports BOTH:
1. Strict 13-point Go/No-Go gate (100% apples-to-apples with v2.2 - v2.5)
2. Split-gate diagnostic (Combined Tier-1 discrimination AUROC >= 0.88 + read-only scalar
   temperature-offset diagnostic showing pure calibration shift vs discrimination capacity).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import minimize
import torch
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
from spectra_lhi_v2.ontology_v2 import PATHOLOGY_LABELS  # noqa: E402
from spectra_lhi_v2_2.evaluate_tier1_v2_2 import (  # noqa: E402
    TIER1_COHORT_SOURCES,
    _compute_binary_auc_ap,
    _compute_ece10,
    _download_with_fallback,
    _evaluate_go_no_go_gate,
    _iter_cohort_from_dir,
    _iter_cohort_from_zip,
    _load_v21_baseline,
    _operating_point_summaries,
    _prepare_remote_zip_stream,
    _saturation_summary,
    _sigmoid_np,
    _threshold_confusion_metrics,
    compute_stratified_bootstrap_ci,
)
from .model_raddino_v2_6 import (  # noqa: E402
    SpectraRadDinoMergedInferenceNet,
    SpectraRadDinoV26Net,
    load_merged_inference_checkpoint,
)
from .preprocessing_v2_6 import V26PreprocessConfig, preprocess_gray_to_raddino_tensor  # noqa: E402


class LockedV26Evaluator:
    """Zero-refit inference evaluator for SPECTRA-LHI v2.6 merged (or LoRA) checkpoints."""

    def __init__(
        self,
        ckpt_path: Path,
        calibrator_npz: Path,
        thresholds_yaml: Path,
        exp_log_json: Optional[Path] = None,
    ) -> None:
        self.ckpt_path = Path(ckpt_path).resolve()
        self.cal_path = Path(calibrator_npz).resolve()
        self.thresholds_yaml = Path(thresholds_yaml).resolve()

        for req in (self.ckpt_path, self.cal_path, self.thresholds_yaml):
            if not req.is_file():
                raise FileNotFoundError(f"Missing required v2.6 artifact: {req}")

        self.thresholds_cfg = yaml.safe_load(self.thresholds_yaml.read_text(encoding="utf-8")) or {}
        if not str(self.thresholds_cfg.get("status") or "").startswith("LOCKED_VALIDATION_V2_6"):
            raise RuntimeError(f"Thresholds YAML must be LOCKED_VALIDATION_V2_6, got: {self.thresholds_cfg.get('status')}")

        with np.load(self.cal_path, allow_pickle=False) as cal:
            labels = [str(x) for x in cal["labels"].tolist()]
            if labels != list(PATHOLOGY_LABELS):
                raise ValueError(f"Label mismatch in calibrator: {labels}")
            self.scales = np.asarray(cal["scales"], dtype=np.float32)
            self.biases = np.asarray(cal["biases"], dtype=np.float32)
            self.suppressed = np.asarray(cal["suppressed"], dtype=bool)
            self.calibrated_classes = [lbl for idx, lbl in enumerate(PATHOLOGY_LABELS) if not bool(self.suppressed[idx])]
            self.suppressed_classes = [lbl for idx, lbl in enumerate(PATHOLOGY_LABELS) if bool(self.suppressed[idx])]

        self.banner_threshold_pneumo = float(
            (self.thresholds_cfg.get("safety_banners") or {}).get("banner_threshold_pneumo") or 0.20
        )
        self.exp_log = (
            json.loads(Path(exp_log_json).read_text(encoding="utf-8"))
            if exp_log_json and Path(exp_log_json).is_file()
            else {}
        )
        self.preprocess_cfg = V26PreprocessConfig()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cpu":
            torch.set_num_threads(max(4, os.cpu_count() or 4))

        payload = torch.load(str(self.ckpt_path), map_location=self.device, weights_only=False)
        if payload.get("format") == "spectra_raddino_v2_6_merged":
            self.model: torch.nn.Module = load_merged_inference_checkpoint(self.ckpt_path, map_location=self.device)
        else:
            cfg_meta = payload.get("config") or {}
            lora_net = SpectraRadDinoV26Net(
                model_id=str(cfg_meta.get("backbone_id") or "microsoft/rad-dino"),
                lora_r=int(cfg_meta.get("lora_r", 16)),
                lora_alpha=int(cfg_meta.get("lora_alpha", 32)),
                lora_dropout=float(cfg_meta.get("lora_dropout", 0.05)),
                head_dropout=float(cfg_meta.get("head_dropout", 0.2)),
                grad_checkpointing=False,
            )
            lora_net.load_state_dict(payload["model_state_dict"], strict=True)
            self.model = lora_net.export_merged_inference_model().to(self.device).eval()

    def _calibrate_logits(self, logits_np: np.ndarray) -> np.ndarray:
        probs = _sigmoid_np(logits_np * self.scales[None, :] + self.biases[None, :]).astype(np.float64)
        for c_idx in range(len(PATHOLOGY_LABELS)):
            if bool(self.suppressed[c_idx]):
                probs[:, c_idx] = 0.0
        return np.clip(probs, 0.0, 1.0)

    @torch.inference_mode()
    def predict_batch(self, gray_images: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        tensors = torch.stack(
            [preprocess_gray_to_raddino_tensor(g, cfg=self.preprocess_cfg) for g in gray_images],
            dim=0,
        ).to(self.device)
        out = self.model(tensors)
        logits_np = out["pathology_logits"].float().cpu().numpy().astype(np.float64)
        return logits_np, self._calibrate_logits(logits_np)


def _readonly_scalar_temperature_diagnostic(logits_tb: np.ndarray, y_tb: np.ndarray, scale: float, bias: float, thr: float) -> Dict[str, Any]:
    """Read-only post-hoc scalar temperature diagnostic separating discrimination from global calibration shift."""
    z = logits_tb.astype(np.float64) * float(scale) + float(bias)
    yt = y_tb.astype(np.float64)

    def _obj(x: np.ndarray) -> float:
        t = float(np.exp(float(x[0])))
        d = float(x[1])
        p = np.clip(_sigmoid_np((z + d) / t), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p)))

    res = minimize(_obj, x0=np.array([0.0, 0.0]), bounds=[(-1.5, 2.5), (-4.0, 4.0)], method="L-BFGS-B")
    t_opt = float(np.exp(float(res.x[0])))
    d_opt = float(res.x[1])
    p_adj = _sigmoid_np((z + d_opt) / t_opt)
    ece_adj, _ = _compute_ece10(p_adj, y_tb)
    cm_adj = _threshold_confusion_metrics(y_tb, p_adj, thr)
    return {
        "note": "READ-ONLY diagnostic only (never used for locked gate grading)",
        "posthoc_scalar_T": round(t_opt, 4),
        "posthoc_bias_delta": round(d_opt, 4),
        "ece10_after_scalar_temp": round(ece_adj, 5),
        "at_locked_thr": cm_adj,
    }


def _iter_cohort(cname: str, spec: Dict[str, Any], local_cache_dir: Optional[Path]) -> Tuple[str, Iterable[Tuple[str, int, bytes]]]:
    if local_cache_dir is not None:
        cdir = local_cache_dir / cname.lower()
        if cdir.exists():
            loc = _iter_cohort_from_dir(cdir, spec["pattern"])
            if len(loc) == int(spec["expected_total"]):
                return f"local_cache:{cdir}", loc
    try:
        return _prepare_remote_zip_stream(
            spec["urls"],
            spec["pattern"],
            expected_total=int(spec["expected_total"]),
            expected_pos=int(spec["expected_pos"]),
            expected_neg=int(spec["expected_neg"]),
            max_workers=2,
        )
    except Exception:
        if local_cache_dir is None:
            raise
        zip_p = local_cache_dir / spec["zip_name"]
        src = _download_with_fallback(spec["urls"], zip_p)
        try:
            full = _iter_cohort_from_zip(zip_p, spec["pattern"])
        finally:
            if zip_p.exists():
                zip_p.unlink()
        return src, full


def evaluate_tier1_v2_6(
    ckpt_path: Path,
    calibrator_npz: Path,
    thresholds_yaml: Path,
    exp_log_json: Optional[Path],
    dedup_report_json: Optional[Path],
    output_json: Path,
    output_md: Path,
    batch_size: int = 16,
    n_boot: int = 1000,
    local_cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    evaluator = LockedV26Evaluator(
        ckpt_path=ckpt_path,
        calibrator_npz=calibrator_npz,
        thresholds_yaml=thresholds_yaml,
        exp_log_json=exp_log_json,
    )
    dedup_rep = (
        json.loads(Path(dedup_report_json).read_text(encoding="utf-8"))
        if dedup_report_json and Path(dedup_report_json).is_file()
        else {"passed": False, "leaked_into_manifest": -1}
    )

    tb_idx = PATHOLOGY_LABELS.index("TB_ACT_INFILTRATE")
    ptx_idx = PATHOLOGY_LABELS.index("CRIT_PNEUMOTHORAX")
    tb_thr = float(evaluator.thresholds_cfg["classes"]["TB_ACT_INFILTRATE"]["threshold"])
    ptx_clin_thr = float(evaluator.thresholds_cfg["classes"]["CRIT_PNEUMOTHORAX"]["threshold"])
    ptx_ban_thr = float(evaluator.banner_threshold_pneumo)
    sup_idxs = [i for i, flag in enumerate(evaluator.suppressed.tolist()) if flag]

    cohort_results: Dict[str, Dict[str, Any]] = {}
    cohort_arrays: Dict[str, Dict[str, Any]] = {}

    for cname, spec in TIER1_COHORT_SOURCES.items():
        expected_n = int(spec["expected_total"])
        src_used, samples_iter = _iter_cohort(cname, spec, local_cache_dir=local_cache_dir)
        y_list, p_tb_list, z_tb_list, p_ptx_list = [], [], [], []
        sup_max = 0.0
        buf: List[np.ndarray] = []

        t0 = datetime.datetime.now(datetime.timezone.utc)
        for idx0, (fname, lbl, raw_b) in enumerate(samples_iter, start=1):
            gray = cv2.imdecode(np.frombuffer(raw_b, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise RuntimeError(f"Failed decoding {cname}/{fname}")
            y_list.append(int(lbl))
            buf.append(gray)
            if len(buf) >= batch_size:
                logits_np, probs_np = evaluator.predict_batch(buf)
                z_tb_list.extend(logits_np[:, tb_idx].tolist())
                p_tb_list.extend(probs_np[:, tb_idx].tolist())
                p_ptx_list.extend(probs_np[:, ptx_idx].tolist())
                if sup_idxs:
                    sup_max = max(sup_max, float(np.max(np.abs(probs_np[:, sup_idxs]))))
                buf.clear()
            if idx0 % 50 == 0 or idx0 == expected_n:
                print(f"  [{cname}] {idx0}/{expected_n} evaluated...", flush=True)
        if buf:
            logits_np, probs_np = evaluator.predict_batch(buf)
            z_tb_list.extend(logits_np[:, tb_idx].tolist())
            p_tb_list.extend(probs_np[:, tb_idx].tolist())
            p_ptx_list.extend(probs_np[:, ptx_idx].tolist())
            if sup_idxs:
                sup_max = max(sup_max, float(np.max(np.abs(probs_np[:, sup_idxs]))))

        elapsed_s = (datetime.datetime.now(datetime.timezone.utc) - t0).total_seconds()
        y_arr = np.asarray(y_list, dtype=np.int64)
        z_tb = np.asarray(z_tb_list, dtype=np.float64)
        p_tb = np.asarray(p_tb_list, dtype=np.float64)
        p_ptx = np.asarray(p_ptx_list, dtype=np.float64)

        auroc, auprc = _compute_binary_auc_ap(y_arr, p_tb)
        ece10, brier = _compute_ece10(p_tb, y_arr)
        cm = _threshold_confusion_metrics(y_arr, p_tb, tb_thr)
        ops = _operating_point_summaries(y_arr, p_tb)
        sat = _saturation_summary(p_tb.tolist())
        boot = compute_stratified_bootstrap_ci(y_arr, p_tb, thr=tb_thr, n_boot=n_boot)

        def _ptx_stats(mask: np.ndarray) -> Dict[str, Any]:
            sub = p_ptx[mask] * 100.0
            n = max(1, len(sub))
            ban_fp = int(np.sum(p_ptx[mask] >= ptx_ban_thr))
            clin_fp = int(np.sum(p_ptx[mask] >= ptx_clin_thr))
            return {
                "n": int(len(sub)),
                "banner_fp_count_at_locked_pct": ban_fp,
                "banner_fp_rate_pct": round((ban_fp / float(n)) * 100.0, 2),
                "clinical_fp_count_at_locked_pct": clin_fp,
                "clinical_fp_rate_pct": round((clin_fp / float(n)) * 100.0, 2),
            }

        cohort_results[cname] = {
            "cohort": cname,
            "source_url_or_dir": src_used,
            "n_total": int(len(y_arr)),
            "n_tb_pos": int(np.sum(y_arr == 1)),
            "n_tb_neg": int(np.sum(y_arr == 0)),
            "ptb_metrics": {
                "auroc": round(auroc, 4),
                "auprc": round(auprc, 4),
                "ece10": round(ece10, 5),
                "brier_score": round(brier, 5),
                **cm,
                **ops,
                "bootstrap_95ci": boot,
            },
            "saturation_check": sat,
            "pneumothorax_false_positive_banner": {
                "locked_banner_threshold_pct": round(ptx_ban_thr * 100.0, 2),
                "locked_clinical_threshold_pct": round(ptx_clin_thr * 100.0, 2),
                "all_non_ptx_cohort": _ptx_stats(np.ones(len(y_arr), dtype=bool)),
                "normal_only": _ptx_stats(y_arr == 0),
                "tb_positive_only": _ptx_stats(y_arr == 1),
            },
            "suppressed_uncalibrated_max_prob": float(sup_max),
            "elapsed_sec": round(elapsed_s, 2),
        }
        cohort_arrays[cname] = {"y_tb": y_arr, "z_tb": z_tb, "p_tb": p_tb, "p_ptx": p_ptx}

    # Combined 800
    y_comb = np.concatenate([cohort_arrays["Montgomery"]["y_tb"], cohort_arrays["Shenzhen"]["y_tb"]])
    z_comb = np.concatenate([cohort_arrays["Montgomery"]["z_tb"], cohort_arrays["Shenzhen"]["z_tb"]])
    p_comb = np.concatenate([cohort_arrays["Montgomery"]["p_tb"], cohort_arrays["Shenzhen"]["p_tb"]])
    p_ptx_comb = np.concatenate([cohort_arrays["Montgomery"]["p_ptx"], cohort_arrays["Shenzhen"]["p_ptx"]])

    c_auc, c_ap = _compute_binary_auc_ap(y_comb, p_comb)
    c_ece, c_brier = _compute_ece10(p_comb, y_comb)
    c_cm = _threshold_confusion_metrics(y_comb, p_comb, tb_thr)
    c_ops = _operating_point_summaries(y_comb, p_comb)
    c_sat = _saturation_summary(p_comb.tolist())
    c_boot = compute_stratified_bootstrap_ci(y_comb, p_comb, thr=tb_thr, n_boot=n_boot)

    def _comb_ptx(mask: np.ndarray) -> Dict[str, Any]:
        sub = p_ptx_comb[mask] * 100.0
        n = max(1, len(sub))
        ban_fp = int(np.sum(p_ptx_comb[mask] >= ptx_ban_thr))
        clin_fp = int(np.sum(p_ptx_comb[mask] >= ptx_clin_thr))
        return {
            "n": int(len(sub)),
            "banner_fp_count_at_locked_pct": ban_fp,
            "banner_fp_rate_pct": round((ban_fp / float(n)) * 100.0, 2),
            "clinical_fp_count_at_locked_pct": clin_fp,
            "clinical_fp_rate_pct": round((clin_fp / float(n)) * 100.0, 2),
        }

    comb_metrics = {
        "cohort": "Combined_Tier1_800",
        "n_total": int(len(y_comb)),
        "n_tb_pos": int(np.sum(y_comb == 1)),
        "n_tb_neg": int(np.sum(y_comb == 0)),
        "ptb_metrics": {
            "auroc": round(c_auc, 4),
            "auprc": round(c_ap, 4),
            "ece10": round(c_ece, 5),
            "brier_score": round(c_brier, 5),
            **c_cm,
            **c_ops,
            "bootstrap_95ci": c_boot,
        },
        "saturation_check": c_sat,
        "pneumothorax_false_positive_banner": {
            "locked_banner_threshold_pct": round(ptx_ban_thr * 100.0, 2),
            "locked_clinical_threshold_pct": round(ptx_clin_thr * 100.0, 2),
            "all_non_ptx_cohort": _comb_ptx(np.ones(len(y_comb), dtype=bool)),
            "normal_only": _comb_ptx(y_comb == 0),
            "tb_positive_only": _comb_ptx(y_comb == 1),
        },
        "suppressed_uncalibrated_max_prob": max(
            cohort_results["Montgomery"]["suppressed_uncalibrated_max_prob"],
            cohort_results["Shenzhen"]["suppressed_uncalibrated_max_prob"],
        ),
    }
    cohort_results["Combined_Tier1_800"] = comb_metrics

    strict_gate = _evaluate_go_no_go_gate(
        combined=comb_metrics,
        exp_log=evaluator.exp_log,
        dedup_report=dedup_rep,
        v21_baseline=_load_v21_baseline(),
    )
    temp_diag = _readonly_scalar_temperature_diagnostic(
        z_comb,
        y_comb,
        scale=float(evaluator.scales[tb_idx]),
        bias=float(evaluator.biases[tb_idx]),
        thr=tb_thr,
    )
    split_gate = {
        "discrimination_gate_auroc_ge_0_88": bool(c_auc >= 0.88),
        "discrimination_auroc": round(c_auc, 4),
        "posthoc_scalar_temp_diagnostic": temp_diag,
    }

    payload = {
        "schema_version": "spectra-v2.6-tier1-validation",
        "version_label": "v2.6",
        "evaluated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "zero_test_set_refitting": True,
        "ckpt_path": str(ckpt_path),
        "calibrator_npz": str(calibrator_npz),
        "thresholds_yaml": str(thresholds_yaml),
        "calibrated_classes": evaluator.calibrated_classes,
        "suppressed_classes": evaluator.suppressed_classes,
        "dedup_verification_report": dedup_rep,
        "cohorts": cohort_results,
        "go_no_go_gate_strict_13pt": strict_gate,
        "split_gate_diagnostic": split_gate,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_lines = [
        "# SPECTRA-LHI v2.6 (RAD-DINO LoRA) — Locked Tier-1 External Validation Report",
        "",
        f"- **Evaluated (UTC):** `{payload['evaluated_at_utc']}`",
        f"- **Strict 13-Point Gate Verdict:** **{strict_gate['verdict']}** (`{sum(1 for v in strict_gate['checks'].values() if v)}/13` passed)",
        f"- **Split-Gate Discrimination (`AUROC >= 0.88`):** `{'PASS' if split_gate['discrimination_gate_auroc_ge_0_88'] else 'FAIL'}` (`{c_auc:.4f}`)",
        "",
        "## Locked Tier-1 Results (Zero Refitting)",
        "",
        "| Cohort | AUROC [95% CI] | Sens [95% CI] | Spec [95% CI] | PPV | NPV | ECE10 | Max 1-dp % |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cname in ("Montgomery", "Shenzhen", "Combined_Tier1_800"):
        cd = cohort_results[cname]
        m = cd["ptb_metrics"]
        ci = m["bootstrap_95ci"]
        md_lines.append(
            f"| **{cname}** | `{m['auroc']:.4f}` (`{ci['auroc'][0]:.4f}`–`{ci['auroc'][1]:.4f}`) | "
            f"`{m['sensitivity']:.4f}` (`{ci['sensitivity'][0]:.4f}`–`{ci['sensitivity'][1]:.4f}`) | "
            f"`{m['specificity']:.4f}` (`{ci['specificity'][0]:.4f}`–`{ci['specificity'][1]:.4f}`) | "
            f"`{m['ppv']:.4f}` | `{m['npv']:.4f}` | `{m['ece10']:.5f}` | `{cd['saturation_check']['max_identical_1dp_pct']:.2f}%` |"
        )
    md_lines.extend(
        [
            "",
            "## Split-Gate Read-Only Post-Hoc Scalar Temperature Diagnostic",
            "",
            f"- `T={temp_diag['posthoc_scalar_T']}`, `delta={temp_diag['posthoc_bias_delta']}`, "
            f"`ECE10={temp_diag['ece10_after_scalar_temp']:.5f}`, `Sens={temp_diag['at_locked_thr']['sensitivity']:.4f}`, "
            f"`Spec={temp_diag['at_locked_thr']['specificity']:.4f}`",
        ]
    )
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run Locked Zero-Refit Tier-1 External Validation on SPECTRA-LHI v2.6")
    p.add_argument("--ckpt-path", type=Path, required=True)
    p.add_argument("--calibrator-npz", type=Path, required=True)
    p.add_argument("--thresholds-yaml", type=Path, default=REPO_ROOT / "config" / "thresholds_v2.6.yaml")
    p.add_argument("--exp-log-json", type=Path, default=None)
    p.add_argument("--dedup-report-json", type=Path, default=None)
    p.add_argument("--output-json", type=Path, default=V26_DIR / "tier1_validation_metrics_v2.6.json")
    p.add_argument("--output-md", type=Path, default=V26_DIR / "tier1_validation_report_v2.6.md")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--local-cache-dir", type=Path, default=None)
    return p


def _cli() -> None:
    args = build_arg_parser().parse_args()

    res = evaluate_tier1_v2_6(
        ckpt_path=args.ckpt_path,
        calibrator_npz=args.calibrator_npz,
        thresholds_yaml=args.thresholds_yaml,
        exp_log_json=args.exp_log_json,
        dedup_report_json=args.dedup_report_json,
        output_json=args.output_json,
        output_md=args.output_md,
        batch_size=args.batch_size,
        n_boot=args.n_boot,
        local_cache_dir=args.local_cache_dir,
    )
    print(json.dumps({"strict_verdict": res["go_no_go_gate_strict_13pt"]["verdict"], "split_gate": res["split_gate_diagnostic"]}, indent=2))


if __name__ == "__main__":
    _cli()
