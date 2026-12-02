"""SPECTRA-LHI v2.1 Automated Release Gate, Zero-Leakage Verifier, Golden OOD Suite & TorchScript Export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

_V2_1_DIR = Path(__file__).resolve().parent
_V2_ROOT = _V2_1_DIR.parent

if __package__ in (None, ""):
    import importlib.util

    _spec = importlib.util.spec_from_file_location(
        "spectra_lhi_v2",
        str(_V2_ROOT / "__init__.py"),
        submodule_search_locations=[str(_V2_ROOT)],
    )
    if _spec and _spec.loader and "spectra_lhi_v2" not in sys.modules:
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules["spectra_lhi_v2"] = _mod
        _spec.loader.exec_module(_mod)
    _spec2 = importlib.util.spec_from_file_location(
        "spectra_lhi_v2.v2_1",
        str(_V2_1_DIR / "__init__.py"),
        submodule_search_locations=[str(_V2_1_DIR)],
    )
    if _spec2 and _spec2.loader and "spectra_lhi_v2.v2_1" not in sys.modules:
        _mod2 = importlib.util.module_from_spec(_spec2)
        sys.modules["spectra_lhi_v2.v2_1"] = _mod2
        _spec2.loader.exec_module(_mod2)
    __package__ = "spectra_lhi_v2.v2_1"

from scipy.special import logsumexp

from spectra_lhi_v2.calibrate_bayes import _logit, _sigmoid
from spectra_lhi_v2.dataset_curate import SUPPORTED_IMAGE_EXTS, _load_gray_for_hash, compute_dhash256, compute_md5
from spectra_lhi_v2.dicom_windowing_and_cr_restore import build_3ch_radiological_tensor, letterbox_1to1
from spectra_lhi_v2.ontology_v2 import PATHOLOGY_LABELS
from spectra_lhi_v2.train_real_v2 import IMAGENET_MEAN, IMAGENET_STD, compute_detailed_classification_metrics
from . import PARENCHYMAL_CLASSES
from .model_v2_1 import (
    SpectraLHIV21Net,
    export_torchscript_v2_1,
    try_export_onnx_v2_1,
    verify_export_equivalence_v2_1,
)
from .train_v2_1 import CuratedLHIv21Dataset, infer_dataset_v2_1

GOLDEN_24NOV_CASES: List[Tuple[str, str, str, Tuple[str, ...]]] = [
    ("REF-1524", "102209_sp_e7f409451340_4bb42f5c2b3b", "Cavitation + Fibrosis", ("TB_ACT_CAVITATION", "TB_INACT_FIBROSIS")),
    ("REF-2607", "103043_sp_180305885f9d_4bb42f5c2b3b", "Normal CT-verified PA", ("TB_INACT_FIBROSIS", "TB_ACT_INFILTRATE")),
    ("REF-3019", "104209_sp_ca502f20b451_4bb42f5c2b3b", "RLL Peripheral Pleural Mass", ("CA_MASS", "CA_SPN_NODULE")),
    ("REF-1672", "104556_sp_673a2483dd2b_4bb42f5c2b3b", "Pediatric Miliary TB (AP)", ("TB_ACT_MILIARY", "TB_ACT_INFILTRATE")),
    ("REF-7485", "105204_sp_7badd7cec88a_4bb42f5c2b3b", "Stage IV Adenoca (Mass+Hilar)", ("CA_MASS", "CA_SPN_NODULE", "TB_ACT_HILAR_ADENOPATHY")),
    ("REF-3360", "105819_sp_bd0c481173ca_4bb42f5c2b3b", "Pure COPD + Rt Cardiomegaly", ("AIR_HYPERINFLATION", "CARDIO_CARDIOMEGALY")),
]


def verify_zero_leakage_against_manifest(
    eval_image_paths: Sequence[Path],
    manifest_path: Path,
    hamming_thr: int = 12,
) -> Tuple[bool, List[Dict[str, Any]]]:
    """Verify zero MD5 or 256-bit perceptual dHash/hflip-dHash overlap against train/val splits."""
    train_val_rows: List[Dict[str, Any]] = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("split") in {"train", "val"}:
            md5 = r.get("md5")
            dh = r.get("dhash256")
            dfh = r.get("hflip_dhash256")
            if not md5 or not dh or not dfh:
                ip = Path(r["image_path"])
                if ip.exists():
                    md5 = compute_md5(ip)
                    g = _load_gray_for_hash(ip)
                    if g is not None:
                        dh = hex(compute_dhash256(g, False))
                        dfh = hex(compute_dhash256(g, True))
            if md5 and dh and dfh:
                train_val_rows.append(
                    {
                        "sample_id": r["sample_id"],
                        "split": r["split"],
                        "md5": md5,
                        "dh_int": int(str(dh), 16),
                        "dfh_int": int(str(dfh), 16),
                    }
                )

    md5_map = {r["md5"]: r for r in train_val_rows}
    violations: List[Dict[str, Any]] = []

    for ep in eval_image_paths:
        if not ep.exists():
            continue
        ep_md5 = compute_md5(ep)
        if ep_md5 in md5_map:
            m = md5_map[ep_md5]
            violations.append({"eval_file": str(ep), "reason": "exact_md5", "matched_sample": m["sample_id"], "split": m["split"]})
            continue
        gray = _load_gray_for_hash(ep)
        if gray is None:
            continue
        ep_dh = compute_dhash256(gray, False)
        for r in train_val_rows:
            d1 = (ep_dh ^ r["dh_int"]).bit_count()
            d2 = (ep_dh ^ r["dfh_int"]).bit_count()
            if min(d1, d2) <= hamming_thr:
                violations.append(
                    {
                        "eval_file": str(ep),
                        "reason": f"perceptual_dhash_dist_{min(d1, d2)}",
                        "matched_sample": r["sample_id"],
                        "split": r["split"],
                    }
                )
                break

    return (len(violations) == 0), violations


def fetch_golden_ood_readonly(
    gcs_prefix: str,
    cache_dir: Path,
    subdirs: Sequence[str] = ("2026/11/24", "2026/11/21"),
) -> List[Path]:
    """Download evaluation-only images READ-ONLY from GCS archive into external cache dir."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    base = gcs_prefix.rstrip("/")
    for sub in subdirs:
        dest = cache_dir / sub
        dest.mkdir(parents=True, exist_ok=True)
        existing = list(dest.rglob("original.png"))
        if existing:
            continue
        try:
            subprocess.run(
                ["gcloud", "storage", "cp", "-r", f"{base}/{sub}/*", str(dest)],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except Exception as exc:
            print(f"[GOLDEN_OOD] Optional GCS fetch note ({sub}): {exc}")
    return sorted(p for p in cache_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS and p.name.startswith("original"))


def _prepare_tensor_from_path(img_path: Path, target_size: int) -> torch.Tensor:
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        raise ValueError(f"Cannot read {img_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray_u8 = np.mean(rgb.astype(np.float32), axis=2).astype(np.uint8)
    gray_lb = letterbox_1to1(gray_u8, target_size=target_size, pad_value=0).astype(np.float32) / 255.0
    ten_3ch = build_3ch_radiological_tensor(gray_lb, target_size=target_size, is_monitor_photo=False)
    x = ((ten_3ch - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)
    return torch.from_numpy(x).unsqueeze(0)


@torch.no_grad()
def _score_v2_image(img_path: Path, v2_ts: Any, scales: np.ndarray, biases: np.ndarray, img_size: int) -> Dict[str, float]:
    x = _prepare_tensor_from_path(img_path, img_size)
    p_raw_t, _, seg_t, cam_t, _ = v2_ts(x)
    p_raw = p_raw_t.squeeze(0).cpu().numpy().astype(np.float64)
    logits = _logit(p_raw)
    seg = seg_t.squeeze(0).cpu().numpy()
    cam = cam_t.squeeze(0).cpu().numpy()

    ch, cw = cam.shape[1], cam.shape[2]
    r_m = cv2.resize((seg[0] >= 0.5).astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
    l_m = cv2.resize((seg[1] >= 0.5).astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
    h_m = cv2.resize((seg[2] >= 0.5).astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
    h_d = cv2.dilate(h_m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    pure = (r_m | l_m) & (~h_d)
    if int(np.sum(pure)) >= 50:
        log_n = float(np.log(int(np.sum(pure))))
        par_set = set(PARENCHYMAL_CLASSES)
        for idx, lbl in enumerate(PATHOLOGY_LABELS):
            if lbl in par_set:
                logits[idx] = float((logsumexp(cam[idx][pure] * 5.0) - log_n) / 5.0)

    probs = _sigmoid(logits * scales + biases)
    return {lbl: round(float(probs[i]) * 100.0, 1) for i, lbl in enumerate(PATHOLOGY_LABELS)}


@torch.no_grad()
def _score_v2_1_image(
    img_path: Path,
    model_v2_1: SpectraLHIV21Net,
    scales: np.ndarray,
    biases: np.ndarray,
    img_size: int,
) -> Dict[str, float]:
    x = _prepare_tensor_from_path(img_path, img_size)
    out = model_v2_1(x)
    logits = out["pathology_logits"].squeeze(0).cpu().numpy().astype(np.float64)
    probs = _sigmoid(logits * scales + biases)
    return {lbl: round(float(probs[i]) * 100.0, 1) for i, lbl in enumerate(PATHOLOGY_LABELS)}


def evaluate_v2_1_gate(
    v2_dir: Path,
    v2_1_dir: Path,
    manifest_path: Path,
    golden_images: Optional[Sequence[Path]] = None,
    export_on_pass: bool = False,
    min_local_auroc: float = 0.990,
    min_local_sens95: float = 0.970,
    min_ood_macro_auroc: float = 0.820,
    min_seg_dice: float = 0.960,
    max_ctr_mae: float = 0.020,
    max_ece10: float = 0.020,
    max_normal_fibrosis_pct: float = 10.0,
) -> Tuple[bool, Dict[str, Any], str]:
    """Run all 5 clinical & technical gates plus Zero-Leakage audit and side-by-side comparison."""
    rep_v2 = json.loads((v2_dir / "training_report_v2.json").read_text(encoding="utf-8"))
    rep_v2_1 = json.loads((v2_1_dir / "training_report_v2_1.json").read_text(encoding="utf-8"))

    cal_21 = np.load(v2_1_dir / "calibrator_v2_1.npz", allow_pickle=True)
    scales_21 = np.asarray(cal_21["scales"], dtype=np.float64)
    biases_21 = np.asarray(cal_21["biases"], dtype=np.float64)

    ckpt_21 = torch.load(v2_1_dir / "best_v2_1.pt", map_location="cpu", weights_only=True)
    backbone_21 = str(ckpt_21.get("backbone", rep_v2_1["hardware"].get("backbone", "convnext_tiny")))
    img_sz_21 = int(ckpt_21.get("image_size", rep_v2_1["hardware"].get("image_size", 512)))
    model_21 = SpectraLHIV21Net(backbone_name=backbone_21, pretrained=False, grad_checkpointing=False).cpu().eval()
    model_21.load_state_dict(ckpt_21["ema_state_dict"])

    checks: Dict[str, Dict[str, Any]] = {}

    # Gate 1: Local Test Non-Regression
    loc_tb = (rep_v2_1.get("local_test_metrics", {}).get("per_class") or {}).get("TB_ACT_INFILTRATE", {})
    loc_auc = float(loc_tb.get("auroc", 0.0))
    loc_s95 = float(loc_tb.get("sens_at_95spec", 0.0))
    checks["1_local_tb_non_regression"] = {
        "passed": (loc_auc >= min_local_auroc) and (loc_s95 >= min_local_sens95),
        "auroc": loc_auc,
        "sens_at_95spec": loc_s95,
        "target": f"auroc>={min_local_auroc}, sens95>={min_local_sens95}",
    }

    # Gate 2: External Hospital OOD Macro AUROC (IEEE8023)
    ood_auc = float(rep_v2_1.get("ood_vault_metrics", {}).get("macro_auroc", 0.0))
    v2_ood_auc = float(rep_v2.get("ood_vault_metrics", {}).get("macro_auroc", 0.0))
    checks["2_external_ood_ieee8023"] = {
        "passed": (ood_auc >= min_ood_macro_auroc) and (ood_auc >= v2_ood_auc),
        "v2_auroc": v2_ood_auc,
        "v2_1_auroc": ood_auc,
        "target": f"auroc>={min_ood_macro_auroc} (baseline {v2_ood_auc})",
    }

    # Gate 3: LHI Focus Classes + VinDr Val + ECE10 + Clean Normal Fibrosis < 10%
    v2_val_pc = rep_v2.get("id_val_metrics", {}).get("per_class", {})
    v2_1_val_pc = rep_v2_1.get("id_val_metrics", {}).get("per_class", {})
    cal_ece = float(rep_v2_1.get("calibration_comparison_val", {}).get("vector_platt_scaling", {}).get("ece10", 1.0))
    fib_norm_pct = float(rep_v2_1.get("calibration_comparison_val", {}).get("normal_fibrosis_median_pct", 99.0))

    focus_deltas: Dict[str, Any] = {}
    focus_ok = True
    for cls_name in ("TB_ACT_CAVITATION", "CA_MASS", "CA_SPN_NODULE", "AIR_HYPERINFLATION", "CARDIO_CARDIOMEGALY"):
        v2_c = float(v2_val_pc.get(cls_name, {}).get("auroc", 0.0))
        v21_c = float(v2_1_val_pc.get(cls_name, {}).get("auroc", 0.0))
        npos_21 = int(v2_1_val_pc.get(cls_name, {}).get("n_pos", 0))
        # Cavitation v2 had Montgomery n_pos=4 synthetic inflation (0.9968); in v2.1 require genuine multi-source support + high AUROC
        cls_pass = (v21_c >= 0.85 and npos_21 >= 15) if cls_name == "TB_ACT_CAVITATION" else (v21_c >= max(v2_c, 0.80))
        if npos_21 == 0:
            cls_pass = False
        focus_deltas[cls_name] = {"v2_auroc": v2_c, "v2_1_auroc": v21_c, "v2_1_val_pos": npos_21, "passed": cls_pass}
        if not cls_pass:
            focus_ok = False

    # Use precomputed VinDr validation subset metrics if available; fallback to manifest val inference
    vindr_val_metrics: Dict[str, Any] = dict(rep_v2_1.get("vindr_val_metrics") or {})
    val_ds: Optional[CuratedLHIv21Dataset] = None
    if not vindr_val_metrics and manifest_path.exists():
        val_ds = CuratedLHIv21Dataset(manifest_path, ["val"], image_size=img_sz_21, augment=False)
        vindr_indices = [i for i, r in enumerate(val_ds.records) if r.get("source") == "VinDr_CXR"]
        if len(vindr_indices) >= 10:
            sub_ds = torch.utils.data.Subset(val_ds, vindr_indices)
            sub_loader = torch.utils.data.DataLoader(sub_ds, batch_size=16, shuffle=False)
            v_out = infer_dataset_v2_1(model_21, sub_loader, device="cpu")
            v_probs = _sigmoid(v_out["pathology_logits"] * scales_21[None, :] + biases_21[None, :])
            vindr_val_metrics = compute_detailed_classification_metrics(v_probs, v_out["pathology_targets"], PATHOLOGY_LABELS, min_positives=2)

    checks["3_lhi_focus_and_calibration"] = {
        "passed": focus_ok and (cal_ece <= max_ece10) and (fib_norm_pct < max_normal_fibrosis_pct),
        "ece10": cal_ece,
        "normal_fibrosis_median_pct": fib_norm_pct,
        "focus_classes": focus_deltas,
        "vindr_val_metrics": vindr_val_metrics,
    }

    # Gate 4: Segmentation & CTR Stability
    seg_dice = float(rep_v2_1.get("id_val_metrics", {}).get("seg_mean_dice") or 0.0)
    ctr_mae = float(rep_v2_1.get("id_val_metrics", {}).get("ctr_mae") or 999.0)
    checks["4_segmentation_and_ctr"] = {
        "passed": (seg_dice >= min_seg_dice) and (ctr_mae <= max_ctr_mae),
        "seg_mean_dice": seg_dice,
        "ctr_mae": ctr_mae,
        "target": f"dice>={min_seg_dice}, ctr_mae<={max_ctr_mae}",
    }

    # Gate 5: Zero-Leakage Audit + Golden OOD Comparison Table
    eval_paths = list(golden_images or [])
    leak_ok, leak_violations = verify_zero_leakage_against_manifest(eval_paths, manifest_path, hamming_thr=12)

    comparison_rows: List[Dict[str, Any]] = []
    md_lines = [
        "| Case ID | Clinical Focus | Target Class(es) | `v2` Score (%) | `v2.1` Score (%) |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]

    v2_ts_path = v2_dir / "spectra_lhi_v2.ts"
    v2_cal_path = v2_dir / "calibrator_v2.npz"
    if eval_paths and v2_ts_path.exists() and v2_cal_path.exists():
        cal_2 = np.load(v2_cal_path, allow_pickle=True)
        scales_2 = np.asarray(cal_2["scales"], dtype=np.float64)
        biases_2 = np.asarray(cal_2["biases"], dtype=np.float64)
        img_sz_2 = int(rep_v2["hardware"].get("image_size", 384))
        v2_ts = torch.jit.load(str(v2_ts_path), map_location="cpu").eval()

        for ref_id, prefix, desc, targets in GOLDEN_24NOV_CASES:
            match_p = next((p for p in eval_paths if prefix in p.as_posix()), None)
            if match_p is None:
                continue
            s_v2 = _score_v2_image(match_p, v2_ts, scales_2, biases_2, img_sz_2)
            s_21 = _score_v2_1_image(match_p, model_21, scales_21, biases_21, img_sz_21)
            v2_str = ", ".join(f"{t}={s_v2[t]:.1f}%" for t in targets)
            v21_str = ", ".join(f"{t}={s_21[t]:.1f}%" for t in targets)
            comparison_rows.append({"ref_id": ref_id, "desc": desc, "v2": {t: s_v2[t] for t in targets}, "v2_1": {t: s_21[t] for t in targets}})
            md_lines.append(f"| **{ref_id}** | {desc} | `{', '.join(targets)}` | {v2_str} | **{v21_str}** |")
    elif not eval_paths:
        md_lines.append("| (none) | Golden OOD images not downloaded/mounted in this environment | — | — | — |")
    else:
        md_lines.append(f"| (skipped) | Baseline `{v2_ts_path.name}` not present at `{v2_dir}` | — | — | — |")

    checks["5_golden_ood_zero_leakage"] = {
        "passed": leak_ok,
        "checked_images": len(eval_paths),
        "violations": leak_violations,
    }

    all_passed = all(c["passed"] for c in checks.values())
    export_eq: Optional[Dict[str, Any]] = None
    if all_passed and export_on_pass:
        if val_ds is None and manifest_path.exists():
            val_ds = CuratedLHIv21Dataset(manifest_path, ["val"], image_size=img_sz_21, augment=False)
        if val_ds is not None and len(val_ds) > 0:
            sample_x = torch.stack([val_ds[i]["image"] for i in range(min(2, len(val_ds)))], dim=0).cpu()
        else:
            torch.manual_seed(42)
            sample_x = torch.randn(2, 3, img_sz_21, img_sz_21)
        ts_path = export_torchscript_v2_1(model_21, sample_x[:1], v2_1_dir / "spectra_lhi_v2_1.ts")
        onnx_path, notes = try_export_onnx_v2_1(model_21, sample_x[:1], v2_1_dir)
        eq = verify_export_equivalence_v2_1(model_21, ts_path, sample_x, prob_tol=1e-6)
        export_eq = {
            "passed": eq.passed,
            "max_abs_prob_diff": eq.max_abs_prob_diff,
            "ctr_max_abs_diff": eq.ctr_max_abs_diff,
            "cam_min_spearman": eq.cam_min_spearman,
            "torchscript_path": str(ts_path),
            "onnx_path": str(onnx_path) if onnx_path else None,
            "notes": notes,
        }
        all_passed = all_passed and bool(eq.passed)

    gate_report = {
        "overall_passed": all_passed,
        "checks": checks,
        "golden_ood_comparison": comparison_rows,
        "export_equivalence": export_eq,
    }
    (v2_1_dir / "gate_report_v2_1.json").write_text(json.dumps(gate_report, indent=2), encoding="utf-8")
    md_table = "\n".join(md_lines)
    return all_passed, gate_report, md_table


def _main() -> None:
    parser = argparse.ArgumentParser(description="SPECTRA-LHI v2.1 Automated Release Gate & Golden OOD Sanity Suite")
    parser.add_argument("--v2-dir", type=Path, default=_V2_ROOT / "artifacts_v2_384_convnext_tiny")
    parser.add_argument("--v2-1-dir", type=Path, default=_V2_ROOT / "artifacts_v2_1_512_convnext_tiny")
    parser.add_argument("--manifest", type=Path, default=_V2_1_DIR / "data_curated_v2_1" / "manifest_v2_1.jsonl")
    parser.add_argument("--gcs-golden-prefix", type=str, default=None, help="e.g. gs://spectrapkdkn-dev-archive/uploads (READ-ONLY)")
    parser.add_argument("--eval-cache-dir", type=Path, default=Path(tempfile.gettempdir()) / "spectra_golden_ood_eval")
    parser.add_argument("--golden-local-dir", type=Path, default=None)
    parser.add_argument("--export-on-pass", action="store_true")
    args = parser.parse_args()

    golden_imgs: List[Path] = []
    if args.gcs_golden_prefix:
        golden_imgs.extend(fetch_golden_ood_readonly(args.gcs_golden_prefix, args.eval_cache_dir))
    if args.golden_local_dir and args.golden_local_dir.exists():
        golden_imgs.extend(sorted(p for p in args.golden_local_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS))

    passed, report, md_table = evaluate_v2_1_gate(
        v2_dir=args.v2_dir,
        v2_1_dir=args.v2_1_dir,
        manifest_path=args.manifest,
        golden_images=golden_imgs,
        export_on_pass=args.export_on_pass,
    )
    print(json.dumps(report, indent=2))
    print("\n=== GOLDEN OOD SANITY COMPARISON (v2 vs v2.1) ===")
    print(md_table)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    _main()
