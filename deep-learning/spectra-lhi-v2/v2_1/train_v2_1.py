"""SPECTRA-LHI v2.1 512px Multi-Source GPU Trainer with Balanced Sampling, PosWeight ASL & Stratified Platt."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import minimize
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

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

from spectra_lhi_v2.calibrate_bayes import (
    VectorPlattCalibrator,
    _masked_bce_and_brier,
    _sigmoid,
    audit_subgroup_fairness,
    compute_ece,
    fit_temperature_scaling,
    get_lhi_setting_post_test_probs,
)
from spectra_lhi_v2.dicom_windowing_and_cr_restore import build_3ch_radiological_tensor
from spectra_lhi_v2.model_v2 import ModelEMA, compute_cardiothoracic_ratio
from spectra_lhi_v2.ontology_v2 import (
    LABEL_NEGATIVE,
    LABEL_POSITIVE,
    LABEL_UNANNOTATED,
    PATHOLOGY_LABELS,
    QA_LABELS,
    SEG_ANATOMICAL_MASKS,
)
from spectra_lhi_v2.train_real_v2 import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    _age_bucket,
    _resolve_runtime_hardware,
    _worker_init_fn,
    compute_detailed_classification_metrics,
)
from . import LHI_FOCUS_CLASSES
from .augment_v2_1 import DomainRobustCXRAugmentor
from .losses_v2_1 import (
    FocalCAMBoxAlignmentLoss,
    SafeHomoscedasticMultiTaskLoss,
    SideAgnosticEffusionLoss,
    StrictMaskedAsymmetricLoss,
    compute_class_pos_weights,
)
from .model_v2_1 import (
    SpectraLHIV21Net,
    export_torchscript_v2_1,
    try_export_onnx_v2_1,
    verify_export_equivalence_v2_1,
)


class CuratedLHIv21Dataset(Dataset):
    """Streaming v2.1 multi-task CXR dataset supporting 512px resolution, strict -9 targets & effusion_any."""

    def __init__(
        self,
        manifest_path: Path,
        splits: Sequence[str],
        image_size: int = 512,
        augment: bool = False,
        ecg_synth_prob: float = 0.15,
        seed: int = 42,
    ) -> None:
        self.image_size = int(image_size)
        self.seg_size = self.image_size // 4
        self.cam_size = self.image_size // 8
        self.augment = augment
        self.ecg_synth_prob = float(ecg_synth_prob) if augment else 0.0
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        self.augmentor = (
            DomainRobustCXRAugmentor(
                max_rotate_deg=8.0,
                max_shift_frac=0.05,
                max_scale_delta=0.07,
                ecg_lead_prob=self.ecg_synth_prob,
                moire_prob=0.15,
                seed=seed,
            )
            if augment
            else None
        )

        allowed = set(splits)
        self.records: List[Dict[str, Any]] = []
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") in allowed and Path(row["image_path"]).exists():
                self.records.append(row)

    def reseed(self, worker_id: int) -> None:
        w_seed = self.seed + int(worker_id) * 1009
        self.rng = np.random.default_rng(w_seed)
        if self.augmentor is not None:
            self.augmentor.rng = np.random.default_rng(w_seed + 17)

    def __len__(self) -> int:
        return len(self.records)

    def metadata_list(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for r in self.records:
            sex_raw = str(r.get("sex") or "Unknown").upper()
            sex_clean = sex_raw if sex_raw in {"M", "F"} else "Unknown"
            view_raw = str(r.get("view_position") or "Unknown").upper()
            view_clean = "AP" if view_raw.startswith("AP") else ("PA" if view_raw == "PA" else "Other")
            out.append(
                {
                    "sample_id": r["sample_id"],
                    "source": r.get("source", "Unknown"),
                    "hospital_site": r.get("hospital_site", "Unknown"),
                    "sex": sex_clean,
                    "age_group": _age_bucket(r.get("age_years")),
                    "view_position": view_clean,
                }
            )
        return out

    def target_matrix(self) -> np.ndarray:
        mat = np.full((len(self.records), len(PATHOLOGY_LABELS)), LABEL_UNANNOTATED, dtype=np.int64)
        for i, r in enumerate(self.records):
            t = r.get("targets") or {}
            for c, lbl in enumerate(PATHOLOGY_LABELS):
                mat[i, c] = int(t.get(lbl, LABEL_UNANNOTATED))
        return mat

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.records[idx]
        raw_gray = cv2.imread(str(rec["image_path"]), cv2.IMREAD_GRAYSCALE)
        if raw_gray is None:
            raw_gray = np.zeros((self.image_size, self.image_size), dtype=np.uint8)

        chw = build_3ch_radiological_tensor(raw_gray.astype(np.float32), target_size=self.image_size, is_monitor_photo=False)
        targets_dict: Dict[str, int] = rec.get("targets") or {}
        path_y = np.array([int(targets_dict.get(k, LABEL_UNANNOTATED)) for k in PATHOLOGY_LABELS], dtype=np.int64)
        qa_y = np.array([int(targets_dict.get(k, LABEL_UNANNOTATED)) for k in QA_LABELS], dtype=np.int64)
        eff_any = int(rec.get("effusion_any", LABEL_UNANNOTATED))

        n_seg = len(SEG_ANATOMICAL_MASKS)
        n_path = len(PATHOLOGY_LABELS)
        seg_masks = np.zeros((n_seg, self.seg_size, self.seg_size), dtype=np.float32)
        seg_ch_valid = np.zeros(n_seg, dtype=np.bool_)
        has_seg = False
        if rec.get("seg_npz_path") and Path(rec["seg_npz_path"]).exists():
            with np.load(rec["seg_npz_path"]) as z:
                m_raw = z["masks"].astype(np.float32)
                seg_ch_valid = z["channel_valid"].astype(np.bool_)
                for c in range(n_seg):
                    if seg_ch_valid[c]:
                        seg_masks[c] = (
                            cv2.resize(m_raw[c], (self.seg_size, self.seg_size), interpolation=cv2.INTER_NEAREST) > 0.5
                        ).astype(np.float32)
                has_seg = bool(np.any(seg_ch_valid))

        box_masks_at_seg = np.zeros((n_path, self.seg_size, self.seg_size), dtype=np.float32)
        has_box = np.zeros(n_path, dtype=np.bool_)
        if rec.get("box_npz_path") and Path(rec["box_npz_path"]).exists():
            with np.load(rec["box_npz_path"]) as z:
                b_raw = z["box_masks"].astype(np.float32)
                has_box = z["has_box"].astype(np.bool_)
                for c in range(n_path):
                    if has_box[c]:
                        box_masks_at_seg[c] = (
                            cv2.resize(b_raw[c], (self.seg_size, self.seg_size), interpolation=cv2.INTER_NEAREST) > 0.5
                        ).astype(np.float32)

        if self.augment and self.augmentor is not None:
            combined_masks: Optional[np.ndarray] = None
            if has_seg or bool(np.any(has_box)):
                combined_masks = np.concatenate([seg_masks, box_masks_at_seg], axis=0)
            chw, warped_masks, did_ecg = self.augmentor(chw, masks=combined_masks)
            if warped_masks is not None:
                seg_masks = warped_masks[:n_seg]
                box_masks_at_seg = warped_masks[n_seg:]
            if did_ecg:
                qa_y[list(QA_LABELS).index("QA_EXTRAPULM_ARTIFACTS")] = LABEL_POSITIVE

        box_masks = np.zeros((n_path, self.cam_size, self.cam_size), dtype=np.float32)
        for c in range(n_path):
            if has_box[c]:
                box_masks[c] = (
                    cv2.resize(box_masks_at_seg[c], (self.cam_size, self.cam_size), interpolation=cv2.INTER_AREA) > 0.25
                ).astype(np.float32)
                if not np.any(box_masks[c] > 0):
                    has_box[c] = False

        chw = ((chw - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)
        return {
            "image": torch.from_numpy(chw),
            "pathology_targets": torch.from_numpy(path_y),
            "effusion_any": torch.tensor(eff_any, dtype=torch.int64),
            "qa_targets": torch.from_numpy(qa_y),
            "seg_masks": torch.from_numpy(seg_masks),
            "has_seg": torch.tensor(has_seg, dtype=torch.bool),
            "seg_channel_mask": torch.from_numpy(seg_ch_valid),
            "box_masks": torch.from_numpy(box_masks),
            "has_box": torch.from_numpy(has_box),
        }


def build_balanced_source_sampler(records: Sequence[Mapping[str, Any]]) -> WeightedRandomSampler:
    """Inverse-sqrt source weighting + rare LHI, Seg-Mask, AP-view & BBox boosts."""
    src_counts = Counter(str(r.get("source", "Unknown")) for r in records)
    seg_frac = sum(1 for r in records if r.get("seg_npz_path")) / max(1, len(records))
    seg_boost = 1.8 if seg_frac < 0.25 else 1.25
    weights: List[float] = []
    rare_lhi = ("TB_ACT_CAVITATION", "CA_MASS", "AIR_HYPERINFLATION", "TB_ACT_MILIARY", "TB_ACT_HILAR_ADENOPATHY")

    for r in records:
        src = str(r.get("source", "Unknown"))
        w = 1.0 / np.sqrt(max(1.0, float(src_counts[src])))
        t = r.get("targets") or {}
        if any(int(t.get(k, LABEL_UNANNOTATED)) == LABEL_POSITIVE for k in rare_lhi):
            w *= 2.4
        if r.get("seg_npz_path"):
            w *= seg_boost
        if str(r.get("view_position") or "").upper().startswith("AP"):
            w *= 1.4
        if r.get("box_npz_path"):
            w *= 1.3
        weights.append(float(w))

    w_t = torch.as_tensor(weights, dtype=torch.double)
    return WeightedRandomSampler(weights=w_t, num_samples=len(records), replacement=True)


def fit_stratified_vector_platt(
    logits: np.ndarray,
    targets: np.ndarray,
    sources: Sequence[str],
    l2_reg: float = 2e-3,
    scale_bounds: Tuple[float, float] = (0.25, 3.0),
) -> Dict[str, Any]:
    """Fit bounded 2-param Vector Platt scaling balanced across source x normal/pathology strata."""
    n_samples, n_classes = logits.shape
    scales = np.ones(n_classes, dtype=np.float64)
    biases = np.zeros(n_classes, dtype=np.float64)

    has_any_pos = np.array([bool(np.any(targets[i] == LABEL_POSITIVE)) for i in range(n_samples)])
    strata = [f"{sources[i]}|{'pos' if has_any_pos[i] else 'norm'}" for i in range(n_samples)]
    stratum_counts = Counter(strata)
    sample_w_global = np.array([1.0 / np.sqrt(max(1.0, float(stratum_counts[s]))) for s in strata], dtype=np.float64)

    for c in range(n_classes):
        valid = (targets[:, c] == LABEL_NEGATIVE) | (targets[:, c] == LABEL_POSITIVE)
        if np.sum(valid) < 4 or len(np.unique(targets[valid, c])) < 2:
            continue
        zc = logits[valid, c].astype(np.float64)
        yc = targets[valid, c].astype(np.float64)
        wc = sample_w_global[valid]
        wc = wc / max(float(np.mean(wc)), 1e-9)

        def _loss(ab: np.ndarray, _z: np.ndarray = zc, _y: np.ndarray = yc, _w: np.ndarray = wc) -> float:
            a, b = float(ab[0]), float(ab[1])
            p = np.clip(_sigmoid(a * _z + b), 1e-7, 1.0 - 1e-7)
            nll = -np.mean(_w * (_y * np.log(p) + (1.0 - _y) * np.log(1.0 - p)))
            reg = l2_reg * ((a - 1.0) ** 2 + b ** 2)
            return float(nll + reg)

        res = minimize(_loss, x0=np.array([1.0, 0.0]), bounds=[scale_bounds, (-6.0, 6.0)], method="L-BFGS-B")
        scales[c] = float(res.x[0])
        biases[c] = float(res.x[1])

    vec_cal = VectorPlattCalibrator(scales=scales, biases=biases)
    raw_probs = _sigmoid(logits)
    temp = fit_temperature_scaling(logits, targets)
    temp_probs = _sigmoid(logits / temp)
    vec_probs = vec_cal.transform_probs(logits)

    raw_nll, raw_brier = _masked_bce_and_brier(raw_probs, targets)
    t_nll, t_brier = _masked_bce_and_brier(temp_probs, targets)
    v_nll, v_brier = _masked_bce_and_brier(vec_probs, targets)

    fib_idx = PATHOLOGY_LABELS.index("TB_INACT_FIBROSIS")
    clean_norm_mask = (~has_any_pos) & (targets[:, fib_idx] != LABEL_POSITIVE)
    fib_norm_med = float(np.median(vec_probs[clean_norm_mask, fib_idx]) * 100.0) if np.any(clean_norm_mask) else 0.0

    return {
        "uncalibrated": {"nll": round(raw_nll, 5), "brier": round(raw_brier, 5), "ece10": round(compute_ece(raw_probs, targets), 5)},
        "temperature_scaling": {"T": round(temp, 4), "nll": round(t_nll, 5), "brier": round(t_brier, 5), "ece10": round(compute_ece(temp_probs, targets), 5)},
        "vector_platt_scaling": {"nll": round(v_nll, 5), "brier": round(v_brier, 5), "ece10": round(compute_ece(vec_probs, targets), 5)},
        "normal_fibrosis_median_pct": round(fib_norm_med, 2),
        "calibrator": vec_cal,
    }


@torch.no_grad()
def infer_dataset_v2_1(
    model: torch.nn.Module,
    loader: DataLoader,
    device: str = "cpu",
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
) -> Dict[str, Any]:
    model.eval()
    dev = torch.device(device)
    non_blocking = dev.type == "cuda"
    amp_ok = bool(use_amp and dev.type == "cuda")

    path_logits, path_targets, eff_any_targets, qa_logits, qa_targets = [], [], [], [], []
    seg_dice_scores, pred_ctrs, gt_ctrs = [], [], []

    for batch in loader:
        x = batch["image"].to(dev, non_blocking=non_blocking)
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_ok):
            out = model(x)
        path_logits.append(out["pathology_logits"].float().cpu().numpy())
        path_targets.append(batch["pathology_targets"].numpy())
        eff_any_targets.append(batch["effusion_any"].numpy())
        qa_logits.append(out["qa_logits"].float().cpu().numpy())
        qa_targets.append(batch["qa_targets"].numpy())

        has_seg = batch["has_seg"].numpy()
        if np.any(has_seg):
            seg_p = torch.sigmoid(out["seg_logits"].float()).cpu()
            seg_t = batch["seg_masks"]
            ch_m = batch["seg_channel_mask"]
            if seg_p.shape[-2:] != seg_t.shape[-2:]:
                seg_t = torch.nn.functional.interpolate(seg_t, size=seg_p.shape[-2:], mode="nearest")
            for i in range(seg_p.shape[0]):
                if not bool(has_seg[i]):
                    continue
                valid_ch = ch_m[i]
                if not bool(valid_ch.any()):
                    continue
                p_bin = (seg_p[i, valid_ch] >= 0.5).float()
                t_bin = (seg_t[i, valid_ch] >= 0.5).float()
                inter = float((p_bin * t_bin).sum().item())
                denom = float((p_bin.sum() + t_bin.sum()).item())
                if denom > 0:
                    seg_dice_scores.append((2.0 * inter) / denom)
                p_ctr = float(compute_cardiothoracic_ratio(seg_p[i : i + 1]).item())
                t_ctr = float(compute_cardiothoracic_ratio(seg_t[i : i + 1]).item())
                if t_ctr > 0.05:
                    pred_ctrs.append(p_ctr)
                    gt_ctrs.append(t_ctr)

    return {
        "pathology_logits": np.vstack(path_logits),
        "pathology_targets": np.vstack(path_targets),
        "effusion_any_targets": np.concatenate(eff_any_targets),
        "qa_logits": np.vstack(qa_logits),
        "qa_targets": np.vstack(qa_targets),
        "seg_mean_dice": round(float(np.mean(seg_dice_scores)), 4) if seg_dice_scores else None,
        "seg_eval_count": len(seg_dice_scores),
        "ctr_mae": round(float(np.mean(np.abs(np.array(pred_ctrs) - np.array(gt_ctrs)))), 4) if gt_ctrs else None,
    }


def compute_selection_score(val_metrics: Mapping[str, Any], seg_dice: Optional[float]) -> float:
    """Support-gated weighted clinical selection score prioritizing LHI focus classes + segmentation."""
    per_cls = val_metrics.get("per_class") or {}
    if not per_cls:
        return 0.0
    focus = set(LHI_FOCUS_CLASSES)
    num, den = 0.0, 0.0
    for lbl, m in per_cls.items():
        w = 1.5 if lbl in focus else 1.0
        num += w * (float(m["auroc"]) + float(m["auprc"]))
        den += w
    base = num / max(den, 1e-9)
    dice_bonus = 0.35 * float(seg_dice) if seg_dice is not None else 0.0
    return base + dice_bonus


def train_and_evaluate_v2_1(
    manifest_path: Path,
    output_dir: Path,
    image_size: int = 512,
    batch_size: int = 16,
    grad_accum: int = 2,
    grad_checkpointing: bool = False,
    phase1_epochs: int = 2,
    phase2_epochs: int = 18,
    base_lr: float = 1.5e-4,
    device: str = "auto",
    backbone: str = "convnext_tiny",
    pretrained: bool = True,
    use_amp: Optional[bool] = None,
    num_workers: Optional[int] = None,
    patience: int = 6,
    min_val_pos: int = 10,
    export_on_finish: bool = False,
    seed: int = 42,
) -> Path:
    torch.manual_seed(seed)
    np.random.seed(seed)

    hw = _resolve_runtime_hardware(device=device, use_amp=use_amp, num_workers=num_workers)
    eff_device = hw["device"]
    dev = torch.device(eff_device)
    if eff_device == "cpu":
        torch.set_num_threads(8)
    else:
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

    output_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    train_ds = CuratedLHIv21Dataset(manifest_path, ["train"], image_size=image_size, augment=True, seed=seed)
    val_ds = CuratedLHIv21Dataset(manifest_path, ["val"], image_size=image_size, augment=False, seed=seed)
    local_test_ds = CuratedLHIv21Dataset(manifest_path, ["local_test"], image_size=image_size, augment=False, seed=seed)
    ood_ds = CuratedLHIv21Dataset(manifest_path, ["ood_vault"], image_size=image_size, augment=False, seed=seed)

    pos_w = compute_class_pos_weights(train_ds.target_matrix(), min_w=1.0, max_w=6.0)
    sampler = build_balanced_source_sampler(train_ds.records)

    nw = hw["num_workers"]
    eval_nw = min(2, nw)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=nw,
        pin_memory=hw["pin_memory"],
        persistent_workers=bool(nw > 0),
        worker_init_fn=_worker_init_fn if nw > 0 else None,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=eval_nw, pin_memory=hw["pin_memory"])
    local_loader = DataLoader(local_test_ds, batch_size=batch_size, shuffle=False, num_workers=eval_nw if len(local_test_ds) > 0 else 0, pin_memory=hw["pin_memory"])
    ood_loader = DataLoader(ood_ds, batch_size=batch_size, shuffle=False, num_workers=eval_nw if len(ood_ds) > 0 else 0, pin_memory=hw["pin_memory"])

    print(
        f"[V2.1_HARDWARE] device={eff_device} gpu={hw['gpu_name']} ({hw['vram_gb']}GB) "
        f"amp={hw['amp_dtype_name']} img={image_size}px bs={batch_size}x{grad_accum} gc={grad_checkpointing}",
        flush=True,
    )
    print(f"[V2.1_SPLITS] train={len(train_ds)} val={len(val_ds)} local_test={len(local_test_ds)} ood_vault={len(ood_ds)}", flush=True)
    tr_seg_n = sum(1 for r in train_ds.records if r.get("seg_npz_path") and Path(r["seg_npz_path"]).exists())
    va_seg_n = sum(1 for r in val_ds.records if r.get("seg_npz_path") and Path(r["seg_npz_path"]).exists())
    print(f"[V2.1_SEG_CHECK] train_with_seg={tr_seg_n} val_with_seg={va_seg_n}", flush=True)

    model = SpectraLHIV21Net(backbone_name=backbone, pretrained=pretrained, grad_checkpointing=grad_checkpointing).to(dev)
    asl_loss = StrictMaskedAsymmetricLoss(gamma_neg=2.0, gamma_pos=0.0, clip=0.02, pos_weight=pos_w, class_balanced_mean=True).to(dev)
    eff_any_loss = SideAgnosticEffusionLoss(pos_weight=2.0).to(dev)
    qa_loss_fn = StrictMaskedAsymmetricLoss(gamma_neg=2.0, gamma_pos=0.0, clip=0.0, class_balanced_mean=False).to(dev)
    from spectra_lhi_v2.losses_v2 import SegDiceBCELoss

    seg_loss_fn = SegDiceBCELoss().to(dev)
    cam_loss_fn = FocalCAMBoxAlignmentLoss().to(dev)
    mtl_loss = SafeHomoscedasticMultiTaskLoss(n_tasks=5).to(dev)

    scaler = torch.amp.GradScaler("cuda", enabled=hw["use_grad_scaler"])
    ema = ModelEMA(model, decay=0.995)
    ckpt_path = output_dir / "best_v2_1.pt"
    history: List[Dict[str, Any]] = []
    best_score = -1.0
    global_step = 0
    accum_steps = max(1, int(grad_accum))

    def _run_epoch(phase_name: str, ep_idx: int, opt: torch.optim.Optimizer, sched: Optional[Any]) -> float:
        nonlocal global_step
        model.train()
        running = 0.0
        n_b = 0
        total_b = len(train_loader)
        non_blocking = hw["is_cuda"]
        opt.zero_grad(set_to_none=True)

        for b_idx, batch in enumerate(train_loader, 1):
            x = batch["image"].to(dev, non_blocking=non_blocking)
            y_path = batch["pathology_targets"].to(dev, non_blocking=non_blocking)
            y_eff = batch["effusion_any"].to(dev, non_blocking=non_blocking)
            y_qa = batch["qa_targets"].to(dev, non_blocking=non_blocking)
            seg_t = batch["seg_masks"].to(dev, non_blocking=non_blocking)
            has_seg = batch["has_seg"].to(dev, non_blocking=non_blocking)
            seg_ch = batch["seg_channel_mask"].to(dev, non_blocking=non_blocking)
            box_m = batch["box_masks"].to(dev, non_blocking=non_blocking)
            has_box = batch["has_box"].to(dev, non_blocking=non_blocking)

            with torch.amp.autocast(device_type=dev.type, dtype=hw["amp_dtype"], enabled=hw["amp_enabled"]):
                out = model(x)
                l_path = asl_loss(out["pathology_logits"], y_path)
                l_eff = eff_any_loss(out["pathology_logits"], y_eff)
                l_qa = qa_loss_fn(out["qa_logits"], y_qa)
                l_seg = seg_loss_fn(out["seg_logits"], seg_t, has_seg, seg_ch)
                l_cam = cam_loss_fn(out["cam_maps"], box_m, has_box, torch.sigmoid(out["seg_logits"]))
                active = [
                    bool(torch.any((y_path == LABEL_NEGATIVE) | (y_path == LABEL_POSITIVE))),
                    bool(torch.any((y_eff == LABEL_NEGATIVE) | (y_eff == LABEL_POSITIVE))),
                    bool(torch.any((y_qa == LABEL_NEGATIVE) | (y_qa == LABEL_POSITIVE))),
                    bool(torch.any(has_seg)),
                    bool(torch.any(has_box)),
                ]
                total = mtl_loss([l_path, l_eff, l_qa, l_seg, l_cam], active_mask=active) / float(accum_steps)

            if hw["use_grad_scaler"]:
                scaler.scale(total).backward()
            else:
                total.backward()

            if (b_idx % accum_steps == 0) or (b_idx == total_b):
                if hw["use_grad_scaler"]:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(mtl_loss.parameters()), max_norm=1.0)
                if hw["use_grad_scaler"]:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
                eff_decay = min(0.995, (1.0 + global_step) / (10.0 + global_step))
                ema.update(model, step_decay=eff_decay)

            running += float(total.detach().item() * accum_steps)
            n_b += 1
            if b_idx % max(1, total_b // 4) == 0 or b_idx == total_b:
                print(
                    f"[{phase_name} Ep {ep_idx}] {b_idx}/{total_b} loss={running/n_b:.4f}",
                    flush=True,
                )
        if sched is not None:
            sched.step()
        return running / max(1, n_b)

    def _eval_and_save(phase_name: str, ep_idx: int, train_loss: float) -> bool:
        nonlocal best_score
        val_raw = infer_dataset_v2_1(ema.ema_model, val_loader, device=eff_device, use_amp=hw["amp_enabled"], amp_dtype=hw["amp_dtype"])
        val_probs = _sigmoid(val_raw["pathology_logits"])
        m = compute_detailed_classification_metrics(val_probs, val_raw["pathology_targets"], PATHOLOGY_LABELS, min_positives=min_val_pos)
        if not m["per_class"]:
            m = compute_detailed_classification_metrics(val_probs, val_raw["pathology_targets"], PATHOLOGY_LABELS, min_positives=1)
        m["seg_mean_dice"] = val_raw["seg_mean_dice"]
        sel_score = compute_selection_score(m, m["seg_mean_dice"])
        history.append({"phase": phase_name, "epoch": ep_idx, "train_loss": round(train_loss, 5), "sel_score": round(sel_score, 4), "val": m})
        print(f"[EVAL {phase_name} Ep {ep_idx}] macro_auroc={m['macro_auroc']:.4f} sel={sel_score:.4f} dice={m['seg_mean_dice']}", flush=True)
        improved = sel_score >= best_score
        if improved:
            best_score = sel_score
            torch.save(
                {
                    "ema_state_dict": {k: v.detach().cpu() for k, v in ema.ema_model.state_dict().items()},
                    "val_metrics": m,
                    "backbone": backbone,
                    "image_size": int(image_size),
                    "pathology_labels": list(PATHOLOGY_LABELS),
                    "qa_labels": list(QA_LABELS),
                },
                ckpt_path,
            )
        return improved

    model.set_phase_1_freeze()
    opt_p1 = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad] + list(mtl_loss.parameters()), lr=base_lr * 2.5, weight_decay=1e-4)
    for ep in range(1, max(1, phase1_epochs) + 1):
        _eval_and_save("Phase1_Frozen", ep, _run_epoch("Phase1_Frozen", ep, opt_p1, None))

    p_groups = model.set_phase_2_param_groups(base_lr=base_lr, decay=0.75)
    p_groups.append({"params": list(mtl_loss.parameters()), "lr": base_lr})
    opt_p2 = torch.optim.AdamW(p_groups, weight_decay=1e-4)
    sched_p2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p2, T_max=max(1, phase2_epochs))
    no_improve = 0
    for ep in range(1, max(1, phase2_epochs) + 1):
        tr_l = _run_epoch("Phase2_Unfrozen", ep, opt_p2, sched_p2)
        if _eval_and_save("Phase2_Unfrozen", ep, tr_l):
            no_improve = 0
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                print(f"[EARLY_STOP] No improvement for {patience} epochs.", flush=True)
                break

    best_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    best_model = SpectraLHIV21Net(backbone_name=str(best_ckpt.get("backbone", backbone)), pretrained=False, grad_checkpointing=False).to(dev).eval()
    best_model.load_state_dict(best_ckpt["ema_state_dict"])

    val_out = infer_dataset_v2_1(best_model, val_loader, device=eff_device, use_amp=hw["amp_enabled"], amp_dtype=hw["amp_dtype"])
    local_out = infer_dataset_v2_1(best_model, local_loader, device=eff_device, use_amp=hw["amp_enabled"], amp_dtype=hw["amp_dtype"]) if len(local_test_ds) > 0 else None
    ood_out = infer_dataset_v2_1(best_model, ood_loader, device=eff_device, use_amp=hw["amp_enabled"], amp_dtype=hw["amp_dtype"]) if len(ood_ds) > 0 else None

    val_sources = [r.get("source", "Unknown") for r in val_ds.records]
    cal_bench = fit_stratified_vector_platt(val_out["pathology_logits"], val_out["pathology_targets"], sources=val_sources)
    vec_cal = cal_bench["calibrator"]
    np.savez_compressed(
        output_dir / "calibrator_v2_1.npz",
        scales=vec_cal.scales,
        biases=vec_cal.biases,
        temperature=np.array([cal_bench["temperature_scaling"]["T"]], dtype=np.float64),
        labels=np.array(PATHOLOGY_LABELS),
    )

    val_probs_cal = vec_cal.transform_probs(val_out["pathology_logits"])
    val_metrics_final = compute_detailed_classification_metrics(val_probs_cal, val_out["pathology_targets"], PATHOLOGY_LABELS, min_positives=2)
    val_metrics_final["qa"] = compute_detailed_classification_metrics(_sigmoid(val_out["qa_logits"]), val_out["qa_targets"], QA_LABELS, min_positives=2)
    val_metrics_final["seg_mean_dice"] = val_out["seg_mean_dice"]
    val_metrics_final["ctr_mae"] = val_out["ctr_mae"]

    vindr_idx_arr = np.array([i for i, s in enumerate(val_sources) if s == "VinDr_CXR"], dtype=np.int64)
    vindr_val_metrics: Dict[str, Any] = {}
    if len(vindr_idx_arr) >= 10:
        vindr_val_metrics = compute_detailed_classification_metrics(
            val_probs_cal[vindr_idx_arr],
            val_out["pathology_targets"][vindr_idx_arr],
            PATHOLOGY_LABELS,
            min_positives=2,
        )

    local_metrics: Dict[str, Any] = {}
    if local_out is not None:
        lp_cal = vec_cal.transform_probs(local_out["pathology_logits"])
        local_metrics = compute_detailed_classification_metrics(lp_cal, local_out["pathology_targets"], PATHOLOGY_LABELS, min_positives=2)
        local_metrics["ece10_after_platt"] = round(compute_ece(lp_cal, local_out["pathology_targets"]), 5)

    ood_metrics: Dict[str, Any] = {}
    if ood_out is not None:
        op_cal = vec_cal.transform_probs(ood_out["pathology_logits"])
        ood_metrics = compute_detailed_classification_metrics(op_cal, ood_out["pathology_targets"], PATHOLOGY_LABELS, min_positives=2)
        ood_metrics["ece10_after_platt"] = round(compute_ece(op_cal, ood_out["pathology_targets"]), 5)

    best_model_cpu = best_model.cpu().eval()
    export_info: Dict[str, Any] = {
        "passed": False,
        "deferred_to_release_gate": not export_on_finish,
        "checkpoint_path": str(ckpt_path),
    }
    if export_on_finish:
        sample_x = torch.stack([val_ds[i]["image"] for i in range(min(2, len(val_ds)))], dim=0).cpu()
        ts_path = export_torchscript_v2_1(best_model_cpu, sample_x[:1], output_dir / "spectra_lhi_v2_1.ts")
        onnx_path, export_notes = try_export_onnx_v2_1(best_model_cpu, sample_x[:1], output_dir)
        eq_report = verify_export_equivalence_v2_1(best_model_cpu, ts_path, sample_x)
        export_info = {
            "passed": eq_report.passed,
            "max_abs_prob_diff": eq_report.max_abs_prob_diff,
            "ctr_max_abs_diff": eq_report.ctr_max_abs_diff,
            "cam_min_spearman": eq_report.cam_min_spearman,
            "optional_notes": export_notes,
            "torchscript_path": str(ts_path),
            "onnx_path": str(onnx_path) if onnx_path is not None else None,
            "checkpoint_path": str(ckpt_path),
        }

    tb_idx = PATHOLOGY_LABELS.index("TB_ACT_INFILTRATE")
    val_tb_valid = (val_out["pathology_targets"][:, tb_idx] == 0) | (val_out["pathology_targets"][:, tb_idx] == 1)
    pi_val = float(np.mean(val_out["pathology_targets"][val_tb_valid, tb_idx])) if np.any(val_tb_valid) else 0.35
    pi_val = min(max(pi_val, 0.01), 0.99)
    val_meta = val_ds.metadata_list()

    report = {
        "schema_version": "spectra-v2.1",
        "training_runtime_sec": round(time.time() - t_start, 2),
        "hardware": {
            "device": eff_device,
            "gpu_name": hw["gpu_name"],
            "vram_gb": hw["vram_gb"],
            "amp_dtype": hw["amp_dtype_name"],
            "backbone": backbone,
            "image_size": image_size,
            "batch_size": batch_size,
            "grad_accum": accum_steps,
            "grad_checkpointing": grad_checkpointing,
        },
        "dataset_splits": {"train": len(train_ds), "val": len(val_ds), "local_test": len(local_test_ds), "ood_vault": len(ood_ds)},
        "training_history": history,
        "calibration_comparison_val": {
            "uncalibrated": cal_bench["uncalibrated"],
            "temperature_scaling": cal_bench["temperature_scaling"],
            "vector_platt_scaling": cal_bench["vector_platt_scaling"],
            "normal_fibrosis_median_pct": cal_bench["normal_fibrosis_median_pct"],
        },
        "id_val_metrics": val_metrics_final,
        "vindr_val_metrics": vindr_val_metrics,
        "local_test_metrics": local_metrics,
        "ood_vault_metrics": ood_metrics,
        "subgroup_fairness_val_tb": {
            "by_view": audit_subgroup_fairness(val_probs_cal[:, tb_idx], val_out["pathology_targets"][:, tb_idx], [m["view_position"] for m in val_meta]),
            "by_source": audit_subgroup_fairness(val_probs_cal[:, tb_idx], val_out["pathology_targets"][:, tb_idx], [m["source"] for m in val_meta]),
        },
        "bayes_prior_odds_shift_tb": {"pi_val": round(pi_val, 4), "settings": get_lhi_setting_post_test_probs(0.50, pi_val)},
        "export_equivalence": export_info,
    }
    report_path = output_dir / "training_report_v2_1.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Saved v2.1 training report -> {report_path}")
    return report_path


def run_smoke_test_v2_1(output_dir: Optional[Path] = None) -> Path:
    """Fast CPU smoke verification over synthetic curated manifest."""
    from spectra_lhi_v2.prepare_real_dataset import _build_montgomery_6mask_npz

    work = output_dir or Path(tempfile.mkdtemp(prefix="spectra_v2_1_smoke_"))
    cur = work / "curated"
    img_dir = cur / "images"
    seg_dir = cur / "seg"
    box_dir = cur / "box"
    img_dir.mkdir(parents=True, exist_ok=True)
    seg_dir.mkdir(parents=True, exist_ok=True)
    box_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    sz = 128
    yy, xx = np.mgrid[0:sz, 0:sz]
    splits = ["train"] * 12 + ["val"] * 8 + ["local_test"] * 4 + ["ood_vault"] * 4
    for i, sp in enumerate(splits):
        img = np.full((sz, sz), 38, dtype=np.uint8)
        r_l = ((xx - 0.32 * sz) / (0.16 * sz)) ** 2 + ((yy - 0.48 * sz) / (0.30 * sz)) ** 2 <= 1.0
        l_l = ((xx - 0.68 * sz) / (0.16 * sz)) ** 2 + ((yy - 0.48 * sz) / (0.30 * sz)) ** 2 <= 1.0
        hrt = ((xx - 0.56 * sz) / (0.14 * sz)) ** 2 + ((yy - 0.62 * sz) / (0.16 * sz)) ** 2 <= 1.0
        img[r_l | l_l] = 65
        img[hrt] = 190

        targets = {lbl: LABEL_NEGATIVE for lbl in PATHOLOGY_LABELS}
        for q in QA_LABELS:
            targets[q] = LABEL_NEGATIVE
        eff_any = LABEL_NEGATIVE

        # Inject focal signal on even samples
        box_arr = np.zeros((len(PATHOLOGY_LABELS), sz // 8, sz // 8), dtype=np.float32)
        has_b = np.zeros(len(PATHOLOGY_LABELS), dtype=np.bool_)
        if i % 2 == 0:
            lesion = ((xx - 0.30 * sz) ** 2 + (yy - 0.28 * sz) ** 2) <= (0.08 * sz) ** 2
            img[lesion] = 225
            targets["TB_ACT_INFILTRATE"] = LABEL_POSITIVE
            targets["TB_ACT_CAVITATION"] = LABEL_POSITIVE if i % 4 == 0 else LABEL_NEGATIVE
            targets["CA_MASS"] = LABEL_POSITIVE if i % 4 == 2 else LABEL_NEGATIVE
            targets["TB_INACT_FIBROSIS"] = LABEL_UNANNOTATED
            eff_any = LABEL_POSITIVE if i % 4 == 0 else LABEL_NEGATIVE
            if i % 4 == 0:
                targets["PLEURA_EFFUSION_RIGHT"] = -1
                targets["PLEURA_EFFUSION_LEFT"] = -1
            box_arr[0, 3:7, 3:7] = 1.0
            has_b[0] = True

        img_p = img_dir / f"s_{i:03d}.png"
        cv2.imwrite(str(img_p), img)

        seg_p = seg_dir / f"s_{i:03d}.npz"
        masks = np.zeros((len(SEG_ANATOMICAL_MASKS), sz // 4, sz // 4), dtype=np.float32)
        sy, sx = np.mgrid[0 : sz // 4, 0 : sz // 4]
        masks[0] = (((sx - 0.32 * (sz // 4)) / (0.16 * (sz // 4))) ** 2 + ((sy - 0.48 * (sz // 4)) / (0.30 * (sz // 4))) ** 2 <= 1.0).astype(np.float32)
        masks[1] = (((sx - 0.68 * (sz // 4)) / (0.16 * (sz // 4))) ** 2 + ((sy - 0.48 * (sz // 4)) / (0.30 * (sz // 4))) ** 2 <= 1.0).astype(np.float32)
        masks[2] = (((sx - 0.56 * (sz // 4)) / (0.14 * (sz // 4))) ** 2 + ((sy - 0.62 * (sz // 4)) / (0.16 * (sz // 4))) ** 2 <= 1.0).astype(np.float32)
        ch_v = np.array([True, True, True, False, False, False], dtype=np.bool_)
        np.savez_compressed(seg_p, masks=masks, channel_valid=ch_v)

        box_p = box_dir / f"s_{i:03d}.npz"
        np.savez_compressed(box_p, box_masks=box_arr, has_box=has_b)

        rows.append(
            {
                "sample_id": f"smoke_{i:03d}",
                "image_path": str(img_p),
                "seg_npz_path": str(seg_p),
                "box_npz_path": str(box_p) if np.any(has_b) else None,
                "source": "Smoke_Multi",
                "hospital_site": "Smoke_Hosp",
                "split": sp,
                "patient_id": f"p_{i}",
                "cluster_id": i,
                "age_years": 45,
                "sex": "M" if i % 2 == 0 else "F",
                "view_position": "PA",
                "targets": targets,
                "effusion_any": eff_any,
            }
        )

    man_p = cur / "manifest_v2_1.jsonl"
    man_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return train_and_evaluate_v2_1(
        manifest_path=man_p,
        output_dir=work / "artifacts",
        image_size=128,
        batch_size=4,
        grad_accum=1,
        grad_checkpointing=False,
        phase1_epochs=1,
        phase2_epochs=1,
        base_lr=3e-4,
        device="cpu",
        backbone="convnext_tiny",
        pretrained=False,
        min_val_pos=1,
        export_on_finish=True,
    )


def _main() -> None:
    parser = argparse.ArgumentParser(description="Train SPECTRA-LHI v2.1 on Curated Multi-Source Dataset")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--manifest", type=Path, default=_V2_1_DIR / "data_curated_v2_1" / "manifest_v2_1.jsonl")
    parser.add_argument("--output-dir", type=Path, default=_V2_ROOT / "artifacts_v2_1_512_convnext_tiny")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--phase1-epochs", type=int, default=2)
    parser.add_argument("--phase2-epochs", type=int, default=18)
    parser.add_argument("--base-lr", type=float, default=1.5e-4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--backbone", type=str, default="convnext_tiny", choices=["convnext_tiny", "convnext_small"])
    parser.add_argument("--num-workers", type=int, default=-1)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--min-val-pos", type=int, default=15)
    parser.add_argument("--export-ts", action="store_true", help="Export TorchScript right away (recommended to use evaluate_v2_1_gate.py --export-on-pass instead)")
    args = parser.parse_args()

    if args.smoke_test:
        rep = run_smoke_test_v2_1()
        print(json.dumps({"status": "V2_1_SMOKE_PASSED", "report": str(rep)}, indent=2))
        return

    train_and_evaluate_v2_1(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        grad_checkpointing=args.grad_checkpointing,
        phase1_epochs=args.phase1_epochs,
        phase2_epochs=args.phase2_epochs,
        base_lr=args.base_lr,
        device=args.device,
        backbone=args.backbone,
        pretrained=True,
        use_amp=False if args.no_amp else None,
        num_workers=args.num_workers,
        patience=args.patience,
        min_val_pos=args.min_val_pos,
        export_on_finish=args.export_ts,
    )


if __name__ == "__main__":
    _main()
