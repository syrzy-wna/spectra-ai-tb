"""SPECTRA-LHI v2 Full Real Multi-Source Clinical Training, Calibration, OOD & Fairness Pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
import torch
from torch.utils.data import DataLoader, Dataset

if __package__ in (None, ""):
    import importlib.util
    import sys

    _pkg_dir = Path(__file__).resolve().parent
    _spec = importlib.util.spec_from_file_location(
        "spectra_lhi_v2",
        str(_pkg_dir / "__init__.py"),
        submodule_search_locations=[str(_pkg_dir)],
    )
    if _spec and _spec.loader and "spectra_lhi_v2" not in sys.modules:
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules["spectra_lhi_v2"] = _mod
        _spec.loader.exec_module(_mod)
    __package__ = "spectra_lhi_v2"

from .calibrate_bayes import (
    _sigmoid,
    audit_subgroup_fairness,
    compare_calibration_methods,
    compute_ece,
    get_lhi_setting_post_test_probs,
)
from .dicom_windowing_and_cr_restore import SafeCXRAugmentor, build_3ch_radiological_tensor
from .export_verify import export_torchscript, try_export_onnx_and_litert, verify_export_equivalence
from .losses_v2 import (
    CAMBoxAlignmentLoss,
    HomoscedasticMultiTaskLoss,
    MaskedAsymmetricLoss,
    SegDiceBCELoss,
)
from .model_v2 import ModelEMA, SpectraLHIV2Net, compute_cardiothoracic_ratio
from .ontology_v2 import (
    LABEL_NEGATIVE,
    LABEL_POSITIVE,
    LABEL_UNANNOTATED,
    PATHOLOGY_LABELS,
    QA_LABELS,
    SEG_ANATOMICAL_MASKS,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def _age_bucket(age_years: Optional[Any]) -> str:
    if age_years is None:
        return "Unknown"
    try:
        age = int(float(age_years))
    except Exception:
        return "Unknown"
    if age < 18:
        return "Pediatric_<18"
    if age < 60:
        return "Adult_18_59"
    return "Elderly_60+"


class CuratedLHIv2Dataset(Dataset):
    """Streaming multi-task clinical CXR dataset backed by `data_curated/manifest.jsonl`."""

    def __init__(
        self,
        manifest_path: Path,
        splits: Sequence[str],
        image_size: int = 224,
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
            SafeCXRAugmentor(
                max_rotate_deg=7.0,
                max_shift_frac=0.05,
                max_scale_delta=0.06,
                ecg_lead_prob=0.0,  # Managed explicitly below so QA_EXTRAPULM_ARTIFACTS label stays exact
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
        """Reset worker-local RNG state cleanly when PyTorch DataLoader spawns multiple workers."""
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

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.records[idx]
        raw_gray = cv2.imread(str(rec["image_path"]), cv2.IMREAD_GRAYSCALE)
        if raw_gray is None:
            raw_gray = np.zeros((self.image_size, self.image_size), dtype=np.uint8)

        # Build 3-channel radiological windowing tensor in [0, 1]
        chw = build_3ch_radiological_tensor(raw_gray.astype(np.float32), target_size=self.image_size, is_monitor_photo=False)

        targets_dict: Dict[str, int] = rec.get("targets") or {}
        path_y = np.array([int(targets_dict.get(k, LABEL_UNANNOTATED)) for k in PATHOLOGY_LABELS], dtype=np.int64)
        qa_y = np.array([int(targets_dict.get(k, LABEL_UNANNOTATED)) for k in QA_LABELS], dtype=np.int64)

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

            chw, warped_masks = self.augmentor(chw, masks=combined_masks)
            if warped_masks is not None:
                seg_masks = warped_masks[:n_seg]
                box_masks_at_seg = warped_masks[n_seg:]

            # Explicitly inject synthetic radiopaque ECG wire on random subset & annotate QA artifact flag
            if float(self.rng.random()) < self.ecg_synth_prob:
                specs = self.augmentor._sample_ecg_specs(self.image_size, self.image_size)
                for c in range(chw.shape[0]):
                    chw[c] = self.augmentor._inject_synthetic_ecg_leads(chw[c], specs)
                qa_y[list(QA_LABELS).index("QA_EXTRAPULM_ARTIFACTS")] = LABEL_POSITIVE

        # Downsample box_masks to CAM spatial resolution (H/8, W/8)
        box_masks = np.zeros((n_path, self.cam_size, self.cam_size), dtype=np.float32)
        for c in range(n_path):
            if has_box[c]:
                box_masks[c] = (
                    cv2.resize(box_masks_at_seg[c], (self.cam_size, self.cam_size), interpolation=cv2.INTER_AREA) > 0.25
                ).astype(np.float32)
                if not np.any(box_masks[c] > 0):
                    has_box[c] = False

        # ImageNet standardization matching pretrained ConvNeXt backbone
        chw = ((chw - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)

        return {
            "image": torch.from_numpy(chw),
            "pathology_targets": torch.from_numpy(path_y),
            "qa_targets": torch.from_numpy(qa_y),
            "seg_masks": torch.from_numpy(seg_masks),
            "has_seg": torch.tensor(has_seg, dtype=torch.bool),
            "seg_channel_mask": torch.from_numpy(seg_ch_valid),
            "box_masks": torch.from_numpy(box_masks),
            "has_box": torch.from_numpy(has_box),
        }


def _worker_init_fn(worker_id: int) -> None:
    """Reseed NumPy and dataset RNG uniquely inside each DataLoader worker process."""
    info = torch.utils.data.get_worker_info()
    base_seed = int(torch.initial_seed() % (2**31 - 1))
    np.random.seed(base_seed + int(worker_id))
    if info is not None and hasattr(info.dataset, "reseed"):
        info.dataset.reseed(worker_id)


def _resolve_runtime_hardware(
    device: str = "auto",
    use_amp: Optional[bool] = None,
    num_workers: Optional[int] = None,
) -> Dict[str, Any]:
    """Select GPU/CPU device, optimal AMP dtype (BF16 on L4/A100 vs FP16+GradScaler on T4), and DataLoader workers."""
    import os

    req = (device or "auto").strip().lower()
    if req == "auto":
        dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        dev_str = req
        if dev_str.startswith("cuda") and not torch.cuda.is_available():
            print("[WARN] CUDA requested but unavailable; falling back cleanly to CPU.")
            dev_str = "cpu"

    is_cuda = dev_str.startswith("cuda")
    amp_enabled = bool(is_cuda if use_amp is None else (use_amp and is_cuda))
    amp_dtype = torch.float32
    gpu_name = "CPU"
    vram_gb = 0.0
    if is_cuda:
        idx = torch.device(dev_str).index or 0
        gpu_name = torch.cuda.get_device_name(idx)
        vram_gb = round(torch.cuda.get_device_properties(idx).total_memory / (1024**3), 2)
        if amp_enabled:
            major, _ = torch.cuda.get_device_capability(idx)
            bf16_ok = bool(major >= 8 and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
            amp_dtype = torch.bfloat16 if bf16_ok else torch.float16

    if num_workers is None or int(num_workers) < 0:
        cpu_cnt = os.cpu_count() or 2
        eff_workers = min(4, max(2, cpu_cnt // 2)) if is_cuda else 0
    else:
        eff_workers = int(num_workers)

    return {
        "device": dev_str,
        "is_cuda": is_cuda,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "amp_enabled": amp_enabled,
        "amp_dtype": amp_dtype,
        "amp_dtype_name": str(amp_dtype).replace("torch.", ""),
        "use_grad_scaler": bool(amp_enabled and amp_dtype == torch.float16),
        "num_workers": eff_workers,
        "pin_memory": is_cuda,
    }


@torch.no_grad()
def infer_dataset(
    model: torch.nn.Module,
    loader: DataLoader,
    device: str = "cpu",
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
) -> Dict[str, Any]:
    """Collect logits, pathology/QA targets, and anatomical segmentation predictions."""
    model.eval()
    dev = torch.device(device)
    non_blocking = dev.type == "cuda"
    amp_ok = bool(use_amp and dev.type == "cuda")
    path_logits: List[np.ndarray] = []
    path_targets: List[np.ndarray] = []
    qa_logits: List[np.ndarray] = []
    qa_targets: List[np.ndarray] = []
    seg_dice_scores: List[float] = []
    pred_ctrs: List[float] = []
    gt_ctrs: List[float] = []

    for batch in loader:
        x = batch["image"].to(dev, non_blocking=non_blocking)
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_ok):
            out = model(x)
        path_logits.append(out["pathology_logits"].float().cpu().numpy())
        path_targets.append(batch["pathology_targets"].numpy())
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

    res: Dict[str, Any] = {
        "pathology_logits": np.vstack(path_logits),
        "pathology_targets": np.vstack(path_targets),
        "qa_logits": np.vstack(qa_logits),
        "qa_targets": np.vstack(qa_targets),
        "seg_mean_dice": round(float(np.mean(seg_dice_scores)), 4) if seg_dice_scores else None,
        "seg_eval_count": len(seg_dice_scores),
        "ctr_mae": round(float(np.mean(np.abs(np.array(pred_ctrs) - np.array(gt_ctrs)))), 4) if gt_ctrs else None,
    }
    return res


def compute_detailed_classification_metrics(
    probs: np.ndarray,
    targets: np.ndarray,
    label_names: Sequence[str],
    min_positives: int = 2,
) -> Dict[str, Any]:
    """Compute per-class AUROC, AUPRC & Sensitivity@95%Specificity strictly over {0, 1} labels."""
    per_class: Dict[str, Dict[str, Any]] = {}
    aurocs: List[float] = []
    auprcs: List[float] = []
    sens_vals: List[float] = []

    for c, name in enumerate(label_names):
        valid = (targets[:, c] == LABEL_NEGATIVE) | (targets[:, c] == LABEL_POSITIVE)
        if not np.any(valid):
            continue
        yt = targets[valid, c]
        yp = probs[valid, c]
        n_pos = int(np.sum(yt == 1))
        n_neg = int(np.sum(yt == 0))
        if n_pos < min_positives or n_neg < min_positives:
            continue
        auc = float(roc_auc_score(yt, yp))
        ap = float(average_precision_score(yt, yp))
        fpr, tpr, _ = roc_curve(yt, yp)
        elig = tpr[fpr <= 0.05]
        s95 = float(np.max(elig)) if len(elig) > 0 else 0.0
        aurocs.append(auc)
        auprcs.append(ap)
        sens_vals.append(s95)
        per_class[name] = {
            "n_total": int(len(yt)),
            "n_pos": n_pos,
            "auroc": round(auc, 4),
            "auprc": round(ap, 4),
            "sens_at_95spec": round(s95, 4),
        }

    return {
        "macro_auroc": round(float(np.mean(aurocs)), 4) if aurocs else 0.0,
        "macro_auprc": round(float(np.mean(auprcs)), 4) if auprcs else 0.0,
        "mean_sens_at_95spec": round(float(np.mean(sens_vals)), 4) if sens_vals else 0.0,
        "evaluated_classes": len(per_class),
        "per_class": per_class,
    }


def train_and_evaluate_real_v2(
    manifest_path: Path,
    output_dir: Path,
    image_size: int = 224,
    batch_size: int = 16,
    phase1_epochs: int = 1,
    phase2_epochs: int = 2,
    base_lr: float = 2e-4,
    device: str = "auto",
    backbone: str = "convnext_tiny",
    use_amp: Optional[bool] = None,
    num_workers: Optional[int] = None,
    patience: int = 5,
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

    train_ds = CuratedLHIv2Dataset(manifest_path, ["train"], image_size=image_size, augment=True, seed=seed)
    val_ds = CuratedLHIv2Dataset(manifest_path, ["val"], image_size=image_size, augment=False, seed=seed)
    local_test_ds = CuratedLHIv2Dataset(manifest_path, ["local_test"], image_size=image_size, augment=False, seed=seed)
    ood_ds = CuratedLHIv2Dataset(manifest_path, ["ood_vault"], image_size=image_size, augment=False, seed=seed)

    print(
        f"[HARDWARE] device={eff_device} gpu={hw['gpu_name']} ({hw['vram_gb']} GB) "
        f"amp={hw['amp_enabled']} ({hw['amp_dtype_name']}) workers={hw['num_workers']} "
        f"backbone={backbone} img={image_size}px bs={batch_size}",
        flush=True,
    )
    print(
        f"[TRAIN_REAL] Dataset splits -> train={len(train_ds)}, val={len(val_ds)}, "
        f"local_test={len(local_test_ds)}, ood_vault={len(ood_ds)}",
        flush=True,
    )

    nw = hw["num_workers"]
    eval_nw = min(2, nw)
    w_init = _worker_init_fn if nw > 0 else None
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=nw,
        pin_memory=hw["pin_memory"],
        persistent_workers=bool(nw > 0),
        worker_init_fn=w_init,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=eval_nw,
        pin_memory=hw["pin_memory"],
        worker_init_fn=_worker_init_fn if eval_nw > 0 else None,
    )
    local_loader = DataLoader(
        local_test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=eval_nw if len(local_test_ds) > 0 else 0,
        pin_memory=hw["pin_memory"],
    )
    ood_loader = DataLoader(
        ood_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=eval_nw if len(ood_ds) > 0 else 0,
        pin_memory=hw["pin_memory"],
    )

    print(f"[TRAIN_REAL] Loading ImageNet-pretrained {backbone} backbone...")
    model = SpectraLHIV2Net(backbone_name=backbone, pretrained=True).to(dev)

    asl_loss = MaskedAsymmetricLoss(gamma_neg=4.0, gamma_pos=0.0, clip=0.05).to(dev)
    qa_loss_fn = MaskedAsymmetricLoss(gamma_neg=2.0, gamma_pos=0.0, clip=0.0).to(dev)
    seg_loss_fn = SegDiceBCELoss().to(dev)
    cam_loss_fn = CAMBoxAlignmentLoss().to(dev)
    mtl_loss = HomoscedasticMultiTaskLoss(n_tasks=4).to(dev)

    scaler = torch.amp.GradScaler("cuda", enabled=hw["use_grad_scaler"])
    ema = ModelEMA(model, decay=0.995)
    ckpt_path = output_dir / "best_v2.pt"
    history: List[Dict[str, Any]] = []
    best_score = -1.0
    global_step = 0

    def _run_one_epoch(
        phase_name: str,
        ep_idx: int,
        opt: torch.optim.Optimizer,
        sched: Optional[Any],
    ) -> float:
        nonlocal global_step
        model.train()
        running = 0.0
        n_b = 0
        t_ep = time.time()
        total_b = len(train_loader)
        non_blocking = hw["is_cuda"]
        for b_idx, batch in enumerate(train_loader, 1):
            x = batch["image"].to(dev, non_blocking=non_blocking)
            y_path = batch["pathology_targets"].to(dev, non_blocking=non_blocking)
            y_qa = batch["qa_targets"].to(dev, non_blocking=non_blocking)
            seg_t = batch["seg_masks"].to(dev, non_blocking=non_blocking)
            has_seg = batch["has_seg"].to(dev, non_blocking=non_blocking)
            seg_ch_mask = batch["seg_channel_mask"].to(dev, non_blocking=non_blocking)
            box_m = batch["box_masks"].to(dev, non_blocking=non_blocking)
            has_box = batch["has_box"].to(dev, non_blocking=non_blocking)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=hw["amp_dtype"], enabled=hw["amp_enabled"]):
                out = model(x)
                l_path = asl_loss(out["pathology_logits"], y_path)
                l_qa = qa_loss_fn(out["qa_logits"], y_qa)
                l_seg = seg_loss_fn(out["seg_logits"], seg_t, has_seg, seg_ch_mask)
                l_cam = cam_loss_fn(out["cam_maps"], box_m, has_box)
                active_tasks = [
                    bool(torch.any((y_path == LABEL_NEGATIVE) | (y_path == LABEL_POSITIVE))),
                    bool(torch.any((y_qa == LABEL_NEGATIVE) | (y_qa == LABEL_POSITIVE))),
                    bool(torch.any(has_seg)),
                    bool(torch.any(has_box)),
                ]
                total = mtl_loss([l_path, l_qa, l_seg, l_cam], active_mask=active_tasks)

            if hw["use_grad_scaler"]:
                scaler.scale(total).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(mtl_loss.parameters()), max_norm=1.0)
                scaler.step(opt)
                scaler.update()
            else:
                total.backward()
                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(mtl_loss.parameters()), max_norm=1.0)
                opt.step()

            global_step += 1
            eff_decay = min(0.995, (1.0 + global_step) / (10.0 + global_step))
            ema.update(model, step_decay=eff_decay)
            running += float(total.detach().item())
            n_b += 1

            if b_idx % max(1, total_b // 4) == 0 or b_idx == total_b:
                print(
                    f"[{phase_name} Ep {ep_idx}] batch {b_idx}/{total_b} "
                    f"loss={running/n_b:.4f} (path={float(l_path.detach().item()):.3f}, "
                    f"qa={float(l_qa.detach().item()):.3f}, seg={float(l_seg.detach().item()):.3f}, "
                    f"cam={float(l_cam.detach().item()):.3f}) elapsed={time.time()-t_ep:.1f}s",
                    flush=True,
                )

        if sched is not None:
            sched.step()
        return running / max(1, n_b)

    def _eval_and_maybe_save(phase_name: str, ep_idx: int, train_loss: float) -> bool:
        nonlocal best_score
        val_raw = infer_dataset(
            ema.ema_model,
            val_loader,
            device=eff_device,
            use_amp=hw["amp_enabled"],
            amp_dtype=hw["amp_dtype"],
        )
        val_probs = _sigmoid(val_raw["pathology_logits"])
        m = compute_detailed_classification_metrics(
            val_probs, val_raw["pathology_targets"], PATHOLOGY_LABELS, min_positives=2
        )
        m["seg_mean_dice"] = val_raw["seg_mean_dice"]
        history.append({"phase": phase_name, "epoch": ep_idx, "train_loss": round(train_loss, 5), "val": m})
        print(
            f"[EVAL {phase_name} Ep {ep_idx}] val_macro_auroc={m['macro_auroc']:.4f} "
            f"val_macro_auprc={m['macro_auprc']:.4f} sens@95spec={m['mean_sens_at_95spec']:.4f} "
            f"seg_dice={m['seg_mean_dice']}",
            flush=True,
        )
        score = m["macro_auroc"] + m["macro_auprc"]
        improved = score >= best_score
        if improved:
            best_score = score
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

    # Phase 1: Frozen backbone warmup
    model.set_phase_1_freeze()
    opt_p1 = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad] + list(mtl_loss.parameters()),
        lr=base_lr * 2.5,
        weight_decay=1e-4,
    )
    for ep in range(1, phase1_epochs + 1):
        tr_l = _run_one_epoch("Phase1_Frozen", ep, opt_p1, None)
        _eval_and_maybe_save("Phase1_Frozen", ep, tr_l)

    # Phase 2: Gradual unfreezing with Layer-wise LR decay + CosineAnnealingLR + EarlyStopping
    p_groups = model.set_phase_2_param_groups(base_lr=base_lr, decay=0.75)
    p_groups.append({"params": list(mtl_loss.parameters()), "lr": base_lr})
    opt_p2 = torch.optim.AdamW(p_groups, weight_decay=1e-4)
    sched_p2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p2, T_max=max(1, phase2_epochs))
    no_improve = 0
    for ep in range(1, phase2_epochs + 1):
        tr_l = _run_one_epoch("Phase2_Unfrozen", ep, opt_p2, sched_p2)
        if _eval_and_maybe_save("Phase2_Unfrozen", ep, tr_l):
            no_improve = 0
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                print(f"[EARLY_STOP] No val (AUROC+AUPRC) improvement for {patience} Phase-2 epochs.", flush=True)
                break

    # Load best EMA weights for full clinical evaluation suite
    best_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    best_backbone = str(best_ckpt.get("backbone", backbone))
    best_model = SpectraLHIV2Net(backbone_name=best_backbone, pretrained=False).to(dev).eval()
    best_model.load_state_dict(best_ckpt["ema_state_dict"])

    print("[CALIBRATE] Collecting ID Val, Local Test & Leave-Hospital-Out OOD logits...")
    val_out = infer_dataset(best_model, val_loader, device=eff_device, use_amp=hw["amp_enabled"], amp_dtype=hw["amp_dtype"])
    local_out = (
        infer_dataset(best_model, local_loader, device=eff_device, use_amp=hw["amp_enabled"], amp_dtype=hw["amp_dtype"])
        if len(local_test_ds) > 0
        else None
    )
    ood_out = (
        infer_dataset(best_model, ood_loader, device=eff_device, use_amp=hw["amp_enabled"], amp_dtype=hw["amp_dtype"])
        if len(ood_ds) > 0
        else None
    )

    # 1. Fit & compare Uncalibrated vs Temperature vs 2-Param Vector/Platt Scaling on ID Val
    cal_bench = compare_calibration_methods(val_out["pathology_logits"], val_out["pathology_targets"])
    vec_cal = cal_bench["calibrator"]
    np.savez_compressed(
        output_dir / "calibrator_v2.npz",
        scales=vec_cal.scales,
        biases=vec_cal.biases,
        temperature=np.array([cal_bench["temperature_scaling"]["T"]], dtype=np.float64),
        labels=np.array(PATHOLOGY_LABELS),
    )

    # Compute calibrated ID Val, Local Test, and OOD metrics
    val_probs_cal = vec_cal.transform_probs(val_out["pathology_logits"])
    val_metrics_final = compute_detailed_classification_metrics(
        val_probs_cal, val_out["pathology_targets"], PATHOLOGY_LABELS, min_positives=2
    )
    val_metrics_final["qa"] = compute_detailed_classification_metrics(
        _sigmoid(val_out["qa_logits"]), val_out["qa_targets"], QA_LABELS, min_positives=2
    )
    val_metrics_final["seg_mean_dice"] = val_out["seg_mean_dice"]
    val_metrics_final["seg_eval_count"] = val_out["seg_eval_count"]
    val_metrics_final["ctr_mae"] = val_out["ctr_mae"]

    local_metrics: Dict[str, Any] = {}
    if local_out is not None:
        lp_raw = _sigmoid(local_out["pathology_logits"])
        lp_cal = vec_cal.transform_probs(local_out["pathology_logits"])
        local_metrics = compute_detailed_classification_metrics(
            lp_cal, local_out["pathology_targets"], PATHOLOGY_LABELS, min_positives=3
        )
        local_metrics["ece10_before"] = round(compute_ece(lp_raw, local_out["pathology_targets"]), 5)
        local_metrics["ece10_after_platt"] = round(compute_ece(lp_cal, local_out["pathology_targets"]), 5)

    ood_metrics: Dict[str, Any] = {}
    if ood_out is not None:
        op_raw = _sigmoid(ood_out["pathology_logits"])
        op_cal = vec_cal.transform_probs(ood_out["pathology_logits"])
        ood_metrics = compute_detailed_classification_metrics(
            op_cal, ood_out["pathology_targets"], PATHOLOGY_LABELS, min_positives=3
        )
        ood_metrics["qa"] = compute_detailed_classification_metrics(
            _sigmoid(ood_out["qa_logits"]), ood_out["qa_targets"], QA_LABELS, min_positives=3
        )
        ood_metrics["ece10_before"] = round(compute_ece(op_raw, ood_out["pathology_targets"]), 5)
        ood_metrics["ece10_after_platt"] = round(compute_ece(op_cal, ood_out["pathology_targets"]), 5)

    # 2. Subgroup fairness audits on ID Val (TB_ACT_INFILTRATE primary index 0)
    tb_idx = PATHOLOGY_LABELS.index("TB_ACT_INFILTRATE")
    val_meta = val_ds.metadata_list()
    fairness_val = {
        "by_sex": audit_subgroup_fairness(val_probs_cal[:, tb_idx], val_out["pathology_targets"][:, tb_idx], [m["sex"] for m in val_meta], threshold=0.35),
        "by_age_group": audit_subgroup_fairness(val_probs_cal[:, tb_idx], val_out["pathology_targets"][:, tb_idx], [m["age_group"] for m in val_meta], threshold=0.35),
        "by_view": audit_subgroup_fairness(val_probs_cal[:, tb_idx], val_out["pathology_targets"][:, tb_idx], [m["view_position"] for m in val_meta], threshold=0.35),
        "by_source": audit_subgroup_fairness(val_probs_cal[:, tb_idx], val_out["pathology_targets"][:, tb_idx], [m["source"] for m in val_meta], threshold=0.35),
    }

    # 3. Bayes Prior-Odds Shift table across LHI tiers
    val_tb_valid = (val_out["pathology_targets"][:, tb_idx] == 0) | (val_out["pathology_targets"][:, tb_idx] == 1)
    pi_val = float(np.mean(val_out["pathology_targets"][val_tb_valid, tb_idx])) if np.any(val_tb_valid) else 0.35
    pi_val = min(max(pi_val, 0.01), 0.99)
    bayes_table = {
        f"p_cal_{p_v:.2f}": get_lhi_setting_post_test_probs(p_calibrated=p_v, pi_val=pi_val)
        for p_v in (0.20, 0.50, 0.80)
    }

    # 4. TorchScript / ONNX Export & Equivalence Verification Gate (always traced cleanly on CPU)
    best_model = best_model.cpu().eval()
    if hw["is_cuda"]:
        torch.cuda.empty_cache()
    sample_x = torch.stack([val_ds[i]["image"] for i in range(min(4, len(val_ds)))], dim=0).cpu()
    ts_path = export_torchscript(best_model, sample_x[:1], output_dir / "spectra_lhi_v2.ts")
    onnx_path, export_notes = try_export_onnx_and_litert(best_model, sample_x[:1], output_dir)
    eq_report = verify_export_equivalence(best_model, ts_path, sample_x)

    report = {
        "training_runtime_sec": round(time.time() - t_start, 2),
        "hardware": {
            "device": eff_device,
            "gpu_name": hw["gpu_name"],
            "vram_gb": hw["vram_gb"],
            "amp_enabled": hw["amp_enabled"],
            "amp_dtype": hw["amp_dtype_name"],
            "backbone": best_backbone,
            "image_size": image_size,
            "batch_size": batch_size,
            "num_workers": hw["num_workers"],
        },
        "dataset_splits": {
            "train": len(train_ds),
            "val": len(val_ds),
            "local_test": len(local_test_ds),
            "ood_vault": len(ood_ds),
        },
        "training_history": history,
        "calibration_comparison_val": {
            "uncalibrated": cal_bench["uncalibrated"],
            "temperature_scaling": cal_bench["temperature_scaling"],
            "vector_platt_scaling": cal_bench["vector_platt_scaling"],
        },
        "id_val_metrics": val_metrics_final,
        "local_test_metrics": local_metrics,
        "ood_vault_metrics": ood_metrics,
        "subgroup_fairness_val_tb": fairness_val,
        "bayes_prior_odds_shift_tb": {"pi_val": round(pi_val, 4), "settings": bayes_table},
        "export_equivalence": {
            "passed": eq_report.passed,
            "max_abs_prob_diff": eq_report.max_abs_prob_diff,
            "ctr_max_abs_diff": eq_report.ctr_max_abs_diff,
            "cam_min_spearman": eq_report.cam_min_spearman,
            "backends_verified": eq_report.backends_verified,
            "optional_notes": export_notes,
            "torchscript_path": str(ts_path),
            "onnx_path": str(onnx_path) if onnx_path is not None else None,
            "checkpoint_path": str(ckpt_path),
        },
    }
    report_path = output_dir / "training_report_v2.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Saved full report -> {report_path}")
    return report_path


def _main() -> None:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Train SPECTRA-LHI v2 on Real Multi-Source Clinical Dataset")
    parser.add_argument("--manifest", type=Path, default=base_dir / "data_curated" / "manifest.jsonl")
    parser.add_argument("--output-dir", type=Path, default=base_dir / "artifacts_v2")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--phase1-epochs", type=int, default=1)
    parser.add_argument("--phase2-epochs", type=int, default=2)
    parser.add_argument("--base-lr", type=float, default=1.5e-4)
    parser.add_argument("--device", type=str, default="auto", help="auto | cuda | cpu")
    parser.add_argument("--backbone", type=str, default="convnext_tiny", choices=["convnext_tiny", "convnext_small"])
    parser.add_argument("--num-workers", type=int, default=-1, help="-1=auto based on CUDA/CPU cores")
    parser.add_argument("--no-amp", action="store_true", help="Disable AMP mixed precision on CUDA")
    parser.add_argument("--patience", type=int, default=5, help="Phase-2 early stopping patience (0=disabled)")
    args = parser.parse_args()

    train_and_evaluate_real_v2(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        phase1_epochs=args.phase1_epochs,
        phase2_epochs=args.phase2_epochs,
        base_lr=args.base_lr,
        device=args.device,
        backbone=args.backbone,
        use_amp=(False if args.no_amp else None),
        num_workers=args.num_workers,
        patience=args.patience,
    )


if __name__ == "__main__":
    _main()

