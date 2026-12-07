"""SPECTRA-LHI v2.2 GPU Trainer (AdamW, Cosine Decay, AMP, Per-Epoch Drive/GCS Auto-Resume & SPN Fallback Check)."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import json
import os
from pathlib import Path
import random
import subprocess
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

if __package__ in (None, ""):
    from pathlib import Path as _P
    import sys as _S
    _S.path.insert(0, str(_P(__file__).resolve().parent))
    import _bootstrap  # noqa: F401
    __package__ = "spectra_lhi_v2_2"

from spectra_lhi_v2.dicom_windowing_and_cr_restore import build_3ch_radiological_tensor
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
    _resolve_runtime_hardware,
    _worker_init_fn,
    compute_detailed_classification_metrics,
)
from . import ANATOMY_COMPARTMENTS, V22_DEFAULT_IMAGE_SIZE
from .augment_v2_2 import RadiologyAugmentorV22
from .losses_v2_2 import PerClassWeightedBCEAndFocalLoss, compute_v2_2_pos_weights
from .model_v2_2 import SpectraLHIV22Net


def _git_hash_short() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _atomic_save_checkpoint(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


class ModelEMA:
    """Exponential Moving Average (EMA) of model parameters & buffers for OOD calibration stability."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.updates = 0
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, ema_v in self.ema.state_dict().items():
            model_v = msd.get(k)
            if model_v is None:
                continue
            src = model_v.detach().to(device=ema_v.device)
            if torch.is_floating_point(ema_v):
                ema_v.mul_(d).add_(src.to(dtype=ema_v.dtype), alpha=(1.0 - d))
            else:
                ema_v.copy_(src)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "decay": self.decay,
            "updates": self.updates,
            "ema_state_dict": self.ema.state_dict(),
        }

    def load_state_dict(self, payload: Mapping[str, Any]) -> None:
        self.decay = float(payload.get("decay", self.decay))
        self.updates = int(payload.get("updates", 0))
        if "ema_state_dict" in payload:
            self.ema.load_state_dict(payload["ema_state_dict"], strict=True)


def compute_tb_source_loss_weights(records: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
    """Compute inverse-prevalence-balanced per-source loss weights for TB_ACT_INFILTRATE.

    Ensures each TB-annotated hospital source (`TBX11K`, `VinDr_CXR`, `India_NITRD_DADB`, etc.)
    contributes balanced positive gradient signal without being drowned by larger cohorts.
    """
    pos_counts: Counter[str] = Counter()
    for r in records:
        t = r.get("targets") or {}
        if int(t.get("TB_ACT_INFILTRATE", LABEL_UNANNOTATED)) == LABEL_POSITIVE:
            pos_counts[str(r.get("source") or "UNKNOWN")] += 1
    if len(pos_counts) <= 1:
        return {}
    inv = {src: 1.0 / max(1.0, float(cnt) ** 0.5) for src, cnt in pos_counts.items()}
    mean_inv = sum(inv.values()) / float(len(inv))
    return {
        src: float(np.clip(val / max(mean_inv, 1e-8), 0.5, 3.0))
        for src, val in inv.items()
    }


def compute_per_source_tb_auroc(
    logits: np.ndarray,
    targets: np.ndarray,
    sources: Sequence[str],
    min_pos: int = 2,
    min_neg: int = 2,
) -> Dict[str, float]:
    """Compute TB_ACT_INFILTRATE AUROC separately inside each TB-supervised hospital source."""
    tb_idx = PATHOLOGY_LABELS.index("TB_ACT_INFILTRATE")
    src_arr = np.asarray([str(s) for s in sources])
    col_y = targets[:, tb_idx]
    col_p = 1.0 / (1.0 + np.exp(-np.clip(logits[:, tb_idx], -40.0, 40.0)))
    out: Dict[str, float] = {}
    for src in sorted(set(src_arr.tolist())):
        m = (src_arr == src) & ((col_y == LABEL_NEGATIVE) | (col_y == LABEL_POSITIVE))
        if int(np.sum(m)) == 0:
            continue
        ys = (col_y[m] == LABEL_POSITIVE).astype(np.int64)
        n_pos = int(np.sum(ys == 1))
        n_neg = int(np.sum(ys == 0))
        if n_pos >= min_pos and n_neg >= min_neg:
            out[src] = round(float(roc_auc_score(ys, col_p[m])), 5)
    return out


def compute_composite_checkpoint_score(
    val_macro: float,
    per_source_tb_auroc: Mapping[str, float],
    mode: str = "val_macro",
) -> float:
    """Compute checkpoint selection score (`val_macro` or v2.5 worst-hospital floor composite)."""
    if mode != "composite_v2_5" or not per_source_tb_auroc:
        return float(val_macro)
    worst_tb = min(float(v) for v in per_source_tb_auroc.values())
    return float(0.5 * float(val_macro) + 0.5 * worst_tb)


class CuratedDatasetV22(Dataset):
    """Streaming Dataset for SPECTRA-LHI v2.2/v2.5 JSONL manifest with anatomy & hard-negative supervision."""

    def __init__(
        self,
        manifest_jsonl: Path,
        splits: Sequence[str],
        image_size: int = V22_DEFAULT_IMAGE_SIZE,
        augment: bool = False,
        seed: int = 42,
        trim_dark_borders: bool = False,
        augment_profile: str = "v2_4",
        tb_source_weights: Optional[Mapping[str, float]] = None,
    ) -> None:
        self.image_size = int(image_size)
        self.augment = bool(augment)
        self.seed = int(seed)
        self.trim_dark_borders = bool(trim_dark_borders)
        self.augment_profile = str(augment_profile)
        self.tb_source_weights = dict(tb_source_weights or {})
        if augment:
            self.augmentor = (
                RadiologyAugmentorV22.for_v2_5(seed=seed)
                if self.augment_profile == "v2_5"
                else RadiologyAugmentorV22(seed=seed)
            )
        else:
            self.augmentor = None
        allowed = set(splits)
        self.records: List[Dict[str, Any]] = []
        for ln in manifest_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("split") in allowed:
                p = Path(r.get("image_path") or r.get("raw_path") or "")
                if p.exists():
                    r["_resolved_path"] = str(p)
                    self.records.append(r)

    def reseed(self, worker_id: int) -> None:
        if self.augmentor is not None:
            self.augmentor.rng = np.random.default_rng(self.seed + int(worker_id) * 1009)

    def __len__(self) -> int:
        return len(self.records)

    def target_matrix(self) -> np.ndarray:
        mat = np.full((len(self.records), len(PATHOLOGY_LABELS)), LABEL_UNANNOTATED, dtype=np.int64)
        for i, r in enumerate(self.records):
            t = r.get("targets") or {}
            for c, lbl in enumerate(PATHOLOGY_LABELS):
                mat[i, c] = int(t.get(lbl, LABEL_UNANNOTATED))
        return mat

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        gray = cv2.imread(rec["_resolved_path"], cv2.IMREAD_GRAYSCALE)
        if gray is None:
            gray = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        apply_trim = self.trim_dark_borders and (not bool(rec.get("borders_pretrimmed", False)))
        chw = build_3ch_radiological_tensor(
            gray.astype(np.float32),
            target_size=self.image_size,
            is_monitor_photo=False,
            trim_dark_borders=apply_trim,
        )

        t_dict = rec.get("targets") or {}
        path_y = np.array([int(t_dict.get(k, LABEL_UNANNOTATED)) for k in PATHOLOGY_LABELS], dtype=np.int64)
        anat_dict = rec.get("anatomy_targets") or {}
        anat_y = np.array([int(anat_dict.get(k, LABEL_UNANNOTATED)) for k in ANATOMY_COMPARTMENTS], dtype=np.int64)
        qa_y = np.array([int(t_dict.get(k, LABEL_UNANNOTATED)) for k in QA_LABELS], dtype=np.int64)
        is_hn = bool(rec.get("is_ptb_hard_negative", False))
        src = str(rec.get("source") or "UNKNOWN")
        tb_sw = float(self.tb_source_weights.get(src, 1.0))

        if self.augment and self.augmentor is not None:
            chw, path_y, _, _, _ = self.augmentor(chw, path_y)

        chw = ((chw - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)
        return {
            "image": torch.from_numpy(chw),
            "pathology_targets": torch.from_numpy(path_y),
            "anatomy_targets": torch.from_numpy(anat_y),
            "qa_targets": torch.from_numpy(qa_y),
            "is_ptb_hard_negative": torch.tensor(is_hn, dtype=torch.bool),
            "tb_source_weight": torch.tensor(tb_sw, dtype=torch.float32),
            "source": src,
        }


def build_v2_2_train_sampler(
    records: Sequence[Mapping[str, Any]],
    balance_tb_sources: bool = False,
) -> WeightedRandomSampler:
    """Use precomputed `train_repeat_factor` and optional TB hospital source balancing."""
    tb_pos_counts: Counter[str] = Counter()
    if balance_tb_sources:
        for r in records:
            t = r.get("targets") or {}
            if int(t.get("TB_ACT_INFILTRATE", LABEL_UNANNOTATED)) == LABEL_POSITIVE:
                tb_pos_counts[str(r.get("source") or "UNKNOWN")] += 1
    max_tb_pos = max(tb_pos_counts.values(), default=0)

    weights: List[float] = []
    for r in records:
        w = float(max(1, int(r.get("train_repeat_factor", 1))))
        if balance_tb_sources and max_tb_pos > 0:
            t = r.get("targets") or {}
            if int(t.get("TB_ACT_INFILTRATE", LABEL_UNANNOTATED)) == LABEL_POSITIVE:
                src_n = max(1, tb_pos_counts[str(r.get("source") or "UNKNOWN")])
                w = max(w, min(4.0, (max_tb_pos / float(src_n)) ** 0.5))
        weights.append(w)
    num_samples = max(len(records), int(round(sum(weights))))
    return WeightedRandomSampler(weights=torch.as_tensor(weights, dtype=torch.double), num_samples=num_samples, replacement=True)


@torch.no_grad()
def evaluate_v2_2_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: str,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Dict[str, Any]:
    model.eval()
    dev = torch.device(device)
    logits_list, targets_list, sources_list, hn_list = [], [], [], []
    for batch in loader:
        x = batch["image"].to(dev, non_blocking=(dev.type == "cuda"))
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=(use_amp and dev.type == "cuda")):
            out = model(x)
        logits_list.append(out["pathology_logits"].float().cpu().numpy())
        targets_list.append(batch["pathology_targets"].numpy())
        sources_list.extend(list(batch["source"]))
        hn_list.append(batch["is_ptb_hard_negative"].numpy())

    logits = np.concatenate(logits_list, axis=0)
    targets = np.concatenate(targets_list, axis=0)
    sources = np.asarray(sources_list)
    is_hard_neg = np.concatenate(hn_list, axis=0).astype(bool)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
    metrics = compute_detailed_classification_metrics(probs, targets, PATHOLOGY_LABELS, min_positives=2)
    per_source_tb = compute_per_source_tb_auroc(logits, targets, sources.tolist())
    return {
        "logits": logits,
        "targets": targets,
        "sources": sources,
        "is_hard_neg": is_hard_neg,
        "metrics": metrics,
        "per_source_tb_auroc": per_source_tb,
    }


def train_v2_2(
    manifest_jsonl: Path,
    output_dir: Path,
    backbone_name: str = "convnext_tiny",
    image_size: int = 512,
    use_fpn_multiscale: bool = True,
    pretrained: bool = True,
    epochs: int = 30,
    warmup_epochs: int = 3,
    batch_size: int = 32,
    grad_accum_steps: int = 1,
    lr_head: float = 1e-4,
    lr_backbone: float = 1e-5,
    early_stop_patience: int = 7,
    resume: bool = True,
    seed: int = 42,
    num_workers: int = 2,
    dropout: float = 0.0,
    tb_label_smoothing: float = 0.0,
    max_pos_weight: float = 8.0,
    enable_tf32: bool = True,
    enable_cudnn_benchmark: bool = True,
    version_tag: str = "v2.4",
    num_ms_dropout: int = 1,
    use_ema: bool = False,
    ema_decay: float = 0.999,
    llrd: float = 1.0,
    triage_label_smoothing: float = 0.0,
    logit_penalty_weight: float = 0.0,
    logit_penalty_margin: float = 2.5,
    grad_clip_norm: float = 2.0,
    trim_dark_borders: bool = False,
    augment_profile: str = "v2_4",
    checkpoint_metric: str = "val_macro",
    balance_tb_sources: bool = False,
    prefetch_factor: Optional[int] = None,
) -> Dict[str, Any]:
    """Full v2.2/v2.5 GPU training loop with per-epoch Drive/GCS persistence (`last.pt`, `best.pt`, `experiment_log.json`)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    hw = _resolve_runtime_hardware(device="auto")
    dev = torch.device(hw["device"])
    if dev.type == "cuda":
        if enable_tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
        if enable_cudnn_benchmark:
            torch.backends.cudnn.benchmark = True
    amp_enabled = bool(hw["amp_enabled"])
    amp_dtype = hw["amp_dtype"]
    scaler = torch.amp.GradScaler("cuda", enabled=bool(hw["use_grad_scaler"]))

    tmp_ds = CuratedDatasetV22(manifest_jsonl, ["train"], image_size=image_size, augment=False, seed=seed)
    tb_source_weights = compute_tb_source_loss_weights(tmp_ds.records) if balance_tb_sources else {}
    train_ds = CuratedDatasetV22(
        manifest_jsonl,
        ["train"],
        image_size=image_size,
        augment=True,
        seed=seed,
        trim_dark_borders=trim_dark_borders,
        augment_profile=augment_profile,
        tb_source_weights=tb_source_weights,
    )
    val_ds = CuratedDatasetV22(
        manifest_jsonl,
        ["val"],
        image_size=image_size,
        augment=False,
        seed=seed,
        trim_dark_borders=trim_dark_borders,
    )
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError(f"Empty splits in {manifest_jsonl}: train={len(train_ds)}, val={len(val_ds)}")

    sampler = build_v2_2_train_sampler(train_ds.records, balance_tb_sources=balance_tb_sources)
    loader_kw: Dict[str, Any] = {}
    if int(num_workers) > 0:
        loader_kw["persistent_workers"] = True
        if prefetch_factor is not None:
            loader_kw["prefetch_factor"] = int(prefetch_factor)
    train_loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, len(train_ds)),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=(dev.type == "cuda"),
        worker_init_fn=_worker_init_fn,
        **loader_kw,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(batch_size, len(val_ds)),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(dev.type == "cuda"),
        worker_init_fn=_worker_init_fn,
        **loader_kw,
    )

    model = SpectraLHIV22Net(
        backbone_name=backbone_name,
        pretrained=pretrained,
        use_fpn_multiscale=use_fpn_multiscale,
        grad_checkpointing=(image_size >= 768),
        dropout=dropout,
        num_ms_dropout=num_ms_dropout,
    ).to(dev)
    ema_helper = ModelEMA(model, decay=ema_decay) if use_ema else None

    pos_w = compute_v2_2_pos_weights(train_ds.target_matrix(), max_w=max_pos_weight)
    criterion = PerClassWeightedBCEAndFocalLoss(
        pos_weight=pos_w,
        tb_label_smoothing=tb_label_smoothing,
        triage_label_smoothing=triage_label_smoothing,
        logit_penalty_weight=logit_penalty_weight,
        logit_penalty_margin=logit_penalty_margin,
    ).to(dev)

    last_ckpt_path = output_dir / "last.pt"
    best_ckpt_path = output_dir / "best.pt"
    log_path = output_dir / "experiment_log.json"

    start_epoch = 1
    best_val_macro = -1.0
    best_selection_score = -1.0
    no_improve = 0
    history: List[Dict[str, Any]] = []

    model.freeze_for_stage1_warmup()
    optimizer = torch.optim.AdamW(
        model.build_optimizer_param_groups(lr_head=lr_head, lr_backbone=lr_backbone, llrd=llrd)
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    if resume and last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_macro = float(ckpt.get("best_val_macro", -1.0))
        best_selection_score = float(ckpt.get("best_selection_score", best_val_macro))
        no_improve = int(ckpt.get("no_improve", 0))
        history = list(ckpt.get("history", []))
        if ema_helper is not None and "ema_state_dict" in ckpt:
            ema_helper.load_state_dict(ckpt["ema_state_dict"])
        if start_epoch > warmup_epochs:
            for p in model.parameters():
                p.requires_grad = True
            optimizer = torch.optim.AdamW(
                model.build_optimizer_param_groups(lr_head=lr_head, lr_backbone=lr_backbone, llrd=llrd)
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup_epochs))
        if "optimizer_state_dict" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except Exception:
                pass
        if "scheduler_state_dict" in ckpt:
            try:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            except Exception:
                pass
        if "scaler_state_dict" in ckpt:
            try:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            except Exception:
                pass
        print(
            f"[RESUME] Loaded {last_ckpt_path} — resuming from epoch {start_epoch}/{epochs} "
            f"(best_sel={best_selection_score:.4f}, best_macro={best_val_macro:.4f})"
        )

    config_snapshot = {
        "version": str(version_tag),
        "backbone_name": backbone_name,
        "backbone_backend": getattr(model, "backbone_backend", "torchvision"),
        "image_size": int(image_size),
        "use_fpn_multiscale": bool(use_fpn_multiscale),
        "dropout": float(dropout),
        "num_ms_dropout": int(num_ms_dropout),
        "use_ema": bool(use_ema),
        "ema_decay": float(ema_decay),
        "is_ema_weights": bool(use_ema),
        "llrd": float(llrd),
        "tb_label_smoothing": float(tb_label_smoothing),
        "triage_label_smoothing": float(triage_label_smoothing),
        "logit_penalty_weight": float(logit_penalty_weight),
        "logit_penalty_margin": float(logit_penalty_margin),
        "grad_clip_norm": float(grad_clip_norm),
        "trim_dark_borders": bool(trim_dark_borders),
        "augment_profile": str(augment_profile),
        "checkpoint_metric": str(checkpoint_metric),
        "balance_tb_sources": bool(balance_tb_sources),
        "tb_source_weights": tb_source_weights,
        "max_pos_weight": float(max_pos_weight),
        "epochs": int(epochs),
        "warmup_epochs": int(warmup_epochs),
        "batch_size": int(batch_size),
        "grad_accum_steps": int(grad_accum_steps),
        "lr_head": float(lr_head),
        "lr_backbone": float(lr_backbone),
        "seed": int(seed),
        "git_hash": _git_hash_short(),
        "manifest_jsonl": str(manifest_jsonl),
    }

    for ep in range(start_epoch, epochs + 1):
        if ep == warmup_epochs + 1:
            for p in model.parameters():
                p.requires_grad = True
            optimizer = torch.optim.AdamW(
                model.build_optimizer_param_groups(lr_head=lr_head, lr_backbone=lr_backbone, llrd=llrd)
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup_epochs))

        model.train()
        t0 = time.time()
        running_loss = 0.0
        steps = 0
        seen_samples = 0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, batch in enumerate(train_loader):
            x = batch["image"].to(dev, non_blocking=(dev.type == "cuda"))
            py = batch["pathology_targets"].to(dev)
            ay = batch["anatomy_targets"].to(dev)
            hn = batch["is_ptb_hard_negative"].to(dev)
            tb_sw = batch["tb_source_weight"].to(dev) if balance_tb_sources else None
            seen_samples += int(x.shape[0])

            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
                out = model(x)
                losses = criterion(
                    pathology_logits=out["pathology_logits"],
                    pathology_targets=py,
                    anatomy_logits=out["anatomy_logits"],
                    anatomy_targets=ay,
                    is_ptb_hard_negative=hn,
                    tb_source_weight=tb_sw,
                )
                loss = losses["total_loss"] / float(max(1, grad_accum_steps))

            scaler.scale(loss).backward()
            if (step_idx + 1) % max(1, grad_accum_steps) == 0 or (step_idx + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip_norm))
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if ema_helper is not None:
                    ema_helper.update(model)

            running_loss += float(losses["total_loss"].detach().item())
            steps += 1

        train_elapsed = max(1e-6, time.time() - t0)
        img_per_sec = seen_samples / train_elapsed
        scheduler.step()

        eval_model = ema_helper.ema if ema_helper is not None else model
        val_res = evaluate_v2_2_epoch(eval_model, val_loader, hw["device"], amp_enabled, amp_dtype)
        val_macro = float(val_res["metrics"].get("macro_auroc", 0.0))
        spn_auroc = float((val_res["metrics"].get("per_class") or {}).get("CA_SPN_NODULE", {}).get("auroc", 0.0))
        ptx_auroc = float((val_res["metrics"].get("per_class") or {}).get("CRIT_PNEUMOTHORAX", {}).get("auroc", 0.0))
        tb_auroc = float((val_res["metrics"].get("per_class") or {}).get("TB_ACT_INFILTRATE", {}).get("auroc", 0.0))
        per_src_tb = val_res["per_source_tb_auroc"]
        worst_hosp_tb = min(per_src_tb.values()) if per_src_tb else tb_auroc
        sel_score = compute_composite_checkpoint_score(val_macro, per_src_tb, mode=checkpoint_metric)

        ep_rec = {
            "epoch": ep,
            "train_loss": round(running_loss / max(1, steps), 5),
            "val_macro_auroc": round(val_macro, 5),
            "val_tb_auroc": round(tb_auroc, 5),
            "val_tb_auroc_tbx11k": per_src_tb.get("TBX11K"),
            "val_tb_auroc_vindr": per_src_tb.get("VinDr_CXR"),
            "val_tb_auroc_by_source": per_src_tb,
            "worst_hosp_tb_auroc": round(float(worst_hosp_tb), 5),
            "composite_score": round(float(sel_score), 5),
            "val_pneumo_auroc": round(ptx_auroc, 5),
            "val_spn_auroc": round(spn_auroc, 5),
            "img_per_sec": round(img_per_sec, 1),
            "elapsed_s": round(time.time() - t0, 2),
        }
        history.append(ep_rec)

        is_best = sel_score > best_selection_score
        if is_best:
            best_selection_score = sel_score
            best_val_macro = max(best_val_macro, val_macro)
            no_improve = 0
            best_weights = ema_helper.ema.state_dict() if ema_helper is not None else model.state_dict()
            _atomic_save_checkpoint(
                {
                    "epoch": ep,
                    "config": config_snapshot,
                    "model_state_dict": best_weights,
                    "best_val_macro": val_macro,
                    "best_selection_score": best_selection_score,
                    "val_metrics": val_res["metrics"],
                    "per_source_tb_auroc": per_src_tb,
                },
                best_ckpt_path,
            )
            np.savez_compressed(
                output_dir / "val_outputs_best.npz",
                val_logits=val_res["logits"],
                val_targets=val_res["targets"],
                val_sources=val_res["sources"],
                val_is_hard_neg=val_res["is_hard_neg"],
                labels=np.array(PATHOLOGY_LABELS),
            )
        else:
            no_improve += 1

        # Save last.pt + experiment_log.json at the END OF EVERY EPOCH for Colab crash/disconnect resilience
        last_payload: Dict[str, Any] = {
            "epoch": ep,
            "config": config_snapshot,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val_macro": best_val_macro,
            "best_selection_score": best_selection_score,
            "no_improve": no_improve,
            "history": history,
        }
        if ema_helper is not None:
            last_payload["ema_state_dict"] = ema_helper.state_dict()
        _atomic_save_checkpoint(last_payload, last_ckpt_path)

        fallback_note = (
            "RECOMMEND_FALLBACK_768PX_OR_CONVNEXT_SMALL: Validation SPN AUROC < 0.60."
            if spn_auroc < 0.60 and image_size < 768
            else "OK"
        )
        log_payload = {
            "config": config_snapshot,
            "best_val_macro_auroc": round(best_val_macro, 5),
            "best_selection_score": round(best_selection_score, 5),
            "last_epoch": ep,
            "early_stopped": bool(no_improve >= early_stop_patience),
            "spn_fallback_advisory": fallback_note,
            "history": history,
        }
        log_path.write_text(json.dumps(log_payload, indent=2), encoding="utf-8")
        tb_tbx_s = f"{per_src_tb['TBX11K']:.4f}" if "TBX11K" in per_src_tb else "n/a"
        tb_vd_s = f"{per_src_tb['VinDr_CXR']:.4f}" if "VinDr_CXR" in per_src_tb else "n/a"
        print(
            f"[Epoch {ep:02d}/{epochs}] loss={ep_rec['train_loss']:.4f} val_macro={val_macro:.4f} "
            f"val_tb_tbx={tb_tbx_s} val_tb_vindr={tb_vd_s} worst_hosp_tb={worst_hosp_tb:.4f} "
            f"comp={sel_score:.4f} (best={best_selection_score:.4f}) spn={spn_auroc:.4f} ptx={ptx_auroc:.4f} "
            f"{img_per_sec:.1f} img/s"
        )

        if no_improve >= early_stop_patience:
            print(f"[EARLY_STOP] No selection_score improvement for {early_stop_patience} epochs.")
            break

    return {
        "best_ckpt": str(best_ckpt_path),
        "last_ckpt": str(last_ckpt_path),
        "val_outputs_best": str(output_dir / "val_outputs_best.npz"),
        "experiment_log": str(log_path),
        "best_val_macro_auroc": round(best_val_macro, 5),
        "best_selection_score": round(best_selection_score, 5),
        "history": history,
    }


def _cli() -> None:
    p = argparse.ArgumentParser(description="Train SPECTRA-LHI v2.2 / v2.5 on Colab Pro T4/L4/A100 GPU with auto-resume")
    p.add_argument("--manifest-jsonl", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--backbone",
        type=str,
        default="convnext_tiny",
        choices=["convnext_tiny", "convnext_small", "convnext_tiny_in22k", "convnext_tiny.fb_in22k_ft_in1k_384"],
    )
    p.add_argument("--image-size", type=int, default=512, choices=[512, 768])
    p.add_argument("--no-fpn-multiscale", action="store_true")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--lr-head", type=float, default=1e-4)
    p.add_argument("--lr-backbone", type=float, default=1e-5)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--num-ms-dropout", type=int, default=1)
    p.add_argument("--use-ema", action="store_true")
    p.add_argument("--llrd", type=float, default=1.0)
    p.add_argument("--tb-label-smoothing", type=float, default=0.0)
    p.add_argument("--triage-label-smoothing", type=float, default=0.0)
    p.add_argument("--logit-penalty-weight", type=float, default=0.0)
    p.add_argument("--max-pos-weight", type=float, default=8.0)
    p.add_argument("--checkpoint-metric", type=str, default="val_macro", choices=["val_macro", "composite_v2_5"])
    p.add_argument("--balance-tb-sources", action="store_true")
    p.add_argument("--trim-dark-borders", action="store_true")
    p.add_argument("--augment-profile", type=str, default="v2_4", choices=["v2_4", "v2_5"])
    p.add_argument("--version-tag", type=str, default="v2.4")
    args = p.parse_args()

    train_v2_2(
        manifest_jsonl=args.manifest_jsonl,
        output_dir=args.output_dir,
        backbone_name=args.backbone,
        image_size=args.image_size,
        use_fpn_multiscale=(not args.no_fpn_multiscale),
        pretrained=(not args.no_pretrained),
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr_head=args.lr_head,
        lr_backbone=args.lr_backbone,
        resume=(not args.no_resume),
        seed=args.seed,
        dropout=args.dropout,
        num_ms_dropout=args.num_ms_dropout,
        use_ema=args.use_ema,
        llrd=args.llrd,
        tb_label_smoothing=args.tb_label_smoothing,
        triage_label_smoothing=args.triage_label_smoothing,
        logit_penalty_weight=args.logit_penalty_weight,
        max_pos_weight=args.max_pos_weight,
        checkpoint_metric=args.checkpoint_metric,
        balance_tb_sources=args.balance_tb_sources,
        trim_dark_borders=args.trim_dark_borders,
        augment_profile=args.augment_profile,
        version_tag=args.version_tag,
    )


if __name__ == "__main__":
    _cli()
