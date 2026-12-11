"""SPECTRA-LHI v2.6 Colab L4 Trainer for RAD-DINO + All-Linear LoRA + Patch Attention Pooling."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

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
from spectra_lhi_v2.dicom_windowing_and_cr_restore import load_cxr_array  # noqa: E402
from spectra_lhi_v2.ontology_v2 import (  # noqa: E402
    LABEL_NEGATIVE,
    LABEL_POSITIVE,
    LABEL_UNANNOTATED,
    PATHOLOGY_LABELS,
)
from spectra_lhi_v2.train_real_v2 import (  # noqa: E402
    _worker_init_fn,
    compute_detailed_classification_metrics,
)
from spectra_lhi_v2_2.train_v2_2 import (  # noqa: E402
    build_v2_2_train_sampler,
    compute_per_source_tb_auroc,
    compute_tb_source_loss_weights,
)
from . import V26_BACKBONE_ID, V26_IMAGE_SIZE  # noqa: E402
from .model_raddino_v2_6 import SpectraRadDinoV26Net  # noqa: E402
from .preprocessing_v2_6 import (  # noqa: E402
    RadDinoTrainAugmentorV26,
    V26PreprocessConfig,
    gray_u8_to_raddino_tensor,
    prepare_raddino_uint8_518,
)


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


def _resolve_l4_amp_device(requested_device: Optional[str] = None) -> Tuple[torch.device, bool, torch.dtype]:
    if requested_device:
        dev = torch.device(requested_device)
    elif torch.cuda.is_available():
        dev = torch.device("cuda")
    else:
        dev = torch.device("cpu")

    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        bf16_ok = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        return dev, True, (torch.bfloat16 if bf16_ok else torch.float16)
    return dev, False, torch.float32


def compute_v2_6_pos_weights(
    targets: np.ndarray,
    min_w: float = 1.0,
    max_w: float = 8.0,
) -> torch.Tensor:
    """Compute bounded per-class positive weights `sqrt(N_neg / N_pos)` clipped to `[min_w, max_w]`."""
    arr = np.asarray(targets)
    weights = np.ones(len(PATHOLOGY_LABELS), dtype=np.float32)
    for c in range(len(PATHOLOGY_LABELS)):
        col = arr[:, c].astype(np.float64)
        valid = np.isfinite(col) & ((col == float(LABEL_NEGATIVE)) | (col == float(LABEL_POSITIVE)))
        if not np.any(valid):
            continue
        col_v = col[valid]
        n_pos = float(np.sum(col_v == float(LABEL_POSITIVE)))
        n_neg = float(np.sum(col_v == float(LABEL_NEGATIVE)))
        if n_pos > 0.0 and n_neg > 0.0:
            weights[c] = float(np.clip(np.sqrt(n_neg / n_pos), min_w, max_w))
    return torch.from_numpy(weights)


def compute_composite_v2_6_score(
    val_macro: float,
    per_source_tb_auroc: Mapping[str, float],
    val_pneumo: float = 0.0,
    val_spn: float = 0.0,
) -> float:
    """Composite validation metric balancing overall macro, worst-hospital TB floor, PTX, and SPN."""
    worst_tb = min((float(v) for v in per_source_tb_auroc.values()), default=float(val_macro))
    return float(
        0.30 * float(val_macro)
        + 0.30 * worst_tb
        + 0.20 * float(val_pneumo)
        + 0.20 * float(val_spn)
    )


class MaskedBalancedBCELossV26(nn.Module):
    """Masked multi-label loss for partially annotated multi-hospital CXRs.

    Supports either class-balanced `bce` or asymmetric focal `asl` loss, hard-negative TB weighting,
    per-source TB balancing, label smoothing (0.02), and logit-norm penalty preventing 88%/99% clamping.
    """

    def __init__(
        self,
        pos_weight: Optional[torch.Tensor] = None,
        loss_type: str = "bce",
        label_smoothing: float = 0.02,
        ptb_hard_neg_weight: float = 2.0,
        logit_penalty_weight: float = 1e-3,
        logit_penalty_margin: float = 3.0,
        asl_gamma_neg: float = 2.0,
        asl_gamma_pos: float = 0.0,
        asl_clip: float = 0.05,
    ) -> None:
        super().__init__()
        lt = str(loss_type).lower().strip()
        if lt not in ("bce", "asl"):
            raise ValueError(f"Unsupported loss_type={loss_type}; expected 'bce' or 'asl'")
        eps = float(label_smoothing)
        if eps < 0.0 or eps >= 0.5:
            raise ValueError(f"label_smoothing must be in [0.0, 0.5), got {eps}")
        self.loss_type = lt
        self.label_smoothing = eps
        self.ptb_hard_neg_weight = float(ptb_hard_neg_weight)
        self.logit_penalty_weight = float(logit_penalty_weight)
        self.logit_penalty_margin = float(logit_penalty_margin)
        self.asl_gamma_neg = float(asl_gamma_neg)
        self.asl_gamma_pos = float(asl_gamma_pos)
        self.asl_clip = float(asl_clip)
        self.tb_inf_idx = PATHOLOGY_LABELS.index("TB_ACT_INFILTRATE")

        if pos_weight is not None:
            self.register_buffer("pos_weight", torch.as_tensor(pos_weight, dtype=torch.float32).clone())
        else:
            self.register_buffer("pos_weight", torch.ones(len(PATHOLOGY_LABELS), dtype=torch.float32))

    def forward(
        self,
        pathology_logits: torch.Tensor,
        pathology_targets: torch.Tensor,
        is_ptb_hard_negative: Optional[torch.Tensor] = None,
        tb_source_weight: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        logits_f = pathology_logits.float()
        rt_f = pathology_targets.float()
        valid_mask = torch.isfinite(rt_f) & ((rt_f == float(LABEL_POSITIVE)) | (rt_f == float(LABEL_NEGATIVE)))
        y_hard = torch.where(rt_f == float(LABEL_POSITIVE), torch.ones_like(rt_f), torch.zeros_like(rt_f))

        if self.label_smoothing > 0.0:
            y_smooth = y_hard * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
        else:
            y_smooth = y_hard

        pw = self.pos_weight.to(device=logits_f.device, dtype=logits_f.dtype).view(1, -1)
        pos_mult = torch.where(y_hard > 0.5, pw, torch.ones_like(pw))

        if self.loss_type == "bce":
            elem = F.binary_cross_entropy_with_logits(logits_f, y_smooth, reduction="none") * pos_mult
        else:
            probs = torch.sigmoid(logits_f)
            probs_neg = (1.0 - probs + self.asl_clip).clamp(max=1.0)
            xs_pos = probs.clamp(min=1e-6, max=1.0 - 1e-6)
            xs_neg = probs_neg.clamp(min=1e-6, max=1.0 - 1e-6)
            los_pos = y_smooth * torch.log(xs_pos)
            los_neg = (1.0 - y_smooth) * torch.log(xs_neg)
            loss = los_pos + los_neg
            if self.asl_gamma_neg > 0.0 or self.asl_gamma_pos > 0.0:
                pt = torch.where(y_hard > 0.5, xs_pos, xs_neg)
                gamma = torch.where(
                    y_hard > 0.5,
                    torch.full_like(pt, self.asl_gamma_pos),
                    torch.full_like(pt, self.asl_gamma_neg),
                )
                loss = loss * torch.pow((1.0 - pt).clamp(min=0.0, max=1.0), gamma)
            elem = (-loss) * pos_mult

        weights = valid_mask.to(logits_f.dtype)
        tb_w = weights[:, self.tb_inf_idx]
        tb_changed = False
        if is_ptb_hard_negative is not None:
            hn_mask = is_ptb_hard_negative.bool() & (rt_f[:, self.tb_inf_idx] == float(LABEL_NEGATIVE))
            if torch.any(hn_mask):
                tb_w = torch.where(hn_mask, tb_w * self.ptb_hard_neg_weight, tb_w)
                tb_changed = True
        if tb_source_weight is not None:
            sw = tb_source_weight.to(device=logits_f.device, dtype=logits_f.dtype).clamp(min=0.25, max=4.0)
            tb_w = tb_w * sw
            tb_changed = True
        if tb_changed:
            weights = weights.clone()
            weights[:, self.tb_inf_idx] = tb_w

        denom = weights.sum().clamp(min=1.0)
        cls_loss = (elem * weights).sum() / denom

        reg_loss = torch.zeros((), device=logits_f.device, dtype=logits_f.dtype)
        if self.logit_penalty_weight > 0.0 and torch.any(valid_mask):
            excess = torch.relu(logits_f.abs() - self.logit_penalty_margin)
            reg_loss = self.logit_penalty_weight * (
                (excess.pow(2) * valid_mask.to(logits_f.dtype)).sum() / valid_mask.sum().clamp(min=1)
            )

        return {"total_loss": cls_loss + reg_loss, "cls_loss": cls_loss, "logit_reg_loss": reg_loss}


class RadDinoDatasetV26(Dataset):
    """Streaming Dataset reading existing clean v2.5 manifest JSONL for RAD-DINO (518x518, zero hflip)."""

    def __init__(
        self,
        manifest_jsonl: Path,
        splits: Sequence[str],
        augment: bool = False,
        seed: int = 42,
        preprocess_cfg: Optional[V26PreprocessConfig] = None,
        tb_source_weights: Optional[Mapping[str, float]] = None,
    ) -> None:
        self.augment = bool(augment)
        self.seed = int(seed)
        self.preprocess_cfg = preprocess_cfg or V26PreprocessConfig()
        self.tb_source_weights = dict(tb_source_weights or {})
        self.augmentor = RadDinoTrainAugmentorV26(seed=self.seed) if self.augment else None

        allowed = set(splits)
        self.records: List[Dict[str, Any]] = []
        for ln in Path(manifest_jsonl).read_text(encoding="utf-8").splitlines():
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
        p = Path(rec["_resolved_path"])
        try:
            raw = load_cxr_array(p)
            lo, hi = np.percentile(raw, [0.1, 99.9])
            denom = max(float(hi - lo), 1e-6)
            gray_u8 = np.clip((raw - float(lo)) / denom * 255.0, 0, 255).astype(np.uint8)
        except Exception:
            gray_u8 = np.zeros((self.preprocess_cfg.target_size, self.preprocess_cfg.target_size), dtype=np.uint8)

        u8_518 = prepare_raddino_uint8_518(gray_u8, cfg=self.preprocess_cfg)
        if self.augment and self.augmentor is not None:
            u8_518 = self.augmentor(u8_518)
        ten = gray_u8_to_raddino_tensor(u8_518, cfg=self.preprocess_cfg)

        t_dict = rec.get("targets") or {}
        path_y = np.array([int(t_dict.get(k, LABEL_UNANNOTATED)) for k in PATHOLOGY_LABELS], dtype=np.int64)
        is_hn = bool(rec.get("is_ptb_hard_negative", False))
        src = str(rec.get("source") or "UNKNOWN")
        tb_sw = float(self.tb_source_weights.get(src, 1.0))

        return {
            "image": ten,
            "pathology_targets": torch.from_numpy(path_y),
            "is_ptb_hard_negative": torch.tensor(is_hn, dtype=torch.bool),
            "tb_source_weight": torch.tensor(tb_sw, dtype=torch.float32),
            "source": src,
        }


@torch.no_grad()
def evaluate_v2_6_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Dict[str, Any]:
    model.eval()
    logits_list, targets_list, sources_list, hn_list = [], [], [], []
    for batch in loader:
        x = batch["image"].to(device, non_blocking=(device.type == "cuda"))
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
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


def _verify_zero_tier1_leakage(dedup_report_path: Optional[Path]) -> None:
    if dedup_report_path is None:
        return
    p = Path(dedup_report_path)
    if not p.is_file():
        raise FileNotFoundError(f"Required dedup verification report missing: {p}")
    rep = json.loads(p.read_text(encoding="utf-8"))
    if not bool(rep.get("passed")) or int(rep.get("leaked_into_manifest", -1)) != 0:
        raise RuntimeError(f"Dedup gate failed in {p}: passed={rep.get('passed')}, leaked={rep.get('leaked_into_manifest')}")


def train_raddino_v2_6(
    manifest_jsonl: Path,
    output_dir: Path,
    dedup_report_json: Optional[Path] = None,
    model_id: str = V26_BACKBONE_ID,
    epochs: int = 8,
    batch_size: int = 16,
    grad_accum_steps: int = 2,
    lr_lora: float = 1e-4,
    lr_head: float = 5e-4,
    weight_decay: float = 1e-2,
    warmup_ratio: float = 0.10,
    patience: int = 3,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    head_dropout: float = 0.2,
    loss_type: str = "bce",
    label_smoothing: float = 0.02,
    logit_penalty_weight: float = 1e-3,
    logit_penalty_margin: float = 3.0,
    grad_clip_norm: float = 1.0,
    num_workers: int = 4,
    seed: int = 42,
    device_str: Optional[str] = None,
    resume_if_exists: bool = False,
    grad_checkpointing: bool = True,
    backbone_override: Optional[nn.Module] = None,
    export_merged_on_best: bool = True,
) -> Dict[str, Any]:
    _verify_zero_tier1_leakage(dedup_report_json)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dev, use_amp, amp_dtype = _resolve_l4_amp_device(device_str)
    preprocess_cfg = V26PreprocessConfig()

    train_ds = RadDinoDatasetV26(manifest_jsonl, splits=("train",), augment=True, seed=seed, preprocess_cfg=preprocess_cfg)
    val_ds = RadDinoDatasetV26(manifest_jsonl, splits=("val",), augment=False, seed=seed, preprocess_cfg=preprocess_cfg)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError(f"Empty dataset split in {manifest_jsonl}: train={len(train_ds)}, val={len(val_ds)}")

    tb_src_weights = compute_tb_source_loss_weights(train_ds.records)
    train_ds.tb_source_weights = tb_src_weights

    sampler = build_v2_2_train_sampler(train_ds.records, balance_tb_sources=True)
    dl_kwargs: Dict[str, Any] = {}
    if num_workers > 0:
        dl_kwargs["persistent_workers"] = True
        dl_kwargs["prefetch_factor"] = 2

    train_loader = DataLoader(
        train_ds,
        batch_size=int(batch_size),
        sampler=sampler,
        num_workers=int(num_workers),
        pin_memory=(dev.type == "cuda"),
        worker_init_fn=_worker_init_fn,
        **dl_kwargs,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=(dev.type == "cuda"),
        worker_init_fn=_worker_init_fn,
        **dl_kwargs,
    )

    model = SpectraRadDinoV26Net(
        model_id=model_id,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        head_dropout=head_dropout,
        grad_checkpointing=grad_checkpointing,
        backbone_override=backbone_override,
    ).to(dev)

    pos_w = compute_v2_6_pos_weights(train_ds.target_matrix(), min_w=1.0, max_w=8.0)
    criterion = MaskedBalancedBCELossV26(
        pos_weight=pos_w,
        loss_type=loss_type,
        label_smoothing=label_smoothing,
        ptb_hard_neg_weight=2.0,
        logit_penalty_weight=logit_penalty_weight,
        logit_penalty_margin=logit_penalty_margin,
    ).to(dev)

    param_groups = model.build_optimizer_param_groups(lr_lora=lr_lora, lr_head=lr_head, weight_decay=weight_decay)
    optimizer = torch.optim.AdamW(param_groups)

    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, int(grad_accum_steps))))
    total_steps = max(1, steps_per_epoch * int(epochs))
    warmup_steps = max(1, int(round(float(warmup_ratio) * total_steps)))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.02, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    last_ckpt = output_dir / "last_v2_6.pt"
    best_ckpt = output_dir / "best_v2_6.pt"
    best_merged_ckpt = output_dir / "best_v2_6_merged.pt"
    val_npz = output_dir / "val_outputs_best_v2_6.npz"
    exp_log_p = output_dir / "experiment_log_v2_6.json"

    start_epoch = 1
    best_composite = -1.0
    best_macro = -1.0
    no_improve_epochs = 0
    history: List[Dict[str, Any]] = []

    if resume_if_exists and last_ckpt.is_file():
        ckpt = torch.load(str(last_ckpt), map_location=dev, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_composite = float(ckpt.get("best_composite_score", -1.0))
        best_macro = float(ckpt.get("best_val_macro_auroc", -1.0))
        no_improve_epochs = int(ckpt.get("no_improve_epochs", 0))
        history = list(ckpt.get("history") or [])
        print(f"[RESUME] Resuming v2.6 from epoch {start_epoch}/{epochs} (best_comp={best_composite:.4f})", flush=True)

    param_summary = model.parameter_summary()
    config_log: Dict[str, Any] = {
        "version": "v2.6",
        "backbone_id": model_id,
        "image_size": V26_IMAGE_SIZE,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "lora_target_modules": list(model.lora_target_modules),
        "head_dropout": head_dropout,
        "preprocess": {
            "apply_lung_roi_crop": preprocess_cfg.apply_lung_roi_crop,
            "roi_margin_frac": preprocess_cfg.roi_margin_frac,
            "roi_min_keep_frac": preprocess_cfg.roi_min_keep_frac,
            "apply_pct_clip_1_99": preprocess_cfg.apply_pct_clip_1_99,
            "auto_fix_inverted_polarity": preprocess_cfg.auto_fix_inverted_polarity,
            "allow_horizontal_flip": False,
        },
        "loss_type": loss_type,
        "label_smoothing": label_smoothing,
        "logit_penalty_weight": logit_penalty_weight,
        "logit_penalty_margin": logit_penalty_margin,
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "lr_lora": lr_lora,
        "lr_head": lr_head,
        "weight_decay": weight_decay,
        "warmup_ratio": warmup_ratio,
        "tb_source_weights": tb_src_weights,
        "parameter_summary": param_summary,
        "git_hash": _git_hash_short(),
        "manifest_jsonl": str(manifest_jsonl),
    }

    for epoch in range(start_epoch, int(epochs) + 1):
        t0 = time.monotonic()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        n_batches = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            x = batch["image"].to(dev, non_blocking=(device_str == "cuda" or dev.type == "cuda"))
            y = batch["pathology_targets"].to(dev, non_blocking=(dev.type == "cuda"))
            is_hn = batch["is_ptb_hard_negative"].to(dev, non_blocking=(dev.type == "cuda"))
            tb_sw = batch["tb_source_weight"].to(dev, non_blocking=(dev.type == "cuda"))

            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                out = model(x)
                loss_dict = criterion(
                    pathology_logits=out["pathology_logits"],
                    pathology_targets=y,
                    is_ptb_hard_negative=is_hn,
                    tb_source_weight=tb_sw,
                )
                loss = loss_dict["total_loss"] / float(max(1, int(grad_accum_steps)))

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if step_idx % max(1, int(grad_accum_steps)) == 0 or step_idx == len(train_loader):
                if grad_clip_norm > 0.0:
                    if scaler.is_enabled():
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        float(grad_clip_norm),
                    )
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            run_loss += float(loss_dict["total_loss"].detach().item())
            n_batches += 1

        val_res = evaluate_v2_6_epoch(model, val_loader, device=dev, use_amp=use_amp, amp_dtype=amp_dtype)
        m = val_res["metrics"]
        per_cls = m.get("per_class") or {}
        val_macro = float(m.get("macro_auroc") or 0.0)
        val_tb = float((per_cls.get("TB_ACT_INFILTRATE") or {}).get("auroc") or 0.0)
        val_pneumo = float((per_cls.get("CRIT_PNEUMOTHORAX") or {}).get("auroc") or 0.0)
        val_spn = float((per_cls.get("CA_SPN_NODULE") or {}).get("auroc") or 0.0)
        per_src_tb = val_res["per_source_tb_auroc"]
        worst_tb = min((float(v) for v in per_src_tb.values()), default=val_tb)
        comp_score = compute_composite_v2_6_score(
            val_macro=val_macro,
            per_source_tb_auroc=per_src_tb,
            val_pneumo=val_pneumo,
            val_spn=val_spn,
        )
        elapsed_s = time.monotonic() - t0
        img_per_sec = float(len(train_ds)) / max(elapsed_s, 1e-6)

        improved = comp_score > best_composite
        if improved:
            best_composite = comp_score
            best_macro = max(best_macro, val_macro)
            no_improve_epochs = 0
            _atomic_save_checkpoint(
                {
                    "epoch": epoch,
                    "version": "v2.6",
                    "model_state_dict": model.state_dict(),
                    "best_composite_score": best_composite,
                    "best_val_macro_auroc": val_macro,
                    "config": config_log,
                },
                best_ckpt,
            )
            np.savez_compressed(
                val_npz,
                logits=val_res["logits"].astype(np.float32),
                targets=val_res["targets"].astype(np.int64),
                sources=val_res["sources"],
                is_hard_neg=val_res["is_hard_neg"],
                labels=np.array(PATHOLOGY_LABELS),
            )
            if export_merged_on_best:
                model.merge_and_export_inference_checkpoint(best_merged_ckpt)
        else:
            no_improve_epochs += 1

        ep_rec = {
            "epoch": epoch,
            "train_loss": round(run_loss / max(1, n_batches), 5),
            "val_macro_auroc": round(val_macro, 5),
            "val_tb_auroc": round(val_tb, 5),
            "val_tb_auroc_by_source": per_src_tb,
            "worst_hosp_tb_auroc": round(worst_tb, 5),
            "val_pneumo_auroc": round(val_pneumo, 5),
            "val_spn_auroc": round(val_spn, 5),
            "composite_score": round(comp_score, 5),
            "img_per_sec": round(img_per_sec, 1),
            "elapsed_s": round(elapsed_s, 2),
        }
        history.append(ep_rec)
        print(
            f"[Epoch {epoch:02d}/{epochs}] loss={ep_rec['train_loss']:.4f} val_macro={val_macro:.4f} "
            f"val_tb={val_tb:.4f} worst_tb={worst_tb:.4f} ptx={val_pneumo:.4f} spn={val_spn:.4f} "
            f"comp={comp_score:.4f} ({img_per_sec:.1f} img/s)",
            flush=True,
        )

        _atomic_save_checkpoint(
            {
                "epoch": epoch,
                "version": "v2.6",
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_composite_score": best_composite,
                "best_val_macro_auroc": best_macro,
                "no_improve_epochs": no_improve_epochs,
                "history": history,
                "config": config_log,
            },
            last_ckpt,
        )
        early_stopped = no_improve_epochs >= int(patience)
        exp_payload = {
            "config": config_log,
            "best_val_macro_auroc": round(max(best_macro, val_macro), 5),
            "best_composite_score": round(best_composite, 5),
            "last_epoch": epoch,
            "early_stopped": early_stopped,
            "history": history,
        }
        exp_log_p.write_text(json.dumps(exp_payload, indent=2), encoding="utf-8")
        if early_stopped:
            print(f"[EARLY STOP] No composite improvement for {patience} epochs; stopping at epoch {epoch}.", flush=True)
            break

    return {
        "best_ckpt": str(best_ckpt),
        "best_merged_ckpt": str(best_merged_ckpt) if best_merged_ckpt.is_file() else None,
        "last_ckpt": str(last_ckpt),
        "val_outputs_npz": str(val_npz),
        "experiment_log": str(exp_log_p),
        "best_composite_score": round(best_composite, 5),
        "history": history,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train SPECTRA-LHI v2.6 (RAD-DINO + All-Linear LoRA)")
    p.add_argument("--manifest-jsonl", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--dedup-report-json", type=Path, default=None)
    p.add_argument("--model-id", type=str, default=V26_BACKBONE_ID)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum-steps", type=int, default=2)
    p.add_argument("--lr-lora", type=float, default=1e-4)
    p.add_argument("--lr-head", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--warmup-ratio", type=float, default=0.10)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--head-dropout", type=float, default=0.2)
    p.add_argument("--loss-type", type=str, choices=("bce", "asl"), default="bce")
    p.add_argument("--label-smoothing", type=float, default=0.02)
    p.add_argument("--logit-penalty-weight", type=float, default=1e-3)
    p.add_argument("--logit-penalty-margin", type=float, default=3.0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume-if-exists", action="store_true")
    p.add_argument("--no-grad-checkpointing", action="store_true")
    p.add_argument("--no-export-merged-on-best", action="store_true")
    return p


def _cli() -> None:
    args = build_arg_parser().parse_args()

    res = train_raddino_v2_6(
        manifest_jsonl=args.manifest_jsonl,
        output_dir=args.output_dir,
        dedup_report_json=args.dedup_report_json,
        model_id=args.model_id,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr_lora=args.lr_lora,
        lr_head=args.lr_head,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        patience=args.patience,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        head_dropout=args.head_dropout,
        loss_type=args.loss_type,
        label_smoothing=args.label_smoothing,
        logit_penalty_weight=args.logit_penalty_weight,
        logit_penalty_margin=args.logit_penalty_margin,
        num_workers=args.num_workers,
        seed=args.seed,
        resume_if_exists=args.resume_if_exists,
        grad_checkpointing=not args.no_grad_checkpointing,
        export_merged_on_best=not args.no_export_merged_on_best,
    )
    print(json.dumps({"best_composite_score": res["best_composite_score"], "best_merged_ckpt": res["best_merged_ckpt"]}, indent=2))


if __name__ == "__main__":
    _cli()
