"""SPECTRA-LHI v2 2-Phase Curriculum Trainer with EMA, Layer-wise LR Decay & Smoke-Test."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_curve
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

from .losses_v2 import (
    CAMBoxAlignmentLoss,
    HomoscedasticMultiTaskLoss,
    MaskedAsymmetricLoss,
    SegDiceBCELoss,
)
from .model_v2 import ModelEMA, SpectraLHIV2Net
from .ontology_v2 import LABEL_NEGATIVE, LABEL_POSITIVE, LABEL_UNANNOTATED, PATHOLOGY_LABELS, QA_LABELS, SEG_ANATOMICAL_MASKS


class SyntheticLHIv2Dataset(Dataset):
    """Synthetic thoracic phantom dataset for offline CPU unit & smoke-test verification."""

    def __init__(self, n_samples: int = 24, image_size: int = 128, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)
        self.images: List[torch.Tensor] = []
        self.path_targets: List[torch.Tensor] = []
        self.qa_targets: List[torch.Tensor] = []
        self.seg_masks: List[torch.Tensor] = []
        self.has_seg: List[torch.Tensor] = []
        self.box_masks: List[torch.Tensor] = []
        self.has_box: List[torch.Tensor] = []

        seg_h = image_size // 4
        seg_w = image_size // 4
        cam_h = image_size // 8
        cam_w = image_size // 8

        for i in range(n_samples):
            img = np.zeros((3, image_size, image_size), dtype=np.float32) + 0.15
            # Left/right lung background ellipses
            yy, xx = np.mgrid[0:image_size, 0:image_size]
            r_lung = ((xx - 0.32 * image_size) / (0.16 * image_size)) ** 2 + ((yy - 0.48 * image_size) / (0.30 * image_size)) ** 2 <= 1.0
            l_lung = ((xx - 0.68 * image_size) / (0.16 * image_size)) ** 2 + ((yy - 0.48 * image_size) / (0.30 * image_size)) ** 2 <= 1.0
            heart = ((xx - 0.56 * image_size) / (0.14 * image_size)) ** 2 + ((yy - 0.62 * image_size) / (0.16 * image_size)) ** 2 <= 1.0
            img[:, r_lung | l_lung] = 0.25
            img[:, heart] = 0.72

            path_y = np.zeros(len(PATHOLOGY_LABELS), dtype=np.int64)
            # Mark last two rare classes as unannotated (-9) on odd samples to verify masking
            if i % 2 == 1:
                path_y[-1] = LABEL_UNANNOTATED

            box_m = np.zeros((len(PATHOLOGY_LABELS), cam_h, cam_w), dtype=np.float32)
            has_b = np.zeros(len(PATHOLOGY_LABELS), dtype=np.bool_)

            # Pattern A: Right apical infiltrate (idx 0)
            if i % 3 == 0:
                lesion = ((xx - 0.30 * image_size) ** 2 + (yy - 0.28 * image_size) ** 2) <= (0.07 * image_size) ** 2
                img[:, lesion] = 0.85
                path_y[0] = LABEL_POSITIVE
                box_m[0, int(0.18 * cam_h) : int(0.40 * cam_h), int(0.20 * cam_w) : int(0.42 * cam_w)] = 1.0
                has_b[0] = True

            # Pattern B: Right pleural effusion (PLEURA_EFFUSION_RIGHT idx 14)
            eff_idx = PATHOLOGY_LABELS.index("PLEURA_EFFUSION_RIGHT")
            if i % 3 == 1:
                eff_zone = r_lung & (yy >= 0.58 * image_size)
                img[:, eff_zone] = 0.88
                path_y[eff_idx] = LABEL_POSITIVE
                box_m[eff_idx, int(0.55 * cam_h) : int(0.82 * cam_h), int(0.16 * cam_w) : int(0.46 * cam_w)] = 1.0
                has_b[eff_idx] = True

            qa_y = np.zeros(len(QA_LABELS), dtype=np.int64)
            if i % 4 == 0:
                qa_y[1] = LABEL_POSITIVE  # Synthetic extrapulmonary artifact label

            seg = np.zeros((len(SEG_ANATOMICAL_MASKS), seg_h, seg_w), dtype=np.float32)
            sy, sx = np.mgrid[0:seg_h, 0:seg_w]
            seg[0] = (((sx - 0.32 * seg_w) / (0.16 * seg_w)) ** 2 + ((sy - 0.48 * seg_h) / (0.30 * seg_h)) ** 2 <= 1.0).astype(np.float32)
            seg[1] = (((sx - 0.68 * seg_w) / (0.16 * seg_w)) ** 2 + ((sy - 0.48 * seg_h) / (0.30 * seg_h)) ** 2 <= 1.0).astype(np.float32)
            seg[2] = (((sx - 0.56 * seg_w) / (0.14 * seg_w)) ** 2 + ((sy - 0.62 * seg_h) / (0.16 * seg_h)) ** 2 <= 1.0).astype(np.float32)

            self.images.append(torch.from_numpy(img))
            self.path_targets.append(torch.from_numpy(path_y))
            self.qa_targets.append(torch.from_numpy(qa_y))
            self.seg_masks.append(torch.from_numpy(seg))
            self.has_seg.append(torch.tensor(True))
            self.box_masks.append(torch.from_numpy(box_m))
            self.has_box.append(torch.from_numpy(has_b))

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "image": self.images[idx],
            "pathology_targets": self.path_targets[idx],
            "qa_targets": self.qa_targets[idx],
            "seg_masks": self.seg_masks[idx],
            "has_seg": self.has_seg[idx],
            "box_masks": self.box_masks[idx],
            "has_box": self.has_box[idx],
        }


def compute_validation_metrics(probs: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
    """Compute Macro-AUPRC & Sensitivity@95%Specificity strictly over valid {0, 1} labels."""
    auprcs: List[float] = []
    sens_95spec: List[float] = []

    for c in range(targets.shape[1]):
        valid = (targets[:, c] == LABEL_NEGATIVE) | (targets[:, c] == LABEL_POSITIVE)
        if not np.any(valid):
            continue
        y_true = targets[valid, c]
        y_score = probs[valid, c]
        if len(np.unique(y_true)) < 2:
            continue
        auprcs.append(float(average_precision_score(y_true, y_score)))
        fpr, tpr, _ = roc_curve(y_true, y_score)
        # Sensitivity where Specificity >= 0.95 (i.e. FPR <= 0.05)
        eligible = tpr[fpr <= 0.05]
        sens_95spec.append(float(np.max(eligible)) if len(eligible) > 0 else 0.0)

    return {
        "macro_auprc": round(float(np.mean(auprcs)), 4) if auprcs else 0.0,
        "mean_sens_at_95spec": round(float(np.mean(sens_95spec)), 4) if sens_95spec else 0.0,
        "evaluated_classes": len(auprcs),
    }


@dataclass
class TrainingSummary:
    phase1_losses: List[float]
    phase2_losses: List[float]
    val_metrics: Dict[str, float]
    checkpoint_path: str


def run_training(
    model: SpectraLHIV2Net,
    train_loader: DataLoader,
    val_loader: DataLoader,
    output_dir: Path,
    phase1_epochs: int = 1,
    phase2_epochs: int = 1,
    base_lr: float = 2e-4,
    grad_clip: float = 1.0,
    patience: int = 4,
    device: str = "cpu",
) -> TrainingSummary:
    """Execute 2-Phase training (Linear Probe -> Layer-wise LR Decay) with EMA & EarlyStopping."""
    output_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    model.to(dev)

    asl_loss = MaskedAsymmetricLoss(gamma_neg=4.0, gamma_pos=0.0, clip=0.05).to(dev)
    qa_loss_fn = MaskedAsymmetricLoss(gamma_neg=2.0, gamma_pos=0.0, clip=0.0).to(dev)
    seg_loss_fn = SegDiceBCELoss().to(dev)
    cam_loss_fn = CAMBoxAlignmentLoss().to(dev)
    mtl_loss = HomoscedasticMultiTaskLoss(n_tasks=4).to(dev)

    ema = ModelEMA(model, decay=0.999)

    def _run_epoch(opt: torch.optim.Optimizer, sched: Optional[Any], step_counter: int) -> Tuple[float, int]:
        model.train()
        running = 0.0
        n_batches = 0
        for batch in train_loader:
            x = batch["image"].to(dev)
            y_path = batch["pathology_targets"].to(dev)
            y_qa = batch["qa_targets"].to(dev)
            seg_t = batch["seg_masks"].to(dev)
            has_seg = batch["has_seg"].to(dev)
            seg_ch_mask = batch.get("seg_channel_mask")
            if seg_ch_mask is not None:
                seg_ch_mask = seg_ch_mask.to(dev)
            box_m = batch["box_masks"].to(dev)
            has_box = batch["has_box"].to(dev)

            opt.zero_grad(set_to_none=True)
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

            total.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(mtl_loss.parameters()), max_norm=grad_clip)
            opt.step()

            step_counter += 1
            eff_decay = min(0.999, (1.0 + step_counter) / (10.0 + step_counter))
            ema.update(model, step_decay=eff_decay)
            running += float(total.item())
            n_batches += 1

        if sched is not None:
            sched.step()
        return running / max(1, n_batches), step_counter

    global_step = 0
    # Phase 1: Frozen backbone linear probe / FPN + heads warmup
    model.set_phase_1_freeze()
    opt_p1 = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad] + list(mtl_loss.parameters()),
        lr=base_lr * 2.0,
        weight_decay=1e-4,
    )
    phase1_losses: List[float] = []
    for _ in range(max(1, phase1_epochs)):
        loss_val, global_step = _run_epoch(opt_p1, None, global_step)
        phase1_losses.append(round(loss_val, 5))

    # Phase 2: Gradual unfreezing with Layer-wise LR decay + CosineAnnealingLR + EarlyStopping
    param_groups = model.set_phase_2_param_groups(base_lr=base_lr, decay=0.75)
    param_groups.append({"params": list(mtl_loss.parameters()), "lr": base_lr})
    opt_p2 = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    sched_p2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p2, T_max=max(1, phase2_epochs))

    phase2_losses: List[float] = []
    best_auprc = -1.0
    best_metrics: Dict[str, float] = {}
    no_improve = 0
    ckpt_path = output_dir / "best_v2.pt"

    for _ in range(max(1, phase2_epochs)):
        loss_val, global_step = _run_epoch(opt_p2, sched_p2, global_step)
        phase2_losses.append(round(loss_val, 5))

        val_metrics = evaluate_model(ema.ema_model, val_loader, device=device)
        score = val_metrics["macro_auprc"]
        if score >= best_auprc:
            best_auprc = score
            best_metrics = val_metrics
            no_improve = 0
            torch.save(
                {
                    "ema_state_dict": ema.ema_model.state_dict(),
                    "val_metrics": val_metrics,
                    "pathology_labels": list(PATHOLOGY_LABELS),
                    "qa_labels": list(QA_LABELS),
                },
                ckpt_path,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    return TrainingSummary(
        phase1_losses=phase1_losses,
        phase2_losses=phase2_losses,
        val_metrics=best_metrics,
        checkpoint_path=str(ckpt_path),
    )


@torch.no_grad()
def evaluate_model(model: torch.nn.Module, loader: DataLoader, device: str = "cpu") -> Dict[str, float]:
    """Evaluate EMA/model probabilities across validation dataloader."""
    model.eval()
    dev = torch.device(device)
    all_probs: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    for batch in loader:
        x = batch["image"].to(dev)
        out = model(x)
        probs = torch.sigmoid(out["pathology_logits"]).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(batch["pathology_targets"].numpy())

    return compute_validation_metrics(np.vstack(all_probs), np.vstack(all_targets))


def run_smoke_test(output_dir: Optional[Path] = None) -> TrainingSummary:
    """Execute end-to-end CPU training + EMA validation smoke test on synthetic phantoms."""
    train_ds = SyntheticLHIv2Dataset(n_samples=12, image_size=128, seed=11)
    val_ds = SyntheticLHIv2Dataset(n_samples=9, image_size=128, seed=99)
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=3, shuffle=False)

    net = SpectraLHIV2Net(backbone_name="convnext_tiny", pretrained=False)
    target_dir = output_dir or Path(tempfile.mkdtemp(prefix="spectra_lhi_v2_smoke_"))
    return run_training(
        model=net,
        train_loader=train_loader,
        val_loader=val_loader,
        output_dir=target_dir,
        phase1_epochs=1,
        phase2_epochs=2,
        base_lr=4e-4,
        device="cpu",
    )


def _main() -> None:
    parser = argparse.ArgumentParser(description="SPECTRA-LHI v2 2-Phase Trainer")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast offline CPU verification")
    parser.add_argument("--output-dir", type=Path, default=None, help="Checkpoint output directory")
    args = parser.parse_args()

    if args.smoke_test:
        res = run_smoke_test(output_dir=args.output_dir)
        print(
            json.dumps(
                {
                    "status": "SMOKE_TEST_PASSED",
                    "phase1_losses": res.phase1_losses,
                    "phase2_losses": res.phase2_losses,
                    "val_metrics": res.val_metrics,
                    "checkpoint_path": res.checkpoint_path,
                },
                indent=2,
            )
        )
    else:
        raise SystemExit("Pass --smoke-test for offline verification or integrate real Manifest DataLoader.")


if __name__ == "__main__":
    _main()
