"""SPECTRA-LHI v2 Loss Functions: 4-State Masked ASL, Seg Dice+BCE, CAM-Box & Uncertainty."""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ontology_v2 import LABEL_NEGATIVE, LABEL_POSITIVE, LABEL_UNANNOTATED, LABEL_UNCERTAIN


class MaskedAsymmetricLoss(nn.Module):
    """Multi-label Asymmetric Loss supporting 4-state targets {0, 1, -1 (uncertain), -9 (missing)}.

    Zero-weight masks out unannotated (`-9`) labels completely so missing diseases across
    heterogeneous datasets are never treated as negatives. Uncertain (`-1`) labels can either be
    ignored or weighted softly (`target=0.5`).
    """

    def __init__(
        self,
        gamma_neg: float = 4.0,
        gamma_pos: float = 0.0,
        clip: float = 0.05,
        uncertain_policy: str = "ignore",
        uncertain_weight: float = 0.25,
        eps: float = 1e-7,
    ) -> None:
        super().__init__()
        if uncertain_policy not in {"ignore", "soft"}:
            raise ValueError(f"Unsupported uncertain_policy: {uncertain_policy}")
        self.gamma_neg = float(gamma_neg)
        self.gamma_pos = float(gamma_pos)
        self.clip = float(clip)
        self.uncertain_policy = uncertain_policy
        self.uncertain_weight = float(uncertain_weight)
        self.eps = float(eps)

    def forward(self, logits: torch.Tensor, raw_targets: torch.Tensor) -> torch.Tensor:
        """Compute masked asymmetric loss normalized by active sample-label weights (FP32-safe)."""
        logits = logits.float()
        probs = torch.sigmoid(logits)
        xs_pos = probs.clamp(min=self.eps, max=1.0 - self.eps)
        xs_neg = (1.0 - probs + self.clip).clamp(min=self.eps, max=1.0)

        # Build float targets & explicit sample-label validity weights
        targets = torch.zeros_like(logits)
        weights = torch.zeros_like(logits)

        pos_mask = raw_targets == LABEL_POSITIVE
        neg_mask = raw_targets == LABEL_NEGATIVE
        unc_mask = raw_targets == LABEL_UNCERTAIN

        targets = torch.where(pos_mask, torch.ones_like(targets), targets)
        weights = torch.where(pos_mask | neg_mask, torch.ones_like(weights), weights)

        if self.uncertain_policy == "soft":
            targets = torch.where(unc_mask, torch.full_like(targets, 0.5), targets)
            weights = torch.where(unc_mask, torch.full_like(weights, self.uncertain_weight), weights)
        # Note: LABEL_UNANNOTATED (-9) and ignored -1 retain weight = 0.0

        los_pos = targets * torch.log(xs_pos)
        los_neg = (1.0 - targets) * torch.log(xs_neg)
        loss = los_pos + los_neg

        if self.gamma_neg > 0.0 or self.gamma_pos > 0.0:
            pt = xs_pos * targets + xs_neg * (1.0 - targets)
            one_sided_gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
            focal_mod = torch.pow(1.0 - pt, one_sided_gamma)
            loss = loss * focal_mod

        weighted_loss = -loss * weights
        denom = weights.sum().clamp(min=1.0)
        return weighted_loss.sum() / denom


class SegDiceBCELoss(nn.Module):
    """Soft Dice + BCE loss over 6 anatomical chest segmentation masks."""

    def __init__(self, dice_weight: float = 0.5, bce_weight: float = 0.5, smooth: float = 1e-4) -> None:
        super().__init__()
        self.dice_weight = float(dice_weight)
        self.bce_weight = float(bce_weight)
        self.smooth = float(smooth)

    def forward(
        self,
        seg_logits: torch.Tensor,
        seg_targets: torch.Tensor,
        has_seg_mask: Optional[torch.Tensor] = None,
        seg_channel_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        seg_logits = seg_logits.float()
        if has_seg_mask is not None:
            valid = has_seg_mask.bool()
            if not torch.any(valid):
                return seg_logits.sum() * 0.0
            seg_logits = seg_logits[valid]
            seg_targets = seg_targets[valid]
            if seg_channel_mask is not None:
                seg_channel_mask = seg_channel_mask[valid]

        if seg_targets.shape[-2:] != seg_logits.shape[-2:]:
            seg_targets = F.interpolate(seg_targets.float(), size=seg_logits.shape[-2:], mode="nearest")
        else:
            seg_targets = seg_targets.float()

        bce_elem = F.binary_cross_entropy_with_logits(seg_logits, seg_targets, reduction="none")
        probs = torch.sigmoid(seg_logits)

        dims = (-2, -1)
        inter = (probs * seg_targets).sum(dim=dims)
        union = probs.sum(dim=dims) + seg_targets.sum(dim=dims)
        dice_per_ch = 1.0 - ((2.0 * inter + self.smooth) / (union + self.smooth))

        if seg_channel_mask is not None:
            ch_w = seg_channel_mask.float()
            bce = (bce_elem.mean(dim=dims) * ch_w).sum() / ch_w.sum().clamp(min=1.0)
            dice_loss = (dice_per_ch * ch_w).sum() / ch_w.sum().clamp(min=1.0)
        else:
            bce = bce_elem.mean()
            dice_loss = dice_per_ch.mean()

        return self.bce_weight * bce + self.dice_weight * dice_loss


class CAMBoxAlignmentLoss(nn.Module):
    """Weakly-supervised localization loss aligning class CAM maps with ground-truth boxes."""

    def __init__(self, com_weight: float = 0.25, eps: float = 1e-6) -> None:
        super().__init__()
        self.com_weight = float(com_weight)
        self.eps = float(eps)

    def forward(
        self,
        cam_maps: torch.Tensor,
        box_masks: Optional[torch.Tensor],
        has_box: Optional[torch.Tensor],
    ) -> torch.Tensor:
        cam_maps = cam_maps.float()
        if box_masks is None or has_box is None:
            return cam_maps.sum() * 0.0

        active = has_box.bool()
        if not torch.any(active):
            return cam_maps.sum() * 0.0

        # Resize box masks cleanly to CAM spatial resolution (H_f, W_f)
        if box_masks.shape[-2:] != cam_maps.shape[-2:]:
            box_resized = F.interpolate(box_masks.float(), size=cam_maps.shape[-2:], mode="nearest")
        else:
            box_resized = box_masks.float()

        cam_prob = torch.sigmoid(cam_maps)
        selected_cam = cam_prob[active]  # (N_act, H_f, W_f)
        selected_box = box_resized[active]  # (N_act, H_f, W_f)

        # Energy-inside-box & Soft IoU objective
        inter = (selected_cam * selected_box).sum(dim=(-2, -1))
        union = (selected_cam + selected_box - selected_cam * selected_box).sum(dim=(-2, -1)) + self.eps
        iou_loss = (1.0 - inter / union).mean()

        # Center-of-mass L1 alignment in normalized [0, 1] coordinates
        h_f, w_f = cam_maps.shape[-2:]
        yy = torch.linspace(0.0, 1.0, h_f, device=cam_maps.device, dtype=cam_maps.dtype).view(1, h_f, 1)
        xx = torch.linspace(0.0, 1.0, w_f, device=cam_maps.device, dtype=cam_maps.dtype).view(1, 1, w_f)

        cam_mass = selected_cam.sum(dim=(-2, -1)).clamp(min=self.eps)
        box_mass = selected_box.sum(dim=(-2, -1)).clamp(min=self.eps)

        cam_cy = (selected_cam * yy).sum(dim=(-2, -1)) / cam_mass
        cam_cx = (selected_cam * xx).sum(dim=(-2, -1)) / cam_mass
        box_cy = (selected_box * yy).sum(dim=(-2, -1)) / box_mass
        box_cx = (selected_box * xx).sum(dim=(-2, -1)) / box_mass

        com_loss = (torch.abs(cam_cy - box_cy) + torch.abs(cam_cx - box_cx)).mean() * 0.5
        return iou_loss + self.com_weight * com_loss


class HomoscedasticMultiTaskLoss(nn.Module):
    """Kendall-Gal homoscedastic uncertainty weighting over multi-task objectives."""

    def __init__(self, n_tasks: int = 4) -> None:
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(n_tasks, dtype=torch.float32))

    def forward(
        self,
        task_losses: Sequence[torch.Tensor],
        active_mask: Optional[Sequence[bool]] = None,
    ) -> torch.Tensor:
        if len(task_losses) != self.log_vars.numel():
            raise ValueError(f"Expected {self.log_vars.numel()} task losses, got {len(task_losses)}.")
        total = task_losses[0].new_tensor(0.0)
        clamped_lv = self.log_vars.clamp(min=-4.0, max=4.0)
        for idx, loss_val in enumerate(task_losses):
            lv_f = loss_val.float()
            if active_mask is not None and not bool(active_mask[idx]):
                total = total + 0.0 * lv_f
                continue
            precision = torch.exp(-clamped_lv[idx])
            total = total + 0.5 * precision * lv_f + 0.5 * clamped_lv[idx]
        return total

