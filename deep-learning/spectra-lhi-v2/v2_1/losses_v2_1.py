"""SPECTRA-LHI v2.1 Loss Functions: Strict -9/NaN Masked ASL, PosWeight, Side-Agnostic Effusion & CAM-Box."""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from spectra_lhi_v2.ontology_v2 import (
    LABEL_NEGATIVE,
    LABEL_POSITIVE,
    LABEL_UNANNOTATED,
    LABEL_UNCERTAIN,
    PATHOLOGY_LABELS,
)
from . import DEFAULT_LHI_FOCUS_MULTIPLIERS, PARENCHYMAL_CLASSES


def compute_class_pos_weights(
    targets: np.ndarray,
    min_w: float = 1.0,
    max_w: float = 6.0,
    focus_boost: Optional[Mapping[str, float]] = None,
) -> torch.Tensor:
    """Compute controlled sqrt(N_neg / max(1, N_pos)) positive weights per pathology class."""
    arr = np.asarray(targets)
    if arr.ndim != 2 or arr.shape[1] != len(PATHOLOGY_LABELS):
        raise ValueError(f"Expected targets of shape (N, {len(PATHOLOGY_LABELS)}), got {arr.shape}")

    boost = dict(DEFAULT_LHI_FOCUS_MULTIPLIERS if focus_boost is None else focus_boost)
    weights = np.ones(len(PATHOLOGY_LABELS), dtype=np.float32)

    for c, lbl in enumerate(PATHOLOGY_LABELS):
        col = arr[:, c].astype(np.float64)
        valid = np.isfinite(col) & ((col == float(LABEL_NEGATIVE)) | (col == float(LABEL_POSITIVE)))
        if not np.any(valid):
            weights[c] = 1.0
            continue
        col_v = col[valid]
        n_pos = float(np.sum(col_v == float(LABEL_POSITIVE)))
        n_neg = float(np.sum(col_v == float(LABEL_NEGATIVE)))
        if n_pos <= 0.0 or n_neg <= 0.0:
            base_w = 1.0
        else:
            base_w = float(np.clip(np.sqrt(n_neg / max(1.0, n_pos)), min_w, max_w))
        mult = float(boost.get(lbl, 1.0))
        weights[c] = float(np.clip(base_w * mult, min_w, max_w * 1.5))

    return torch.from_numpy(weights)


class StrictMaskedAsymmetricLoss(nn.Module):
    """Strict 4-state + NaN Masked Asymmetric Loss with controlled class pos_weight & class-balanced mean.

    Zero-weight masks out LABEL_UNANNOTATED (-9), NaN, and ignored LABEL_UNCERTAIN (-1) entries.
    Lowering gamma_neg (e.g. 2.0) and clip (0.02) prevents negative-logit clustering seen in v2.
    """

    def __init__(
        self,
        gamma_neg: float = 2.0,
        gamma_pos: float = 0.0,
        clip: float = 0.02,
        uncertain_policy: str = "ignore",
        uncertain_weight: float = 0.25,
        pos_weight: Optional[torch.Tensor] = None,
        class_balanced_mean: bool = True,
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
        self.class_balanced_mean = bool(class_balanced_mean)
        self.eps = float(eps)

        if pos_weight is not None:
            self.register_buffer("pos_weight", torch.as_tensor(pos_weight, dtype=torch.float32).clone())
        else:
            self.register_buffer("pos_weight", None)

    def forward(self, logits: torch.Tensor, raw_targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        rt_f = raw_targets.float()
        probs = torch.sigmoid(logits_f)
        xs_pos = probs.clamp(min=self.eps, max=1.0 - self.eps)
        xs_neg = (1.0 - probs + self.clip).clamp(min=self.eps, max=1.0)

        valid_num = torch.isfinite(rt_f)
        pos_mask = valid_num & (rt_f == float(LABEL_POSITIVE))
        neg_mask = valid_num & (rt_f == float(LABEL_NEGATIVE))
        unc_mask = valid_num & (rt_f == float(LABEL_UNCERTAIN))

        targets = torch.zeros_like(logits_f)
        weights = torch.zeros_like(logits_f)
        targets = torch.where(pos_mask, torch.ones_like(targets), targets)
        weights = torch.where(pos_mask | neg_mask, torch.ones_like(weights), weights)

        if self.uncertain_policy == "soft":
            targets = torch.where(unc_mask, torch.full_like(targets, 0.5), targets)
            weights = torch.where(unc_mask, torch.full_like(weights, self.uncertain_weight), weights)

        los_pos = targets * torch.log(xs_pos)
        if self.pos_weight is not None:
            pw = self.pos_weight.to(device=logits_f.device, dtype=logits_f.dtype).view(1, -1)
            los_pos = los_pos * pw
        los_neg = (1.0 - targets) * torch.log(xs_neg)
        loss = los_pos + los_neg

        if self.gamma_neg > 0.0 or self.gamma_pos > 0.0:
            pt = xs_pos * targets + xs_neg * (1.0 - targets)
            one_sided_gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
            focal_mod = torch.pow(1.0 - pt, one_sided_gamma)
            loss = loss * focal_mod

        weighted_loss = -loss * weights
        if not self.class_balanced_mean:
            denom = weights.sum().clamp(min=1.0)
            return weighted_loss.sum() / denom

        # Average within each annotated class first so high-prevalence TB does not drown rare LHI classes
        cls_weights = weights.sum(dim=0)
        active_cls = cls_weights > 0.0
        if not torch.any(active_cls):
            return logits_f.sum() * 0.0
        cls_losses = weighted_loss.sum(dim=0)[active_cls] / cls_weights[active_cls]
        return cls_losses.mean()


class SideAgnosticEffusionLoss(nn.Module):
    """Supervises unlateralized pleural effusion labels using max(logit_right, logit_left)."""

    def __init__(self, pos_weight: float = 2.0) -> None:
        super().__init__()
        self.idx_r = PATHOLOGY_LABELS.index("PLEURA_EFFUSION_RIGHT")
        self.idx_l = PATHOLOGY_LABELS.index("PLEURA_EFFUSION_LEFT")
        self.pos_weight = float(pos_weight)

    def forward(self, logits: torch.Tensor, effusion_any_targets: Optional[torch.Tensor]) -> torch.Tensor:
        logits_f = logits.float()
        if effusion_any_targets is None:
            return logits_f.sum() * 0.0
        t_f = effusion_any_targets.float()
        valid = torch.isfinite(t_f) & ((t_f == float(LABEL_NEGATIVE)) | (t_f == float(LABEL_POSITIVE)))
        if not torch.any(valid):
            return logits_f.sum() * 0.0
        max_eff_logit = torch.maximum(logits_f[:, self.idx_r], logits_f[:, self.idx_l])[valid]
        y_v = t_f[valid]
        pw = torch.tensor(self.pos_weight, device=logits_f.device, dtype=logits_f.dtype)
        return F.binary_cross_entropy_with_logits(max_eff_logit, y_v, pos_weight=pw)


class FocalCAMBoxAlignmentLoss(nn.Module):
    """Aligns focal class CAMs with expert bounding boxes while suppressing out-of-box & cardiac noise."""

    DEFAULT_CLASS_WEIGHTS: Dict[str, float] = {
        "CA_MASS": 1.5,
        "CA_SPN_NODULE": 1.5,
        "TB_ACT_CAVITATION": 1.5,
        "PLEURA_EFFUSION_RIGHT": 1.5,
        "PLEURA_EFFUSION_LEFT": 1.5,
        "CARDIO_CARDIOMEGALY": 1.5,
        "TB_INACT_FIBROSIS": 1.5,
    }

    def __init__(
        self,
        com_weight: float = 0.25,
        bg_weight: float = 0.25,
        cardiac_leak_weight: float = 0.15,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.com_weight = float(com_weight)
        self.bg_weight = float(bg_weight)
        self.cardiac_leak_weight = float(cardiac_leak_weight)
        self.eps = float(eps)

        cw = torch.ones(len(PATHOLOGY_LABELS), dtype=torch.float32)
        p_mask = torch.zeros(len(PATHOLOGY_LABELS), dtype=torch.bool)
        for i, lbl in enumerate(PATHOLOGY_LABELS):
            cw[i] = float(self.DEFAULT_CLASS_WEIGHTS.get(lbl, 1.0))
            if lbl in PARENCHYMAL_CLASSES:
                p_mask[i] = True
        self.register_buffer("class_weights", cw)
        self.register_buffer("parenchymal_mask", p_mask)

    def forward(
        self,
        cam_maps: torch.Tensor,
        box_masks: Optional[torch.Tensor],
        has_box: Optional[torch.Tensor],
        seg_probs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        cam_f = cam_maps.float()
        if box_masks is None or has_box is None:
            return cam_f.sum() * 0.0

        active = has_box.bool()
        if not torch.any(active):
            return cam_f.sum() * 0.0

        b_sz, n_cls, h_f, w_f = cam_f.shape
        box_f = box_masks.float()
        if box_f.shape[-2:] != (h_f, w_f):
            box_f = F.interpolate(box_f, size=(h_f, w_f), mode="nearest")

        cam_prob = torch.sigmoid(cam_f)
        cw_full = self.class_weights.to(cam_f.device, cam_f.dtype).view(1, n_cls).expand(b_sz, n_cls)

        sel_cam = cam_prob[active]
        sel_box = box_f[active]
        sel_cw = cw_full[active]

        inter = (sel_cam * sel_box).sum(dim=(-2, -1))
        union = (sel_cam + sel_box - sel_cam * sel_box).sum(dim=(-2, -1)) + self.eps
        iou_loss = 1.0 - inter / union

        yy = torch.linspace(0.0, 1.0, h_f, device=cam_f.device, dtype=cam_f.dtype).view(1, h_f, 1)
        xx = torch.linspace(0.0, 1.0, w_f, device=cam_f.device, dtype=cam_f.dtype).view(1, 1, w_f)
        cam_mass = sel_cam.sum(dim=(-2, -1)).clamp(min=self.eps)
        box_mass = sel_box.sum(dim=(-2, -1)).clamp(min=self.eps)
        com_loss = (
            torch.abs((sel_cam * yy).sum(dim=(-2, -1)) / cam_mass - (sel_box * yy).sum(dim=(-2, -1)) / box_mass)
            + torch.abs((sel_cam * xx).sum(dim=(-2, -1)) / cam_mass - (sel_box * xx).sum(dim=(-2, -1)) / box_mass)
        ) * 0.5

        outside = (1.0 - sel_box).clamp(min=0.0)
        bg_pen = (sel_cam * outside).sum(dim=(-2, -1)) / outside.sum(dim=(-2, -1)).clamp(min=self.eps)

        per_item_loss = iou_loss + self.com_weight * com_loss + self.bg_weight * bg_pen

        if seg_probs is not None and self.cardiac_leak_weight > 0.0:
            heart_low = F.interpolate(seg_probs[:, 2:3].detach().float(), size=(h_f, w_f), mode="bilinear", align_corners=False)
            heart_dil = F.max_pool2d(heart_low, kernel_size=3, stride=1, padding=1).expand(b_sz, n_cls, h_f, w_f)
            par_exp = self.parenchymal_mask.to(cam_f.device).view(1, n_cls).expand(b_sz, n_cls)
            sel_heart = heart_dil[active]
            sel_par = par_exp[active].to(cam_f.dtype)
            h_leak = (sel_cam * sel_heart * outside).sum(dim=(-2, -1)) / (sel_heart * outside).sum(dim=(-2, -1)).clamp(min=self.eps)
            per_item_loss = per_item_loss + self.cardiac_leak_weight * sel_par * h_leak

        return (per_item_loss * sel_cw).sum() / sel_cw.sum().clamp(min=1.0)


class SafeHomoscedasticMultiTaskLoss(nn.Module):
    """Strictly positive Liebel-Korner uncertainty weighting over multi-task objectives."""

    def __init__(self, n_tasks: int = 5) -> None:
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
        clamped_s = self.log_vars.clamp(min=-2.0, max=3.0)
        for idx, loss_val in enumerate(task_losses):
            lv_f = loss_val.float()
            if active_mask is not None and not bool(active_mask[idx]):
                total = total + 0.0 * lv_f
                continue
            precision = torch.exp(-clamped_s[idx])
            total = total + 0.5 * precision * lv_f + F.softplus(clamped_s[idx])
        return total
