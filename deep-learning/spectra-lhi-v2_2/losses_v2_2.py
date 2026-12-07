"""SPECTRA-LHI v2.2 Loss Functions: Per-Class PosWeight BCE + Focal Loss (gamma=2.0) + Hard-Neg PTB & Anatomy Loss."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from spectra_lhi_v2.ontology_v2 import (
    LABEL_NEGATIVE,
    LABEL_POSITIVE,
    PATHOLOGY_LABELS,
)
from . import DIFFICULT_FOCAL_CLASSES


def compute_v2_2_pos_weights(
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


class PerClassWeightedBCEAndFocalLoss(nn.Module):
    """BCEWithLogitsLoss with per-class pos_weight + Focal Loss (gamma=2.0) on Pneumothorax & SPN.

    Also applies extra negative penalty weighting on `is_ptb_hard_negative` rows (non-TB consolidation,
    fibrosis, mass) so the active PTB head separates tuberculosis cleanly from general abnormalities.
    """

    def __init__(
        self,
        pos_weight: Optional[torch.Tensor] = None,
        focal_classes: Sequence[str] = DIFFICULT_FOCAL_CLASSES,
        focal_gamma: float = 2.0,
        ptb_hard_neg_weight: float = 2.0,
        anatomy_loss_weight: float = 0.25,
        tb_label_smoothing: float = 0.0,
        triage_label_smoothing: float = 0.0,
        logit_penalty_weight: float = 0.0,
        logit_penalty_margin: float = 2.5,
    ) -> None:
        super().__init__()
        self.focal_gamma = float(focal_gamma)
        self.ptb_hard_neg_weight = float(ptb_hard_neg_weight)
        self.anatomy_loss_weight = float(anatomy_loss_weight)
        eps = float(tb_label_smoothing)
        t_eps = float(triage_label_smoothing)
        if eps < 0.0 or eps >= 0.5 or t_eps < 0.0 or t_eps >= 0.5:
            raise ValueError(f"label smoothing must be in [0.0, 0.5), got tb={eps}, triage={t_eps}")
        self.tb_label_smoothing = eps
        self.triage_label_smoothing = t_eps
        self.logit_penalty_weight = float(logit_penalty_weight)
        self.logit_penalty_margin = float(logit_penalty_margin)

        if pos_weight is not None:
            self.register_buffer("pos_weight", torch.as_tensor(pos_weight, dtype=torch.float32).clone())
        else:
            self.register_buffer("pos_weight", torch.ones(len(PATHOLOGY_LABELS), dtype=torch.float32))

        f_mask = torch.zeros(len(PATHOLOGY_LABELS), dtype=torch.bool)
        for lbl in focal_classes:
            if lbl in PATHOLOGY_LABELS:
                f_mask[PATHOLOGY_LABELS.index(lbl)] = True
        self.register_buffer("focal_mask", f_mask)
        triage_names = (
            "TB_ACT_INFILTRATE",
            "CRIT_PNEUMOTHORAX",
            "CA_SPN_NODULE",
            "CA_MASS",
            "TB_ACT_CONSOLIDATION",
            "TB_INACT_FIBROSIS",
        )
        t_mask = torch.zeros(len(PATHOLOGY_LABELS), dtype=torch.bool)
        for lbl in triage_names:
            if lbl in PATHOLOGY_LABELS:
                t_mask[PATHOLOGY_LABELS.index(lbl)] = True
        self.register_buffer("triage_mask", t_mask)
        self.tb_inf_idx = PATHOLOGY_LABELS.index("TB_ACT_INFILTRATE")

    def forward(
        self,
        pathology_logits: torch.Tensor,
        pathology_targets: torch.Tensor,
        anatomy_logits: Optional[torch.Tensor] = None,
        anatomy_targets: Optional[torch.Tensor] = None,
        is_ptb_hard_negative: Optional[torch.Tensor] = None,
        tb_source_weight: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        logits_f = pathology_logits.float()
        rt_f = pathology_targets.float()

        valid_mask = torch.isfinite(rt_f) & ((rt_f == float(LABEL_POSITIVE)) | (rt_f == float(LABEL_NEGATIVE)))
        y_hard = torch.where(rt_f == float(LABEL_POSITIVE), torch.ones_like(rt_f), torch.zeros_like(rt_f))
        if self.tb_label_smoothing > 0.0 or self.triage_label_smoothing > 0.0:
            y_bce = y_hard.clone()
            if self.triage_label_smoothing > 0.0:
                t_smooth = y_hard * (1.0 - self.triage_label_smoothing) + 0.5 * self.triage_label_smoothing
                tr_m = self.triage_mask.to(device=logits_f.device).view(1, -1)
                y_bce = torch.where(tr_m, t_smooth, y_bce)
            if self.tb_label_smoothing > 0.0:
                eps = self.tb_label_smoothing
                y_bce[:, self.tb_inf_idx] = y_hard[:, self.tb_inf_idx] * (1.0 - eps) + 0.5 * eps
        else:
            y_bce = y_hard

        bce = F.binary_cross_entropy_with_logits(logits_f, y_bce, reduction="none")
        pw = self.pos_weight.to(device=logits_f.device, dtype=logits_f.dtype).view(1, -1)
        pos_mult = torch.where(y_hard > 0.5, pw, torch.ones_like(pw))

        # Apply Focal modulation (1 - pt)^gamma strictly on difficult classes (Pneumothorax & SPN)
        probs = torch.sigmoid(logits_f).clamp(min=1e-6, max=1.0 - 1e-6)
        pt = torch.where(y_hard > 0.5, probs, 1.0 - probs)
        focal_mod = torch.pow((1.0 - pt).clamp(min=0.0, max=1.0), self.focal_gamma)
        use_focal = self.focal_mask.to(device=logits_f.device).view(1, -1)
        mod = torch.where(use_focal, focal_mod, torch.ones_like(focal_mod))

        loss_elem = bce * pos_mult * mod

        # Hard-negative PTB boost (non-TB consolidation / fibrosis / mass with TB=0) & per-source TB balancing
        sample_weights = valid_mask.to(logits_f.dtype)
        tb_w_col = sample_weights[:, self.tb_inf_idx]
        changed_tb = False
        if is_ptb_hard_negative is not None:
            hn_mask = is_ptb_hard_negative.bool() & (rt_f[:, self.tb_inf_idx] == float(LABEL_NEGATIVE))
            if torch.any(hn_mask):
                tb_w_col = torch.where(
                    hn_mask,
                    tb_w_col * self.ptb_hard_neg_weight,
                    tb_w_col,
                )
                changed_tb = True
        if tb_source_weight is not None:
            tb_w_col = tb_w_col * tb_source_weight.to(device=logits_f.device, dtype=logits_f.dtype)
            changed_tb = True
        if changed_tb:
            sample_weights = sample_weights.clone()
            sample_weights[:, self.tb_inf_idx] = tb_w_col

        weighted = loss_elem * sample_weights
        cls_denom = sample_weights.sum(dim=0)
        active = cls_denom > 0.0
        if torch.any(active):
            path_loss = (weighted.sum(dim=0)[active] / cls_denom[active]).mean()
        else:
            path_loss = logits_f.sum() * 0.0

        logit_pen = logits_f.sum() * 0.0
        if self.logit_penalty_weight > 0.0:
            tr_valid = valid_mask & self.triage_mask.to(device=logits_f.device).view(1, -1)
            if torch.any(tr_valid):
                excess = torch.relu(logits_f.abs() - self.logit_penalty_margin)
                logit_pen = self.logit_penalty_weight * ((excess.pow(2) * tr_valid.to(logits_f.dtype)).sum() / tr_valid.sum().clamp(min=1.0))

        anat_loss = logits_f.sum() * 0.0
        if anatomy_logits is not None and anatomy_targets is not None:
            a_f = anatomy_targets.float()
            a_valid = torch.isfinite(a_f) & ((a_f == float(LABEL_POSITIVE)) | (a_f == float(LABEL_NEGATIVE)))
            if torch.any(a_valid):
                a_y = torch.where(a_f == float(LABEL_POSITIVE), torch.ones_like(a_f), torch.zeros_like(a_f))
                a_bce = F.binary_cross_entropy_with_logits(anatomy_logits.float(), a_y, reduction="none")
                anat_loss = (a_bce * a_valid.to(a_bce.dtype)).sum() / a_valid.sum().clamp(min=1.0)

        total = path_loss + logit_pen + self.anatomy_loss_weight * anat_loss
        return {
            "total_loss": total,
            "pathology_loss": path_loss,
            "logit_penalty_loss": logit_pen,
            "anatomy_loss": anat_loss,
        }


# End of losses_v2_2.py
