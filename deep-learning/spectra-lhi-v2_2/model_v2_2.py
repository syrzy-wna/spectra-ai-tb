"""SPECTRA-LHI v2.2 Architecture: ConvNeXt + Optional Multi-Scale FPN + Separate Per-Class Heads + Anatomy Head."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torchvision.models import (
    ConvNeXt_Small_Weights,
    ConvNeXt_Tiny_Weights,
    convnext_small,
    convnext_tiny,
)

from spectra_lhi_v2.model_v2 import AnatomicalSegDecoder, FeaturePyramidNeck
from spectra_lhi_v2.ontology_v2 import PATHOLOGY_LABELS, QA_LABELS, SEG_ANATOMICAL_MASKS
from spectra_lhi_v2.v2_1.model_v2_1 import MaskedLogSumExpPool2d
from . import ANATOMY_COMPARTMENTS


def compute_deterministic_effusion_max(right_prob: float, left_prob: float) -> float:
    """Deterministic 5-Sign Effusion aggregator (`max(Right, Left)` — never trained separately)."""
    return float(max(float(right_prob), float(left_prob)))


class PerClassSpatialHead(nn.Module):
    """Dedicated per-class residual convolutional head outputting `[B, 1, H_c, W_c]` spatial CAM."""

    def __init__(self, in_channels: int, hidden_dim: int = 96, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=hidden_dim),
            nn.GELU(),
            nn.Dropout2d(p=dropout),
            nn.Conv2d(hidden_dim, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SpectraLHIV22Net(nn.Module):
    """SPECTRA-LHI v2.2 Multi-Task Network with separate per-class heads & auxiliary 4-compartment anatomy head.

    - Supports `convnext_tiny` (default) and `convnext_small` fallback toggle.
    - Supports `use_fpn_multiscale=True` (fuses P3 + P4 for small SPN/miliary resolution).
    - Trains ONLY per-side effusion heads (`PLEURA_EFFUSION_RIGHT`, `PLEURA_EFFUSION_LEFT`);
      never trains a separate global aggregate effusion head.
    """

    def __init__(
        self,
        backbone_name: str = "convnext_tiny",
        pretrained: bool = True,
        use_fpn_multiscale: bool = True,
        fpn_dim: int = 256,
        head_hidden_dim: int = 96,
        num_pathology: int = len(PATHOLOGY_LABELS),
        num_anatomy: int = len(ANATOMY_COMPARTMENTS),
        num_qa: int = len(QA_LABELS),
        num_seg_masks: int = len(SEG_ANATOMICAL_MASKS),
        lse_r: float = 5.0,
        grad_checkpointing: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.backbone_name = str(backbone_name)
        self.use_fpn_multiscale = bool(use_fpn_multiscale)
        self.grad_checkpointing = bool(grad_checkpointing)
        self.dropout = float(dropout)

        if backbone_name == "convnext_tiny":
            weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            backbone = convnext_tiny(weights=weights)
        elif backbone_name == "convnext_small":
            weights = ConvNeXt_Small_Weights.DEFAULT if pretrained else None
            backbone = convnext_small(weights=weights)
        else:
            raise ValueError(f"Unsupported backbone_name: {backbone_name}")

        self.backbone_features = backbone.features
        self.fpn = FeaturePyramidNeck(in_channels=(192, 384, 768), fpn_dim=fpn_dim)
        head_in_ch = fpn_dim * 2 if self.use_fpn_multiscale else fpn_dim

        self.shared_proj = nn.Sequential(
            nn.Conv2d(head_in_ch, fpn_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=16, num_channels=fpn_dim),
            nn.GELU(),
        )
        # Keep spatial dropout outside shared_proj so v2.2/v2.3 state_dicts load strict=True
        self.spatial_dropout = nn.Dropout2d(p=self.dropout) if self.dropout > 0.0 else nn.Identity()

        head_drop = self.dropout if self.dropout > 0.0 else 0.1
        # Dedicated separate head per pathology class
        self.class_heads = nn.ModuleList(
            [
                PerClassSpatialHead(in_channels=fpn_dim, hidden_dim=head_hidden_dim, dropout=head_drop)
                for _ in range(num_pathology)
            ]
        )
        self.lse_pool = MaskedLogSumExpPool2d(r=lse_r, num_pathology=num_pathology)

        # Auxiliary 4-compartment anatomy head: (parenchyma, mediastinum, pleura, cardiac)
        self.anatomy_head = nn.Sequential(
            nn.Linear(fpn_dim * 3, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, num_anatomy),
        )

        self.qa_head = nn.Sequential(
            nn.Linear(fpn_dim * 3, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, num_qa),
        )
        self.seg_decoder = AnatomicalSegDecoder(fpn_dim=fpn_dim, num_masks=num_seg_masks)

    def _extract_pyramid(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feats: List[torch.Tensor] = []
        h = x
        use_ckpt = self.training and self.grad_checkpointing and not torch.jit.is_tracing()
        for idx, block in enumerate(self.backbone_features):
            if use_ckpt and idx >= 3 and h.requires_grad:
                h = checkpoint(block, h, use_reentrant=False)
            else:
                h = block(h)
            if idx in (3, 5, 7):
                feats.append(h)
        return feats[0], feats[1], feats[2]

    def freeze_for_stage1_warmup(self) -> None:
        """Freeze early backbone stages and unfreeze ONLY the last 2 stages (6, 7) + all task heads."""
        for idx, block in enumerate(self.backbone_features):
            req = idx >= 6
            for p in block.parameters():
                p.requires_grad = req
        for mod in (self.fpn, self.shared_proj, self.class_heads, self.anatomy_head, self.qa_head, self.seg_decoder):
            for p in mod.parameters():
                p.requires_grad = True

    def build_optimizer_param_groups(
        self,
        lr_head: float = 1e-4,
        lr_backbone: float = 1e-5,
        weight_decay: float = 1e-2,
    ) -> List[Dict[str, object]]:
        """Create differential AdamW parameter groups (`lr_head=1e-4`, `lr_backbone=1e-5`)."""
        backbone_params = [p for p in self.backbone_features.parameters() if p.requires_grad]
        head_params: List[nn.Parameter] = []
        for mod in (self.fpn, self.shared_proj, self.class_heads, self.anatomy_head, self.qa_head, self.seg_decoder):
            head_params.extend([p for p in mod.parameters() if p.requires_grad])

        groups: List[Dict[str, object]] = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": float(lr_backbone), "weight_decay": float(weight_decay)})
        if head_params:
            groups.append({"params": head_params, "lr": float(lr_head), "weight_decay": float(weight_decay)})
        return groups

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        c3, c4, c5 = self._extract_pyramid(x)
        p3, p4, p5 = self.fpn(c3, c4, c5)

        seg_logits = self.seg_decoder(p3, p4)
        seg_probs = torch.sigmoid(seg_logits)

        if self.use_fpn_multiscale:
            p4_up = F.interpolate(p4, size=p3.shape[-2:], mode="bilinear", align_corners=False)
            spatial_in = torch.cat([p3, p4_up], dim=1)
        else:
            spatial_in = p3

        feat = self.spatial_dropout(self.shared_proj(spatial_in))
        cam_list = [head(feat) for head in self.class_heads]
        cam_maps = torch.cat(cam_list, dim=1)
        pathology_logits = self.lse_pool(cam_maps, seg_probs)

        p_cat = torch.cat(
            [
                F.adaptive_avg_pool2d(p3, 1).flatten(1),
                F.adaptive_avg_pool2d(p4, 1).flatten(1),
                F.adaptive_avg_pool2d(p5, 1).flatten(1),
            ],
            dim=1,
        )
        anatomy_logits = self.anatomy_head(p_cat)
        qa_logits = self.qa_head(p_cat)

        return {
            "pathology_logits": pathology_logits,
            "anatomy_logits": anatomy_logits,
            "qa_logits": qa_logits,
            "seg_logits": seg_logits,
            "cam_maps": cam_maps,
        }


class SpectraV22ExportWrapper(nn.Module):
    """4-tuple raw-logit TorchScript wrapper strictly compatible with v2.1.1 / v2.2 runtime."""

    def __init__(self, core: SpectraLHIV22Net) -> None:
        super().__init__()
        self.core = core.eval()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.core(x)
        return (
            out["pathology_logits"],
            out["qa_logits"],
            out["seg_logits"],
            out["cam_maps"],
        )


@dataclass
class V22ExportCheck:
    passed: bool
    max_abs_logit_diff: float
    cam_min_spearman: float
    output_shapes: List[List[int]] = field(default_factory=list)


def export_v2_2_torchscript(
    model: SpectraLHIV22Net,
    image_size: int,
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    was_gc = model.grad_checkpointing
    model.grad_checkpointing = False
    wrapper = SpectraV22ExportWrapper(model).cpu().eval()
    sample = torch.randn(1, 3, int(image_size), int(image_size), dtype=torch.float32)
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, sample, strict=False)
    traced.save(str(output_path))
    model.grad_checkpointing = was_gc
    return output_path


def verify_v2_2_torchscript_equivalence(
    model: SpectraLHIV22Net,
    ts_path: Path,
    test_batch: torch.Tensor,
    tol: float = 1e-4,
) -> V22ExportCheck:
    was_gc = model.grad_checkpointing
    model.grad_checkpointing = False
    wrapper = SpectraV22ExportWrapper(model).cpu().eval()
    ts_mod = torch.jit.load(str(ts_path), map_location="cpu").eval()
    x = test_batch.detach().cpu()

    with torch.no_grad():
        ref_t = wrapper(x)
        ts_t = ts_mod(x)

    model.grad_checkpointing = was_gc
    max_diff = max(float((a - b).abs().max().item()) for a, b in zip(ref_t, ts_t))

    ref_cam = ref_t[3].numpy()
    ts_cam = ts_t[3].numpy()
    min_rho = 1.0
    for b in range(ref_cam.shape[0]):
        for c in range(ref_cam.shape[1]):
            a = ref_cam[b, c].ravel()
            bb = ts_cam[b, c].ravel()
            if np.std(a) < 1e-12 and np.std(bb) < 1e-12:
                rho = 1.0
            else:
                stat = spearmanr(a, bb).statistic
                rho = 0.0 if np.isnan(stat) else float(stat)
            min_rho = min(min_rho, rho)

    return V22ExportCheck(
        passed=(max_diff < tol and min_rho >= 0.99),
        max_abs_logit_diff=round(max_diff, 8),
        cam_min_spearman=round(min_rho, 6),
        output_shapes=[list(t.shape) for t in ts_t],
    )
