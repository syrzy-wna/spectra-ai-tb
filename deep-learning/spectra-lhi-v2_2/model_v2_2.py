"""SPECTRA-LHI v2.2 Architecture: ConvNeXt + Optional Multi-Scale FPN + Separate Per-Class Heads + Anatomy Head."""

from __future__ import annotations

import logging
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


logger = logging.getLogger(__name__)


def compute_deterministic_effusion_max(right_prob: float, left_prob: float) -> float:
    """Deterministic 5-Sign Effusion aggregator (`max(Right, Left)` — never trained separately)."""
    return float(max(float(right_prob), float(left_prob)))


class PerClassSpatialHead(nn.Module):
    """Dedicated per-class residual convolutional head outputting `[B, 1, H_c, W_c]` spatial CAM.

    Supports Multi-Sample Dropout (`num_ms_dropout > 1`) during training with zero extra parameters
    so existing `state_dict` checkpoints and eval/TorchScript paths stay identical.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 96,
        dropout: float = 0.1,
        num_ms_dropout: int = 1,
    ) -> None:
        super().__init__()
        self.num_ms_dropout = max(1, int(num_ms_dropout))
        self.dropout_p = float(dropout)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=hidden_dim),
            nn.GELU(),
            nn.Dropout2d(p=dropout),
            nn.Conv2d(hidden_dim, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.num_ms_dropout <= 1 or self.dropout_p <= 0.0 or torch.jit.is_tracing():
            return self.net(x)
        # Share conv1 + gn + gelu; average K independent 2D-dropout samples through conv2
        h = self.net[2](self.net[1](self.net[0](x)))
        drop_fn = self.net[3]
        conv2 = self.net[4]
        out = conv2(drop_fn(h))
        for _ in range(1, self.num_ms_dropout):
            out = out + conv2(drop_fn(h))
        return out / float(self.num_ms_dropout)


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
        num_ms_dropout: int = 1,
    ) -> None:
        super().__init__()
        self.backbone_name = str(backbone_name)
        self.use_fpn_multiscale = bool(use_fpn_multiscale)
        self.grad_checkpointing = bool(grad_checkpointing)
        self.dropout = float(dropout)
        self.num_ms_dropout = max(1, int(num_ms_dropout))
        self.backbone_backend = "torchvision"

        if backbone_name in ("convnext_tiny_in22k", "convnext_tiny.fb_in22k_ft_in1k_384"):
            timm_mod = None
            try:
                import timm  # type: ignore

                timm_mod = timm.create_model(
                    "convnext_tiny.fb_in22k_ft_in1k_384",
                    pretrained=pretrained,
                    features_only=True,
                    out_indices=(1, 2, 3),
                )
            except Exception as exc:
                logger.warning(
                    "timm ConvNeXt-IN22K unavailable (%s); falling back cleanly to torchvision convnext_tiny.",
                    exc,
                )
                timm_mod = None

            if timm_mod is not None:
                self.backbone_features = timm_mod
                self.backbone_backend = "timm"
            else:
                weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
                self.backbone_features = convnext_tiny(weights=weights).features
                self.backbone_backend = "torchvision_fallback"
        elif backbone_name == "convnext_tiny":
            weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            self.backbone_features = convnext_tiny(weights=weights).features
        elif backbone_name == "convnext_small":
            weights = ConvNeXt_Small_Weights.DEFAULT if pretrained else None
            self.backbone_features = convnext_small(weights=weights).features
        else:
            raise ValueError(f"Unsupported backbone_name: {backbone_name}")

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
                PerClassSpatialHead(
                    in_channels=fpn_dim,
                    hidden_dim=head_hidden_dim,
                    dropout=head_drop,
                    num_ms_dropout=self.num_ms_dropout,
                )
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

    def _backbone_stage_modules(self) -> List[List[nn.Module]]:
        """Group backbone layers into 4 hierarchical stages `[stage0, stage1, stage2, stage3]`."""
        if self.backbone_backend == "timm":
            children = dict(self.backbone_features.named_children())
            s0 = [m for k, m in children.items() if k.startswith("stem") or k == "stages_0"]
            s1 = [m for k, m in children.items() if k == "stages_1"]
            s2 = [m for k, m in children.items() if k == "stages_2"]
            s3 = [m for k, m in children.items() if k == "stages_3"]
            assigned = set(id(m) for grp in (s0, s1, s2, s3) for m in grp)
            rem = [m for m in children.values() if id(m) not in assigned]
            s3.extend(rem)
            return [s0, s1, s2, s3]

        # torchvision ConvNeXt Sequential(stem, stage0, ds1, stage1, ds2, stage2, ds3, stage3)
        blocks = list(self.backbone_features)
        if len(blocks) >= 8:
            return [blocks[0:2], blocks[2:4], blocks[4:6], blocks[6:8]]
        return [blocks]

    def _extract_pyramid(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.backbone_backend == "timm":
            feats = self.backbone_features(x)
            return feats[0], feats[1], feats[2]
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
        """Freeze early backbone stages and unfreeze ONLY the last 2 stages + all task heads."""
        stages = self._backbone_stage_modules()
        n_stages = len(stages)
        for s_idx, mod_list in enumerate(stages):
            req = s_idx >= max(0, n_stages - 2)
            for mod in mod_list:
                for p in mod.parameters():
                    p.requires_grad = req
        for mod in (self.fpn, self.shared_proj, self.class_heads, self.anatomy_head, self.qa_head, self.seg_decoder):
            for p in mod.parameters():
                p.requires_grad = True

    def build_optimizer_param_groups(
        self,
        lr_head: float = 1e-4,
        lr_backbone: float = 1e-5,
        weight_decay: float = 1e-2,
        llrd: float = 1.0,
    ) -> List[Dict[str, object]]:
        """Create differential AdamW parameter groups with optional Layer-wise Learning Rate Decay (LLRD)."""
        groups: List[Dict[str, object]] = []
        llrd_val = float(llrd)
        if 0.0 < llrd_val < 1.0:
            stages = self._backbone_stage_modules()
            n_stages = len(stages)
            seen_ids: set[int] = set()
            for s_idx, mod_list in enumerate(stages):
                stage_lr = float(lr_backbone) * (llrd_val ** max(0, n_stages - 1 - s_idx))
                decay_p: List[nn.Parameter] = []
                no_decay_p: List[nn.Parameter] = []
                for mod in mod_list:
                    for name, p in mod.named_parameters():
                        if not p.requires_grad or id(p) in seen_ids:
                            continue
                        seen_ids.add(id(p))
                        if p.ndim <= 1 or name.endswith(".bias"):
                            no_decay_p.append(p)
                        else:
                            decay_p.append(p)
                if decay_p:
                    groups.append({"params": decay_p, "lr": stage_lr, "weight_decay": float(weight_decay)})
                if no_decay_p:
                    groups.append({"params": no_decay_p, "lr": stage_lr, "weight_decay": 0.0})
        else:
            backbone_params = [p for p in self.backbone_features.parameters() if p.requires_grad]
            if backbone_params:
                groups.append({"params": backbone_params, "lr": float(lr_backbone), "weight_decay": float(weight_decay)})

        head_params: List[nn.Parameter] = []
        for mod in (self.fpn, self.shared_proj, self.class_heads, self.anatomy_head, self.qa_head, self.seg_decoder):
            head_params.extend([p for p in mod.parameters() if p.requires_grad])
        if head_params:
            groups.append({"params": head_params, "lr": float(lr_head), "weight_decay": float(weight_decay)})
        return groups

    @staticmethod
    def _ms_linear_head(seq: nn.Sequential, x: torch.Tensor, k: int) -> torch.Tensor:
        if (not seq.training) or k <= 1 or torch.jit.is_tracing():
            return seq(x)
        h = seq[2](seq[1](seq[0](x)))
        drop = seq[3]
        lin = seq[4]
        out = lin(drop(h))
        for _ in range(1, k):
            out = out + lin(drop(h))
        return out / float(k)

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
        anatomy_logits = self._ms_linear_head(self.anatomy_head, p_cat, self.num_ms_dropout)
        qa_logits = self._ms_linear_head(self.qa_head, p_cat, self.num_ms_dropout)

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
