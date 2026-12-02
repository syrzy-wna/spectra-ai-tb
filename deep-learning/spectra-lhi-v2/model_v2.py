"""SPECTRA-LHI v2 Architecture: ConvNeXt + FPN + LSE Pathology + QA + 6-Mask Seg/CTR."""

from __future__ import annotations

from copy import deepcopy
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    ConvNeXt_Small_Weights,
    ConvNeXt_Tiny_Weights,
    convnext_small,
    convnext_tiny,
)

from .ontology_v2 import PATHOLOGY_LABELS, QA_LABELS, SEG_ANATOMICAL_MASKS


class FeaturePyramidNeck(nn.Module):
    """Lightweight top-down FPN fusing ConvNeXt C3 (192), C4 (384), C5 (768) with GroupNorm."""

    def __init__(self, in_channels: Tuple[int, int, int] = (192, 384, 768), fpn_dim: int = 256) -> None:
        super().__init__()
        c3_ch, c4_ch, c5_ch = in_channels
        self.lat3 = nn.Conv2d(c3_ch, fpn_dim, kernel_size=1)
        self.lat4 = nn.Conv2d(c4_ch, fpn_dim, kernel_size=1)
        self.lat5 = nn.Conv2d(c5_ch, fpn_dim, kernel_size=1)

        self.smooth3 = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=16, num_channels=fpn_dim),
            nn.GELU(),
        )
        self.smooth4 = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=16, num_channels=fpn_dim),
            nn.GELU(),
        )
        self.smooth5 = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=16, num_channels=fpn_dim),
            nn.GELU(),
        )

    def forward(self, c3: torch.Tensor, c4: torch.Tensor, c5: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p5 = self.lat5(c5)
        p4 = self.lat4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="bilinear", align_corners=False)
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        return self.smooth3(p3), self.smooth4(p4), self.smooth5(p5)


class LogSumExpPool2d(nn.Module):
    """Temperature-scaled Log-Sum-Exp pooling preserving small localized apical lesions."""

    def __init__(self, r: float = 5.0) -> None:
        super().__init__()
        self.r = float(r)

    def forward(self, spatial_logits: torch.Tensor) -> torch.Tensor:
        b, c, h, w = spatial_logits.shape
        flat = spatial_logits.view(b, c, h * w)
        log_n = torch.log(torch.sum(torch.ones_like(flat[0, 0])))
        # Exact numerically stable LSE(r * x) - log(N) scaled by 1 / r
        return (torch.logsumexp(flat * self.r, dim=-1) - log_n) / self.r


class AnatomicalSegDecoder(nn.Module):
    """Decoder fusing P3 + P4 into 6 anatomical CXR structure masks (lungs, heart, mediastinum, CP angles)."""

    def __init__(self, fpn_dim: int = 256, num_masks: int = len(SEG_ANATOMICAL_MASKS)) -> None:
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(fpn_dim * 2, fpn_dim // 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=fpn_dim // 2),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(fpn_dim // 2, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=64),
            nn.GELU(),
            nn.Conv2d(64, num_masks, kernel_size=1),
        )

    def forward(self, p3: torch.Tensor, p4: torch.Tensor) -> torch.Tensor:
        p4_up = F.interpolate(p4, size=p3.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([p3, p4_up], dim=1))


def compute_cardiothoracic_ratio(seg_probs: torch.Tensor, mask_threshold: float = 0.5) -> torch.Tensor:
    """Compute geometric Cardiothoracic Ratio (CTR = W_heart / W_thorax) branchlessly for JIT/ONNX parity."""
    # Channels aligned with SEG_ANATOMICAL_MASKS:
    # 0=right_lung, 1=left_lung, 2=heart, 3=mediastinum, 4=right_costophrenic, 5=left_costophrenic
    b, _, _, w = seg_probs.shape
    l_active = ((seg_probs[:, 0] >= mask_threshold) | (seg_probs[:, 1] >= mask_threshold)).any(dim=1)
    h_active = (seg_probs[:, 2] >= mask_threshold).any(dim=1)
    both_valid = h_active.any(dim=1) & l_active.any(dim=1)

    x_idx = torch.arange(w, device=seg_probs.device, dtype=seg_probs.dtype).view(1, w).expand(b, w)
    high_sentinel = x_idx[:, -1:] + 2.0
    high_sentinel = high_sentinel.expand(b, w)
    low_sentinel = torch.full_like(x_idx, -1.0)

    h_xmin = torch.where(h_active, x_idx, high_sentinel).min(dim=1).values
    h_xmax = torch.where(h_active, x_idx, low_sentinel).max(dim=1).values
    l_xmin = torch.where(l_active, x_idx, high_sentinel).min(dim=1).values
    l_xmax = torch.where(l_active, x_idx, low_sentinel).max(dim=1).values

    w_heart = (h_xmax - h_xmin + 1.0).clamp(min=0.0)
    w_thorax = (l_xmax - l_xmin + 1.0).clamp(min=1.0)
    ctr = (w_heart / w_thorax).clamp(min=0.0, max=1.0)
    return torch.where(both_valid, ctr, torch.zeros_like(ctr))


class TeacherStudentDistiller(nn.Module):
    """Optional feature projection aligning student C5 features with Rad-DINO / EVA-X embeddings."""

    def __init__(self, student_dim: int = 768, teacher_dim: int = 768) -> None:
        super().__init__()
        self.proj = nn.Linear(student_dim, teacher_dim)

    def forward(self, c5_pooled: torch.Tensor, teacher_emb: Optional[torch.Tensor]) -> torch.Tensor:
        if teacher_emb is None:
            return c5_pooled.sum() * 0.0
        pred = F.normalize(self.proj(c5_pooled), dim=-1)
        targ = F.normalize(teacher_emb.detach(), dim=-1)
        return (1.0 - (pred * targ).sum(dim=-1)).mean()


class SpectraLHIV2Net(nn.Module):
    """SPECTRA-LHI v2 Multi-Task CXR Network (ConvNeXt + FPN + LSE + QA + 6-Mask Seg)."""

    def __init__(
        self,
        backbone_name: str = "convnext_tiny",
        pretrained: bool = False,
        num_pathology: int = len(PATHOLOGY_LABELS),
        num_qa: int = len(QA_LABELS),
        num_seg_masks: int = len(SEG_ANATOMICAL_MASKS),
        fpn_dim: int = 256,
        lse_r: float = 5.0,
        teacher_dim: int = 768,
    ) -> None:
        super().__init__()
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

        # Head 1: Pathology spatial CAM head + LSE pooling
        self.pathology_spatial = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=16, num_channels=fpn_dim),
            nn.GELU(),
            nn.Conv2d(fpn_dim, num_pathology, kernel_size=1),
        )
        self.lse_pool = LogSumExpPool2d(r=lse_r)

        # Head 2: Technical QA Gatekeeper head from multi-scale pooled FPN context
        self.qa_head = nn.Sequential(
            nn.Linear(fpn_dim * 3, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, num_qa),
        )

        # Head 3: 6-Mask Anatomical Segmentation Decoder
        self.seg_decoder = AnatomicalSegDecoder(fpn_dim=fpn_dim, num_masks=num_seg_masks)

        # Optional self-supervised foundation teacher alignment head (Rad-DINO / EVA-X)
        self.distiller = TeacherStudentDistiller(student_dim=768, teacher_dim=teacher_dim)

    def _extract_pyramid(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # torchvision ConvNeXt features indices:
        # [0]=stem, [1]=stage1(96), [2]=ds, [3]=stage2(192, C3),
        # [4]=ds, [5]=stage3(384, C4), [6]=ds, [7]=stage4(768, C5)
        feats: List[torch.Tensor] = []
        h = x
        for idx, block in enumerate(self.backbone_features):
            h = block(h)
            if idx in (3, 5, 7):
                feats.append(h)
        return feats[0], feats[1], feats[2]

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        c3, c4, c5 = self._extract_pyramid(x)
        p3, p4, p5 = self.fpn(c3, c4, c5)

        cam_maps = self.pathology_spatial(p3)
        pathology_logits = self.lse_pool(cam_maps)

        p_cat = torch.cat(
            [
                F.adaptive_avg_pool2d(p3, 1).flatten(1),
                F.adaptive_avg_pool2d(p4, 1).flatten(1),
                F.adaptive_avg_pool2d(p5, 1).flatten(1),
            ],
            dim=1,
        )
        qa_logits = self.qa_head(p_cat)
        seg_logits = self.seg_decoder(p3, p4)
        c5_pooled = F.adaptive_avg_pool2d(c5, 1).flatten(1)

        return {
            "pathology_logits": pathology_logits,
            "qa_logits": qa_logits,
            "seg_logits": seg_logits,
            "cam_maps": cam_maps,
            "c5_pooled": c5_pooled,
        }

    def set_phase_1_freeze(self) -> None:
        """Freeze ConvNeXt backbone for Phase 1 linear/head warmup."""
        for p in self.backbone_features.parameters():
            p.requires_grad = False
        for mod in (self.fpn, self.pathology_spatial, self.qa_head, self.seg_decoder, self.distiller):
            for p in mod.parameters():
                p.requires_grad = True

    def set_phase_2_param_groups(self, base_lr: float = 2e-4, decay: float = 0.75) -> List[Dict[str, object]]:
        """Unfreeze backbone with layer-wise LR decay (deepest head=base_lr, stem decayed)."""
        for p in self.parameters():
            p.requires_grad = True

        # Group ConvNeXt feature blocks from earliest (depth=4) to deepest (depth=1)
        block_depth_map = {0: 4, 1: 4, 2: 3, 3: 3, 4: 2, 5: 2, 6: 1, 7: 1}
        groups: List[Dict[str, object]] = []
        depth_params: Dict[int, List[nn.Parameter]] = {1: [], 2: [], 3: [], 4: []}

        for idx, block in enumerate(self.backbone_features):
            d = block_depth_map.get(idx, 2)
            depth_params[d].extend(list(block.parameters()))

        for depth, params in sorted(depth_params.items()):
            if params:
                groups.append({"params": params, "lr": base_lr * (decay ** depth)})

        head_params: List[nn.Parameter] = []
        for mod in (self.fpn, self.pathology_spatial, self.qa_head, self.seg_decoder, self.distiller):
            head_params.extend(list(mod.parameters()))
        groups.append({"params": head_params, "lr": base_lr})
        return groups


class ModelEMA:
    """Exponential Moving Average tracker (decay=0.999) for calibrated clinical weights."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.ema_model = deepcopy(model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def update(self, model: nn.Module, step_decay: Optional[float] = None) -> None:
        d = self.decay if step_decay is None else float(step_decay)
        model_state = model.state_dict()
        for k, v in self.ema_model.state_dict().items():
            src = model_state[k]
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src.detach(), alpha=1.0 - d)
            else:
                v.copy_(src)


def try_load_optional_teacher(model_id: str = "microsoft/rad-dino") -> Optional[object]:
    """Optionally load frozen self-supervised foundation teacher if transformers/timm exists."""
    try:
        import timm

        return timm.create_model(model_id, pretrained=False).eval()
    except Exception:
        return None
