"""SPECTRA-LHI v2.1 Architecture: ConvNeXt + FPN + Consistent Masked-LSE + Multi-Scale CAM."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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

from spectra_lhi_v2.model_v2 import (
    AnatomicalSegDecoder,
    FeaturePyramidNeck,
    ModelEMA,
    TeacherStudentDistiller,
    compute_cardiothoracic_ratio,
)
from spectra_lhi_v2.ontology_v2 import PATHOLOGY_LABELS, QA_LABELS, SEG_ANATOMICAL_MASKS
from . import PARENCHYMAL_CLASSES


class MaskedLogSumExpPool2d(nn.Module):
    """TorchScript-safe anatomically-masked Log-Sum-Exp pooling consistent across train & export.

    Applies soft lung-parenchyma masking (excluding dilated cardiac silhouette) for the 11
    parenchymal classes while preserving full-field LSE for cardiac/pleural/mediastinal classes.
    """

    def __init__(self, r: float = 5.0, num_pathology: int = len(PATHOLOGY_LABELS)) -> None:
        super().__init__()
        self.r = float(r)
        p_mask = torch.zeros(1, num_pathology, dtype=torch.bool)
        for i, lbl in enumerate(PATHOLOGY_LABELS):
            if lbl in PARENCHYMAL_CLASSES:
                p_mask[0, i] = True
        self.register_buffer("parenchymal_mask", p_mask)

    def forward(self, cam_maps: torch.Tensor, seg_probs: torch.Tensor) -> torch.Tensor:
        b, c, h_c, w_c = cam_maps.shape
        n_px = h_c * w_c

        seg_d = F.interpolate(seg_probs.detach(), size=(h_c, w_c), mode="bilinear", align_corners=False)
        lung_p = torch.maximum(seg_d[:, 0:1], seg_d[:, 1:2])
        heart_p = F.max_pool2d(seg_d[:, 2:3], kernel_size=3, stride=1, padding=1)
        w_raw = (lung_p * (1.0 - 0.85 * heart_p)).clamp(min=0.0, max=1.0)

        min_mass = 0.04 * float(n_px)
        mass = w_raw.sum(dim=(-2, -1), keepdim=True)
        valid_mask = (mass >= min_mass).to(cam_maps.dtype)
        w_use = valid_mask * w_raw + (1.0 - valid_mask) * torch.ones_like(w_raw)

        w_flat = w_use.view(b, 1, n_px).clamp(min=1e-4)
        w_norm = w_flat / w_flat.sum(dim=-1, keepdim=True)

        x_flat = cam_maps.view(b, c, n_px)
        x_max = x_flat.max(dim=-1, keepdim=True).values
        masked_lse = (
            x_max.squeeze(-1) * self.r
            + torch.log((w_norm * torch.exp((x_flat - x_max) * self.r)).sum(dim=-1).clamp(min=1e-12))
        ) / self.r

        global_lse = (torch.logsumexp(x_flat * self.r, dim=-1) - math.log(float(n_px))) / self.r
        return torch.where(self.parenchymal_mask.to(cam_maps.device), masked_lse, global_lse)


class SpectraLHIV21Net(nn.Module):
    """SPECTRA-LHI v2.1 Multi-Task Network (512/384px ConvNeXt + FPN + Masked-LSE + QA + 6-Mask Seg)."""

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
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.grad_checkpointing = bool(grad_checkpointing)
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

        # Multi-scale focal pathology CAM head fusing high-res P3 with semantic P4
        self.pathology_spatial = nn.Sequential(
            nn.Conv2d(fpn_dim * 2, fpn_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=16, num_channels=fpn_dim),
            nn.GELU(),
            nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=16, num_channels=fpn_dim),
            nn.GELU(),
            nn.Conv2d(fpn_dim, num_pathology, kernel_size=1),
        )
        self.lse_pool = MaskedLogSumExpPool2d(r=lse_r, num_pathology=num_pathology)

        self.qa_head = nn.Sequential(
            nn.Linear(fpn_dim * 3, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, num_qa),
        )
        self.seg_decoder = AnatomicalSegDecoder(fpn_dim=fpn_dim, num_masks=num_seg_masks)
        self.distiller = TeacherStudentDistiller(student_dim=768, teacher_dim=teacher_dim)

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

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        c3, c4, c5 = self._extract_pyramid(x)
        p3, p4, p5 = self.fpn(c3, c4, c5)

        seg_logits = self.seg_decoder(p3, p4)
        seg_probs = torch.sigmoid(seg_logits)

        p4_up = F.interpolate(p4, size=p3.shape[-2:], mode="bilinear", align_corners=False)
        cam_maps = self.pathology_spatial(torch.cat([p3, p4_up], dim=1))
        pathology_logits = self.lse_pool(cam_maps, seg_probs)

        p_cat = torch.cat(
            [
                F.adaptive_avg_pool2d(p3, 1).flatten(1),
                F.adaptive_avg_pool2d(p4, 1).flatten(1),
                F.adaptive_avg_pool2d(p5, 1).flatten(1),
            ],
            dim=1,
        )
        qa_logits = self.qa_head(p_cat)
        c5_pooled = F.adaptive_avg_pool2d(c5, 1).flatten(1)

        return {
            "pathology_logits": pathology_logits,
            "qa_logits": qa_logits,
            "seg_logits": seg_logits,
            "cam_maps": cam_maps,
            "c5_pooled": c5_pooled,
        }

    def set_phase_1_freeze(self) -> None:
        for p in self.backbone_features.parameters():
            p.requires_grad = False
        for mod in (self.fpn, self.pathology_spatial, self.qa_head, self.seg_decoder, self.distiller):
            for p in mod.parameters():
                p.requires_grad = True

    def set_phase_2_param_groups(self, base_lr: float = 1.5e-4, decay: float = 0.75) -> List[Dict[str, object]]:
        for p in self.parameters():
            p.requires_grad = True
        block_depth_map = {0: 4, 1: 4, 2: 3, 3: 3, 4: 2, 5: 2, 6: 1, 7: 1}
        groups: List[Dict[str, object]] = []
        depth_params: Dict[int, List[nn.Parameter]] = {1: [], 2: [], 3: [], 4: []}
        for idx, block in enumerate(self.backbone_features):
            depth_params[block_depth_map.get(idx, 2)].extend(list(block.parameters()))
        for depth, params in sorted(depth_params.items()):
            if params:
                groups.append({"params": params, "lr": base_lr * (decay ** depth)})
        head_params: List[nn.Parameter] = []
        for mod in (self.fpn, self.pathology_spatial, self.qa_head, self.seg_decoder, self.distiller):
            head_params.extend(list(mod.parameters()))
        groups.append({"params": head_params, "lr": base_lr})
        return groups


class SpectraV21ExportWrapper(nn.Module):
    """Static-tuple export wrapper preserving exact 5-tensor signature parity with v2."""

    def __init__(self, core: SpectraLHIV21Net) -> None:
        super().__init__()
        self.core = core.eval()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.core(x)
        path_probs = torch.sigmoid(out["pathology_logits"])
        qa_probs = torch.sigmoid(out["qa_logits"])
        seg_probs = torch.sigmoid(out["seg_logits"])
        ctr = compute_cardiothoracic_ratio(seg_probs)
        return path_probs, qa_probs, seg_probs, out["cam_maps"], ctr


@dataclass
class V21EquivalenceReport:
    passed: bool
    max_abs_prob_diff: float
    ctr_max_abs_diff: float
    cam_min_spearman: float
    backends_verified: List[str] = field(default_factory=list)
    optional_notes: List[str] = field(default_factory=list)


def export_torchscript_v2_1(model: SpectraLHIV21Net, sample_input: torch.Tensor, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    was_gc = model.grad_checkpointing
    model.grad_checkpointing = False
    wrapper = SpectraV21ExportWrapper(model).cpu().eval()
    sample_cpu = sample_input.detach().cpu()
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, sample_cpu, strict=False)
    traced.save(str(output_path))
    model.grad_checkpointing = was_gc
    return output_path


def try_export_onnx_v2_1(model: SpectraLHIV21Net, sample_input: torch.Tensor, output_dir: Path) -> Tuple[Optional[Path], List[str]]:
    notes: List[str] = []
    onnx_path = output_dir / "spectra_lhi_v2_1.onnx"
    was_gc = model.grad_checkpointing
    model.grad_checkpointing = False
    wrapper = SpectraV21ExportWrapper(model).cpu().eval()
    try:
        import onnx  # noqa: F401

        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                sample_input.detach().cpu(),
                str(onnx_path),
                input_names=["image"],
                output_names=["pathology_probs", "qa_probs", "seg_probs", "cam_maps", "ctr"],
                dynamic_axes={"image": {0: "batch"}},
                opset_version=17,
            )
        notes.append(f"ONNX exported to {onnx_path.name}")
    except Exception as exc:
        onnx_path = None
        notes.append(f"ONNX export skipped ({type(exc).__name__}: {exc})")
    model.grad_checkpointing = was_gc
    return onnx_path, notes


def verify_export_equivalence_v2_1(
    model: SpectraLHIV21Net,
    torchscript_path: Path,
    test_batch: torch.Tensor,
    prob_tol: float = 1e-4,
    cam_spearman_min: float = 0.99,
) -> V21EquivalenceReport:
    was_gc = model.grad_checkpointing
    model.grad_checkpointing = False
    wrapper = SpectraV21ExportWrapper(model).cpu().eval()
    ts_mod = torch.jit.load(str(torchscript_path), map_location="cpu").eval()
    x = test_batch.detach().cpu()

    with torch.no_grad():
        ref_path, ref_qa, _, ref_cam, ref_ctr = wrapper(x)
        ts_path, ts_qa, _, ts_cam, ts_ctr = ts_mod(x)

    model.grad_checkpointing = was_gc
    prob_diff = max(
        float((ref_path - ts_path).abs().max().item()),
        float((ref_qa - ts_qa).abs().max().item()),
    )
    ctr_diff = float((ref_ctr - ts_ctr).abs().max().item())

    ref_np = ref_cam.numpy()
    ts_np = ts_cam.numpy()
    min_rho = 1.0
    for b in range(ref_np.shape[0]):
        for c in range(ref_np.shape[1]):
            a = ref_np[b, c].ravel()
            bb = ts_np[b, c].ravel()
            if np.std(a) < 1e-12 and np.std(bb) < 1e-12:
                rho = 1.0
            else:
                corr = spearmanr(a, bb).statistic
                rho = 0.0 if np.isnan(corr) else float(corr)
            if rho < min_rho:
                min_rho = rho

    passed = (prob_diff < prob_tol) and (ctr_diff < prob_tol) and (min_rho >= cam_spearman_min)
    return V21EquivalenceReport(
        passed=passed,
        max_abs_prob_diff=round(prob_diff, 8),
        ctr_max_abs_diff=round(ctr_diff, 8),
        cam_min_spearman=round(min_rho, 6),
        backends_verified=["pytorch", "torchscript"],
    )


import numpy as np  # noqa: E402
