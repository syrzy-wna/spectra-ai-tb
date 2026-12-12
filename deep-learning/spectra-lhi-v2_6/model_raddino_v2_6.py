"""SPECTRA-LHI v2.6 Architecture: microsoft/rad-dino + All-Linear LoRA + [CLS]/Patch Attention Pooling."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, Dinov2Config, Dinov2Model

V26_DIR = Path(__file__).resolve().parent
REPO_ROOT = V26_DIR.parents[1]
DL_ROOT = REPO_ROOT / "deep-learning"
APP_MOVIL_DIR = REPO_ROOT / "app-movil"
BACKEND_CNN_DIR = APP_MOVIL_DIR / "backend-cnn"

for _p in (str(V26_DIR), str(DL_ROOT), str(BACKEND_CNN_DIR), str(APP_MOVIL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _bootstrap_v2_6 as _v26_boot  # noqa: F401, E402
if __package__ in (None, ""):
    __package__ = "spectra_lhi_v2_6"
from spectra_lhi_v2.ontology_v2 import PATHOLOGY_LABELS  # noqa: E402
from . import V26_BACKBONE_ID, V26_HIDDEN_SIZE, V26_IMAGE_SIZE  # noqa: E402

RAD_DINO_LORA_TARGET_MODULES: Tuple[str, ...] = ("query", "key", "value", "dense", "fc1", "fc2")


class GatedPatchAttentionPool2d(nn.Module):
    """Gated spatial attention pooling over ViT patch tokens `[B, N_patches, D]` -> `[B, D]` + `[B, G, G]` map."""

    def __init__(self, hidden_size: int = V26_HIDDEN_SIZE, attn_dim: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.attn_dim = int(attn_dim)
        self.attn_v = nn.Linear(self.hidden_size, self.attn_dim)
        self.attn_u = nn.Linear(self.hidden_size, self.attn_dim)
        self.drop = nn.Dropout(float(dropout))
        self.attn_score = nn.Linear(self.attn_dim, 1)

    def forward(self, patch_tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # patch_tokens: [B, N, D]
        bsz, n_tok, _ = patch_tokens.shape
        gated = torch.tanh(self.attn_v(patch_tokens)) * torch.sigmoid(self.attn_u(patch_tokens))
        scores = self.attn_score(self.drop(gated)).squeeze(-1)  # [B, N]
        weights = torch.softmax(scores, dim=-1)  # [B, N]
        pooled = torch.bmm(weights.unsqueeze(1), patch_tokens).squeeze(1)  # [B, D]

        grid = int(round(math.sqrt(float(n_tok))))
        if grid * grid == n_tok:
            attn_map = weights.view(bsz, grid, grid)
        else:
            attn_map = weights.unsqueeze(1)
        return pooled, attn_map


class _DinoClassifierBase(nn.Module):
    """Shared forward + pooling logic for LoRA-wrapped training model and merged inference model."""

    backbone: nn.Module
    hidden_size: int
    num_heads: int
    num_register_tokens: int
    patch_pool: GatedPatchAttentionPool2d
    head_norm: nn.LayerNorm
    head_drop: nn.Dropout
    classifier: nn.Linear

    def _init_head(
        self,
        hidden_size: int,
        num_heads: int,
        attn_dim: int,
        dropout: float,
    ) -> None:
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.patch_pool = GatedPatchAttentionPool2d(hidden_size=self.hidden_size, attn_dim=attn_dim, dropout=0.1)
        feat_dim = self.hidden_size * 2
        self.head_norm = nn.LayerNorm(feat_dim)
        self.head_drop = nn.Dropout(float(dropout))
        self.classifier = nn.Linear(feat_dim, self.num_heads)

    def _forward_backbone(self, pixel_values: torch.Tensor) -> torch.Tensor:
        out = self.backbone(pixel_values=pixel_values, return_dict=True)
        return out.last_hidden_state

    def forward(self, pixel_values: torch.Tensor) -> Dict[str, torch.Tensor]:
        hidden = self._forward_backbone(pixel_values)
        cls_tok = hidden[:, 0, :]
        n_reg = max(0, int(self.num_register_tokens))
        patch_toks = hidden[:, 1 + n_reg :, :]
        patch_pooled, attn_map = self.patch_pool(patch_toks)
        fused = torch.cat([cls_tok, patch_pooled], dim=-1)
        logits = self.classifier(self.head_drop(self.head_norm(fused)))
        return {
            "pathology_logits": logits,
            "cls_token": cls_tok,
            "patch_pool": patch_pooled,
            "patch_attention_map": attn_map,
        }


class SpectraRadDinoMergedInferenceNet(_DinoClassifierBase):
    """Merged zero-PEFT inference module produced by `merge_and_export_inference_checkpoint()`."""

    def __init__(
        self,
        backbone: Dinov2Model,
        num_heads: int = len(PATHOLOGY_LABELS),
        attn_dim: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        cfg = backbone.config
        self.num_register_tokens = int(getattr(cfg, "num_register_tokens", 0) or 0)
        self._init_head(
            hidden_size=int(getattr(cfg, "hidden_size", V26_HIDDEN_SIZE)),
            num_heads=int(num_heads),
            attn_dim=int(attn_dim),
            dropout=float(dropout),
        )


class SpectraRadDinoV26Net(_DinoClassifierBase):
    """SPECTRA-LHI v2.6 RAD-DINO + All-Linear LoRA (`query, key, value, dense, fc1, fc2`) + Pooling."""

    def __init__(
        self,
        model_id: str = V26_BACKBONE_ID,
        num_heads: int = len(PATHOLOGY_LABELS),
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        head_dropout: float = 0.2,
        attn_dim: int = 256,
        grad_checkpointing: bool = True,
        lora_target_modules: Sequence[str] = RAD_DINO_LORA_TARGET_MODULES,
        backbone_override: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        from peft import LoraConfig, get_peft_model

        self.model_id = str(model_id)
        self.lora_r = int(lora_r)
        self.lora_alpha = int(lora_alpha)
        self.lora_dropout = float(lora_dropout)
        self.head_dropout_p = float(head_dropout)
        self.attn_dim = int(attn_dim)
        self.grad_checkpointing = bool(grad_checkpointing)
        self.lora_target_modules = tuple(str(m) for m in lora_target_modules)

        if backbone_override is not None:
            base_model = backbone_override
        else:
            base_model = AutoModel.from_pretrained(self.model_id)

        # Freeze all base backbone weights explicitly before LoRA injection
        for p in base_model.parameters():
            p.requires_grad_(False)

        if self.grad_checkpointing and hasattr(base_model, "gradient_checkpointing_enable"):
            try:
                base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                base_model.gradient_checkpointing_enable()

        lora_cfg = LoraConfig(
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            bias="none",
            target_modules=list(self.lora_target_modules),
        )
        self.backbone = get_peft_model(base_model, lora_cfg)
        if hasattr(self.backbone, "enable_input_require_grads"):
            self.backbone.enable_input_require_grads()

        # Belt-and-suspenders: ensure ONLY lora_* adapters remain trainable inside backbone
        for name, p in self.backbone.named_parameters():
            if "lora_" in name:
                p.requires_grad_(True)
            else:
                p.requires_grad_(False)

        cfg = self.backbone.config
        self.backbone_config_dict = cfg.to_dict() if hasattr(cfg, "to_dict") else {}
        self.num_register_tokens = int(getattr(cfg, "num_register_tokens", 0) or 0)
        hidden_sz = int(getattr(cfg, "hidden_size", V26_HIDDEN_SIZE))
        self._init_head(
            hidden_size=hidden_sz,
            num_heads=int(num_heads),
            attn_dim=self.attn_dim,
            dropout=self.head_dropout_p,
        )

    def parameter_summary(self) -> Dict[str, Any]:
        backbone_total = sum(p.numel() for p in self.backbone.parameters())
        backbone_trainable = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        head_trainable = (
            sum(p.numel() for p in self.patch_pool.parameters() if p.requires_grad)
            + sum(p.numel() for p in self.head_norm.parameters() if p.requires_grad)
            + sum(p.numel() for p in self.classifier.parameters() if p.requires_grad)
        )
        lora_module_suffixes = sorted(
            {
                n.split(".")[-1]
                for n, m in self.backbone.named_modules()
                if hasattr(m, "lora_A") and hasattr(m, "lora_B")
            }
        )
        return {
            "backbone_total_params": int(backbone_total),
            "backbone_trainable_lora_params": int(backbone_trainable),
            "head_trainable_params": int(head_trainable),
            "total_trainable_params": int(backbone_trainable + head_trainable),
            "total_params": int(backbone_total + head_trainable),
            "lora_targets_configured": list(self.lora_target_modules),
            "lora_modules_count": sum(1 for _, m in self.backbone.named_modules() if hasattr(m, "lora_A")),
        }

    def build_optimizer_param_groups(
        self,
        lr_lora: float = 1e-4,
        lr_head: float = 5e-4,
        weight_decay: float = 1e-2,
    ) -> list[Dict[str, Any]]:
        lora_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_decay, head_no_decay = [], []
        for mod in (self.patch_pool, self.head_norm, self.classifier):
            for name, p in mod.named_parameters():
                if not p.requires_grad:
                    continue
                if p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower():
                    head_no_decay.append(p)
                else:
                    head_decay.append(p)

        groups: list[Dict[str, Any]] = []
        if lora_params:
            groups.append({"params": lora_params, "lr": float(lr_lora), "weight_decay": float(weight_decay), "name": "lora"})
        if head_decay:
            groups.append({"params": head_decay, "lr": float(lr_head), "weight_decay": float(weight_decay), "name": "head_decay"})
        if head_no_decay:
            groups.append({"params": head_no_decay, "lr": float(lr_head), "weight_decay": 0.0, "name": "head_no_decay"})
        return groups

    def export_merged_inference_model(self) -> SpectraRadDinoMergedInferenceNet:
        """Return an in-memory merged Dinov2Model + head copy with zero LoRA wrappers."""
        was_training = self.training
        self.eval()
        try:
            backbone_copy = copy.deepcopy(self.backbone).cpu().eval()
            if hasattr(backbone_copy, "merge_and_unload"):
                merged_backbone = backbone_copy.merge_and_unload()
            else:
                merged_backbone = backbone_copy
            merged_net = SpectraRadDinoMergedInferenceNet(
                backbone=merged_backbone,
                num_heads=self.num_heads,
                attn_dim=self.attn_dim,
                dropout=self.head_dropout_p,
            ).cpu().eval()
            merged_net.patch_pool.load_state_dict(copy.deepcopy(self.patch_pool.state_dict()))
            merged_net.head_norm.load_state_dict(copy.deepcopy(self.head_norm.state_dict()))
            merged_net.classifier.load_state_dict(copy.deepcopy(self.classifier.state_dict()))
            for p in merged_net.parameters():
                p.requires_grad_(False)
            return merged_net
        finally:
            if was_training:
                self.train()

    def merge_and_export_inference_checkpoint(self, output_path: Path | str) -> Dict[str, Any]:
        """Merge LoRA adapters into base RAD-DINO weights and save a self-contained serving checkpoint."""
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        merged_net = self.export_merged_inference_model()
        cfg = merged_net.backbone.config
        payload: Dict[str, Any] = {
            "format": "spectra_raddino_v2_6_merged",
            "version": "v2.6",
            "model_id": self.model_id,
            "image_size": int(getattr(cfg, "image_size", V26_IMAGE_SIZE)),
            "num_heads": self.num_heads,
            "attn_dim": self.attn_dim,
            "head_dropout": self.head_dropout_p,
            "labels": list(PATHOLOGY_LABELS[: self.num_heads]),
            "backbone_config": cfg.to_dict(),
            "state_dict": merged_net.state_dict(),
        }
        torch.save(payload, out_p)
        return {
            "merged_checkpoint_path": str(out_p),
            "size_mb": round(out_p.stat().st_size / (1024 * 1024), 2),
            "num_heads": self.num_heads,
        }


def load_merged_inference_checkpoint(
    ckpt_path: Path | str,
    map_location: str | torch.device = "cpu",
) -> SpectraRadDinoMergedInferenceNet:
    """Reload a merged v2.6 RAD-DINO inference checkpoint with zero PEFT dependency."""
    payload = torch.load(str(ckpt_path), map_location=map_location, weights_only=False)
    if payload.get("format") != "spectra_raddino_v2_6_merged":
        raise ValueError(f"Unsupported merged checkpoint format: {payload.get('format')}")
    cfg = Dinov2Config.from_dict(payload["backbone_config"])
    backbone = Dinov2Model(cfg)
    net = SpectraRadDinoMergedInferenceNet(
        backbone=backbone,
        num_heads=int(payload["num_heads"]),
        attn_dim=int(payload.get("attn_dim", 256)),
        dropout=float(payload.get("head_dropout", 0.2)),
    )
    sd = dict(payload["state_dict"])
    target_keys = set(net.state_dict().keys())
    if set(sd.keys()) != target_keys:
        pairs = (
            (".attention.q_proj.", ".attention.attention.query."),
            (".attention.k_proj.", ".attention.attention.key."),
            (".attention.v_proj.", ".attention.attention.value."),
            (".attention.o_proj.", ".attention.output.dense."),
        )
        remapped: Dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            nk = k
            if nk not in target_keys:
                for a, b in pairs:
                    if a in nk and nk.replace(a, b) in target_keys:
                        nk = nk.replace(a, b)
                        break
                    if b in nk and nk.replace(b, a) in target_keys:
                        nk = nk.replace(b, a)
                        break
            remapped[nk] = v
        sd = remapped
    net.load_state_dict(sd, strict=True)
    return net.to(map_location).eval()


def merge_training_checkpoint_to_inference(
    ckpt_path: Path | str,
    output_path: Path | str,
    map_location: str | torch.device = "cpu",
) -> Dict[str, Any]:
    """Load a LoRA training checkpoint (`best_v2_6.pt`) and merge adapters into base weights."""
    ckpt = Path(ckpt_path)
    out_p = Path(output_path)
    payload = torch.load(str(ckpt), map_location=map_location, weights_only=False)
    if payload.get("format") == "spectra_raddino_v2_6_merged":
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if ckpt.resolve() != out_p.resolve():
            torch.save(payload, out_p)
        return {"merged_checkpoint_path": str(out_p), "size_mb": round(out_p.stat().st_size / (1024 * 1024), 2)}

    cfg = payload.get("config") or {}
    net = SpectraRadDinoV26Net(
        model_id=str(cfg.get("backbone_id") or V26_BACKBONE_ID),
        lora_r=int(cfg.get("lora_r", 16)),
        lora_alpha=int(cfg.get("lora_alpha", 32)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        head_dropout=float(cfg.get("head_dropout", 0.2)),
        grad_checkpointing=False,
    )
    net.load_state_dict(payload["model_state_dict"], strict=True)
    return net.merge_and_export_inference_checkpoint(out_p)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Merge SPECTRA-LHI v2.6 LoRA training checkpoint into standalone inference weights")
    p.add_argument("--ckpt-path", type=Path, required=True)
    p.add_argument("--output-path", type=Path, required=True)
    return p


def _cli() -> None:
    args = build_arg_parser().parse_args()
    res = merge_training_checkpoint_to_inference(ckpt_path=args.ckpt_path, output_path=args.output_path)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    _cli()
