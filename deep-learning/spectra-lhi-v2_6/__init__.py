"""SPECTRA-LHI v2.6 package: RAD-DINO + All-Linear LoRA + CLS/Patch Attention Pooling."""

from __future__ import annotations

V26_VERSION = "v2.6"
V26_BACKBONE_ID = "microsoft/rad-dino"
V26_IMAGE_SIZE = 518
V26_PATCH_SIZE = 14
V26_HIDDEN_SIZE = 768
V26_GRID_SIZE = V26_IMAGE_SIZE // V26_PATCH_SIZE  # 37
V26_NORM_MEAN = (0.5307, 0.5307, 0.5307)
V26_NORM_STD = (0.2583, 0.2583, 0.2583)

__all__ = [
    "V26_VERSION",
    "V26_BACKBONE_ID",
    "V26_IMAGE_SIZE",
    "V26_PATCH_SIZE",
    "V26_HIDDEN_SIZE",
    "V26_GRID_SIZE",
    "V26_NORM_MEAN",
    "V26_NORM_STD",
]
