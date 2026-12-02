"""SPECTRA-LHI v2.2 Clean Dataset Pipeline, Per-Class Architecture, Calibration & Threshold Locking."""

from __future__ import annotations

from typing import Dict, Tuple

VERSION = "v2.2"
SCHEMA_VERSION = "spectra-v2.2"
DEFAULT_SEED = 42

ANATOMY_COMPARTMENTS: Tuple[str, ...] = (
    "parenchyma",
    "mediastinum",
    "pleura",
    "cardiac",
)

COMPARTMENT_TO_CLASSES: Dict[str, Tuple[str, ...]] = {
    "parenchyma": (
        "TB_ACT_INFILTRATE",
        "TB_ACT_CONSOLIDATION",
        "TB_ACT_CAVITATION",
        "TB_ACT_MILIARY",
        "TB_INACT_FIBROSIS",
        "TB_INACT_CALCIFICATION",
        "CA_SPN_NODULE",
        "CA_MASS",
        "AIR_BRONCHIECTASIS",
        "AIR_HYPERINFLATION",
        "ILD_RETICULAR",
    ),
    "mediastinum": (
        "CA_MEDIASTINAL_WIDENING",
        "TB_ACT_HILAR_ADENOPATHY",
    ),
    "pleura": (
        "CRIT_PNEUMOTHORAX",
        "PLEURA_EFFUSION_RIGHT",
        "PLEURA_EFFUSION_LEFT",
    ),
    "cardiac": ("CARDIO_CARDIOMEGALY",),
}

# Explicit CheXpert Uncertainty Policy (-1 in raw CheXpert CSV):
# - Ignore (-9 unannotated) on structural/ambiguous findings to prevent label noise poisoning,
# - U-Ones (=1) ONLY when explicitly configured for high-sensitivity effusion/cardiomegaly screening sensitivity checks,
# - Default "multi_domain" maps CheXpert -1 -> LABEL_UNCERTAIN (-1) and ignores it in loss masking
#   except documenting exact policy per class in dataset_manifest_v2.2 & MODEL_CARD.md.
CHEXPERT_UNCERTAINTY_POLICIES: Dict[str, Dict[str, object]] = {
    "multi_domain": {
        "description": "Map CheXpert -1 to LABEL_UNCERTAIN (-1) and exclude via -9/-1 mask during BCE/Focal loss calculation; document explicitly per row.",
        "default_target_state": -1,
        "excluded_from_loss": True,
        "allow_u_ones_classes": (),
    },
    "u_ignore": {
        "description": "Strict ignore (-9) for all CheXpert -1 uncertain entries.",
        "default_target_state": -9,
        "excluded_from_loss": True,
        "allow_u_ones_classes": (),
    },
    "u_zeros": {
        "description": "Conservative U-Zeros mapping all CheXpert -1 entries to negative (0).",
        "default_target_state": 0,
        "excluded_from_loss": False,
        "allow_u_ones_classes": (),
    },
}

DIFFICULT_FOCAL_CLASSES: Tuple[str, ...] = (
    "CRIT_PNEUMOTHORAX",
    "CA_SPN_NODULE",
)

V22_CLASS_MIN_TRAIN_POSITIVES = 1500
V22_DEFAULT_IMAGE_SIZE = 512
V22_FALLBACK_IMAGE_SIZE = 768
