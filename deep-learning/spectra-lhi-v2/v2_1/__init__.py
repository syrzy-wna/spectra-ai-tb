"""SPECTRA-LHI v2.1 Next-Gen Thoracic LHI Training, Calibration & Release Gate Package."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from typing import Tuple

_V2_ROOT = Path(__file__).resolve().parents[1]
if str(_V2_ROOT.parent) not in sys.path:
    pass
if "spectra_lhi_v2" not in sys.modules:
    _spec = importlib.util.spec_from_file_location(
        "spectra_lhi_v2",
        str(_V2_ROOT / "__init__.py"),
        submodule_search_locations=[str(_V2_ROOT)],
    )
    if _spec is not None and _spec.loader is not None:
        _pkg = importlib.util.module_from_spec(_spec)
        sys.modules["spectra_lhi_v2"] = _pkg
        _spec.loader.exec_module(_pkg)

V2_1_SCHEMA_VERSION = "spectra-v2.1"

PARENCHYMAL_CLASSES: Tuple[str, ...] = (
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
)

LHI_FOCUS_CLASSES: Tuple[str, ...] = (
    "TB_ACT_CAVITATION",
    "CA_MASS",
    "CA_SPN_NODULE",
    "AIR_HYPERINFLATION",
    "CARDIO_CARDIOMEGALY",
    "CRIT_PNEUMOTHORAX",
    "TB_INACT_FIBROSIS",
)

DEFAULT_LHI_FOCUS_MULTIPLIERS = {
    "TB_ACT_CAVITATION": 1.5,
    "CA_MASS": 1.35,
    "CA_SPN_NODULE": 1.25,
    "AIR_HYPERINFLATION": 1.35,
    "CARDIO_CARDIOMEGALY": 1.25,
    "CRIT_PNEUMOTHORAX": 1.25,
    "TB_ACT_MILIARY": 1.35,
    "TB_ACT_HILAR_ADENOPATHY": 1.35,
}
