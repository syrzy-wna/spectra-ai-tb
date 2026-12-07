"""SPECTRA-LHI v2.2 Leak-Free Dataset Builder (35k-45k target, >=1,500/class), Patient-Level Split & Double-Read Package."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import pandas as pd

if __package__ in (None, ""):
    from pathlib import Path as _P
    import sys as _S
    _S.path.insert(0, str(_P(__file__).resolve().parent))
    import _bootstrap  # noqa: F401
    __package__ = "spectra_lhi_v2_2"

from spectra_lhi_v2.dataset_curate import SUPPORTED_IMAGE_EXTS
from spectra_lhi_v2.dicom_windowing_and_cr_restore import letterbox_1to1
from spectra_lhi_v2.ontology_v2 import (
    ALL_LABELS,
    LABEL_NEGATIVE,
    LABEL_POSITIVE,
    LABEL_UNANNOTATED,
    LABEL_UNCERTAIN,
    PATHOLOGY_LABELS,
    QA_LABELS,
)
from spectra_lhi_v2.prepare_real_dataset import NIH_LABEL_MAP
from . import (
    ANATOMY_COMPARTMENTS,
    CHEXPERT_UNCERTAINTY_POLICIES,
    COMPARTMENT_TO_CLASSES,
    V22_CLASS_MIN_TRAIN_POSITIVES,
)
from .anti_leakage_dedup_v2_2 import (
    Tier1AndHoldoutExclusionVault,
    compute_phash64,
    compute_sha256,
    filter_and_deduplicate_records,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

V24_REQUIRED_ACTIVE_CLASSES: Tuple[str, ...] = (
    "TB_ACT_INFILTRATE",
    "TB_ACT_CONSOLIDATION",
    "TB_INACT_FIBROSIS",
    "CA_SPN_NODULE",
    "CA_MASS",
    "AIR_HYPERINFLATION",
    "ILD_RETICULAR",
    "CRIT_PNEUMOTHORAX",
    "PLEURA_EFFUSION_RIGHT",
    "PLEURA_EFFUSION_LEFT",
    "CARDIO_CARDIOMEGALY",
)

V24_NON_TB_SOURCES = frozenset(
    {"vindr_cxr", "nih_chestxray14_relabeled", "siim_acr_pneumothorax"}
)

V25_STRICT_NON_TB_SOURCES = frozenset(
    {"nih_chestxray14_relabeled", "siim_acr_pneumothorax"}
)


def _empty_targets(default_val: int = LABEL_UNANNOTATED) -> Dict[str, int]:
    return {lbl: int(default_val) for lbl in ALL_LABELS}


def derive_anatomy_targets(targets: Mapping[str, int]) -> Dict[str, int]:
    """Derive 4-compartment auxiliary anatomy supervision from active pathology targets."""
    out: Dict[str, int] = {}
    for comp in ANATOMY_COMPARTMENTS:
        cls_list = COMPARTMENT_TO_CLASSES[comp]
        states = [int(targets.get(c, LABEL_UNANNOTATED)) for c in cls_list]
        if any(s == LABEL_POSITIVE for s in states):
            out[comp] = LABEL_POSITIVE
        elif any(s == LABEL_NEGATIVE for s in states):
            out[comp] = LABEL_NEGATIVE
        else:
            out[comp] = LABEL_UNANNOTATED
    return out


def compute_is_ptb_hard_negative(targets: Mapping[str, int]) -> bool:
    """Flag non-TB lung pathologies (consolidation, fibrosis, mass) negative for active PTB."""
    tb_act = int(targets.get("TB_ACT_INFILTRATE", LABEL_UNANNOTATED))
    if tb_act != LABEL_NEGATIVE:
        return False
    return any(
        int(targets.get(k, LABEL_UNANNOTATED)) == LABEL_POSITIVE
        for k in ("TB_ACT_CONSOLIDATION", "TB_INACT_FIBROSIS", "CA_MASS")
    )


def _format_active_labels(targets: Mapping[str, int]) -> str:
    pos = [lbl for lbl in PATHOLOGY_LABELS if int(targets.get(lbl, LABEL_UNANNOTATED)) == LABEL_POSITIVE]
    return "|".join(pos) if pos else "NO_FINDING_OR_UNANNOTATED"


# ---------------------------------------------------------------------------
# Multi-Source Loaders (Strict Anti-Leakage + Clinical Label Hygiene)
# ---------------------------------------------------------------------------


def _clean_csv_str(val: Any) -> str:
    """Return trimmed lowercase string for CSV cell values, treating NaN/None as empty."""
    if val is None or pd.isna(val):
        return ""
    s = str(val).strip().lower()
    return "" if s in ("", "nan", "none", "null") else s


def collect_tbx11k_records_v2_2(tbx_dir: Path, csv_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Collect TBX11K records using strict CSV metadata + filename stem prefixes ONLY.

    Never scans parent directory paths for 'tb'/'sick'/'healthy'. Explicitly skips unlabeled
    'test'/'unknown' splits so unannotated images cannot enter train/val.
    """
    if not tbx_dir.exists():
        return []

    resolved_csv = csv_path
    if resolved_csv is None:
        direct_csv = tbx_dir / "data.csv"
        if direct_csv.is_file():
            resolved_csv = direct_csv
        else:
            candidates = sorted(tbx_dir.rglob("data.csv"))
            if candidates:
                resolved_csv = candidates[0]

    meta_map: Dict[str, Dict[str, Any]] = {}
    if resolved_csv and resolved_csv.is_file():
        df = pd.read_csv(resolved_csv)
        df.columns = [str(c).strip().lower() for c in df.columns]
        for _, row in df.iterrows():
            fn = ""
            for col in ("fname", "file_name", "filename", "image_id"):
                val = row.get(col)
                if val is not None and not pd.isna(val) and str(val).strip():
                    fn = str(val).strip()
                    break
            if fn:
                row_dict = dict(row)
                p_fn = Path(fn)
                meta_map[p_fn.name.lower()] = row_dict
                meta_map[p_fn.stem.lower()] = row_dict

    records: List[Dict[str, Any]] = []
    for p in sorted(tbx_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
            continue

        stem_low = p.stem.lower()
        row_meta = meta_map.get(p.name.lower()) or meta_map.get(stem_low) or {}

        csv_source = _clean_csv_str(row_meta.get("source"))
        csv_split = _clean_csv_str(row_meta.get("split"))
        csv_target = _clean_csv_str(row_meta.get("target"))
        csv_image_type = _clean_csv_str(row_meta.get("image_type"))
        csv_tb_type = _clean_csv_str(row_meta.get("tb_type"))
        csv_findings = _clean_csv_str(row_meta.get("findings"))

        # Explicitly skip unlabeled test/unknown splits and rows missing target/type
        if (
            csv_source in {"test", "unknown", "unlabeled"}
            or csv_split in {"test", "unknown", "unlabeled"}
            or stem_low.startswith(("unknown", "test"))
            or csv_target in {"unknown", "unlabeled", "test"}
            or csv_image_type in {"unknown", "unlabeled", "test"}
        ):
            continue
        if meta_map and not row_meta:
            continue
        if row_meta and csv_target == "" and csv_image_type == "":
            continue

        is_stem_tb = stem_low.startswith("tb") and not stem_low.startswith("tbx")
        is_stem_healthy = bool(re.match(r"^h(?:[_-]|\d)", stem_low)) or stem_low == "healthy"
        is_stem_sick = bool(re.match(r"^s(?:[_-]|\d)", stem_low)) or stem_low == "sick"
        img_type_norm = re.sub(r"[\s\-]+", "_", csv_image_type)
        is_csv_sick_non_tb = (
            img_type_norm in {
                "sick",
                "sick_but_no_tb",
                "sick_no_tb",
                "sick_non_tb",
                "sick_but_non_tb",
                "non_tb",
                "non_tb_sick",
                "other",
                "other_disease",
                "other_abnormal",
            }
            or ("sick" in img_type_norm and ("no_tb" in img_type_norm or "non_tb" in img_type_norm or "tb" not in img_type_norm))
        )

        targets = _empty_targets(LABEL_UNANNOTATED)
        is_hard_neg = False

        if csv_target in {"tb", "1", "true", "positive"} or csv_image_type == "tb" or (not row_meta and is_stem_tb):
            if ("latent" in csv_tb_type or "inactive" in csv_tb_type) and "active" not in csv_tb_type:
                # Inactive/latent TB scarring should train TB_INACT_FIBROSIS without contradicting TB_ACT_INFILTRATE
                targets["TB_INACT_FIBROSIS"] = LABEL_POSITIVE
                targets["TB_ACT_INFILTRATE"] = LABEL_UNANNOTATED
                is_hard_neg = False
            else:
                targets["TB_ACT_INFILTRATE"] = LABEL_POSITIVE
                tb_notes = f"{csv_tb_type} {csv_findings}"
                if "miliar" in tb_notes:
                    targets["TB_ACT_MILIARY"] = LABEL_POSITIVE
                if "cavit" in tb_notes:
                    targets["TB_ACT_CAVITATION"] = LABEL_POSITIVE
                if "latent" in csv_tb_type:
                    targets["TB_INACT_FIBROSIS"] = LABEL_POSITIVE
        elif (
            csv_image_type in {"healthy", "normal"}
            or (not row_meta and is_stem_healthy)
            or (row_meta and csv_target in {"no_tb", "0", "false", "negative"} and csv_image_type == "" and is_stem_healthy)
        ):
            for k in ("TB_ACT_INFILTRATE", "TB_ACT_CONSOLIDATION", "TB_ACT_CAVITATION", "TB_ACT_MILIARY"):
                targets[k] = LABEL_NEGATIVE
            is_hard_neg = False
        elif (
            is_csv_sick_non_tb
            or (is_stem_sick and csv_target not in {"tb", "1", "true", "positive"} and csv_image_type != "tb")
        ):
            targets["TB_ACT_INFILTRATE"] = LABEL_NEGATIVE
            targets["TB_ACT_CAVITATION"] = LABEL_NEGATIVE
            targets["TB_ACT_MILIARY"] = LABEL_NEGATIVE
            is_hard_neg = True
        else:
            continue

        raw_pid = row_meta.get("patient_id")
        pid = str(raw_pid).strip() if raw_pid is not None and not pd.isna(raw_pid) and str(raw_pid).strip() else f"tbx_{p.stem}"
        # Keep CSV source hint (e.g. 'shenzhen'/'montgomery') so Tier1AndHoldoutExclusionVault blocks any leak
        src_hint = csv_source or "tbx11k"
        age_val = row_meta.get("age")
        sex_val = row_meta.get("sex")
        view_val = row_meta.get("view")
        records.append(
            {
                "raw_path": p,
                "raw_filename": f"{src_hint}_{p.name}",
                "source": "TBX11K",
                "patient_id": pid,
                "age_years": None if age_val is None or pd.isna(age_val) else age_val,
                "sex": None if sex_val is None or pd.isna(sex_val) else sex_val,
                "view_position": str(view_val).strip() if view_val is not None and not pd.isna(view_val) and str(view_val).strip() else "PA",
                "targets": targets,
                "is_ptb_hard_negative": is_hard_neg or compute_is_ptb_hard_negative(targets),
                "has_chest_tube": False,
                "label_source": "single",
                "chexpert_uncertainty_policy": "n/a",
                "bboxes": row_meta.get("bboxes") or [],
            }
        )
    return records


def collect_rahman_tb_records_v2_3(rahman_dir: Path) -> List[Dict[str, Any]]:
    """Collect multi-hospital TB + Normal CXRs from `tawsifurrahman/tuberculosis-tb-chest-xray-dataset`.

    Matches ONLY immediate parent directory name (`Tuberculosis/` vs `Normal/`) so ancestor folder
    names containing 'tuberculosis' never corrupt Normal controls; relies on Tier1AndHoldoutExclusionVault
    to strip any Shenzhen/Montgomery overlap while retaining Belarus/NIAID/RSNA positives.
    """
    if not rahman_dir.exists():
        return []
    records: List[Dict[str, Any]] = []
    for p in sorted(rahman_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
            continue
        parent_low = p.parent.name.lower()
        targets = _empty_targets(LABEL_UNANNOTATED)
        if parent_low in {"tuberculosis", "tb"}:
            targets["TB_ACT_INFILTRATE"] = LABEL_POSITIVE
            pid = f"rahman_tb_{p.stem}"
        elif parent_low in {"normal", "healthy"}:
            for k in ("TB_ACT_INFILTRATE", "TB_ACT_CONSOLIDATION", "TB_ACT_CAVITATION", "TB_ACT_MILIARY"):
                targets[k] = LABEL_NEGATIVE
            pid = f"rahman_norm_{p.stem}"
        else:
            continue

        records.append(
            {
                "raw_path": p,
                "raw_filename": p.name,
                "source": "Rahman_TB_MultiHospital",
                "patient_id": pid,
                "age_years": None,
                "sex": None,
                "view_position": "PA",
                "targets": targets,
                "is_ptb_hard_negative": False,
                "has_chest_tube": False,
                "label_source": "single",
                "chexpert_uncertainty_policy": "n/a",
                "bboxes": [],
            }
        )
    return records


def _strip_med_ext(name: str) -> str:
    """Strip common medical/image extensions without truncating dotted DICOM UIDs."""
    return re.sub(r"\.(?:dcm|dicom|png|jpe?g)$", "", name.strip(), flags=re.IGNORECASE)


def _parse_siim_row_label(norm_row: Mapping[str, Any]) -> Optional[int]:
    """Parse binary pneumothorax label from vbookshelf CSV or legacy RLE CSV columns."""
    for col in ("has_pneumo", "has_pneumothorax", "pneumothorax", "target", "label"):
        if col in norm_row:
            val = norm_row[col]
            if not pd.isna(val):
                s = str(val).strip().lower()
                if s != "" and s not in ("nan", "none"):
                    if s in ("1", "1.0", "true", "yes", "pos", "positive"):
                        return 1
                    if s in ("0", "0.0", "false", "no", "neg", "negative"):
                        return 0
                    return 1 if float(s) != 0.0 else 0

    if "encodedpixels" in norm_row:
        val = norm_row["encodedpixels"]
        if pd.isna(val):
            return 0
        s = str(val).strip().lower()
        return 0 if s in ("", "-1", "0", "nan", "none") else 1
    return None


def collect_siim_acr_pneumothorax_v2_2(
    siim_dir: Path,
    meta_csv: Optional[Union[Path, Sequence[Path]]] = None,
    include_stage1_test: bool = True,
) -> List[Dict[str, Any]]:
    """Collect SIIM-ACR / vbookshelf Pneumothorax PNGs preserving positives & negatives (NO NIH NLP shortcut)."""
    if not siim_dir.exists():
        return []

    csv_paths: List[Path] = []
    if meta_csv is not None:
        raw_list = [meta_csv] if isinstance(meta_csv, (Path, str)) else list(meta_csv)
        csv_paths = [Path(c) for c in raw_list if c is not None and Path(c).exists()]
    else:
        train_csvs = sorted(siim_dir.rglob("stage_1_train_images.csv"))
        test_csvs = sorted(siim_dir.rglob("stage_1_test_images.csv")) if include_stage1_test else []
        csv_paths = train_csvs + test_csvs
        if not csv_paths:
            rle_csvs = sorted(siim_dir.rglob("train-rle.csv"))
            csv_paths = rle_csvs if rle_csvs else sorted(siim_dir.rglob("*pneumo*.csv"))

    label_map: Dict[str, Dict[str, Any]] = {}
    for csv_p in csv_paths:
        df = pd.read_csv(csv_p)
        for _, row in df.iterrows():
            norm_row = {str(k).strip().lower(): v for k, v in row.items()}
            pos = _parse_siim_row_label(norm_row)
            if pos is None:
                continue

            raw_new_fn = norm_row.get("new_filename") or norm_row.get("filename") or norm_row.get("file_name") or norm_row.get("png_filename")
            new_fn = "" if raw_new_fn is None or pd.isna(raw_new_fn) else str(raw_new_fn).strip()
            if new_fn.lower() in ("nan", "none"):
                new_fn = ""

            raw_orig_id = norm_row.get("imageid") or norm_row.get("image_id") or norm_row.get("orig_filename")
            orig_id = "" if raw_orig_id is None or pd.isna(raw_orig_id) else str(raw_orig_id).strip()
            if orig_id.lower() in ("nan", "none"):
                orig_id = ""

            orig_stem = _strip_med_ext(orig_id) if orig_id else ""
            new_base = Path(new_fn).name if new_fn else ""
            entry_orig_id = orig_stem or (_strip_med_ext(new_base) if new_base else "")

            keys: List[str] = []
            if new_base:
                keys.extend([new_base, _strip_med_ext(new_base)])
            if orig_id:
                keys.extend([orig_id, Path(orig_id).name, orig_stem])

            for key in dict.fromkeys(k for k in keys if k):
                prev = label_map.get(key)
                merged_pos = max(int(prev["pos"]), int(pos)) if prev else int(pos)
                label_map[key] = {
                    "pos": merged_pos,
                    "orig_id": (prev["orig_id"] if prev and prev.get("orig_id") else entry_orig_id),
                    "new_filename": new_base or (prev.get("new_filename", "") if prev else ""),
                    "source_csv": csv_p.name,
                }

    records: List[Dict[str, Any]] = []
    for p in sorted(siim_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
            continue
        rel_parts = [part.lower() for part in p.relative_to(siim_dir).parts]
        if any("mask" in part for part in rel_parts[:-1]) or "mask" in p.stem.lower():
            continue

        stem_clean = _strip_med_ext(p.name)
        meta = label_map.get(p.name) or label_map.get(stem_clean)
        if label_map and meta is None:
            continue

        if meta is not None:
            pos = int(meta["pos"])
            patient_uid = str(meta.get("orig_id") or stem_clean)
        else:
            m_fn = re.search(r"_(?:train|test)_([01])_?$", p.stem.lower())
            if m_fn:
                pos = int(m_fn.group(1))
            else:
                pos = 1 if "pos" in str(p).lower() else 0
            patient_uid = stem_clean

        targets = _empty_targets(LABEL_UNANNOTATED)
        targets["CRIT_PNEUMOTHORAX"] = LABEL_POSITIVE if pos == 1 else LABEL_NEGATIVE
        records.append(
            {
                "raw_path": p,
                "raw_filename": p.name,
                "source": "SIIM_ACR_Pneumothorax",
                "patient_id": f"siim_{patient_uid}",
                "view_position": "PA",
                "targets": targets,
                "is_ptb_hard_negative": False,
                "has_chest_tube": False,
                "label_source": "single",
                "chexpert_uncertainty_policy": "n/a",
                "bboxes": [],
            }
        )
    return records


def _parse_vindr_global_labels_csv(
    global_labels_csv: Path,
    tb_min_consensus_votes: int = 2,
    allow_preaggregated_global_tb: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Parse VinDr-CXR PhysioNet global disease labels (`image_labels_train.csv` / `image_labels_test.csv`)."""
    df = pd.read_csv(global_labels_csv)
    col_lookup = {str(c).strip().lower(): str(c) for c in df.columns}
    if "image_id" not in col_lookup or "tuberculosis" not in col_lookup:
        raise ValueError(
            f"VinDr global labels CSV {global_labels_csv.name} missing 'image_id'/'Tuberculosis' "
            f"(got {list(df.columns)})"
        )
    iid_col = col_lookup["image_id"]
    tb_col = col_lookup["tuberculosis"]
    rad_col = col_lookup.get("rad_id")

    global_map_cols: Dict[str, str] = {}
    for raw_low, orig_col in col_lookup.items():
        if raw_low in {"lung tumor", "mass"}:
            global_map_cols[orig_col] = "CA_MASS"
        elif raw_low in {"nodule/mass", "spn"}:
            global_map_cols[orig_col] = "CA_SPN_NODULE"
        elif raw_low == "pneumothorax":
            global_map_cols[orig_col] = "CRIT_PNEUMOTHORAX"
        elif raw_low == "consolidation":
            global_map_cols[orig_col] = "TB_ACT_CONSOLIDATION"
        elif raw_low == "pulmonary fibrosis":
            global_map_cols[orig_col] = "TB_INACT_FIBROSIS"
        elif raw_low == "cardiomegaly":
            global_map_cols[orig_col] = "CARDIO_CARDIOMEGALY"
        elif raw_low == "ild":
            global_map_cols[orig_col] = "ILD_RETICULAR"
        elif raw_low == "calcification":
            global_map_cols[orig_col] = "TB_INACT_CALCIFICATION"
        elif raw_low in {"copd", "emphysema"}:
            global_map_cols[orig_col] = "AIR_HYPERINFLATION"

    ignore_cols = {iid_col, tb_col}
    if rad_col:
        ignore_cols.add(rad_col)
    if "no finding" in col_lookup:
        ignore_cols.add(col_lookup["no finding"])
    non_tb_disease_cols = [str(c) for c in df.columns if str(c) not in ignore_cols]

    def _cell_pos(v: Any) -> bool:
        if v is None or pd.isna(v):
            return False
        try:
            return float(v) > 0.0
        except (TypeError, ValueError):
            return str(v).strip().lower() in ("1", "true", "yes")

    grouped_rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for _, row in df.iterrows():
        iid = str(row.get(iid_col) or "").strip()
        if iid:
            grouped_rows[iid].append(dict(row))

    out: Dict[str, Dict[str, Any]] = {}
    for iid, rows in grouped_rows.items():
        n_readers = len({str(r.get(rad_col)).strip() for r in rows if rad_col and not pd.isna(r.get(rad_col))}) if rad_col else len(rows)
        if n_readers <= 0:
            n_readers = len(rows)
        tb_votes = sum(1 for r in rows if _cell_pos(r.get(tb_col)))
        is_multi_reader = bool(rad_col is not None and len(rows) >= 2 and n_readers >= 2)

        disease_votes: Counter[str] = Counter()
        any_non_tb_disease = False
        for r in rows:
            for dcol in non_tb_disease_cols:
                if _cell_pos(r.get(dcol)):
                    any_non_tb_disease = True
                    if dcol in global_map_cols:
                        disease_votes[global_map_cols[dcol]] += 1

        if is_multi_reader:
            if tb_votes >= int(tb_min_consensus_votes):
                tb_label = LABEL_POSITIVE
            elif tb_votes == 0:
                tb_label = LABEL_NEGATIVE
            else:
                tb_label = LABEL_UNANNOTATED
            prov = f"vindr_multi_rad_{tb_votes}of{n_readers}"
        else:
            if allow_preaggregated_global_tb:
                tb_label = LABEL_POSITIVE if tb_votes >= 1 else LABEL_NEGATIVE
                prov = "vindr_consensus_panel"
            else:
                tb_label = LABEL_UNANNOTATED
                prov = "vindr_preagg_masked"

        mapped_pos = [
            v_lbl
            for v_lbl, cnt in disease_votes.items()
            if (cnt >= int(tb_min_consensus_votes) if is_multi_reader else cnt >= 1)
        ]
        out[iid] = {
            "tb_label": tb_label,
            "tb_votes": int(tb_votes),
            "n_readers": int(n_readers),
            "is_multi_reader": is_multi_reader,
            "any_non_tb_disease": bool(any_non_tb_disease),
            "mapped_pos": mapped_pos,
            "provenance": prov,
        }
    return out


def _safe_float(val: Any, default: float) -> float:
    """Safely convert CSV cell value to float, treating None/NaN/empty as default."""
    if val is None or pd.isna(val):
        return float(default)
    try:
        out = float(val)
        return float(default) if np.isnan(out) else out
    except (TypeError, ValueError):
        return float(default)


def collect_vindr_cxr_records_v2_2(
    vindr_csv: Optional[Path],
    image_dir: Path,
    global_labels_csv: Optional[Path] = None,
    tb_min_consensus_votes: int = 2,
    allow_preaggregated_global_tb: bool = False,
) -> List[Dict[str, Any]]:
    """Collect VinDr-CXR box & optional PhysioNet global 3-radiologist consensus TB records.

    When `global_labels_csv` is None (legacy v2.4 behavior), `TB_ACT_INFILTRATE` stays `-9`.
    When `global_labels_csv` is supplied, multi-reader `Tuberculosis` votes map deterministically:
    `>= tb_min_consensus_votes` (default `2/3`) -> `1`, unanimous `0/3` -> `0`, ambiguous `1/3` -> `-9`.
    """
    if image_dir is None or not Path(image_dir).exists():
        return []
    image_dir = Path(image_dir)
    if not any(p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS for p in image_dir.rglob("*")):
        return []

    global_meta: Dict[str, Dict[str, Any]] = {}
    if global_labels_csv is not None and Path(global_labels_csv).is_file():
        global_meta = _parse_vindr_global_labels_csv(
            Path(global_labels_csv),
            tb_min_consensus_votes=tb_min_consensus_votes,
            allow_preaggregated_global_tb=allow_preaggregated_global_tb,
        )

    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    meta_width_map: Dict[str, float] = {}
    meta_candidates: List[Path] = []
    if vindr_csv is not None:
        meta_candidates.extend([Path(vindr_csv).parent / "train_meta.csv", Path(vindr_csv).parent / "test_meta.csv"])
    meta_candidates.extend([
        image_dir / "train_meta.csv",
        image_dir.parent / "train_meta.csv",
        image_dir / "test_meta.csv",
        image_dir.parent / "test_meta.csv",
    ])
    for meta_csv_p in meta_candidates:
        if meta_csv_p.is_file():
            mdf = pd.read_csv(meta_csv_p)
            for _, mrow in mdf.iterrows():
                miid = str(mrow.get("image_id") or "")
                dim1 = mrow.get("dim1")
                if miid and dim1 is not None and not pd.isna(dim1):
                    meta_width_map[miid] = float(dim1)

    if vindr_csv is not None and Path(vindr_csv).exists():
        df = pd.read_csv(vindr_csv)
        cols_low = {str(c).strip().lower() for c in df.columns}
        if "class_name" not in cols_low or "image_id" not in cols_low:
            raise ValueError(
                f"VinDr CSV {Path(vindr_csv).name} missing required 'class_name'/'image_id' columns "
                f"(got {sorted(cols_low)}); refuse to load train_meta.csv."
            )
        for _, row in df.iterrows():
            iid = str(row.get("image_id") or "")
            if iid:
                grouped[iid].append(dict(row))
    elif not global_meta:
        return []

    all_iids = sorted(set(grouped.keys()) | set(global_meta.keys()))
    vindr_map = {
        "nodule/mass": "CA_SPN_NODULE",
        "spn": "CA_SPN_NODULE",
        "lung tumor": "CA_MASS",
        "mass": "CA_MASS",
        "pneumothorax": "CRIT_PNEUMOTHORAX",
        "consolidation": "TB_ACT_CONSOLIDATION",
        "pulmonary fibrosis": "TB_INACT_FIBROSIS",
        "cardiomegaly": "CARDIO_CARDIOMEGALY",
        "mediastinal widening": "CA_MEDIASTINAL_WIDENING",
        "ild": "ILD_RETICULAR",
        "calcification": "TB_INACT_CALCIFICATION",
        "no finding": "__NO_FINDING__",
    }
    covered = [
        "CA_SPN_NODULE",
        "CA_MASS",
        "CRIT_PNEUMOTHORAX",
        "TB_ACT_CONSOLIDATION",
        "TB_INACT_FIBROSIS",
        "CARDIO_CARDIOMEGALY",
        "CA_MEDIASTINAL_WIDENING",
        "ILD_RETICULAR",
        "PLEURA_EFFUSION_RIGHT",
        "PLEURA_EFFUSION_LEFT",
    ]

    records: List[Dict[str, Any]] = []
    for iid in all_iids:
        rows = grouped.get(iid) or []
        p = None
        for base_dir in (image_dir, image_dir / "train", image_dir / "test"):
            if not base_dir.exists():
                continue
            for ext in (".png", ".jpg", ".jpeg", ".dcm"):
                cand = base_dir / f"{iid}{ext}"
                if cand.exists():
                    p = cand
                    break
            if p is not None:
                break
        if p is None:
            continue

        targets = _empty_targets(LABEL_UNANNOTATED)
        for c in covered:
            targets[c] = LABEL_NEGATIVE
        boxes: List[Dict[str, Any]] = []
        has_box_disease = False
        for r in rows:
            cname = str(r.get("class_name") or "").strip().lower()
            w_img = _safe_float(r.get("img_width"), _safe_float(r.get("width"), meta_width_map.get(iid, 1024.0)))
            if cname == "pleural effusion":
                has_box_disease = True
                xmin = _safe_float(r.get("x_min"), 0.0)
                xmax = _safe_float(r.get("x_max"), xmin)
                cx = 0.5 * (xmin + xmax) / max(w_img, 1.0)
                side = "PLEURA_EFFUSION_RIGHT" if cx < 0.5 else "PLEURA_EFFUSION_LEFT"
                targets[side] = LABEL_POSITIVE
                if r.get("x_min") is not None and not pd.isna(r.get("x_min")):
                    boxes.append({"label": side, "xyxy": [r.get("x_min"), r.get("y_min"), r.get("x_max"), r.get("y_max")]})
            elif cname in vindr_map and vindr_map[cname] != "__NO_FINDING__":
                has_box_disease = True
                v_lbl = vindr_map[cname]
                targets[v_lbl] = LABEL_POSITIVE
                if r.get("x_min") is not None and not pd.isna(r.get("x_min")):
                    boxes.append({"label": v_lbl, "xyxy": [r.get("x_min"), r.get("y_min"), r.get("x_max"), r.get("y_max")]})
            elif cname and cname != "no finding":
                has_box_disease = True

        g_info = global_meta.get(iid)
        if g_info is not None:
            targets["TB_ACT_INFILTRATE"] = int(g_info["tb_label"])
            for g_lbl in g_info["mapped_pos"]:
                targets[g_lbl] = LABEL_POSITIVE
            tb_prov = str(g_info["provenance"])
            any_non_tb = bool(g_info["any_non_tb_disease"] or has_box_disease)
        else:
            targets["TB_ACT_INFILTRATE"] = LABEL_UNANNOTATED
            tb_prov = "box_only_tb_masked"
            any_non_tb = bool(has_box_disease)

        is_hn = bool(
            int(targets["TB_ACT_INFILTRATE"]) == LABEL_NEGATIVE
            and (compute_is_ptb_hard_negative(targets) or any_non_tb)
        )
        pid = str((rows[0].get("patient_id") if rows else None) or f"vindr_{iid}")
        records.append(
            {
                "raw_path": p,
                "raw_filename": p.name,
                "source": "VinDr_CXR",
                "patient_id": pid,
                "view_position": "PA",
                "targets": targets,
                "is_ptb_hard_negative": is_hn,
                "has_chest_tube": False,
                "label_source": "single",
                "tb_consensus_provenance": tb_prov,
                "chexpert_uncertainty_policy": "n/a",
                "bboxes": boxes,
            }
        )
    return records


def collect_india_dadb_records_v2_5(dadb_dir: Path) -> List[Dict[str, Any]]:
    """Collect balanced NITRD India DA & DB TB vs Normal CXRs (`vbookshelf/da-and-db-tb-chest-x-ray-datasets`).

    Filename convention: `da_test_px*.jpg` / `db_*_pd*.dcm` -> `TB_ACT_INFILTRATE=1`;
    `da_test_nx*.jpg` / `db_*_nd*.dcm` -> `TB_ACT_INFILTRATE=0`. All non-TB heads stay `-9`.
    """
    if not dadb_dir.exists():
        return []
    pydicom_ok = True
    try:
        import pydicom  # noqa: F401
    except ImportError:
        pydicom_ok = False

    records: List[Dict[str, Any]] = []
    skipped_dcm = 0
    for p in sorted(dadb_dir.rglob("*")):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext not in SUPPORTED_IMAGE_EXTS:
            continue
        if ext == ".dcm" and not pydicom_ok:
            skipped_dcm += 1
            continue
        stem_low = p.stem.lower()
        if re.search(r"_(?:p[xd]?\d+|pos\d*)$", stem_low) or "_p" in stem_low.split("_")[-1:]:
            tb_val = LABEL_POSITIVE
        elif re.search(r"_(?:n[xd]?\d+|neg\d*)$", stem_low) or "_n" in stem_low.split("_")[-1:]:
            tb_val = LABEL_NEGATIVE
        elif re.search(r"_(?:px|pd)\d+", stem_low):
            tb_val = LABEL_POSITIVE
        elif re.search(r"_(?:nx|nd)\d+", stem_low):
            tb_val = LABEL_NEGATIVE
        else:
            continue

        targets = _empty_targets(LABEL_UNANNOTATED)
        targets["TB_ACT_INFILTRATE"] = tb_val
        sub = "da" if "da" in stem_low else ("db" if "db" in stem_low else p.parent.name.lower())
        records.append(
            {
                "raw_path": p,
                "raw_filename": p.name,
                "source": "India_NITRD_DADB",
                "patient_id": f"india_{sub}_{stem_low}",
                "view_position": "PA",
                "targets": targets,
                "is_ptb_hard_negative": False,
                "has_chest_tube": False,
                "label_source": "single",
                "tb_consensus_provenance": f"india_nitrd_{sub}",
                "chexpert_uncertainty_policy": "n/a",
                "bboxes": [],
            }
        )
    if skipped_dcm > 0:
        print(f"[WARN] Skipped {skipped_dcm} DICOM files in {dadb_dir} because pydicom is not installed.")
    return records


def collect_node21_records_v2_2(node21_csv: Path, image_dir: Path) -> List[Dict[str, Any]]:
    """Optional NODE21 solitary pulmonary nodule (SPN) collector."""
    if not node21_csv.exists() or not image_dir.exists():
        return []
    df = pd.read_csv(node21_csv)
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for _, row in df.iterrows():
        img_name = str(row.get("img_name") or row.get("image_id") or "")
        if img_name:
            grouped[img_name].append(dict(row))

    records: List[Dict[str, Any]] = []
    for img_name, rows in sorted(grouped.items()):
        p = image_dir / img_name
        if not p.exists():
            continue
        targets = _empty_targets(LABEL_UNANNOTATED)
        has_nod = any(int(r.get("label", 0)) == 1 for r in rows)
        targets["CA_SPN_NODULE"] = LABEL_POSITIVE if has_nod else LABEL_NEGATIVE
        boxes = [
            {"label": "CA_SPN_NODULE", "xywh": [r.get("x"), r.get("y"), r.get("width"), r.get("height")]}
            for r in rows
            if int(r.get("label", 0)) == 1 and r.get("x") is not None
        ]
        records.append(
            {
                "raw_path": p,
                "raw_filename": p.name,
                "source": "NODE21",
                "patient_id": f"node21_{Path(img_name).stem}",
                "view_position": "PA",
                "targets": targets,
                "is_ptb_hard_negative": False,
                "has_chest_tube": False,
                "label_source": "single",
                "chexpert_uncertainty_policy": "n/a",
                "bboxes": boxes,
            }
        )
    return records


def collect_nih14_relabeled_v2_2(
    nih_meta: Path,
    allow_nih_pneumothorax: bool = False,
) -> List[Dict[str, Any]]:
    """Collect NIH14 subset excluding NIH NLP pneumothorax by default (chest-tube shortcut prevention)."""
    if not nih_meta.exists():
        return []
    records: List[Dict[str, Any]] = []
    covered = {
        "TB_ACT_CONSOLIDATION",
        "CA_SPN_NODULE",
        "CA_MASS",
        "CARDIO_CARDIOMEGALY",
        "AIR_HYPERINFLATION",
        "TB_INACT_FIBROSIS",
        "PLEURA_EFFUSION_RIGHT",
        "PLEURA_EFFUSION_LEFT",
    }
    if allow_nih_pneumothorax:
        covered.add("CRIT_PNEUMOTHORAX")

    for line in nih_meta.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        p = Path(r["local_path"])
        if not p.exists():
            continue
        label_names = set(r.get("label_names") or [])
        targets = _empty_targets(LABEL_UNANNOTATED)
        for c in covered:
            targets[c] = LABEL_NEGATIVE
        for nih_lbl, v2_lbl in NIH_LABEL_MAP.items():
            if nih_lbl == "Pneumothorax" and not allow_nih_pneumothorax:
                continue
            # Decouple NIH14 US-hospital non-TB "Infiltration" from TB_ACT_INFILTRATE
            if nih_lbl == "Infiltration":
                continue
            if nih_lbl in label_names and v2_lbl in covered:
                targets[v2_lbl] = LABEL_POSITIVE

        # In v2.4, ALL NIH ChestX-ray14 rows leave TB_ACT_INFILTRATE UNANNOTATED (-9) so US-hospital
        # scanner/framing priors never confound active-TB triage while all non-TB heads stay supervised.
        targets["TB_ACT_INFILTRATE"] = LABEL_UNANNOTATED
        if "Effusion" in label_names:
            targets["PLEURA_EFFUSION_RIGHT"] = LABEL_UNCERTAIN
            targets["PLEURA_EFFUSION_LEFT"] = LABEL_UNCERTAIN

        txt_blob = " ".join(str(r.get(k, "") or "") for k in ("finding_text", "notes", "report_text")).lower()
        has_tube = any(kw in txt_blob for kw in ("chest tube", "thoracostomy", "pigtail", "drain"))
        records.append(
            {
                "raw_path": p,
                "raw_filename": p.name,
                "source": "NIH_ChestXray14_Relabeled",
                "patient_id": f"nih_{r.get('patient_id')}",
                "age_years": r.get("patient_age"),
                "sex": r.get("patient_sex"),
                "view_position": str(r.get("view_position") or "PA").upper(),
                "targets": targets,
                "is_ptb_hard_negative": compute_is_ptb_hard_negative(targets),
                "has_chest_tube": has_tube,
                "finding_text": txt_blob,
                "label_source": "single",
                "chexpert_uncertainty_policy": "n/a",
                "bboxes": r.get("bboxes") or [],
            }
        )
    return records


def collect_chexpert_records_v2_2(
    chexpert_csv: Path,
    root_dir: Path,
    uncertainty_policy: str = "multi_domain",
) -> List[Dict[str, Any]]:
    """Collect CheXpert records with explicit documented uncertainty policy (`multi_domain` default)."""
    if uncertainty_policy not in CHEXPERT_UNCERTAINTY_POLICIES:
        raise ValueError(f"Unknown uncertainty_policy: {uncertainty_policy}")
    if not chexpert_csv.exists():
        return []
    policy_cfg = CHEXPERT_UNCERTAINTY_POLICIES[uncertainty_policy]
    unc_state = int(policy_cfg["default_target_state"])

    col_map = {
        "Consolidation": "TB_ACT_CONSOLIDATION",
        "Cardiomegaly": "CARDIO_CARDIOMEGALY",
        "Lung Lesion": "CA_SPN_NODULE",
        "Pneumothorax": "CRIT_PNEUMOTHORAX",
        "Lung Opacity": "TB_ACT_INFILTRATE",
    }
    df = pd.read_csv(chexpert_csv)
    records: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        rel_p = str(row.get("Path") or row.get("path") or "")
        if not rel_p:
            continue
        p = root_dir / rel_p
        if not p.exists():
            continue
        if "lateral" in rel_p.lower():
            continue
        targets = _empty_targets(LABEL_UNANNOTATED)
        for chx_col, v2_lbl in col_map.items():
            val = row.get(chx_col)
            if pd.isna(val):
                continue
            v = float(val)
            if v == 1.0:
                targets[v2_lbl] = LABEL_POSITIVE
            elif v == 0.0:
                targets[v2_lbl] = LABEL_NEGATIVE
            elif v == -1.0:
                targets[v2_lbl] = unc_state

        eff_val = row.get("Pleural Effusion")
        if not pd.isna(eff_val):
            ev = float(eff_val)
            if ev == 0.0:
                targets["PLEURA_EFFUSION_RIGHT"] = LABEL_NEGATIVE
                targets["PLEURA_EFFUSION_LEFT"] = LABEL_NEGATIVE
            elif ev == 1.0:
                targets["PLEURA_EFFUSION_RIGHT"] = LABEL_UNCERTAIN
                targets["PLEURA_EFFUSION_LEFT"] = LABEL_UNCERTAIN
            elif ev == -1.0:
                targets["PLEURA_EFFUSION_RIGHT"] = unc_state
                targets["PLEURA_EFFUSION_LEFT"] = unc_state

        m = re.search(r"(patient\d+)", rel_p)
        pid = f"chx_{m.group(1)}" if m else f"chx_{p.stem}"
        records.append(
            {
                "raw_path": p,
                "raw_filename": p.name,
                "source": "CheXpert",
                "patient_id": pid,
                "age_years": row.get("Age"),
                "sex": row.get("Sex"),
                "view_position": str(row.get("AP/PA") or row.get("Frontal/Lateral") or "PA").upper(),
                "targets": targets,
                "is_ptb_hard_negative": compute_is_ptb_hard_negative(targets),
                "has_chest_tube": bool(str(row.get("Support Devices") or "") == "1.0"),
                "label_source": "single",
                "chexpert_uncertainty_policy": uncertainty_policy,
                "bboxes": [],
            }
        )
    return records


def collect_padchest_records_v2_2(padchest_csv: Path, image_dir: Path) -> List[Dict[str, Any]]:
    """Collect PadChest filtered frontal subset (PTB/Pneumothorax/SPN/Fibrosis/Effusion/COPD/Cardiomegaly)."""
    if not padchest_csv.exists() or not image_dir.exists():
        return []
    df = pd.read_csv(padchest_csv)
    kw_map = {
        "pneumothorax": "CRIT_PNEUMOTHORAX",
        "pulmonary fibrosis": "TB_INACT_FIBROSIS",
        "fibrosis": "TB_INACT_FIBROSIS",
        "nodule": "CA_SPN_NODULE",
        "mass": "CA_MASS",
        "consolidation": "TB_ACT_CONSOLIDATION",
        "cardiomegaly": "CARDIO_CARDIOMEGALY",
        "hyperinflation": "AIR_HYPERINFLATION",
        "copd": "AIR_HYPERINFLATION",
        "emphysema": "AIR_HYPERINFLATION",
        "miliary": "TB_ACT_MILIARY",
        "cavitation": "TB_ACT_CAVITATION",
        "tuberculosis": "TB_ACT_INFILTRATE",
    }
    records: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        img_id = str(row.get("ImageID") or row.get("image_id") or "")
        if not img_id:
            continue
        p = image_dir / img_id
        if not p.exists():
            continue
        proj = str(row.get("Projection") or "PA").upper()
        if proj.startswith("L"):
            continue
        labels_raw = str(row.get("Labels") or "").lower()
        loc_raw = str(row.get("Localizations") or "").lower()
        targets = _empty_targets(LABEL_UNANNOTATED)
        if "normal" in labels_raw:
            for c in ("TB_ACT_INFILTRATE", "CRIT_PNEUMOTHORAX", "CA_SPN_NODULE", "CA_MASS", "TB_INACT_FIBROSIS", "CARDIO_CARDIOMEGALY", "PLEURA_EFFUSION_RIGHT", "PLEURA_EFFUSION_LEFT"):
                targets[c] = LABEL_NEGATIVE
        else:
            for kw, v2_lbl in kw_map.items():
                if kw in labels_raw:
                    targets[v2_lbl] = LABEL_POSITIVE
            if "pleural effusion" in labels_raw:
                if "right" in loc_raw:
                    targets["PLEURA_EFFUSION_RIGHT"] = LABEL_POSITIVE
                if "left" in loc_raw:
                    targets["PLEURA_EFFUSION_LEFT"] = LABEL_POSITIVE
                if "right" not in loc_raw and "left" not in loc_raw:
                    targets["PLEURA_EFFUSION_RIGHT"] = LABEL_UNCERTAIN
                    targets["PLEURA_EFFUSION_LEFT"] = LABEL_UNCERTAIN

        pid = f"pc_{row.get('PatientID') or img_id}"
        records.append(
            {
                "raw_path": p,
                "raw_filename": p.name,
                "source": "PadChest",
                "patient_id": pid,
                "view_position": proj,
                "targets": targets,
                "is_ptb_hard_negative": compute_is_ptb_hard_negative(targets),
                "has_chest_tube": False,
                "label_source": "single",
                "chexpert_uncertainty_policy": "n/a",
                "bboxes": [],
            }
        )
    return records


# ---------------------------------------------------------------------------
# Patient-Level Stratified Split (70% train / 15% val / 15% internal_test)
# ---------------------------------------------------------------------------


def split_patients_70_15_15(
    records: Sequence[Dict[str, Any]],
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Assign records deterministically at the `(source, patient_id)` level to 70% train / 15% val / 15% internal_test.

    Guarantees ZERO patient overlap across splits and stratifies by rarest positive class + source.
    """
    rng = np.random.default_rng(seed)
    patient_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        pkey = f"{rec.get('source', 'src')}::{rec.get('patient_id', rec.get('image_id'))}"
        patient_groups[pkey].append(rec)

    # Identify global positive counts to order strata rarest-first
    cls_counts = Counter()
    for rec in records:
        t = rec.get("targets") or {}
        for lbl in PATHOLOGY_LABELS:
            if int(t.get(lbl, LABEL_UNANNOTATED)) == LABEL_POSITIVE:
                cls_counts[lbl] += 1

    strata_patients: Dict[str, List[str]] = defaultdict(list)
    for pkey, recs in sorted(patient_groups.items()):
        pos_labels = set()
        tb_states = set()
        any_hard_neg = False
        for r in recs:
            t = r.get("targets") or {}
            tb_states.add(int(t.get("TB_ACT_INFILTRATE", LABEL_UNANNOTATED)))
            if bool(r.get("is_ptb_hard_negative", False)):
                any_hard_neg = True
            for lbl in PATHOLOGY_LABELS:
                if int(t.get(lbl, LABEL_UNANNOTATED)) == LABEL_POSITIVE:
                    pos_labels.add(lbl)
        if LABEL_POSITIVE in tb_states:
            # Ensure >= 15% of each hospital source's TB_ACT_INFILTRATE+ patients land in val
            stratum_lbl = "TB_ACT_INFILTRATE"
        elif LABEL_NEGATIVE in tb_states and any_hard_neg:
            # Ensure >= 15% of each hospital source's non-TB sick hard-negative patients land in val
            stratum_lbl = "TB_HARD_NEG"
        elif pos_labels:
            stratum_lbl = min(pos_labels, key=lambda l: (cls_counts[l], l))
        elif LABEL_NEGATIVE in tb_states:
            stratum_lbl = "TB_HEALTHY_NEG"
        else:
            stratum_lbl = "NEGATIVE_ONLY"
        src = str(recs[0].get("source", "src"))
        strata_patients[f"{src}|{stratum_lbl}"].append(pkey)

    patient_to_split: Dict[str, str] = {}
    for _, pkeys in sorted(strata_patients.items()):
        arr = list(pkeys)
        rng.shuffle(arr)
        n = len(arr)
        if n == 1:
            patient_to_split[arr[0]] = "train"
            continue
        if n == 2:
            patient_to_split[arr[0]] = "train"
            patient_to_split[arr[1]] = "val"
            continue

        n_val = max(1, int(round(0.15 * n)))
        n_test = max(1, int(round(0.15 * n)))
        while n_val + n_test >= n and (n_val > 1 or n_test > 1):
            if n_test >= n_val and n_test > 1:
                n_test -= 1
            elif n_val > 1:
                n_val -= 1
        n_train = n - n_val - n_test
        if n_train < 1:
            n_train = 1
            n_val = max(0, n - 1)
            n_test = 0

        for k in arr[:n_train]:
            patient_to_split[k] = "train"
        for k in arr[n_train : n_train + n_val]:
            patient_to_split[k] = "val"
        for k in arr[n_train + n_val :]:
            patient_to_split[k] = "internal_test"

    out: List[Dict[str, Any]] = []
    for rec in records:
        pkey = f"{rec.get('source', 'src')}::{rec.get('patient_id', rec.get('image_id'))}"
        r_copy = dict(rec)
        r_copy["split"] = patient_to_split[pkey]
        r_copy["patient_key"] = pkey
        r_copy["anatomy_targets"] = derive_anatomy_targets(r_copy.get("targets") or {})
        out.append(r_copy)

    # Assert zero patient overlap across splits
    split_patients: Dict[str, set[str]] = defaultdict(set)
    for r in out:
        split_patients[r["split"]].add(r["patient_key"])
    for s1 in ("train", "val", "internal_test"):
        for s2 in ("train", "val", "internal_test"):
            if s1 < s2:
                overlap = split_patients[s1] & split_patients[s2]
                if overlap:
                    raise RuntimeError(f"Patient overlap between {s1} and {s2}: {len(overlap)} patients")
    return out


def compute_train_oversampling_factors(
    train_records: Sequence[Mapping[str, Any]],
    target_min_train_pos: int = V22_CLASS_MIN_TRAIN_POSITIVES,
    focus_classes: Sequence[str] = ("CRIT_PNEUMOTHORAX", "CA_SPN_NODULE", "TB_ACT_MILIARY", "TB_ACT_CAVITATION"),
    max_repeat: int = 8,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Compute per-sample oversampling repeat counts strictly inside the TRAIN split (>= 1,500 target)."""
    pos_counts = Counter()
    for r in train_records:
        t = r.get("targets") or {}
        for lbl in PATHOLOGY_LABELS:
            if int(t.get(lbl, LABEL_UNANNOTATED)) == LABEL_POSITIVE:
                pos_counts[lbl] += 1

    oversampled_rows: List[Dict[str, Any]] = []
    for r in train_records:
        t = r.get("targets") or {}
        repeat = 1
        for lbl in focus_classes:
            if int(t.get(lbl, LABEL_UNANNOTATED)) == LABEL_POSITIVE:
                cur_n = max(1, pos_counts[lbl])
                if cur_n < target_min_train_pos:
                    need = int(np.ceil(target_min_train_pos / float(cur_n)))
                    repeat = max(repeat, min(max_repeat, need))
        r_copy = dict(r)
        r_copy["train_repeat_factor"] = repeat
        oversampled_rows.append(r_copy)

    effective_pos = Counter()
    for r in oversampled_rows:
        t = r.get("targets") or {}
        rep = int(r.get("train_repeat_factor", 1))
        for lbl in PATHOLOGY_LABELS:
            if int(t.get(lbl, LABEL_UNANNOTATED)) == LABEL_POSITIVE:
                effective_pos[lbl] += rep

    summary = {
        "target_min_train_positives": int(target_min_train_pos),
        "raw_train_positives": dict(pos_counts),
        "effective_oversampled_train_positives": dict(effective_pos),
    }
    return oversampled_rows, summary


# ---------------------------------------------------------------------------
# Manifest, Double-Read Review Package & Curation Entry Point
# ---------------------------------------------------------------------------


def validate_manifest_sanity_v2_3(
    records: Sequence[Mapping[str, Any]],
    min_tbx_for_rate_check: int = 20,
    min_tbx_pos_rate: float = 0.02,
    max_tbx_pos_rate: float = 0.25,
) -> Dict[str, Any]:
    """Fail-fast pre-packing sanity gate preventing TBX11K healthy/sick false-positive corruption."""
    tbx_records = [r for r in records if str(r.get("source", "")).upper() == "TBX11K"]
    hs_violations = 0
    tbx_annotated = 0
    tbx_pos = 0

    for rec in tbx_records:
        targets = rec.get("targets") or {}
        tb_val = int(targets.get("TB_ACT_INFILTRATE", LABEL_UNANNOTATED))
        pid_low = str(rec.get("patient_id") or "").strip().lower()
        stem_low = Path(str(rec.get("raw_path") or "")).stem.lower()
        is_hs = pid_low.startswith(("tbx_h", "tbx_s")) or bool(re.match(r"^[hs](?:[_-]|\d)", stem_low))
        if is_hs and tb_val == LABEL_POSITIVE:
            hs_violations += 1
            raise ValueError(
                f"Sanity gate failed: TBX11K healthy/sick record leaked TB_ACT_INFILTRATE=1 "
                f"(patient_id={rec.get('patient_id')}, raw_path={rec.get('raw_path')})"
            )
        if tb_val in (LABEL_NEGATIVE, LABEL_POSITIVE):
            tbx_annotated += 1
            if tb_val == LABEL_POSITIVE:
                tbx_pos += 1

    pos_rate = (tbx_pos / float(tbx_annotated)) if tbx_annotated > 0 else None
    if tbx_annotated >= int(min_tbx_for_rate_check) and pos_rate is not None:
        if pos_rate > float(max_tbx_pos_rate) or pos_rate < float(min_tbx_pos_rate):
            raise ValueError(
                f"Sanity gate failed: TBX11K TB_ACT_INFILTRATE positive rate {pos_rate:.4f} "
                f"({tbx_pos}/{tbx_annotated}) outside expected [{min_tbx_pos_rate:.2f}, {max_tbx_pos_rate:.2f}] bounds."
            )

    return {
        "tbx11k_total": len(tbx_records),
        "tbx11k_annotated": tbx_annotated,
        "tbx11k_pos": tbx_pos,
        "tbx11k_pos_rate": round(pos_rate, 6) if pos_rate is not None else None,
        "tbx_hs_positive_violations": hs_violations,
        "passed": True,
    }


def validate_manifest_sanity_v2_4(
    records: Sequence[Mapping[str, Any]],
    dedup_report: Optional[Mapping[str, Any]] = None,
    *,
    min_tbx_sick_non_tb: int = 2000,
    min_tbx_pos_rate: float = 0.04,
    max_tbx_pos_rate: float = 0.20,
    allow_rahman_tb: bool = False,
    required_active_classes: Sequence[str] = V24_REQUIRED_ACTIVE_CLASSES,
    min_train_pos_per_active_class: int = 20,
    min_val_pos_per_active_class: int = 5,
    require_split_check: bool = True,
) -> Dict[str, Any]:
    """Fail-fast v2.4 manifest sanity gate guarding TBX11K hard negatives, non-TB masking, and active-head coverage."""
    if dedup_report is not None:
        leaked = int(dedup_report.get("leaked_into_manifest", -1))
        if not bool(dedup_report.get("passed")) or leaked != 0:
            raise ValueError(
                f"Sanity gate v2.4 failed: Tier-1 exclusion vault check failed "
                f"(passed={dedup_report.get('passed')}, leaked_into_manifest={leaked})."
            )

    tbx_total = 0
    tbx_annotated = 0
    tbx_pos = 0
    tbx_healthy_h = 0
    tbx_sick_non_tb = 0
    tbx_latent_unann = 0
    hs_violations = 0
    non_tb_infil_violations: List[str] = []
    rahman_count = 0

    train_pos: Counter[str] = Counter()
    val_pos: Counter[str] = Counter()

    for rec in records:
        src_low = str(rec.get("source") or "").strip().lower()
        targets = rec.get("targets") or {}
        tb_val = int(targets.get("TB_ACT_INFILTRATE", LABEL_UNANNOTATED))
        split = str(rec.get("split") or "").strip().lower()

        if src_low == "rahman_tb_multihospital":
            rahman_count += 1

        if src_low in V24_NON_TB_SOURCES and tb_val in (LABEL_NEGATIVE, LABEL_POSITIVE):
            non_tb_infil_violations.append(f"{rec.get('source')}:{rec.get('patient_id')}:{tb_val}")

        if src_low == "tbx11k":
            tbx_total += 1
            pid_low = str(rec.get("patient_id") or "").strip().lower()
            stem_low = Path(str(rec.get("raw_path") or rec.get("raw_filename") or "")).stem.lower()
            is_h = pid_low.startswith("tbx_h") or bool(re.match(r"^h(?:[_-]|\d)", stem_low))
            is_s = pid_low.startswith("tbx_s") or bool(re.match(r"^s(?:[_-]|\d)", stem_low))
            if (is_h or is_s) and tb_val == LABEL_POSITIVE:
                hs_violations += 1
                raise ValueError(
                    f"Sanity gate v2.4 failed: TBX11K healthy/sick record leaked TB_ACT_INFILTRATE=1 "
                    f"(patient_id={rec.get('patient_id')}, raw_path={rec.get('raw_path')})."
                )
            if tb_val in (LABEL_NEGATIVE, LABEL_POSITIVE):
                tbx_annotated += 1
                if tb_val == LABEL_POSITIVE:
                    tbx_pos += 1
                elif is_s:
                    tbx_sick_non_tb += 1
                elif is_h:
                    tbx_healthy_h += 1
            elif int(targets.get("TB_INACT_FIBROSIS", LABEL_UNANNOTATED)) == LABEL_POSITIVE:
                tbx_latent_unann += 1

        if split in ("train", "val"):
            bucket = train_pos if split == "train" else val_pos
            for cls_name in required_active_classes:
                if int(targets.get(cls_name, LABEL_UNANNOTATED)) == LABEL_POSITIVE:
                    bucket[cls_name] += 1

    if not allow_rahman_tb and rahman_count > 0:
        raise ValueError(
            f"Sanity gate v2.4 failed: found {rahman_count} Rahman_TB_MultiHospital records "
            f"(must be 0 in default v2.4 builds)."
        )

    if non_tb_infil_violations:
        raise ValueError(
            f"Sanity gate v2.4 failed: {len(non_tb_infil_violations)} VinDr/NIH14/SIIM records injected "
            f"TB_ACT_INFILTRATE in (0, 1) (sample={non_tb_infil_violations[:5]})."
        )

    if tbx_sick_non_tb < int(min_tbx_sick_non_tb):
        raise ValueError(
            f"Sanity gate v2.4 failed: TBX11K sick non-TB (s*) negative count {tbx_sick_non_tb} "
            f"< required {min_tbx_sick_non_tb} (check TBX11K s* parser)."
        )

    pos_rate = (tbx_pos / float(tbx_annotated)) if tbx_annotated > 0 else 0.0
    if tbx_annotated == 0 or pos_rate < float(min_tbx_pos_rate) or pos_rate > float(max_tbx_pos_rate):
        raise ValueError(
            f"Sanity gate v2.4 failed: TBX11K TB_ACT_INFILTRATE positive rate {pos_rate:.4f} "
            f"({tbx_pos}/{tbx_annotated}) outside expected [{min_tbx_pos_rate:.2f}, {max_tbx_pos_rate:.2f}] bounds."
        )

    if require_split_check:
        failing_classes: List[str] = []
        for cls_name in required_active_classes:
            tr_n = int(train_pos.get(cls_name, 0))
            va_n = int(val_pos.get(cls_name, 0))
            if tr_n < int(min_train_pos_per_active_class) or va_n < int(min_val_pos_per_active_class):
                failing_classes.append(
                    f"{cls_name}(train={tr_n}<{min_train_pos_per_active_class} or val={va_n}<{min_val_pos_per_active_class})"
                )
        if failing_classes:
            raise ValueError(
                "Sanity gate v2.4 failed: insufficient positives in active pathology classes -> "
                + ", ".join(failing_classes)
            )

    return {
        "version": "v2.4",
        "tbx11k_total": tbx_total,
        "tbx11k_annotated": tbx_annotated,
        "tbx11k_pos": tbx_pos,
        "tbx11k_pos_rate": round(pos_rate, 6),
        "tbx_healthy_h": tbx_healthy_h,
        "tbx_sick_non_tb": tbx_sick_non_tb,
        "tbx_latent_unann": tbx_latent_unann,
        "tbx_hs_positive_violations": hs_violations,
        "non_tb_source_infiltrate_violations": len(non_tb_infil_violations),
        "rahman_tb_count": rahman_count,
        "active_class_train_positives": {c: int(train_pos.get(c, 0)) for c in required_active_classes},
        "active_class_val_positives": {c: int(val_pos.get(c, 0)) for c in required_active_classes},
        "leaked_into_manifest": int(dedup_report.get("leaked_into_manifest", 0)) if dedup_report is not None else 0,
        "passed": True,
    }


def validate_manifest_sanity_v2_5(
    records: Sequence[Mapping[str, Any]],
    dedup_report: Optional[Mapping[str, Any]] = None,
    *,
    min_tbx_sick_non_tb: int = 2000,
    min_tb_hospitals: int = 2,
    required_tb_hospitals: Sequence[str] = ("TBX11K", "VinDr_CXR"),
    min_val_tb_pos_frac_per_hospital: float = 0.12,
    allow_rahman_tb: bool = False,
    required_active_classes: Sequence[str] = V24_REQUIRED_ACTIVE_CLASSES,
    min_train_pos_per_active_class: int = 20,
    min_val_pos_per_active_class: int = 5,
    require_split_check: bool = True,
) -> Dict[str, Any]:
    """Fail-fast v2.5 multi-hospital sanity gate enforcing balanced cross-hospital TB+ & hard-neg supervision."""
    if dedup_report is not None:
        leaked = int(dedup_report.get("leaked_into_manifest", -1))
        if not bool(dedup_report.get("passed")) or leaked != 0:
            raise ValueError(
                f"Sanity gate v2.5 failed: Tier-1 exclusion vault check failed "
                f"(passed={dedup_report.get('passed')}, leaked_into_manifest={leaked})."
            )

    strict_non_tb_violations: List[str] = []
    rahman_count = 0
    tbx_sick_non_tb = 0
    tbx_hs_violations = 0
    train_pos: Counter[str] = Counter()
    val_pos: Counter[str] = Counter()
    tb_by_source: Dict[str, Dict[str, Counter[str]]] = defaultdict(
        lambda: {"train": Counter(), "val": Counter(), "internal_test": Counter(), "all": Counter()}
    )

    for rec in records:
        src = str(rec.get("source") or "UNKNOWN").strip()
        src_low = src.lower()
        targets = rec.get("targets") or {}
        tb_val = int(targets.get("TB_ACT_INFILTRATE", LABEL_UNANNOTATED))
        split = str(rec.get("split") or "train").strip().lower()
        if split not in ("train", "val", "internal_test"):
            split = "train"

        if src_low == "rahman_tb_multihospital":
            rahman_count += 1
        if src_low in V25_STRICT_NON_TB_SOURCES and tb_val in (LABEL_NEGATIVE, LABEL_POSITIVE):
            strict_non_tb_violations.append(f"{src}:{rec.get('patient_id')}:{tb_val}")

        if src_low == "tbx11k":
            pid_low = str(rec.get("patient_id") or "").strip().lower()
            stem_low = Path(str(rec.get("raw_path") or rec.get("raw_filename") or "")).stem.lower()
            is_h = pid_low.startswith("tbx_h") or bool(re.match(r"^h(?:[_-]|\d)", stem_low))
            is_s = pid_low.startswith("tbx_s") or bool(re.match(r"^s(?:[_-]|\d)", stem_low))
            if (is_h or is_s) and tb_val == LABEL_POSITIVE:
                tbx_hs_violations += 1
                raise ValueError(
                    f"Sanity gate v2.5 failed: TBX11K healthy/sick record leaked TB_ACT_INFILTRATE=1 "
                    f"(patient_id={rec.get('patient_id')})"
                )
            if tb_val == LABEL_NEGATIVE and is_s:
                tbx_sick_non_tb += 1

        if tb_val == LABEL_POSITIVE:
            bucket_key = "pos"
        elif tb_val == LABEL_NEGATIVE:
            bucket_key = "neg_hard" if bool(rec.get("is_ptb_hard_negative", False)) else "neg_healthy"
        else:
            bucket_key = "masked"
        tb_by_source[src][split][bucket_key] += 1
        tb_by_source[src]["all"][bucket_key] += 1

        if split in ("train", "val"):
            cls_bucket = train_pos if split == "train" else val_pos
            for cls_name in required_active_classes:
                if int(targets.get(cls_name, LABEL_UNANNOTATED)) == LABEL_POSITIVE:
                    cls_bucket[cls_name] += 1

    if not allow_rahman_tb and rahman_count > 0:
        raise ValueError(f"Sanity gate v2.5 failed: found {rahman_count} Rahman_TB_MultiHospital records.")
    if strict_non_tb_violations:
        raise ValueError(
            f"Sanity gate v2.5 failed: {len(strict_non_tb_violations)} NIH14/SIIM records injected TB_ACT_INFILTRATE in (0, 1)."
        )
    if tbx_sick_non_tb < int(min_tbx_sick_non_tb):
        raise ValueError(
            f"Sanity gate v2.5 failed: TBX11K sick non-TB (s*) count {tbx_sick_non_tb} < required {min_tbx_sick_non_tb}."
        )

    # Check every TB-supervised hospital has BOTH positives and negatives (reject single-class TB shortcut!)
    supervised_tb_hospitals: List[str] = []
    source_tb_summary: Dict[str, Dict[str, Any]] = {}
    for src, sp_map in sorted(tb_by_source.items()):
        tot_pos = int(sp_map["all"]["pos"])
        tot_neg = int(sp_map["all"]["neg_hard"]) + int(sp_map["all"]["neg_healthy"])
        tr_pos = int(sp_map["train"]["pos"])
        va_pos = int(sp_map["val"]["pos"])
        tr_neg = int(sp_map["train"]["neg_hard"]) + int(sp_map["train"]["neg_healthy"])
        va_neg = int(sp_map["val"]["neg_hard"]) + int(sp_map["val"]["neg_healthy"])
        val_pos_share = (va_pos / float(max(1, tot_pos))) if tot_pos > 0 else 0.0

        source_tb_summary[src] = {
            "total_pos": tot_pos,
            "total_neg_hard": int(sp_map["all"]["neg_hard"]),
            "total_neg_healthy": int(sp_map["all"]["neg_healthy"]),
            "total_masked": int(sp_map["all"]["masked"]),
            "train": dict(sp_map["train"]),
            "val": dict(sp_map["val"]),
            "internal_test": dict(sp_map["internal_test"]),
            "val_pos_share": round(val_pos_share, 4),
        }
        if tot_pos > 0:
            if tot_neg == 0:
                raise ValueError(
                    f"Sanity gate v2.5 failed: source '{src}' is positive-only TB ({tot_pos} pos, 0 neg), "
                    f"which creates a fatal P(TB=1|domain)=1.0 scanner shortcut!"
                )
            if require_split_check:
                if tr_pos == 0 or va_pos == 0 or tr_neg == 0 or va_neg == 0:
                    raise ValueError(
                        f"Sanity gate v2.5 failed: source '{src}' missing TB pos/neg coverage across train & val "
                        f"(train={tr_pos}+/{tr_neg}-, val={va_pos}+/{va_neg}-)."
                    )
                if val_pos_share < float(min_val_tb_pos_frac_per_hospital):
                    raise ValueError(
                        f"Sanity gate v2.5 failed: source '{src}' val TB+ share {val_pos_share:.3f} "
                        f"< {min_val_tb_pos_frac_per_hospital:.2f}."
                    )
            supervised_tb_hospitals.append(src)

    if len(supervised_tb_hospitals) < int(min_tb_hospitals):
        raise ValueError(
            f"Sanity gate v2.5 failed: only {len(supervised_tb_hospitals)} TB-supervised hospital source(s) "
            f"{supervised_tb_hospitals} < required {min_tb_hospitals}."
        )
    missing_req_hospitals = [h for h in required_tb_hospitals if h not in supervised_tb_hospitals]
    if missing_req_hospitals:
        raise ValueError(
            f"Sanity gate v2.5 failed: required multi-hospital TB sources missing TB+ & TB- supervision: "
            f"{missing_req_hospitals} (found={supervised_tb_hospitals})."
        )

    if require_split_check:
        failing_classes: List[str] = []
        for cls_name in required_active_classes:
            tr_n = int(train_pos.get(cls_name, 0))
            va_n = int(val_pos.get(cls_name, 0))
            if tr_n < int(min_train_pos_per_active_class) or va_n < int(min_val_pos_per_active_class):
                failing_classes.append(
                    f"{cls_name}(train={tr_n}<{min_train_pos_per_active_class} or val={va_n}<{min_val_pos_per_active_class})"
                )
        if failing_classes:
            raise ValueError(
                "Sanity gate v2.5 failed: insufficient positives in active pathology classes -> "
                + ", ".join(failing_classes)
            )

    return {
        "version": "v2.5",
        "supervised_tb_hospitals": supervised_tb_hospitals,
        "source_tb_summary": source_tb_summary,
        "tbx_sick_non_tb": tbx_sick_non_tb,
        "tbx_hs_positive_violations": tbx_hs_violations,
        "strict_non_tb_source_infiltrate_violations": len(strict_non_tb_violations),
        "rahman_tb_count": rahman_count,
        "active_class_train_positives": {c: int(train_pos.get(c, 0)) for c in required_active_classes},
        "active_class_val_positives": {c: int(val_pos.get(c, 0)) for c in required_active_classes},
        "leaked_into_manifest": int(dedup_report.get("leaked_into_manifest", 0)) if dedup_report is not None else 0,
        "passed": True,
    }


def build_dataset_v2_2(
    raw_records: Sequence[Dict[str, Any]],
    output_dir: Path,
    vault: Tier1AndHoldoutExclusionVault,
    seed: int = 42,
    target_min_train_pos: int = V22_CLASS_MIN_TRAIN_POSITIVES,
    materialise_512_pngs: bool = False,
    sanity_mode: str = "v2_3",
) -> Dict[str, Any]:
    """Run full dedup + sanity gate + patient-level 70/15/15 split + manifest CSV/JSONL + double-read package export."""
    if sanity_mode not in ("v2_3", "v2_4", "v2_5"):
        raise ValueError(f"Unsupported sanity_mode: {sanity_mode}")
    output_dir.mkdir(parents=True, exist_ok=True)
    clean_records, dedup_report = filter_and_deduplicate_records(raw_records, vault=vault)
    if not dedup_report["passed"]:
        raise RuntimeError(f"Tier-1 / Holdout leakage detected! {dedup_report}")

    sanity_v24: Optional[Dict[str, Any]] = None
    sanity_v25: Optional[Dict[str, Any]] = None
    if sanity_mode == "v2_3":
        sanity_report = validate_manifest_sanity_v2_3(clean_records)
        dedup_report["manifest_sanity_v2_3"] = sanity_report
        split_records = split_patients_70_15_15(clean_records, seed=seed)
    elif sanity_mode == "v2_4":
        split_records = split_patients_70_15_15(clean_records, seed=seed)
        sanity_v24 = validate_manifest_sanity_v2_4(split_records, dedup_report=dedup_report)
        sanity_report = sanity_v24
        dedup_report["version"] = "v2.4"
        dedup_report["manifest_sanity_v2_4"] = sanity_v24
    else:
        split_records = split_patients_70_15_15(clean_records, seed=seed)
        sanity_v25 = validate_manifest_sanity_v2_5(split_records, dedup_report=dedup_report)
        sanity_report = sanity_v25
        dedup_report["version"] = "v2.5"
        dedup_report["manifest_sanity_v2_5"] = sanity_v25

    train_only = [r for r in split_records if r["split"] == "train"]
    train_oversampled, oversample_summary = compute_train_oversampling_factors(
        train_only, target_min_train_pos=target_min_train_pos
    )
    train_rep_map = {r["image_id"]: r["train_repeat_factor"] for r in train_oversampled}

    csv_path = output_dir / "dataset_manifest_v2.2.csv"
    jsonl_path = output_dir / "dataset_manifest_v2.2.jsonl"
    dedup_path = output_dir / "dedup_verification_report_v2.2.json"
    double_read_csv = output_dir / "double_read_review_package_v2.2.csv"
    double_read_json = output_dir / "double_read_summary_v2.2.json"

    img_out_dir = output_dir / "images_512"
    csv_cols = ["image_id", "patient_id", "source", "labels", "label_source", "split", "sha256", "phash"]
    double_read_rows: List[Dict[str, Any]] = []

    with open(csv_path, "w", newline="", encoding="utf-8") as cf, open(
        jsonl_path, "w", encoding="utf-8"
    ) as jf:
        writer = csv.DictWriter(cf, fieldnames=csv_cols)
        writer.writeheader()

        for rec in split_records:
            src_img = Path(rec["raw_path"])
            final_img_path = src_img
            if materialise_512_pngs:
                gray = cv2.imread(str(src_img), cv2.IMREAD_GRAYSCALE)
                if gray is not None:
                    lb = letterbox_1to1(gray, target_size=512, pad_value=0)
                    out_png = img_out_dir / f"{rec['image_id']}.png"
                    out_png.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(out_png), lb)
                    final_img_path = out_png

            labels_str = _format_active_labels(rec.get("targets") or {})
            label_source = "single"  # Enforced: remains 'single' until human reviewers mark 'double-read'
            writer.writerow(
                {
                    "image_id": rec["image_id"],
                    "patient_id": rec["patient_id"],
                    "source": rec["source"],
                    "labels": labels_str,
                    "label_source": label_source,
                    "split": rec["split"],
                    "sha256": rec["sha256"],
                    "phash": rec["phash"],
                }
            )

            jsonl_rec = {
                "image_id": rec["image_id"],
                "patient_id": rec["patient_id"],
                "patient_key": rec["patient_key"],
                "source": rec["source"],
                "image_path": str(final_img_path),
                "raw_path": str(src_img),
                "split": rec["split"],
                "label_source": label_source,
                "labels": labels_str,
                "sha256": rec["sha256"],
                "phash": rec["phash"],
                "dhash256": rec["dhash256"],
                "targets": rec["targets"],
                "anatomy_targets": rec["anatomy_targets"],
                "is_ptb_hard_negative": bool(rec.get("is_ptb_hard_negative", False)),
                "has_chest_tube": bool(rec.get("has_chest_tube", False)),
                "chexpert_uncertainty_policy": rec.get("chexpert_uncertainty_policy", "n/a"),
                "tb_consensus_provenance": rec.get("tb_consensus_provenance", "source_native"),
                "view_position": rec.get("view_position", "PA"),
                "train_repeat_factor": int(train_rep_map.get(rec["image_id"], 1)),
            }
            jf.write(json.dumps(jsonl_rec) + "\n")

            if rec["split"] in ("val", "internal_test"):
                double_read_rows.append(
                    {
                        "image_id": rec["image_id"],
                        "patient_id": rec["patient_id"],
                        "source": rec["source"],
                        "split": rec["split"],
                        "proposed_labels_single": labels_str,
                        "current_label_source": "single",
                        "reviewer_1_status": "PENDING",
                        "reviewer_1_labels": "",
                        "reviewer_2_status": "PENDING",
                        "reviewer_2_labels": "",
                        "adjudicated_consensus_labels": "",
                        "label_source_after_review": "single",
                    }
                )

    dr_cols = [
        "image_id",
        "patient_id",
        "source",
        "split",
        "proposed_labels_single",
        "current_label_source",
        "reviewer_1_status",
        "reviewer_1_labels",
        "reviewer_2_status",
        "reviewer_2_labels",
        "adjudicated_consensus_labels",
        "label_source_after_review",
    ]
    with open(double_read_csv, "w", newline="", encoding="utf-8") as df_out:
        dr_writer = csv.DictWriter(df_out, fieldnames=dr_cols)
        dr_writer.writeheader()
        dr_writer.writerows(double_read_rows)

    split_counts = Counter(r["split"] for r in split_records)
    version_str = "v2.5" if sanity_mode == "v2_5" else ("v2.4" if sanity_mode == "v2_4" else "v2.3")
    dr_summary = {
        "version": version_str,
        "total_clean_images": len(split_records),
        "split_counts": dict(split_counts),
        "double_read_queue_count": len(double_read_rows),
        "label_source_status": "ALL_SINGLE_PENDING_HUMAN_DOUBLE_READ",
        "oversampling_summary": oversample_summary,
        "chexpert_uncertainty_policy_doc": CHEXPERT_UNCERTAINTY_POLICIES["multi_domain"],
    }
    if sanity_v25 is not None:
        dr_summary["manifest_sanity_v2_5"] = sanity_v25
    elif sanity_v24 is not None:
        dr_summary["manifest_sanity_v2_4"] = sanity_v24
    else:
        dr_summary["manifest_sanity_v2_3"] = sanity_report
    double_read_json.write_text(json.dumps(dr_summary, indent=2), encoding="utf-8")
    dedup_path.write_text(json.dumps(dedup_report, indent=2), encoding="utf-8")
    if sanity_mode == "v2_5":
        import shutil
        shutil.copy2(csv_path, output_dir / "dataset_manifest_v2.5.csv")
        shutil.copy2(dedup_path, output_dir / "dedup_verification_report_v2.5.json")

    return {
        "manifest_csv": str(csv_path),
        "manifest_jsonl": str(jsonl_path),
        "dedup_report_json": str(dedup_path),
        "double_read_csv": str(double_read_csv),
        "double_read_json": str(double_read_json),
        "dedup_report": dedup_report,
        "manifest_sanity_v2_3": None if (sanity_v24 is not None or sanity_v25 is not None) else sanity_report,
        "manifest_sanity_v2_4": sanity_v24,
        "manifest_sanity_v2_5": sanity_v25,
        "summary": dr_summary,
    }


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free SPECTRA-LHI v2.4 / v2.5 manifest & dedup report")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--shenzhen-dir", type=Path, default=None)
    parser.add_argument("--montgomery-dir", type=Path, default=None)
    parser.add_argument("--radiopaedia-dir", type=Path, default=None)
    parser.add_argument("--rm-audit-dir", type=Path, default=None)
    parser.add_argument("--tbx11k-dir", type=Path, default=None)
    parser.add_argument("--tbx11k-csv", type=Path, default=None)
    parser.add_argument("--rahman-tb-dir", type=Path, default=None)
    parser.add_argument("--siim-dir", type=Path, default=None)
    parser.add_argument("--siim-csv", type=Path, nargs="+", default=None)
    parser.add_argument("--vindr-csv", type=Path, default=None)
    parser.add_argument("--vindr-dir", type=Path, default=None)
    parser.add_argument("--vindr-global-csv", type=Path, default=None)
    parser.add_argument("--vindr-test-csv", type=Path, default=None)
    parser.add_argument("--vindr-test-dir", type=Path, default=None)
    parser.add_argument("--vindr-test-global-csv", type=Path, default=None)
    parser.add_argument("--india-dadb-dir", type=Path, default=None)
    parser.add_argument("--node21-csv", type=Path, default=None)
    parser.add_argument("--node21-dir", type=Path, default=None)
    parser.add_argument("--nih-meta", type=Path, default=None)
    parser.add_argument("--chexpert-csv", type=Path, default=None)
    parser.add_argument("--chexpert-root", type=Path, default=None)
    parser.add_argument("--padchest-csv", type=Path, default=None)
    parser.add_argument("--padchest-dir", type=Path, default=None)
    parser.add_argument("--chexpert-policy", type=str, default="multi_domain")
    parser.add_argument("--allow-nih-pneumothorax", action="store_true")
    parser.add_argument("--materialise-512", action="store_true")
    parser.add_argument("--sanity-mode", type=str, default="v2_4", choices=["v2_3", "v2_4", "v2_5"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    vault = (
        Tier1AndHoldoutExclusionVault.for_v2_5()
        if args.sanity_mode == "v2_5"
        else Tier1AndHoldoutExclusionVault()
    )
    if args.shenzhen_dir:
        vault.add_directory(args.shenzhen_dir, tier="tier1_shenzhen_montgomery")
    if args.montgomery_dir:
        vault.add_directory(args.montgomery_dir, tier="tier1_shenzhen_montgomery")
    if args.radiopaedia_dir:
        vault.add_directory(args.radiopaedia_dir, tier="external_holdout")
    if args.rm_audit_dir:
        vault.add_directory(args.rm_audit_dir, tier="external_holdout")

    raw: List[Dict[str, Any]] = []
    source_counts: Dict[str, int] = {}
    if args.tbx11k_dir:
        recs = collect_tbx11k_records_v2_2(args.tbx11k_dir, args.tbx11k_csv)
        source_counts["TBX11K"] = len(recs)
        raw.extend(recs)
    if args.rahman_tb_dir:
        recs = collect_rahman_tb_records_v2_3(args.rahman_tb_dir)
        source_counts["Rahman_TB"] = len(recs)
        raw.extend(recs)
    if args.siim_dir:
        recs = collect_siim_acr_pneumothorax_v2_2(args.siim_dir, args.siim_csv)
        source_counts["SIIM_ACR_Pneumothorax"] = len(recs)
        raw.extend(recs)
    if args.vindr_dir and (args.vindr_csv or args.vindr_global_csv):
        recs = collect_vindr_cxr_records_v2_2(
            args.vindr_csv,
            args.vindr_dir,
            global_labels_csv=args.vindr_global_csv,
        )
        source_counts["VinDr_CXR_train"] = len(recs)
        raw.extend(recs)
    if args.vindr_test_dir and (args.vindr_test_csv or args.vindr_test_global_csv):
        recs = collect_vindr_cxr_records_v2_2(
            args.vindr_test_csv,
            args.vindr_test_dir,
            global_labels_csv=args.vindr_test_global_csv,
            allow_preaggregated_global_tb=True,
        )
        source_counts["VinDr_CXR_test"] = len(recs)
        raw.extend(recs)
    if args.india_dadb_dir:
        recs = collect_india_dadb_records_v2_5(args.india_dadb_dir)
        source_counts["India_NITRD_DADB"] = len(recs)
        raw.extend(recs)
    if args.node21_csv and args.node21_dir:
        recs = collect_node21_records_v2_2(args.node21_csv, args.node21_dir)
        source_counts["NODE21"] = len(recs)
        raw.extend(recs)
    if args.nih_meta:
        recs = collect_nih14_relabeled_v2_2(args.nih_meta, allow_nih_pneumothorax=args.allow_nih_pneumothorax)
        source_counts["NIH_ChestXray14_Relabeled"] = len(recs)
        raw.extend(recs)
    if args.chexpert_csv and args.chexpert_root:
        recs = collect_chexpert_records_v2_2(args.chexpert_csv, args.chexpert_root, args.chexpert_policy)
        source_counts["CheXpert"] = len(recs)
        raw.extend(recs)
    if args.padchest_csv and args.padchest_dir:
        recs = collect_padchest_records_v2_2(args.padchest_csv, args.padchest_dir)
        source_counts["PadChest"] = len(recs)
        raw.extend(recs)

    print("[COLLECTED_RAW_COUNTS]", json.dumps(source_counts), flush=True)
    res = build_dataset_v2_2(
        raw_records=raw,
        output_dir=args.output_dir,
        vault=vault,
        seed=args.seed,
        materialise_512_pngs=args.materialise_512,
        sanity_mode=args.sanity_mode,
    )
    print(json.dumps({"dedup": res["dedup_report"], "summary": res["summary"]}, indent=2))


if __name__ == "__main__":
    _cli()
