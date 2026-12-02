"""SPECTRA-LHI v2.1 Multi-Source Clinical Dataset Curation, Expert BBox Loaders & Zero-Leakage Exclusion."""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

_V2_1_DIR = Path(__file__).resolve().parent
_V2_ROOT = _V2_1_DIR.parent
REPO_ROOT = _V2_1_DIR.parents[2]

if __package__ in (None, ""):
    import importlib.util

    _spec = importlib.util.spec_from_file_location(
        "spectra_lhi_v2",
        str(_V2_ROOT / "__init__.py"),
        submodule_search_locations=[str(_V2_ROOT)],
    )
    if _spec and _spec.loader and "spectra_lhi_v2" not in sys.modules:
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules["spectra_lhi_v2"] = _mod
        _spec.loader.exec_module(_mod)
    _spec2 = importlib.util.spec_from_file_location(
        "spectra_lhi_v2.v2_1",
        str(_V2_1_DIR / "__init__.py"),
        submodule_search_locations=[str(_V2_1_DIR)],
    )
    if _spec2 and _spec2.loader and "spectra_lhi_v2.v2_1" not in sys.modules:
        _mod2 = importlib.util.module_from_spec(_spec2)
        sys.modules["spectra_lhi_v2.v2_1"] = _mod2
        _spec2.loader.exec_module(_mod2)
    __package__ = "spectra_lhi_v2.v2_1"

from spectra_lhi_v2.dataset_curate import (
    SUPPORTED_IMAGE_EXTS,
    _load_gray_for_hash,
    compute_dhash256,
    compute_md5,
    patient_grouped_stratified_kfold,
)
from spectra_lhi_v2.dicom_windowing_and_cr_restore import letterbox_1to1, load_cxr_array
from spectra_lhi_v2.ontology_v2 import (
    ALL_LABELS,
    LABEL_NEGATIVE,
    LABEL_POSITIVE,
    LABEL_UNANNOTATED,
    LABEL_UNCERTAIN,
    PATHOLOGY_LABELS,
    QA_LABELS,
    SEG_ANATOMICAL_MASKS,
)
from spectra_lhi_v2.prepare_real_dataset import (
    NIH_IDX_TO_NAME,
    NIH_LABEL_MAP,
    _bbox_to_letterbox_mask,
    _build_montgomery_6mask_npz,
    _collect_ieee8023_records,
    _decode_chexmask_rle_bin,
    fetch_chexmask_nih_index,
    fetch_ieee8023_direct,
    fetch_montgomery_and_heart,
    fetch_nih14_hf_streaming,
    fetch_nih14_stratified_subset,
    fetch_pediatric_pneumonia_subset,
    supplement_nih_chexmask_studies,
)

RAW_ROOT_V2 = _V2_ROOT / "raw_datasets"
CURATED_ROOT_V2_1 = _V2_1_DIR / "data_curated_v2_1"


def _empty_targets(default_val: int = LABEL_UNANNOTATED) -> Dict[str, int]:
    return {lbl: default_val for lbl in ALL_LABELS}


def _read_gray_u8(path: Path) -> Optional[np.ndarray]:
    """Load PNG/JPG/DICOM into uint8 grayscale for curation & hashing."""
    try:
        arr = load_cxr_array(path)
    except Exception:
        return None
    if arr is None or arr.size == 0:
        return None
    if arr.dtype != np.uint8:
        lo, hi = np.percentile(arr, [0.2, 99.8])
        denom = max(float(hi - lo), 1e-6)
        arr_u8 = np.clip((arr - float(lo)) / denom * 255.0, 0.0, 255.0).astype(np.uint8)
        return arr_u8
    return arr


def _save_letterboxed_png(gray_u8: np.ndarray, out_path: Path, size: int = 512) -> Tuple[int, int]:
    orig_h, orig_w = gray_u8.shape[:2]
    lb = letterbox_1to1(gray_u8, target_size=size, pad_value=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), lb)
    return orig_h, orig_w


# ---------------------------------------------------------------------------
# Strict -9 Local, Pediatric, NIH14 & Montgomery Collectors
# ---------------------------------------------------------------------------


def collect_local_tb_cohort_v2_1(max_train_per_class: int = 2500, seed: int = 42) -> List[Dict[str, Any]]:
    """Strict -9 policy: Local_TB_Cohort normal only certifies TB/Acute negative, NOT Fibrosis/Mass/Hyperinflation."""
    ds_root = REPO_ROOT / "dataset"
    rng = np.random.default_rng(seed)
    records: List[Dict[str, Any]] = []

    for split_name in ("train", "val", "test"):
        for cls_name in ("normal", "tb"):
            folder = ds_root / split_name / cls_name
            if not folder.exists():
                continue
            files = sorted(folder.glob("*.png"))
            if split_name in ("train", "val"):
                cap = max_train_per_class if split_name == "train" else int(max_train_per_class * 0.25)
                if len(files) > cap:
                    idxs = rng.choice(len(files), size=cap, replace=False)
                    files = [files[i] for i in sorted(idxs)]

            for p in files:
                targets = _empty_targets(LABEL_UNANNOTATED)
                if cls_name == "normal":
                    for k in (
                        "TB_ACT_INFILTRATE",
                        "TB_ACT_CONSOLIDATION",
                        "TB_ACT_MILIARY",
                        "PLEURA_EFFUSION_RIGHT",
                        "PLEURA_EFFUSION_LEFT",
                        "CRIT_PNEUMOTHORAX",
                    ):
                        targets[k] = LABEL_NEGATIVE
                    for q_lbl in QA_LABELS:
                        targets[q_lbl] = LABEL_NEGATIVE
                    eff_any = LABEL_NEGATIVE
                else:
                    targets["TB_ACT_INFILTRATE"] = LABEL_POSITIVE
                    eff_any = LABEL_UNANNOTATED

                records.append(
                    {
                        "raw_path": p,
                        "source": "Local_TB_Cohort",
                        "hospital_site": "Local_Baseline",
                        "preferred_split": "local_test" if split_name == "test" else "id_pool",
                        "patient_id": f"local_{p.stem}",
                        "age_years": None,
                        "sex": None,
                        "view_position": "PA",
                        "targets": targets,
                        "effusion_any": eff_any,
                        "bboxes": [],
                        "seg_info": None,
                    }
                )
    return records


def collect_pediatric_records_v2_1(meta_file: Path) -> List[Dict[str, Any]]:
    """Strict -9 policy on Guangzhou Pediatric: only TB_ACT_INFILTRATE & TB_ACT_CONSOLIDATION annotated."""
    if not meta_file.exists():
        return []
    records: List[Dict[str, Any]] = []
    for line in meta_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        p = Path(r["local_path"])
        if not p.exists():
            continue
        lbl = int(r["label"])
        targets = _empty_targets(LABEL_UNANNOTATED)
        if lbl == 0:
            targets["TB_ACT_INFILTRATE"] = LABEL_NEGATIVE
            targets["TB_ACT_CONSOLIDATION"] = LABEL_NEGATIVE
        else:
            targets["TB_ACT_INFILTRATE"] = LABEL_POSITIVE
            targets["TB_ACT_CONSOLIDATION"] = LABEL_POSITIVE
        records.append(
            {
                "raw_path": p,
                "source": "Guangzhou_Pediatric",
                "hospital_site": "Guangzhou_WCMC",
                "preferred_split": "id_pool",
                "patient_id": f"ped_{r['row_idx']}",
                "age_years": 4,
                "sex": None,
                "view_position": "AP",
                "targets": targets,
                "effusion_any": LABEL_UNANNOTATED,
                "bboxes": [],
                "seg_info": None,
            }
        )
    return records


def collect_nih14_records_v2_1(
    nih_meta: Path,
    chexmask_index: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Map NIH14 onto 4-state ontology while recovering side-agnostic Effusion via effusion_any=1."""
    if not nih_meta.exists():
        return []
    chex_map = chexmask_index or {}
    nih_covered = {
        "TB_ACT_INFILTRATE",
        "TB_ACT_CONSOLIDATION",
        "CA_SPN_NODULE",
        "CA_MASS",
        "CRIT_PNEUMOTHORAX",
        "CARDIO_CARDIOMEGALY",
        "AIR_HYPERINFLATION",
        "TB_INACT_FIBROSIS",
        "PLEURA_EFFUSION_RIGHT",
        "PLEURA_EFFUSION_LEFT",
    }
    records: List[Dict[str, Any]] = []
    for line in nih_meta.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        p = Path(r["local_path"])
        if not p.exists():
            continue
        label_names = set(r.get("label_names") or [])
        bboxes = r.get("bboxes") or []
        targets = _empty_targets(LABEL_UNANNOTATED)
        for lbl in nih_covered:
            targets[lbl] = LABEL_NEGATIVE
        for nih_lbl, v2_lbl in NIH_LABEL_MAP.items():
            if nih_lbl in label_names:
                targets[v2_lbl] = LABEL_POSITIVE
                if v2_lbl == "TB_ACT_CONSOLIDATION":
                    targets["TB_ACT_INFILTRATE"] = LABEL_POSITIVE

        box_frame_w = float(r.get("img_w") or 1024.0)
        mapped_boxes: List[Dict[str, Any]] = []
        effusion_sides: set[str] = set()
        for b in bboxes:
            raw_lbl = b.get("label", "")
            b_lbl = NIH_IDX_TO_NAME[int(raw_lbl)] if isinstance(raw_lbl, int) and 0 <= raw_lbl < len(NIH_IDX_TO_NAME) else str(raw_lbl)
            if "bbox" in b and isinstance(b["bbox"], (list, tuple)) and len(b["bbox"]) == 4:
                bx, by, bw, bh = [float(v) for v in b["bbox"]]
            else:
                bx, by, bw, bh = float(b.get("x", 0.0)), float(b.get("y", 0.0)), float(b.get("w", 0.0)), float(b.get("h", 0.0))
            cx_norm = (bx + bw * 0.5) / max(box_frame_w, 1.0)
            if b_lbl == "Effusion":
                side = "PLEURA_EFFUSION_RIGHT" if cx_norm < 0.5 else "PLEURA_EFFUSION_LEFT"
                effusion_sides.add(side)
                mapped_boxes.append({"label": side, "xywh": [bx, by, bw, bh]})
            elif b_lbl in NIH_LABEL_MAP:
                mapped_boxes.append({"label": NIH_LABEL_MAP[b_lbl], "xywh": [bx, by, bw, bh]})

        eff_any = LABEL_POSITIVE if "Effusion" in label_names else LABEL_NEGATIVE
        if "Effusion" in label_names:
            if effusion_sides:
                for side in effusion_sides:
                    targets[side] = LABEL_POSITIVE
            else:
                targets["PLEURA_EFFUSION_RIGHT"] = LABEL_UNCERTAIN
                targets["PLEURA_EFFUSION_LEFT"] = LABEL_UNCERTAIN

        view = str(r.get("view_position") or "PA").upper()
        targets["QA_PORTABLE_AP_LOW_INSP"] = LABEL_POSITIVE if view == "AP" else LABEL_NEGATIVE
        img_id = Path(str(r.get("image_id") or p.stem)).stem
        chex_rec = chex_map.get(img_id)

        records.append(
            {
                "raw_path": p,
                "source": "NIH_ChestXray14",
                "hospital_site": "NIH_ClinicalCenter",
                "preferred_split": "id_pool",
                "patient_id": f"nih_p_{r.get('patient_id')}",
                "age_years": r.get("patient_age"),
                "sex": r.get("patient_sex"),
                "view_position": view,
                "targets": targets,
                "effusion_any": eff_any,
                "bboxes": mapped_boxes,
                "seg_info": {"chexmask": chex_rec} if chex_rec is not None else None,
            }
        )
    return records


_NEGATION_CLAUSE_RE = re.compile(
    r"\b(?:no|without|free of|absent|negative for|ruled out|no evidence of|tiada)\b[^.;,\n]*"
)


def _strip_negated_clauses(txt_lower: str) -> str:
    """Remove negated phrases (e.g. 'no cavitation', 'without pleural effusion') before keyword matching."""
    if not txt_lower:
        return ""
    cleaned_clauses: List[str] = []
    for part in re.split(r"[.;,\n]+", str(txt_lower).lower()):
        part_s = part.strip()
        if not part_s:
            continue
        stripped = _NEGATION_CLAUSE_RE.sub("", part_s).strip()
        if stripped:
            cleaned_clauses.append(stripped)
    return " ; ".join(cleaned_clauses)


def _parse_radiology_text_labels(txt_lower: str, targets: Dict[str, int]) -> int:
    """Parse radiology report phrases into 4-state ontology labels safely ignoring negations."""
    eff_any = LABEL_NEGATIVE
    aff_txt = _strip_negated_clauses(txt_lower)
    if any(k in aff_txt for k in ("cavit", "rongga", "kavitas")):
        targets["TB_ACT_CAVITATION"] = LABEL_POSITIVE
        targets["TB_ACT_INFILTRATE"] = LABEL_POSITIVE
    if "miliar" in aff_txt:
        targets["TB_ACT_MILIARY"] = LABEL_POSITIVE
        targets["TB_ACT_INFILTRATE"] = LABEL_POSITIVE
    if any(k in aff_txt for k in ("hilar adenopathy", "lymphadenopathy", "adenopathy", "hilar lymph")) or (
        "hilar enlargement" in aff_txt and "vascular hilar" not in aff_txt
    ):
        targets["TB_ACT_HILAR_ADENOPATHY"] = LABEL_POSITIVE
    if any(k in aff_txt for k in ("infiltrat", "opacit", "active", "tubercul", "tb")):
        targets["TB_ACT_INFILTRATE"] = LABEL_POSITIVE
    if "consolidat" in aff_txt or "pneumonia" in aff_txt:
        targets["TB_ACT_CONSOLIDATION"] = LABEL_POSITIVE
        targets["TB_ACT_INFILTRATE"] = LABEL_POSITIVE
    if "effusion" in aff_txt or "blunting" in aff_txt:
        eff_any = LABEL_POSITIVE
        has_r = "right" in aff_txt or "bilateral" in aff_txt
        has_l = "left" in aff_txt or "bilateral" in aff_txt
        if has_r:
            targets["PLEURA_EFFUSION_RIGHT"] = LABEL_POSITIVE
        if has_l:
            targets["PLEURA_EFFUSION_LEFT"] = LABEL_POSITIVE
        if not has_r and not has_l:
            targets["PLEURA_EFFUSION_RIGHT"] = LABEL_UNCERTAIN
            targets["PLEURA_EFFUSION_LEFT"] = LABEL_UNCERTAIN
    if any(k in aff_txt for k in ("fibro", "scar", "atelect")):
        targets["TB_INACT_FIBROSIS"] = LABEL_POSITIVE
    if "nodul" in aff_txt:
        targets["CA_SPN_NODULE"] = LABEL_POSITIVE
    if "mass" in aff_txt:
        targets["CA_MASS"] = LABEL_POSITIVE
    if "calcif" in aff_txt:
        targets["TB_INACT_CALCIFICATION"] = LABEL_POSITIVE
    if "pneumothorax" in aff_txt:
        targets["CRIT_PNEUMOTHORAX"] = LABEL_POSITIVE
    if any(k in aff_txt for k in ("hyperinflat", "emphysema", "copd")):
        targets["AIR_HYPERINFLATION"] = LABEL_POSITIVE
    if "cardiomegal" in aff_txt:
        targets["CARDIO_CARDIOMEGALY"] = LABEL_POSITIVE
    if "bronchiect" in aff_txt:
        targets["AIR_BRONCHIECTASIS"] = LABEL_POSITIVE
    return eff_any


def _parse_age_value(raw_age: Any) -> Optional[int]:
    if raw_age is None:
        return None
    s = str(raw_age).strip()
    if not s:
        return None
    m = re.search(r"(\d+)", s)
    return int(m.group(1)) if m else None


def _build_v2_1_seg_npz(seg_info: Mapping[str, Any], out_npz: Path, mask_size: int = 128) -> bool:
    """Build `(6, mask_size, mask_size)` float32 segmentation masks handling NIH/VinDr/Montgomery/combined masks."""
    n_seg = len(SEG_ANATOMICAL_MASKS)
    masks = np.zeros((n_seg, mask_size, mask_size), dtype=np.float32)
    ch_valid = np.zeros(n_seg, dtype=np.bool_)

    if "chexmask_preprocessed" in seg_info and isinstance(seg_info["chexmask_preprocessed"], Mapping):
        cm = seg_info["chexmask_preprocessed"]
        oh_src = int(cm.get("h") or 1024)
        ow_src = int(cm.get("w") or 1024)
        orig_h = float(seg_info.get("orig_h") or oh_src)
        orig_w = float(seg_info.get("orig_w") or ow_src)
        stretched_square = bool(seg_info.get("stretched_square", False))

        scale = float(oh_src) / max(orig_h, orig_w, 1.0)
        new_h = max(1, min(oh_src, int(round(orig_h * scale))))
        new_w = max(1, min(ow_src, int(round(orig_w * scale))))
        pad_y = max(0, (oh_src - new_h) // 2)
        pad_x = max(0, (ow_src - new_w) // 2)

        def _decode_preproc(rle_str: str) -> Optional[np.ndarray]:
            if not rle_str:
                return None
            parts = [int(x) for x in rle_str.split()]
            if len(parts) < 2:
                return None
            flat = np.zeros(oh_src * ow_src, dtype=np.uint8)
            for st, ln in zip(parts[0::2], parts[1::2]):
                lo = max(0, st - 1)
                hi = min(flat.size, lo + ln)
                flat[lo:hi] = 255
            arr_2d = flat.reshape((oh_src, ow_src), order="C")
            unpadded = arr_2d[pad_y : pad_y + new_h, pad_x : pad_x + new_w]
            if unpadded.size == 0:
                return None
            if stretched_square:
                resized = cv2.resize(unpadded, (mask_size, mask_size), interpolation=cv2.INTER_NEAREST)
                return (resized > 127).astype(np.float32)
            lb = letterbox_1to1(unpadded, target_size=mask_size, pad_value=0)
            return (lb > 127).astype(np.float32)

        for idx_c, key_c in enumerate(("rl", "ll", "heart")):
            dec = _decode_preproc(str(cm.get(key_c) or ""))
            if dec is not None and np.any(dec > 0.5):
                masks[idx_c] = dec
                ch_valid[idx_c] = True

        if not np.any(ch_valid):
            return False
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_npz, masks=masks, channel_valid=ch_valid)
        return True

    if "combined_lung" in seg_info and seg_info.get("combined_lung"):
        comb_raw = cv2.imread(str(seg_info["combined_lung"]), cv2.IMREAD_GRAYSCALE)
        if comb_raw is not None:
            bw = (comb_raw > 127).astype(np.uint8)
            ch_px, cw_px = bw.shape[:2]
            num_l, labels, _, centroids = cv2.connectedComponentsWithStats(bw)
            r_bin = np.zeros_like(bw)
            l_bin = np.zeros_like(bw)
            for comp_id in range(1, num_l):
                if float(centroids[comp_id][0]) < (float(cw_px) * 0.5):
                    r_bin[labels == comp_id] = 255
                else:
                    l_bin[labels == comp_id] = 255
            if np.any(r_bin):
                masks[0] = (letterbox_1to1(r_bin, target_size=mask_size, pad_value=0) > 127).astype(np.float32)
                ch_valid[0] = True
            if np.any(l_bin):
                masks[1] = (letterbox_1to1(l_bin, target_size=mask_size, pad_value=0) > 127).astype(np.float32)
                ch_valid[1] = True

        heart_p = seg_info.get("heart")
        if heart_p:
            hm = cv2.imread(str(heart_p), cv2.IMREAD_GRAYSCALE)
            if hm is not None and np.any(hm > 127):
                masks[2] = (letterbox_1to1((hm > 127).astype(np.uint8) * 255, target_size=mask_size, pad_value=0) > 127).astype(np.float32)
                ch_valid[2] = True

        if not np.any(ch_valid):
            return False
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_npz, masks=masks, channel_valid=ch_valid)
        return True

    _build_montgomery_6mask_npz(seg_info, out_npz, mask_size=mask_size)
    if out_npz.exists():
        with np.load(out_npz) as z:
            return bool(np.any(z["channel_valid"]))
    return False


def collect_montgomery_records_v2_1(montgomery_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Collect Montgomery PA CXRs + Manual Left/Right (or Combined) Lung Masks + Zenodo Heart Masks."""
    from spectra_lhi_v2.prepare_real_dataset import _collect_montgomery_records

    recs = _collect_montgomery_records()
    if recs:
        for r in recs:
            eff_r = r["targets"].get("PLEURA_EFFUSION_RIGHT", LABEL_UNANNOTATED)
            eff_l = r["targets"].get("PLEURA_EFFUSION_LEFT", LABEL_UNANNOTATED)
            r["effusion_any"] = (
                LABEL_POSITIVE
                if (eff_r in (LABEL_POSITIVE, LABEL_UNCERTAIN) or eff_l in (LABEL_POSITIVE, LABEL_UNCERTAIN))
                else (LABEL_NEGATIVE if eff_r == LABEL_NEGATIVE and eff_l == LABEL_NEGATIVE else LABEL_UNANNOTATED)
            )
            if r["targets"].get("TB_ACT_INFILTRATE") == LABEL_POSITIVE and r["targets"].get("TB_ACT_CAVITATION") == LABEL_UNANNOTATED:
                r["targets"]["TB_ACT_CAVITATION"] = LABEL_NEGATIVE
        return recs

    cand_dirs = [d for d in (montgomery_dir, RAW_ROOT_V2 / "montgomery_kaggle", RAW_ROOT_V2 / "montgomery_nlm") if d is not None and d.exists()]
    if not cand_dirs:
        return []

    root = cand_dirs[0]
    cxr_files: List[Path] = []
    for p in sorted(root.rglob("*.png")):
        pl = p.as_posix().lower()
        if any(tok in pl for tok in ("mask", "leftmask", "rightmask", "_mask")):
            continue
        if "mcucxr" in p.stem.lower() or "/cxr" in pl:
            cxr_files.append(p)
    if not cxr_files:
        return []

    heart_dir = RAW_ROOT_V2 / "montgomery_heart_masks"
    heart_lookup = {p.stem: p for p in heart_dir.rglob("*.png")} if heart_dir.exists() else {}

    left_masks: Dict[str, Path] = {}
    right_masks: Dict[str, Path] = {}
    combined_masks: Dict[str, Path] = {}
    for mp in sorted(root.rglob("*.png")):
        mpl = mp.as_posix().lower()
        stem_clean = re.sub(r"_mask$", "", mp.stem)
        if "leftmask" in mpl or "/left/" in mpl:
            left_masks[stem_clean] = mp
        elif "rightmask" in mpl or "/right/" in mpl:
            right_masks[stem_clean] = mp
        elif "mask" in mpl:
            combined_masks[stem_clean] = mp

    txt_lookup = {p.stem: p for p in root.rglob("*.txt")}
    csv_meta: Dict[str, Dict[str, Any]] = {}
    for cf in sorted(root.rglob("*.csv")):
        try:
            df = pd.read_csv(cf)
        except Exception:
            continue
        id_col = next((c for c in ("study_id", "filename", "image_id", "id") if c in df.columns), None)
        find_col = next((c for c in ("findings", "finding", "reading", "label") if c in df.columns), None)
        if id_col and find_col:
            for _, row in df.iterrows():
                sid = Path(str(row[id_col]).strip()).stem
                csv_meta[sid] = {
                    "findings": str(row.get(find_col) or ""),
                    "age": _parse_age_value(row.get("age")),
                    "sex": str(row.get("sex") or "").strip().upper()[:1] or None,
                }

    out_recs: List[Dict[str, Any]] = []
    for cxr_p in cxr_files:
        stem = cxr_p.stem
        cmeta = csv_meta.get(stem, {})
        txt_lower = ""
        sex = cmeta.get("sex")
        age = cmeta.get("age")
        if stem in txt_lookup:
            raw_txt = txt_lookup[stem].read_text(encoding="utf-8", errors="ignore")
            txt_lower = raw_txt.lower()
            m_sex = re.search(r"patient's sex:\s*([MF])", raw_txt, re.IGNORECASE)
            m_age = re.search(r"patient's age:\s*(\d+)", raw_txt, re.IGNORECASE)
            if m_sex:
                sex = m_sex.group(1).upper()
            if m_age:
                age = int(m_age.group(1))
        elif cmeta.get("findings"):
            txt_lower = str(cmeta["findings"]).lower()

        is_normal = stem.endswith("_0") or (txt_lower.strip() in {"normal", "healthy", "no finding", "normal chest x-ray"})
        targets = _empty_targets(LABEL_UNANNOTATED)
        if is_normal:
            for lbl in PATHOLOGY_LABELS:
                targets[lbl] = LABEL_NEGATIVE
            eff_any = LABEL_NEGATIVE
        else:
            targets["TB_ACT_INFILTRATE"] = LABEL_POSITIVE
            eff_any = _parse_radiology_text_labels(txt_lower, targets) if txt_lower else LABEL_UNANNOTATED
            if txt_lower and targets["TB_ACT_CAVITATION"] == LABEL_UNANNOTATED:
                targets["TB_ACT_CAVITATION"] = LABEL_NEGATIVE
        targets["QA_PORTABLE_AP_LOW_INSP"] = LABEL_NEGATIVE

        h_mask = heart_lookup.get(stem)
        r_mask = right_masks.get(stem)
        l_mask = left_masks.get(stem)
        c_mask = combined_masks.get(stem)

        seg_info: Optional[Dict[str, Any]] = None
        if r_mask is not None and l_mask is not None:
            seg_info = {
                "right_lung": str(r_mask),
                "left_lung": str(l_mask),
                "heart": str(h_mask) if h_mask is not None else None,
            }
        elif c_mask is not None:
            seg_info = {
                "combined_lung": str(c_mask),
                "heart": str(h_mask) if h_mask is not None else None,
            }

        out_recs.append(
            {
                "raw_path": cxr_p,
                "source": "Montgomery_NLM",
                "hospital_site": "Montgomery_USA",
                "preferred_split": "id_pool",
                "patient_id": f"mcu_{stem}",
                "age_years": age,
                "sex": sex if sex in {"M", "F"} else None,
                "view_position": "PA",
                "targets": targets,
                "effusion_any": eff_any,
                "bboxes": [],
                "seg_info": seg_info,
            }
        )
    return out_recs


# ---------------------------------------------------------------------------
# Expert Multi-Center Datasets: VinDr-CXR, TBX11K, Shenzhen, Belarus, PadChest
# ---------------------------------------------------------------------------


def _index_image_files(root: Path, exts: Sequence[str] = (".png", ".jpg", ".jpeg", ".dcm", ".dicom")) -> Dict[str, Path]:
    if not root.exists():
        return {}
    allowed = {e.lower() for e in exts}
    lookup: Dict[str, Path] = {}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in allowed:
            # Prefer raster .png/.jpg over .dcm if both exist for speed
            prev = lookup.get(p.stem)
            if prev is None or (prev.suffix.lower() in {".dcm", ".dicom"} and p.suffix.lower() in {".png", ".jpg", ".jpeg"}):
                lookup[p.stem] = p
    return lookup


def resolve_kaggle_auth_env(
    extra_search_dirs: Sequence[Path] = (),
    kaggle_home: Optional[Path] = None,
) -> Tuple[Dict[str, str], Optional[str]]:
    """Resolve dual Kaggle authentication: modern KAGGLE_API_TOKEN / access_token OR legacy kaggle.json.

    Never prints or logs token secret values. Ensures 0o600 permissions on POSIX credential files.
    """
    env = dict(os.environ)
    k_home = (kaggle_home or (Path.home() / ".kaggle")).expanduser()

    def _chmod_600(p: Path) -> None:
        if os.name != "nt":
            try:
                p.chmod(stat.S_IRUSR | stat.S_IWUSR)
            except OSError:
                pass

    # 1. Modern KAGGLE_API_TOKEN env var
    if str(env.get("KAGGLE_API_TOKEN") or "").strip():
        return env, "KAGGLE_API_TOKEN"

    # 2. Modern ~/.kaggle/access_token (or searched dirs)
    token_candidates = [k_home / "access_token"] + [Path(d) / "access_token" for d in extra_search_dirs]
    for tc in token_candidates:
        if tc.exists() and tc.is_file():
            tok = tc.read_text(encoding="utf-8", errors="ignore").strip()
            if tok:
                k_home.mkdir(parents=True, exist_ok=True)
                dest_tok = k_home / "access_token"
                if tc.resolve() != dest_tok.resolve():
                    dest_tok.write_text(tok, encoding="utf-8")
                _chmod_600(dest_tok)
                env["KAGGLE_API_TOKEN"] = tok
                return env, "access_token_file"

    # 3. Legacy KAGGLE_USERNAME + KAGGLE_KEY env vars
    if str(env.get("KAGGLE_USERNAME") or "").strip() and str(env.get("KAGGLE_KEY") or "").strip():
        return env, "env_legacy"

    # 4. Legacy ~/.kaggle/kaggle.json (or searched dirs)
    json_candidates = [k_home / "kaggle.json"] + [Path(d) / "kaggle.json" for d in extra_search_dirs]
    for jc in json_candidates:
        if jc.exists() and jc.is_file():
            k_home.mkdir(parents=True, exist_ok=True)
            dest_json = k_home / "kaggle.json"
            if jc.resolve() != dest_json.resolve():
                shutil.copy2(jc, dest_json)
            _chmod_600(dest_json)
            env.setdefault("KAGGLE_CONFIG_DIR", str(k_home))
            return env, "kaggle_json"

    return env, None


def fetch_chexmask_vindr_index(mb_limit: int = 80, min_dice: float = 0.86) -> Dict[str, Dict[str, Any]]:
    """Stream PhysioNet CheXmask 0.4 Preprocessed/VinDr-CXR.csv (1024x1024 letterboxed RLE masks)."""
    out_dir = RAW_ROOT_V2 / "chexmask_vindr"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_file = out_dir / "chexmask_vindr_index.jsonl"
    meta_file = out_dir / "chexmask_vindr_meta.json"

    cached_mb = 0
    if meta_file.exists():
        try:
            cached_mb = int(json.loads(meta_file.read_text(encoding="utf-8")).get("mb_limit", 0))
        except Exception:
            cached_mb = 0

    if cache_file.exists() and cache_file.stat().st_size > 100_000 and cached_mb >= int(mb_limit):
        idx_map: Dict[str, Dict[str, Any]] = {}
        for line in cache_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                idx_map[rec["image_id"]] = rec
        print(f"[CheXmask-VinDr] Using cached index ({cached_mb}MB): {len(idx_map)} masks (Dice>={min_dice}).")
        return idx_map

    url = "https://physionet.org/files/chexmask-cxr-segmentation-data/0.4/Preprocessed/VinDr-CXR.csv"
    chunk_bytes = 4_000_000
    n_chunks = max(1, (int(mb_limit) + 3) // 4)
    ranges = [(i * chunk_bytes, (i + 1) * chunk_bytes - 1) for i in range(n_chunks)]

    def _fetch_range(ab: Tuple[int, int]) -> bytes:
        a, b = ab
        for attempt in range(2):
            try:
                req = urllib.request.Request(
                    url,
                    headers={"Range": f"bytes={a}-{b}", "User-Agent": "Mozilla/5.0 spectra-lhi"},
                )
                with urllib.request.urlopen(req, timeout=45) as resp:
                    return resp.read()
            except urllib.error.HTTPError as exc:
                if exc.code == 416:
                    return b""
                if attempt == 1:
                    return b""
            except Exception:
                if attempt == 1:
                    return b""
        return b""

    print(f"[CheXmask-VinDr] Streaming up to {mb_limit} MB ({n_chunks} chunks) of Preprocessed/VinDr-CXR.csv...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as ex:
        raw_parts = [p for p in ex.map(_fetch_range, ranges) if p]
    if not raw_parts:
        return {}

    text = b"".join(raw_parts).decode("utf-8", errors="ignore")
    lines = text.splitlines()
    if len(lines) < 3:
        return {}

    header = lines[0]
    valid_lines = [header] + [ln for ln in lines[1:-1] if re.match(r"^[0-9a-f]{16,},", ln, re.IGNORECASE)]
    reader = csv.DictReader(io.StringIO("\n".join(valid_lines)))
    idx_map = {}
    with cache_file.open("w", encoding="utf-8") as fh:
        for row in reader:
            try:
                dice = float(row.get("Dice RCA (Mean)") or 0.0)
                if dice < min_dice:
                    continue
                img_id = Path(str(row.get("image_id") or "").strip()).stem
                rl = str(row.get("Right Lung") or "").strip()
                ll = str(row.get("Left Lung") or "").strip()
                ht = str(row.get("Heart") or "").strip()
                if not img_id or not (rl and ll and ht):
                    continue
                rec = {
                    "image_id": img_id,
                    "dice": round(dice, 4),
                    "h": int(float(row.get("Height") or 1024)),
                    "w": int(float(row.get("Width") or 1024)),
                    "rl": rl,
                    "ll": ll,
                    "heart": ht,
                }
                idx_map[img_id] = rec
                fh.write(json.dumps(rec) + "\n")
            except Exception:
                continue

    meta_file.write_text(json.dumps({"mb_limit": int(mb_limit), "min_dice": min_dice, "count": len(idx_map)}), encoding="utf-8")
    print(f"[CheXmask-VinDr] Indexed {len(idx_map)} VinDr anatomical masks (Dice>={min_dice}).", flush=True)
    return idx_map


def collect_vindr_cxr_records(
    vindr_dir: Path,
    min_rads: int = 2,
    nodule_mass_area_thr: float = 0.0055,
    mass_dim_ratio_thr: float = 0.085,
    chexmask_vindr_index: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Load VinDr-CXR radiologist consensus pathology labels, scaled bboxes & optional CheXmask seg."""
    if not vindr_dir.exists():
        return []
    nested_csv = next((c for c in sorted(vindr_dir.rglob("train.csv"))), None)
    csv_candidates = [
        vindr_dir / "train.csv",
        vindr_dir / "vinbigdata" / "train.csv",
        nested_csv,
        vindr_dir / "annotations" / "annotations_train.csv",
        RAW_ROOT_V2 / "vindr" / "train.csv",
    ]
    csv_path = next((c for c in csv_candidates if c is not None and c.exists()), None)
    if csv_path is None:
        return []

    img_lookup = _index_image_files(vindr_dir)
    if not img_lookup:
        return []

    df = pd.read_csv(csv_path)
    if df.empty:
        return []

    chex_vmap = chexmask_vindr_index or {}
    vindr_covered = {
        "TB_ACT_INFILTRATE",
        "TB_ACT_CONSOLIDATION",
        "TB_INACT_FIBROSIS",
        "TB_INACT_CALCIFICATION",
        "CA_SPN_NODULE",
        "CA_MASS",
        "CA_MEDIASTINAL_WIDENING",
        "ILD_RETICULAR",
        "CRIT_PNEUMOTHORAX",
        "PLEURA_EFFUSION_RIGHT",
        "PLEURA_EFFUSION_LEFT",
        "CARDIO_CARDIOMEGALY",
    }

    vindr_static_map = {
        "Pulmonary fibrosis": "TB_INACT_FIBROSIS",
        "Cardiomegaly": "CARDIO_CARDIOMEGALY",
        "ILD": "ILD_RETICULAR",
        "Calcification": "TB_INACT_CALCIFICATION",
        "Aortic enlargement": "CA_MEDIASTINAL_WIDENING",
        "Consolidation": "TB_ACT_CONSOLIDATION",
        "Infiltration": "TB_ACT_INFILTRATE",
        "Lung Opacity": "TB_ACT_INFILTRATE",
        "Pneumothorax": "CRIT_PNEUMOTHORAX",
    }

    meta_dims: Dict[str, Tuple[float, float]] = {}
    for m_name in ("image_meta.csv", "train_meta.csv", "vindr_meta.csv"):
        m_path = next((p for p in sorted(vindr_dir.rglob(m_name))), None)
        if m_path is not None and m_path.exists():
            mdf = pd.read_csv(m_path)
            for _, mr in mdf.iterrows():
                iid = str(mr.get("image_id") or "").strip()
                w = float(mr.get("width") or mr.get("dim1") or 0.0)
                h = float(mr.get("height") or mr.get("dim0") or 0.0)
                if iid and w > 0 and h > 0:
                    meta_dims[iid] = (w, h)
            break

    has_wh_cols = ("width" in df.columns) and ("height" in df.columns)
    records: List[Dict[str, Any]] = []
    for image_id, grp in df.groupby("image_id", sort=True):
        img_id_str = str(image_id).strip()
        img_path = img_lookup.get(img_id_str)
        if img_path is None:
            continue

        classes_raw = [str(c).strip() for c in grp["class_name"].tolist()]
        rad_col = "rad_id" if "rad_id" in grp.columns else None

        gray_probe = _read_gray_u8(img_path)
        if gray_probe is None:
            continue
        gh, gw = int(gray_probe.shape[0]), int(gray_probe.shape[1])

        # Determine original DICOM dimensions for exact x_min/y_min/x_max/y_max scaling into resized (gw, gh)
        orig_w, orig_h = 0.0, 0.0
        if has_wh_cols:
            w_s = pd.to_numeric(grp["width"], errors="coerce").dropna()
            h_s = pd.to_numeric(grp["height"], errors="coerce").dropna()
            if not w_s.empty and not h_s.empty and float(w_s.iloc[0]) > 0 and float(h_s.iloc[0]) > 0:
                orig_w, orig_h = float(w_s.iloc[0]), float(h_s.iloc[0])
        if orig_w <= 0.0 and img_id_str in meta_dims:
            orig_w, orig_h = meta_dims[img_id_str]
        if orig_w <= 0.0:
            x_max_obs = float(pd.to_numeric(grp["x_max"], errors="coerce").max() or 0.0) if "x_max" in grp.columns else 0.0
            y_max_obs = float(pd.to_numeric(grp["y_max"], errors="coerce").max() or 0.0) if "y_max" in grp.columns else 0.0
            if x_max_obs > gw * 1.15 or y_max_obs > gh * 1.15:
                orig_w = max(float(gw), x_max_obs * 1.05)
                orig_h = max(float(gh), y_max_obs * 1.05)
            else:
                orig_w, orig_h = float(gw), float(gh)

        sx = float(gw) / max(orig_w, 1.0)
        sy = float(gh) / max(orig_h, 1.0)

        chex_rec = chex_vmap.get(img_id_str)
        stretched_sq = (gw == gh) and (abs(orig_w - orig_h) / max(orig_w, orig_h, 1.0) > 0.03)
        seg_info = (
            {
                "chexmask_preprocessed": chex_rec,
                "orig_w": orig_w,
                "orig_h": orig_h,
                "stretched_square": stretched_sq,
            }
            if chex_rec is not None
            else None
        )

        targets = _empty_targets(LABEL_UNANNOTATED)
        for lbl in vindr_covered:
            targets[lbl] = LABEL_NEGATIVE
        targets["QA_PORTABLE_AP_LOW_INSP"] = LABEL_NEGATIVE
        eff_any = LABEL_NEGATIVE
        mapped_boxes: List[Dict[str, Any]] = []

        if all(c.lower() == "no finding" for c in classes_raw):
            records.append(
                {
                    "raw_path": img_path,
                    "source": "VinDr_CXR",
                    "hospital_site": "VinDr_Vietnam",
                    "preferred_split": "id_pool",
                    "patient_id": f"vindr_{img_id_str}",
                    "age_years": None,
                    "sex": None,
                    "view_position": "PA",
                    "targets": targets,
                    "effusion_any": LABEL_NEGATIVE,
                    "bboxes": [],
                    "seg_info": seg_info,
                }
            )
            continue

        for cls_name, c_grp in grp.groupby("class_name"):
            cname = str(cls_name).strip()
            if cname.lower() == "no finding":
                continue
            n_votes = int(c_grp[rad_col].nunique()) if rad_col is not None else len(c_grp)
            eff_req = min_rads if cname in ("Aortic enlargement", "Pulmonary fibrosis", "Other lesion") else max(1, min_rads)
            if n_votes < eff_req:
                if cname in vindr_static_map:
                    targets[vindr_static_map[cname]] = LABEL_UNCERTAIN
                elif cname == "Other lesion":
                    if targets["TB_ACT_INFILTRATE"] == LABEL_NEGATIVE:
                        targets["TB_ACT_INFILTRATE"] = LABEL_UNCERTAIN
                elif cname == "Pleural effusion":
                    eff_any = LABEL_POSITIVE
                    targets["PLEURA_EFFUSION_RIGHT"] = LABEL_UNCERTAIN
                    targets["PLEURA_EFFUSION_LEFT"] = LABEL_UNCERTAIN
                continue

            if cname == "Other lesion":
                if targets["TB_ACT_INFILTRATE"] == LABEL_NEGATIVE:
                    targets["TB_ACT_INFILTRATE"] = LABEL_UNCERTAIN
                continue

            for _, brow in c_grp.iterrows():
                x0, y0, x1, y1 = brow.get("x_min"), brow.get("y_min"), brow.get("x_max"), brow.get("y_max")
                has_coords = (
                    pd.notna(x0) and pd.notna(y0) and pd.notna(x1) and pd.notna(y1)
                    and float(x1) > float(x0) and float(y1) > float(y0)
                )
                if not has_coords:
                    continue
                bx, by = float(x0), float(y0)
                bw, bh = float(x1) - bx, float(y1) - by
                cx_norm = (bx + 0.5 * bw) / max(orig_w, 1.0)
                scaled_xywh = [bx * sx, by * sy, bw * sx, bh * sy]

                if cname == "Nodule/Mass":
                    area_ratio = (bw * bh) / max(orig_w * orig_h, 1.0)
                    max_dim_ratio = max(bw / max(orig_w, 1.0), bh / max(orig_h, 1.0))
                    is_mass = (area_ratio >= nodule_mass_area_thr) or (max_dim_ratio >= mass_dim_ratio_thr)
                    v2_lbl = "CA_MASS" if is_mass else "CA_SPN_NODULE"
                    targets[v2_lbl] = LABEL_POSITIVE
                    mapped_boxes.append({"label": v2_lbl, "xywh": scaled_xywh, "frame_wh": [gw, gh]})
                elif cname == "Pleural effusion":
                    eff_any = LABEL_POSITIVE
                    side = "PLEURA_EFFUSION_RIGHT" if cx_norm < 0.5 else "PLEURA_EFFUSION_LEFT"
                    targets[side] = LABEL_POSITIVE
                    mapped_boxes.append({"label": side, "xywh": scaled_xywh, "frame_wh": [gw, gh]})
                elif cname in vindr_static_map:
                    v2_lbl = vindr_static_map[cname]
                    targets[v2_lbl] = LABEL_POSITIVE
                    if v2_lbl == "TB_ACT_CONSOLIDATION":
                        targets["TB_ACT_INFILTRATE"] = LABEL_POSITIVE
                    mapped_boxes.append({"label": v2_lbl, "xywh": scaled_xywh, "frame_wh": [gw, gh]})

        records.append(
            {
                "raw_path": img_path,
                "source": "VinDr_CXR",
                "hospital_site": "VinDr_Vietnam",
                "preferred_split": "id_pool",
                "patient_id": f"vindr_{img_id_str}",
                "age_years": None,
                "sex": None,
                "view_position": "PA",
                "targets": targets,
                "effusion_any": eff_any,
                "bboxes": mapped_boxes,
                "seg_info": seg_info,
            }
        )
    return records


def _parse_tbx_bbox_field(raw_bbox: Any) -> List[List[float]]:
    """Parse TBX11K data.csv bbox strings (`none`, `[x, y, w, h]`, `{'xmin':...}`, or list of dicts)."""
    if raw_bbox is None or (isinstance(raw_bbox, float) and np.isnan(raw_bbox)):
        return []
    s = str(raw_bbox).strip()
    if not s or s.lower() in {"none", "nan", "[]"}:
        return []
    try:
        parsed = ast.literal_eval(s)
    except Exception:
        return []

    def _from_item(it: Any) -> Optional[List[float]]:
        if isinstance(it, (list, tuple)) and len(it) == 4:
            return [float(v) for v in it]
        if isinstance(it, Mapping):
            if all(k in it for k in ("xmin", "ymin", "width", "height")):
                return [float(it["xmin"]), float(it["ymin"]), float(it["width"]), float(it["height"])]
            if all(k in it for k in ("xmin", "ymin", "xmax", "ymax")):
                x0, y0 = float(it["xmin"]), float(it["ymin"])
                return [x0, y0, float(it["xmax"]) - x0, float(it["ymax"]) - y0]
        return None

    if isinstance(parsed, Mapping):
        one = _from_item(parsed)
        return [one] if one is not None else []
    if isinstance(parsed, (list, tuple)):
        if len(parsed) == 4 and all(isinstance(v, (int, float)) for v in parsed):
            return [[float(v) for v in parsed]]
        out: List[List[float]] = []
        for sub in parsed:
            one = _from_item(sub)
            if one is not None:
                out.append(one)
        return out
    return []


def collect_tbx11k_records(tbx_dir: Path, max_records: int = 8500, seed: int = 42) -> List[Dict[str, Any]]:
    """Load TBX11K via vbookshelf `data.csv`, COCO JSON annotations, or folder hierarchy."""
    if not tbx_dir.exists():
        return []
    img_lookup = _index_image_files(tbx_dir, exts=(".png", ".jpg", ".jpeg"))
    if not img_lookup:
        return []

    records: List[Dict[str, Any]] = []
    seen_files: set[Path] = set()

    # 1. Check `vbookshelf/tbx11k-simplified` data.csv first
    data_csv = next((c for c in sorted(tbx_dir.rglob("data.csv"))), None)
    if data_csv is not None:
        df = pd.read_csv(data_csv)
        if not df.empty and "fname" in df.columns:
            for fname_raw, grp in df.groupby("fname", sort=True):
                stem = Path(str(fname_raw).strip()).stem
                p = img_lookup.get(stem)
                if p is None or p in seen_files:
                    continue
                seen_files.add(p)

                row0 = grp.iloc[0]
                img_type = str(row0.get("image_type") or "").strip().lower()
                target_col = str(row0.get("target") or "").strip().lower()
                tb_type = str(row0.get("tb_type") or "").strip().lower()
                ow = float(row0.get("image_width") or 512.0)
                oh = float(row0.get("image_height") or 512.0)

                targets = _empty_targets(LABEL_UNANNOTATED)
                mapped_boxes: List[Dict[str, Any]] = []
                if img_type == "healthy":
                    targets["TB_ACT_INFILTRATE"] = LABEL_NEGATIVE
                    targets["TB_ACT_CONSOLIDATION"] = LABEL_NEGATIVE
                    eff_any = LABEL_NEGATIVE
                elif img_type in {"sick_but_no_tb", "sick"} or (target_col == "no_tb" and "tb" not in img_type):
                    # Skip non-TB sick images so unlabeled pneumonia/effusion opacities do not create TB_ACT_INFILTRATE=0 contradictions
                    continue
                else:
                    eff_any = LABEL_UNANNOTATED
                    is_latent = any(tok in tb_type for tok in ("latent", "old", "obsolete", "inactive"))
                    v2_lbl = "TB_INACT_FIBROSIS" if is_latent else "TB_ACT_INFILTRATE"
                    targets[v2_lbl] = LABEL_POSITIVE
                    for _, brow in grp.iterrows():
                        bt_row = str(brow.get("tb_type") or tb_type).lower()
                        row_lbl = "TB_INACT_FIBROSIS" if any(tok in bt_row for tok in ("latent", "old", "obsolete", "inactive")) else "TB_ACT_INFILTRATE"
                        targets[row_lbl] = LABEL_POSITIVE
                        for xywh in _parse_tbx_bbox_field(brow.get("bbox")):
                            mapped_boxes.append({"label": row_lbl, "xywh": xywh, "frame_wh": [ow, oh]})

                records.append(
                    {
                        "raw_path": p,
                        "source": "TBX11K",
                        "hospital_site": "TBX11K_Hospital",
                        "preferred_split": "id_pool",
                        "patient_id": f"tbx_{p.stem}",
                        "age_years": None,
                        "sex": None,
                        "view_position": "PA",
                        "targets": targets,
                        "effusion_any": eff_any,
                        "bboxes": mapped_boxes,
                        "seg_info": None,
                    }
                )

    # 2. COCO JSON annotations fallback (`TBX11K_*.json` or `all_*.json`)
    if not records:
        json_files = sorted(tbx_dir.rglob("*.json"))
        for jf in json_files:
            try:
                payload = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(payload, dict) or "images" not in payload:
                continue
            cat_map = {int(c["id"]): str(c["name"]).lower() for c in payload.get("categories", []) if "id" in c}
            ann_by_img: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
            for ann in payload.get("annotations", []):
                ann_by_img[int(ann["image_id"])].append(ann)

            for im_rec in payload.get("images", []):
                fname = Path(str(im_rec.get("file_name", ""))).stem
                p = img_lookup.get(fname)
                if p is None or p in seen_files:
                    continue
                seen_files.add(p)
                anns = ann_by_img.get(int(im_rec["id"]), [])
                p_low = p.as_posix().lower()
                is_health = ("health" in p_low or "normal" in p_low) and not anns
                is_sick_nontb = ("sick" in p_low or "non_tb" in p_low) and not anns

                targets = _empty_targets(LABEL_UNANNOTATED)
                mapped_boxes: List[Dict[str, Any]] = []
                if is_health:
                    targets["TB_ACT_INFILTRATE"] = LABEL_NEGATIVE
                    targets["TB_ACT_CONSOLIDATION"] = LABEL_NEGATIVE
                    eff_any = LABEL_NEGATIVE
                elif is_sick_nontb:
                    continue
                elif anns:
                    targets["TB_ACT_INFILTRATE"] = LABEL_POSITIVE
                    eff_any = LABEL_UNANNOTATED
                    ow = float(im_rec.get("width") or 512.0)
                    oh = float(im_rec.get("height") or 512.0)
                    for a in anns:
                        bbox = a.get("bbox")
                        cname = cat_map.get(int(a.get("category_id", -1)), "tb")
                        v2_lbl = "TB_INACT_FIBROSIS" if "obsolete" in cname or "old" in cname or "inactive" in cname else "TB_ACT_INFILTRATE"
                        targets[v2_lbl] = LABEL_POSITIVE
                        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                            mapped_boxes.append({"label": v2_lbl, "xywh": [float(v) for v in bbox], "frame_wh": [ow, oh]})
                else:
                    continue

                records.append(
                    {
                        "raw_path": p,
                        "source": "TBX11K",
                        "hospital_site": "TBX11K_Hospital",
                        "preferred_split": "id_pool",
                        "patient_id": f"tbx_{p.stem}",
                        "age_years": None,
                        "sex": None,
                        "view_position": "PA",
                        "targets": targets,
                        "effusion_any": eff_any,
                        "bboxes": mapped_boxes,
                        "seg_info": None,
                    }
                )

    # 3. Folder scan fallback if neither data.csv nor COCO JSON matched
    if not records:
        for p in sorted(img_lookup.values()):
            p_low = p.as_posix().lower()
            targets = _empty_targets(LABEL_UNANNOTATED)
            if "/health/" in p_low or "\\health\\" in p_low:
                targets["TB_ACT_INFILTRATE"] = LABEL_NEGATIVE
                targets["TB_ACT_CONSOLIDATION"] = LABEL_NEGATIVE
                eff_any = LABEL_NEGATIVE
            elif "/sick/" in p_low or "\\sick\\" in p_low:
                continue
            elif "/tb/" in p_low or "\\tb\\" in p_low:
                targets["TB_ACT_INFILTRATE"] = LABEL_POSITIVE
                eff_any = LABEL_UNANNOTATED
            else:
                continue
            records.append(
                {
                    "raw_path": p,
                    "source": "TBX11K",
                    "hospital_site": "TBX11K_Hospital",
                    "preferred_split": "id_pool",
                    "patient_id": f"tbx_{p.stem}",
                    "age_years": None,
                    "sex": None,
                    "view_position": "PA",
                    "targets": targets,
                    "effusion_any": eff_any,
                    "bboxes": [],
                    "seg_info": None,
                }
            )

    if len(records) > max_records:
        rng = np.random.default_rng(seed)
        idxs = sorted(rng.choice(len(records), size=max_records, replace=False))
        records = [records[i] for i in idxs]
    return records


def collect_shenzhen_records(shenzhen_dir: Path) -> List[Dict[str, Any]]:
    """Load Shenzhen TB Hospital CXRs from ClinicalReadings (*.txt) and/or Kaggle shenzhen_metadata.csv."""
    if not shenzhen_dir.exists():
        return []
    img_lookup = _index_image_files(shenzhen_dir, exts=(".png", ".jpg", ".jpeg"))
    if not img_lookup:
        return []
    txt_lookup = {p.stem: p for p in shenzhen_dir.rglob("*.txt")}

    csv_meta: Dict[str, Dict[str, Any]] = {}
    for cf in sorted(shenzhen_dir.rglob("*.csv")):
        try:
            df = pd.read_csv(cf)
        except Exception:
            continue
        id_col = next((c for c in ("study_id", "filename", "image_id", "id") if c in df.columns), None)
        find_col = next((c for c in ("findings", "finding", "reading", "label") if c in df.columns), None)
        if not id_col:
            continue
        for _, row in df.iterrows():
            sid = Path(str(row[id_col]).strip()).stem
            csv_meta[sid] = {
                "findings": str(row.get(find_col) or "") if find_col else "",
                "age": _parse_age_value(row.get("age")),
                "sex": str(row.get("sex") or "").strip().upper()[:1] or None,
            }

    records: List[Dict[str, Any]] = []
    for stem, img_p in sorted(img_lookup.items()):
        txt_p = txt_lookup.get(stem)
        cmeta = csv_meta.get(stem, {})
        txt_lower = ""
        if txt_p is not None:
            txt_lower = txt_p.read_text(encoding="utf-8", errors="ignore").lower()
        elif cmeta.get("findings"):
            txt_lower = str(cmeta["findings"]).lower()

        txt_clean = txt_lower.strip()
        is_normal = stem.endswith("_0") or (txt_clean in {"normal", "healthy", "no finding", "normal chest x-ray"})

        targets = _empty_targets(LABEL_UNANNOTATED)
        if is_normal:
            targets["TB_ACT_INFILTRATE"] = LABEL_NEGATIVE
            targets["TB_ACT_CONSOLIDATION"] = LABEL_NEGATIVE
            targets["TB_ACT_CAVITATION"] = LABEL_NEGATIVE
            targets["TB_ACT_MILIARY"] = LABEL_NEGATIVE
            targets["PLEURA_EFFUSION_RIGHT"] = LABEL_NEGATIVE
            targets["PLEURA_EFFUSION_LEFT"] = LABEL_NEGATIVE
            targets["CRIT_PNEUMOTHORAX"] = LABEL_NEGATIVE
            eff_any = LABEL_NEGATIVE
        else:
            targets["TB_ACT_INFILTRATE"] = LABEL_POSITIVE
            eff_any = _parse_radiology_text_labels(txt_lower, targets) if txt_lower else LABEL_UNANNOTATED
            if txt_lower and targets["TB_ACT_CAVITATION"] == LABEL_UNANNOTATED:
                targets["TB_ACT_CAVITATION"] = LABEL_NEGATIVE

        sex_v = cmeta.get("sex")
        records.append(
            {
                "raw_path": img_p,
                "source": "Shenzhen_Hospital",
                "hospital_site": "Shenzhen_No3",
                "preferred_split": "id_pool",
                "patient_id": f"sz_{stem}",
                "age_years": cmeta.get("age"),
                "sex": sex_v if sex_v in {"M", "F"} else None,
                "view_position": "PA",
                "targets": targets,
                "effusion_any": eff_any,
                "bboxes": [],
                "seg_info": None,
            }
        )
    return records


def collect_belarus_records(belarus_dir: Path) -> List[Dict[str, Any]]:
    """Load Belarus TB Portal CXR metadata/images (cavitation & miliary enrichment)."""
    if not belarus_dir.exists():
        return []
    img_lookup = _index_image_files(belarus_dir, exts=(".png", ".jpg", ".jpeg"))
    if not img_lookup:
        return []

    csv_files = list(belarus_dir.rglob("*.csv"))
    meta_rows: Dict[str, str] = {}
    for cf in csv_files:
        try:
            df = pd.read_csv(cf)
            for _, row in df.iterrows():
                key = Path(str(row.iloc[0])).stem
                meta_rows[key] = " ".join(str(v) for v in row.values).lower()
        except Exception:
            continue

    records: List[Dict[str, Any]] = []
    for stem, img_p in sorted(img_lookup.items()):
        txt_lower = meta_rows.get(stem, img_p.as_posix().lower())
        targets = _empty_targets(LABEL_UNANNOTATED)
        targets["TB_ACT_INFILTRATE"] = LABEL_POSITIVE
        eff_any = _parse_radiology_text_labels(txt_lower, targets)
        records.append(
            {
                "raw_path": img_p,
                "source": "Belarus_TB",
                "hospital_site": "Belarus_RPCP",
                "preferred_split": "id_pool",
                "patient_id": f"blr_{stem}",
                "age_years": None,
                "sex": None,
                "view_position": "PA",
                "targets": targets,
                "effusion_any": eff_any,
                "bboxes": [],
                "seg_info": None,
            }
        )
    return records


def _aggregate_padchest_gr_rows(
    rows_iter: Iterable[Tuple[str, int, Mapping[str, Any]]],
    img_dir: Path,
    target_studies: int = 3200,
    normal_cap: int = 900,
    img_size: int = 512,
) -> List[Dict[str, Any]]:
    """Merge multi-row grounded-report annotations per unique radiograph before saving."""
    priority_kw = (
        "cavitation", "cavity", "cavit", "miliary", "hilar", "adenopathy", "lymphadenopathy",
        "copd", "emphysema", "hyperinflat", "air trapping", "mass", "nodule", "pseudonodule",
        "cardiomegal", "fibros", "fibrotic", "pleural thickening", "scar", "pleural effusion",
        "effusion", "pneumothorax", "consolidat", "pneumonia", "infiltrat", "alveolar",
        "tubercul", "bronchiect", "interstitial", "reticular", "calcif", "granuloma",
        "mediastinal", "aortic elongation",
    )

    studies: Dict[str, Dict[str, Any]] = {}
    ordered_keys: List[str] = []
    n_norm = 0

    for sp, idx, row in rows_iter:
        if len(ordered_keys) >= target_studies:
            break
        lbl = str(row.get("label") or "").strip()
        if not lbl:
            continue
        lbl_low = lbl.lower()
        sent = str(row.get("sentence_en") or "").strip()
        locs = str(row.get("locations") or "").strip()
        is_norm = lbl_low == "normal"

        if not is_norm and not any(k in lbl_low for k in priority_kw):
            continue

        pil_img = row.get("image")
        if pil_img is None:
            continue
        gray_arr = np.array(pil_img.convert("L"), dtype=np.uint8)
        thumb = cv2.resize(gray_arr, (64, 64), interpolation=cv2.INTER_AREA)
        img_sig = hashlib.md5(thumb.tobytes()).hexdigest()[:16]
        pid = str(row.get("PatientID") or f"{sp}_{idx}")
        study_key = f"{pid}_{img_sig}"

        if study_key in studies:
            st = studies[study_key]
            if lbl not in st["labels"]:
                st["labels"].append(lbl)
            if locs and locs not in ("[]", "") and locs not in st["locations"]:
                st["locations"].append(locs)
            if sent and sent not in st["sentences"]:
                st["sentences"].append(sent)
            continue

        if is_norm:
            if n_norm >= normal_cap:
                continue
            n_norm += 1

        dest = img_dir / f"pcgr_{len(ordered_keys):05d}_{img_sig[:8]}.jpg"
        if not dest.exists() or dest.stat().st_size < 1000:
            lb = letterbox_1to1(gray_arr, target_size=img_size, pad_value=0)
            cv2.imwrite(str(dest), lb, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

        studies[study_key] = {
            "image_id": dest.stem,
            "local_path": str(dest),
            "labels": [lbl],
            "locations": [locs] if locs and locs != "[]" else [],
            "sentences": [sent] if sent else [],
            "PatientAge": row.get("PatientAge"),
            "PatientID": pid,
            "is_strict_normal": is_norm,
        }
        ordered_keys.append(study_key)

    return [studies[k] for k in ordered_keys]


def fetch_padchest_gr_hf_streaming(
    target_total: int = 3200,
    normal_cap: int = 900,
    img_size: int = 512,
) -> Optional[Path]:
    """Stream curated study-aggregated subset from public non-gated HF `JasonZZ0601/PadChest-GR-Xray`."""
    out_dir = RAW_ROOT_V2 / "padchest_gr_subset"
    img_dir = out_dir / "images"
    meta_file = out_dir / "metadata.jsonl"
    img_dir.mkdir(parents=True, exist_ok=True)

    saved: List[Dict[str, Any]] = []
    if meta_file.exists():
        has_new_schema = False
        for line in meta_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if "labels" in r:
                    has_new_schema = True
                if Path(r.get("local_path", "")).exists():
                    saved.append(r)
        if has_new_schema and len(saved) >= int(target_total * 0.70):
            print(f"[PadChest-GR] Using cached study-aggregated subset: {len(saved)} studies.")
            return out_dir

    try:
        from datasets import load_dataset
    except Exception as exc:
        print(f"[PadChest-GR] `datasets` unavailable ({exc}); skipping PadChest-GR streaming.")
        return None

    print(f"[PadChest-GR] Streaming & aggregating `JasonZZ0601/PadChest-GR-Xray` (target={target_total}, {img_size}px)...", flush=True)

    def _iter_rows() -> Iterable[Tuple[str, int, Mapping[str, Any]]]:
        for sp in ("train", "validation", "test"):
            try:
                ds = load_dataset("JasonZZ0601/PadChest-GR-Xray", split=sp, streaming=True)
                for idx, row in enumerate(ds):
                    yield sp, idx, row
            except Exception as exc:
                print(f"[PadChest-GR] Split `{sp}` interrupted cleanly ({exc}).", flush=True)

    saved = _aggregate_padchest_gr_rows(
        _iter_rows(),
        img_dir=img_dir,
        target_studies=target_total,
        normal_cap=normal_cap,
        img_size=img_size,
    )
    if not saved:
        return None
    with meta_file.open("w", encoding="utf-8") as fh:
        for r in saved:
            fh.write(json.dumps(r) + "\n")
    print(f"[PadChest-GR] Saved {len(saved)} unique aggregated studies -> {out_dir}", flush=True)
    return out_dir


def _normalize_padchest_label_tokens(labels_input: Any) -> List[str]:
    if isinstance(labels_input, (list, tuple)):
        return [str(x).strip().lower() for x in labels_input if str(x).strip()]
    s = str(labels_input or "").strip()
    if not s:
        return []
    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, (list, tuple)):
                return [str(x).strip().lower() for x in parsed if str(x).strip()]
        except Exception:
            pass
    return [tok.strip(" '\"\t\r\n").lower() for tok in re.split(r"[,;\n]+", s) if tok.strip(" '\"\t\r\n")]


def _map_padchest_text_to_targets(
    labels_input: Any,
    locs_raw: str,
    padchest_covered: set[str],
    strict_abnormal_unannotated: bool = False,
) -> Tuple[Dict[str, int], int]:
    tokens = _normalize_padchest_label_tokens(labels_input)
    if not tokens:
        return _empty_targets(LABEL_UNANNOTATED), LABEL_UNANNOTATED

    all_normal = all(tok in {"normal", "no finding", "normal chest x-ray"} for tok in tokens)
    if all_normal:
        targets = _empty_targets(LABEL_UNANNOTATED)
        for lbl in padchest_covered:
            targets[lbl] = LABEL_NEGATIVE
        return targets, LABEL_NEGATIVE

    non_norm = [t for t in tokens if t not in {"normal", "no finding"}]
    lbls_raw = " ; ".join(non_norm)
    locs_l = str(locs_raw or "").lower()

    if strict_abnormal_unannotated:
        targets = _empty_targets(LABEL_UNANNOTATED)
        eff_any = LABEL_UNANNOTATED
    else:
        targets = _empty_targets(LABEL_UNANNOTATED)
        for lbl in padchest_covered:
            targets[lbl] = LABEL_NEGATIVE
        eff_any = LABEL_NEGATIVE

    if any(k in lbls_raw for k in ("infiltrat", "alveolar pattern", "tuberculosis", "airspace")):
        targets["TB_ACT_INFILTRATE"] = LABEL_POSITIVE
    if any(k in lbls_raw for k in ("consolidat", "pneumonia")):
        targets["TB_ACT_CONSOLIDATION"] = LABEL_POSITIVE
        targets["TB_ACT_INFILTRATE"] = LABEL_POSITIVE
    if any(k in lbls_raw for k in ("cavitation", "cavity", "cavit")):
        targets["TB_ACT_CAVITATION"] = LABEL_POSITIVE
        targets["TB_ACT_INFILTRATE"] = LABEL_POSITIVE
    if "miliary" in lbls_raw:
        targets["TB_ACT_MILIARY"] = LABEL_POSITIVE
        targets["TB_ACT_INFILTRATE"] = LABEL_POSITIVE
    if any(
        ("adenopathy" in tok or "lymphadenopathy" in tok or "hilar adenopathy" in tok or "hilar lymph" in tok)
        or ("hilar enlargement" in tok and "vascular" not in tok)
        for tok in non_norm
    ):
        targets["TB_ACT_HILAR_ADENOPATHY"] = LABEL_POSITIVE
    if any(k in lbls_raw for k in ("pulmonary fibrosis", "fibros", "fibrotic", "apical pleural thickening", "scar")):
        targets["TB_INACT_FIBROSIS"] = LABEL_POSITIVE
    if "calcif" in lbls_raw or "granuloma" in lbls_raw:
        targets["TB_INACT_CALCIFICATION"] = LABEL_POSITIVE
    if "nodul" in lbls_raw or "pseudonodule" in lbls_raw:
        targets["CA_SPN_NODULE"] = LABEL_POSITIVE
    if "mass" in lbls_raw:
        targets["CA_MASS"] = LABEL_POSITIVE
    if "mediastinal" in lbls_raw or "aortic elongation" in lbls_raw:
        targets["CA_MEDIASTINAL_WIDENING"] = LABEL_POSITIVE
    if "bronchiect" in lbls_raw:
        targets["AIR_BRONCHIECTASIS"] = LABEL_POSITIVE
    if any(k in lbls_raw for k in ("copd", "emphysema", "hyperinflat", "air trapping")):
        targets["AIR_HYPERINFLATION"] = LABEL_POSITIVE
    if "interstitial" in lbls_raw or "reticular" in lbls_raw:
        targets["ILD_RETICULAR"] = LABEL_POSITIVE
    if "pneumothorax" in lbls_raw:
        targets["CRIT_PNEUMOTHORAX"] = LABEL_POSITIVE
    if "cardiomegal" in lbls_raw:
        targets["CARDIO_CARDIOMEGALY"] = LABEL_POSITIVE
    if "effusion" in lbls_raw:
        eff_any = LABEL_POSITIVE
        has_r = "right" in locs_l or "bilateral" in locs_l
        has_l = "left" in locs_l or "bilateral" in locs_l
        if has_r:
            targets["PLEURA_EFFUSION_RIGHT"] = LABEL_POSITIVE
        if has_l:
            targets["PLEURA_EFFUSION_LEFT"] = LABEL_POSITIVE
        if not has_r and not has_l:
            targets["PLEURA_EFFUSION_RIGHT"] = LABEL_UNCERTAIN
            targets["PLEURA_EFFUSION_LEFT"] = LABEL_UNCERTAIN
    return targets, eff_any


def collect_padchest_records(padchest_dir: Path, max_records: int = 4000, seed: int = 42) -> List[Dict[str, Any]]:
    """Load PadChest (classic CSV OR study-aggregated PadChest-GR metadata.jsonl) enriching LHI & rare TB classes."""
    if not padchest_dir.exists():
        return []

    padchest_covered = {
        "TB_ACT_INFILTRATE", "TB_ACT_CONSOLIDATION", "TB_ACT_CAVITATION", "TB_ACT_MILIARY",
        "TB_ACT_HILAR_ADENOPATHY", "TB_INACT_FIBROSIS", "TB_INACT_CALCIFICATION",
        "CA_SPN_NODULE", "CA_MASS", "CA_MEDIASTINAL_WIDENING", "AIR_BRONCHIECTASIS",
        "AIR_HYPERINFLATION", "ILD_RETICULAR", "CRIT_PNEUMOTHORAX",
        "PLEURA_EFFUSION_RIGHT", "PLEURA_EFFUSION_LEFT", "CARDIO_CARDIOMEGALY",
    }

    records: List[Dict[str, Any]] = []
    meta_jsonl = next((p for p in sorted(padchest_dir.rglob("metadata.jsonl"))), None)
    if meta_jsonl is not None and meta_jsonl.exists():
        for line in meta_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            img_p = Path(str(r.get("local_path") or ""))
            if not img_p.exists():
                continue
            lbl_input = r.get("labels") if "labels" in r else r.get("label", "")
            locs_val = r.get("locations")
            locs_raw = " ".join(str(x) for x in locs_val).lower() if isinstance(locs_val, list) else str(locs_val or "").lower()
            targets, eff_any = _map_padchest_text_to_targets(
                lbl_input,
                locs_raw,
                padchest_covered,
                strict_abnormal_unannotated=True,
            )
            age_v = _parse_age_value(r.get("PatientAge"))
            records.append(
                {
                    "raw_path": img_p,
                    "source": "PadChest",
                    "hospital_site": "SanJuan_Spain",
                    "preferred_split": "id_pool",
                    "patient_id": f"pc_{r.get('PatientID') or img_p.stem}",
                    "age_years": age_v,
                    "sex": None,
                    "view_position": "PA",
                    "targets": targets,
                    "effusion_any": eff_any,
                    "bboxes": [],
                    "seg_info": None,
                }
            )
    else:
        csv_files = sorted(padchest_dir.rglob("*.csv"))
        if not csv_files:
            return []
        img_lookup = _index_image_files(padchest_dir, exts=(".png", ".jpg", ".jpeg"))
        if not img_lookup:
            return []
        df = pd.read_csv(csv_files[0], low_memory=False)
        for _, row in df.iterrows():
            img_id = Path(str(row.get("ImageID") or "")).stem
            img_p = img_lookup.get(img_id)
            if img_p is None:
                continue
            lbls_raw = str(row.get("Labels") or "").lower()
            locs_raw = str(row.get("LabelsLocalizationsBySentence") or "").lower()
            if not lbls_raw or "exclude" in lbls_raw or "suboptimal study" in lbls_raw:
                continue
            targets, eff_any = _map_padchest_text_to_targets(lbls_raw, locs_raw, padchest_covered)
            proj = str(row.get("Projection") or "PA").upper()
            targets["QA_PORTABLE_AP_LOW_INSP"] = LABEL_POSITIVE if "AP" in proj else LABEL_NEGATIVE
            pid = str(row.get("PatientID") or img_id)
            records.append(
                {
                    "raw_path": img_p,
                    "source": "PadChest",
                    "hospital_site": "SanJuan_Spain",
                    "preferred_split": "id_pool",
                    "patient_id": f"pc_{pid}",
                    "age_years": None,
                    "sex": str(row.get("PatientSex_DICOM") or "").upper() or None,
                    "view_position": proj,
                    "targets": targets,
                    "effusion_any": eff_any,
                    "bboxes": [],
                    "seg_info": None,
                }
            )

    if len(records) > max_records:
        rng = np.random.default_rng(seed)
        rare_keys = ("TB_ACT_CAVITATION", "TB_ACT_MILIARY", "TB_ACT_HILAR_ADENOPATHY", "AIR_HYPERINFLATION", "CA_MASS")
        rare = [r for r in records if any(r["targets"][k] == LABEL_POSITIVE for k in rare_keys)]
        rest = [r for r in records if not any(r["targets"][k] == LABEL_POSITIVE for k in rare_keys)]
        keep_rest = max(0, max_records - len(rare))
        if len(rest) > keep_rest:
            idxs = sorted(rng.choice(len(rest), size=keep_rest, replace=False))
            rest = [rest[i] for i in idxs]
        records = rare[:max_records] + rest
    return records


# ---------------------------------------------------------------------------
# Zero-Leakage Exclusion Vault (local_test + IEEE8023 + GCS UAT Read-Only)
# ---------------------------------------------------------------------------


def build_exclusion_vault(
    extra_dirs: Sequence[Path] = (),
    gcs_prefixes: Sequence[str] = (),
    vault_json_out: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compute cryptographic MD5 + 256-bit dHash Exclusion Vault from evaluation/GCS archives (READ-ONLY)."""
    entries: List[Dict[str, Any]] = []
    scan_dirs: List[Tuple[str, Path]] = [(f"dir:{d.name}", d) for d in extra_dirs if d.exists()]

    tmp_gcs_dir: Optional[Path] = None
    try:
        if gcs_prefixes:
            tmp_gcs_dir = Path(tempfile.mkdtemp(prefix="spectra_gcs_vault_ro_"))
            for idx, prefix in enumerate(gcs_prefixes):
                sub = tmp_gcs_dir / f"gcs_{idx}"
                sub.mkdir(parents=True, exist_ok=True)
                try:
                    # Strictly read-only cp from GCS uploads into outside-repo temp folder
                    subprocess.run(
                        ["gcloud", "storage", "cp", "-r", f"{prefix.rstrip('/')}/*", str(sub)],
                        check=True,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                    )
                    scan_dirs.append((f"gcs:{prefix}", sub))
                except Exception as exc:
                    print(f"[EXCLUSION_VAULT] Non-fatal GCS sync warn ({prefix}): {exc}")

        seen_md5: set[str] = set()
        for tag, sdir in scan_dirs:
            for p in sorted(sdir.rglob("*")):
                if not p.is_file() or p.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
                    continue
                md5 = compute_md5(p)
                if md5 in seen_md5:
                    continue
                seen_md5.add(md5)
                gray = _load_gray_for_hash(p)
                if gray is None:
                    continue
                entries.append(
                    {
                        "source_tag": tag,
                        "name": p.name,
                        "md5": md5,
                        "dhash256": hex(compute_dhash256(gray, horizontal_flip=False)),
                        "hflip_dhash256": hex(compute_dhash256(gray, horizontal_flip=True)),
                    }
                )
    finally:
        if tmp_gcs_dir is not None and tmp_gcs_dir.exists():
            shutil.rmtree(tmp_gcs_dir, ignore_errors=True)

    vault = {"count": len(entries), "entries": entries}
    if vault_json_out is not None:
        vault_json_out.parent.mkdir(parents=True, exist_ok=True)
        vault_json_out.write_text(json.dumps(vault, indent=2), encoding="utf-8")
    return vault


def _matches_exclusion_vault(
    md5: str,
    dh: int,
    vault_entries: Sequence[Mapping[str, Any]],
    vault_md5_set: set[str],
    hamming_thr: int = 12,
) -> Optional[str]:
    if md5 in vault_md5_set:
        return f"md5:{md5[:10]}"
    for e in vault_entries:
        vh = int(str(e["dhash256"]), 16)
        vfh = int(str(e["hflip_dhash256"]), 16)
        if (dh ^ vh).bit_count() <= hamming_thr or (dh ^ vfh).bit_count() <= hamming_thr:
            return f"dhash:{e.get('name')}"
    return None


class _FastDHashIndex:
    """Exact O(N) Pigeonhole-principle multi-band index for 256-bit dHash (exact parity with brute-force)."""

    def __init__(self, hamming_thr: int = 10, n_bands: int = 16) -> None:
        self.hamming_thr = int(hamming_thr)
        self.n_bands = int(n_bands)
        if self.n_bands <= self.hamming_thr:
            raise ValueError("n_bands must exceed hamming_thr for exact pigeonhole guarantee.")
        self.entries: List[Tuple[int, int, int]] = []
        self.buckets: List[Dict[int, List[int]]] = [defaultdict(list) for _ in range(self.n_bands)]

    def find_match(self, dh: int) -> Optional[int]:
        cands: set[int] = set()
        for b in range(self.n_bands):
            key = (dh >> (b * 16)) & 0xFFFF
            bucket = self.buckets[b].get(key)
            if bucket:
                cands.update(bucket)
        for entry_idx in sorted(cands):
            prev_dh, prev_flip, prev_cid = self.entries[entry_idx]
            if (dh ^ prev_dh).bit_count() <= self.hamming_thr or (dh ^ prev_flip).bit_count() <= self.hamming_thr:
                return prev_cid
        return None

    def add(self, dh: int, dh_flip: int, cid: int) -> None:
        entry_idx = len(self.entries)
        self.entries.append((dh, dh_flip, cid))
        for b in range(self.n_bands):
            k1 = (dh >> (b * 16)) & 0xFFFF
            self.buckets[b][k1].append(entry_idx)
            k2 = (dh_flip >> (b * 16)) & 0xFFFF
            if k2 != k1:
                self.buckets[b][k2].append(entry_idx)


def fetch_nih14_v2_1_streaming(
    target_total: int = 6000,
    seed: int = 42,
    chexmask_index: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Resilient NIH14 HuggingFace streaming prioritizing Emphysema, CheXmask & AP views with checkpointing."""
    out_dir = RAW_ROOT_V2 / "nih14_subset"
    img_dir = out_dir / "images"
    meta_file = out_dir / "metadata.jsonl"
    img_dir.mkdir(parents=True, exist_ok=True)

    saved_records: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    if meta_file.exists():
        for line in meta_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if Path(rec.get("local_path", "")).exists():
                    saved_records.append(rec)
                    seen_ids.add(str(rec.get("image_id", "")))
        if len(saved_records) >= int(target_total * 0.90):
            print(f"[NIH14-v2.1] Using cached subset: {len(saved_records)} records.")
            return meta_file

    try:
        from datasets import load_dataset
        from spectra_lhi_v2.prepare_real_dataset import _normalize_hf_bboxes
    except Exception as exc:
        print(f"[NIH14-v2.1] `datasets` unavailable ({exc}); falling back to base fetch_nih14_hf_streaming.")
        return fetch_nih14_hf_streaming(target_total=target_total, seed=seed, chexmask_index=chexmask_index)

    scale = max(1.0, float(target_total) / 1600.0)
    quotas: Dict[str, int] = {
        "Pneumothorax": int(180 * scale),
        "Cardiomegaly": int(200 * scale),
        "Effusion": int(280 * scale),
        "Consolidation": int(180 * scale),
        "Pneumonia": int(140 * scale),
        "Nodule": int(200 * scale),
        "Mass": int(180 * scale),
        "Emphysema": max(550, int(180 * scale)),
        "Fibrosis": int(160 * scale),
        "Infiltration": int(220 * scale),
        "No Finding": int(420 * scale),
    }
    counts: Dict[str, int] = {k: 0 for k in quotas}
    chex_ids = set(chexmask_index.keys()) if chexmask_index else set()
    chex_kept = 0
    chex_cap = max(1200, target_total // 2)
    for r in saved_records:
        for l in (r.get("label_names") or ["No Finding"]):
            if l in counts:
                counts[l] += 1
        if str(r.get("image_id", "")) in chex_ids:
            chex_kept += 1

    print(
        f"[NIH14-v2.1] Resilient HF streaming `timm/nih-chest-xray-14` (target={target_total}, existing={len(saved_records)})...",
        flush=True,
    )
    split_plans = [
        ("test", min(target_total, max(2200, int(target_total * 0.55))), 25596),
        ("train", target_total, max(32000, target_total * 5)),
    ]

    def _flush_checkpoint() -> None:
        with meta_file.open("w", encoding="utf-8") as fh:
            for rec in saved_records:
                fh.write(json.dumps(rec) + "\n")

    try:
        for sp, phase_cap, max_scan in split_plans:
            if len(saved_records) >= target_total:
                break
            ds = load_dataset("timm/nih-chest-xray-14", split=sp, streaming=True)
            for scanned, row in enumerate(ds, 1):
                if len(saved_records) >= phase_cap or scanned > max_scan:
                    break
                img_id = Path(str(row.get("image_id") or "").strip()).stem
                if not img_id or img_id in seen_ids:
                    continue

                lbl_names = row.get("label_names")
                if not lbl_names:
                    lbl_idxs = row.get("labels") or []
                    lbl_names = [NIH_IDX_TO_NAME[int(i)] for i in lbl_idxs if 0 <= int(i) < len(NIH_IDX_TO_NAME)] or ["No Finding"]
                lbl_names = [str(x) for x in lbl_names]

                bboxes = _normalize_hf_bboxes(row.get("bboxes"))
                is_bbox = len(bboxes) > 0
                is_chex = img_id in chex_ids and chex_kept < chex_cap
                is_ap = str(row.get("view_position") or "").upper() == "AP"
                is_rare = "Emphysema" in lbl_names or "Pneumothorax" in lbl_names
                quota_hit = any(counts.get(l, 999999) < quotas.get(l, 0) for l in lbl_names)
                if not (is_bbox or is_chex or is_rare or (is_ap and len(saved_records) < int(target_total * 0.85)) or quota_hit):
                    continue

                pil_img = row.get("image")
                if pil_img is None:
                    continue
                gray_img = pil_img.convert("L")
                orig_w, orig_h = gray_img.size
                dest = img_dir / f"{img_id}.jpg"
                if not dest.exists() or dest.stat().st_size < 1000:
                    gray_img.save(dest, format="JPEG", quality=92)

                rec = {
                    "image_id": img_id,
                    "label_names": lbl_names,
                    "bboxes": bboxes,
                    "patient_id": row.get("patient_id"),
                    "patient_age": row.get("patient_age"),
                    "patient_sex": row.get("patient_sex"),
                    "view_position": row.get("view_position"),
                    "original_width": row.get("original_width"),
                    "original_height": row.get("original_height"),
                    "img_w": int(orig_w),
                    "img_h": int(orig_h),
                    "local_path": str(dest),
                    "_hf_split": sp,
                }
                saved_records.append(rec)
                seen_ids.add(img_id)
                if is_chex:
                    chex_kept += 1
                for l in lbl_names:
                    if l in counts:
                        counts[l] += 1

                if len(saved_records) % 500 == 0:
                    _flush_checkpoint()
                    print(
                        f"[NIH14-v2.1:{sp}] scanned={scanned} kept={len(saved_records)}/{target_total} chexmask={chex_kept} emph={counts['Emphysema']}",
                        flush=True,
                    )
    except Exception as exc:
        print(f"[NIH14-v2.1] Streaming interrupted ({exc}); checkpointed {len(saved_records)} records.", flush=True)

    _flush_checkpoint()
    if len(saved_records) < 500:
        return fetch_nih14_stratified_subset(target_total=target_total, seed=seed, chexmask_index=chexmask_index)
    print(f"[NIH14-v2.1] Saved {len(saved_records)} studies (chexmask_overlap={chex_kept}) -> {meta_file}", flush=True)
    return meta_file


def assemble_curated_dataset_v2_1(
    output_root: Path = CURATED_ROOT_V2_1,
    img_size: int = 512,
    max_local_per_class: int = 2500,
    max_ieee: int = 600,
    vindr_dir: Optional[Path] = None,
    tbx11k_dir: Optional[Path] = None,
    shenzhen_dir: Optional[Path] = None,
    belarus_dir: Optional[Path] = None,
    padchest_dir: Optional[Path] = None,
    montgomery_dir: Optional[Path] = None,
    exclude_dirs: Sequence[Path] = (),
    exclude_gcs_prefixes: Sequence[str] = (),
    chexmask_index: Optional[Mapping[str, Any]] = None,
    chexmask_vindr_index: Optional[Mapping[str, Any]] = None,
    require_expert_data: bool = False,
    require_seg_masks: bool = False,
    min_seg_masks: int = 100,
    min_val_seg_masks: int = 20,
    backup_meta_dir: Optional[Path] = None,
    seed: int = 42,
) -> Path:
    """Assemble strict -9, leakage-free v2.1 multi-source curated dataset."""
    output_root.mkdir(parents=True, exist_ok=True)
    img_out_dir = output_root / "images"
    seg_out_dir = output_root / "seg_masks"
    box_out_dir = output_root / "box_masks"
    seg_grid = img_size // 4
    cam_grid = img_size // 8

    if chexmask_index is None:
        cm_cache = RAW_ROOT_V2 / "chexmask_nih" / "chexmask_index.jsonl"
        if cm_cache.exists():
            chexmask_index = {
                json.loads(l)["image_id"]: json.loads(l)
                for l in cm_cache.read_text(encoding="utf-8").splitlines()
                if l.strip()
            }
    if chexmask_vindr_index is None:
        cmv_cache = RAW_ROOT_V2 / "chexmask_vindr" / "chexmask_vindr_index.jsonl"
        if cmv_cache.exists():
            chexmask_vindr_index = {
                json.loads(l)["image_id"]: json.loads(l)
                for l in cmv_cache.read_text(encoding="utf-8").splitlines()
                if l.strip()
            }

    # Build External Exclusion Vault (GCS archived UAT + extra holdout dirs)
    vault_path = output_root / "exclusion_vault_hashes.json"
    vault = build_exclusion_vault(extra_dirs=exclude_dirs, gcs_prefixes=exclude_gcs_prefixes, vault_json_out=vault_path)
    vault_entries = vault["entries"]
    vault_md5_set = {e["md5"] for e in vault_entries}
    print(f"[EXCLUSION_VAULT] Armed with {len(vault_entries)} external evaluation hashes.", flush=True)

    raw_records: List[Dict[str, Any]] = []
    raw_records.extend(collect_local_tb_cohort_v2_1(max_train_per_class=max_local_per_class, seed=seed))
    raw_records.extend(collect_nih14_records_v2_1(RAW_ROOT_V2 / "nih14_subset" / "metadata.jsonl", chexmask_index=chexmask_index))
    raw_records.extend(collect_pediatric_records_v2_1(RAW_ROOT_V2 / "pediatric_subset" / "metadata.jsonl"))
    raw_records.extend(collect_montgomery_records_v2_1(montgomery_dir=montgomery_dir))

    if vindr_dir is not None:
        raw_records.extend(collect_vindr_cxr_records(vindr_dir, chexmask_vindr_index=chexmask_vindr_index))
    if tbx11k_dir is not None:
        raw_records.extend(collect_tbx11k_records(tbx11k_dir, seed=seed))
    if shenzhen_dir is not None:
        raw_records.extend(collect_shenzhen_records(shenzhen_dir))
    if belarus_dir is not None:
        raw_records.extend(collect_belarus_records(belarus_dir))
    if padchest_dir is not None:
        raw_records.extend(collect_padchest_records(padchest_dir, seed=seed))

    ieee_recs = _collect_ieee8023_records(max_records=max_ieee, seed=seed)
    for r in ieee_recs:
        c = r["targets"].get("TB_ACT_CONSOLIDATION", LABEL_UNANNOTATED)
        eff_r = r["targets"].get("PLEURA_EFFUSION_RIGHT", LABEL_UNANNOTATED)
        r["effusion_any"] = LABEL_NEGATIVE if eff_r == LABEL_NEGATIVE and c == LABEL_NEGATIVE else LABEL_UNANNOTATED
    raw_records.extend(ieee_recs)

    print(f"[CURATE_V2_1] Collected {len(raw_records)} candidate records. Deduplicating (MD5 + O(N) Multi-Band 256-bit dHash)...", flush=True)

    md5_to_cluster: Dict[str, int] = {}
    dhash_idx = _FastDHashIndex(hamming_thr=10, n_bands=16)
    processed_rows: List[Dict[str, Any]] = []
    exact_dups_removed = 0
    mirrored_clusters = 0
    vault_hits = 0

    for idx, rec in enumerate(raw_records):
        if idx > 0 and idx % 2500 == 0:
            print(f"[CURATE_V2_1] Processed {idx}/{len(raw_records)} records (kept={len(processed_rows)})...", flush=True)
        p = Path(rec["raw_path"])
        gray = _read_gray_u8(p)
        if gray is None:
            continue

        md5 = compute_md5(p)
        if md5 in md5_to_cluster:
            exact_dups_removed += 1
            continue

        dh = compute_dhash256(gray, horizontal_flip=False)
        dh_flip = compute_dhash256(gray, horizontal_flip=True)

        # Check Exclusion Vault on any train/val candidate
        vault_hit_reason = None
        if rec["preferred_split"] == "id_pool" and vault_entries:
            vault_hit_reason = _matches_exclusion_vault(md5, dh, vault_entries, vault_md5_set, hamming_thr=12)
            if vault_hit_reason is not None:
                vault_hits += 1

        matched_cluster = dhash_idx.find_match(dh)
        if matched_cluster is not None:
            mirrored_clusters += 1

        cid = matched_cluster if matched_cluster is not None else len(processed_rows)
        md5_to_cluster[md5] = cid
        if matched_cluster is None:
            dhash_idx.add(dh, dh_flip, cid)

        sample_id = f"{rec['source'].lower()}_{idx:06d}"
        curated_img_path = img_out_dir / f"{sample_id}.png"
        orig_h, orig_w = _save_letterboxed_png(gray, curated_img_path, size=img_size)

        seg_path_str = None
        if rec.get("seg_info"):
            seg_npz = seg_out_dir / f"{sample_id}.npz"
            if _build_v2_1_seg_npz(rec["seg_info"], seg_npz, mask_size=seg_grid):
                seg_path_str = str(seg_npz)

        box_path_str = None
        if rec.get("bboxes"):
            box_arr = np.zeros((len(PATHOLOGY_LABELS), cam_grid, cam_grid), dtype=np.float32)
            has_b = np.zeros(len(PATHOLOGY_LABELS), dtype=np.bool_)
            for b in rec["bboxes"]:
                lbl = b["label"]
                if lbl in PATHOLOGY_LABELS:
                    c_idx = PATHOLOGY_LABELS.index(lbl)
                    fw, fh = b.get("frame_wh", [orig_w, orig_h])
                    box_arr[c_idx] = np.maximum(
                        box_arr[c_idx],
                        _bbox_to_letterbox_mask(b["xywh"], orig_w=int(fw), orig_h=int(fh), grid_size=cam_grid),
                    )
                    has_b[c_idx] = True
            if np.any(has_b):
                box_npz = box_out_dir / f"{sample_id}.npz"
                box_npz.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(box_npz, box_masks=box_arr, has_box=has_b)
                box_path_str = str(box_npz)

        processed_rows.append(
            {
                "sample_id": sample_id,
                "image_path": str(curated_img_path),
                "seg_npz_path": seg_path_str,
                "box_npz_path": box_path_str,
                "source": rec["source"],
                "hospital_site": rec["hospital_site"],
                "preferred_split": "excluded_vault" if vault_hit_reason else rec["preferred_split"],
                "vault_hit_reason": vault_hit_reason,
                "patient_id": rec["patient_id"],
                "cluster_id": cid,
                "md5": md5,
                "dhash256": hex(dh),
                "hflip_dhash256": hex(dh_flip),
                "age_years": rec["age_years"],
                "sex": rec["sex"],
                "view_position": rec["view_position"],
                "targets": rec["targets"],
                "effusion_any": int(rec.get("effusion_any", LABEL_UNANNOTATED)),
            }
        )

    test_clusters = {r["cluster_id"] for r in processed_rows if r["preferred_split"] in ("local_test", "excluded_vault")}
    ood_clusters = {r["cluster_id"] for r in processed_rows if r["preferred_split"] == "ood_vault"}

    id_pool = [
        r
        for r in processed_rows
        if r["preferred_split"] == "id_pool" and r["cluster_id"] not in test_clusters and r["cluster_id"] not in ood_clusters
    ]

    if len(id_pool) >= 10:
        pids = [r["patient_id"] for r in id_pool]
        cids = [r["cluster_id"] for r in id_pool]
        strat = [1 if any(r["targets"][l] == LABEL_POSITIVE for l in PATHOLOGY_LABELS) else 0 for r in id_pool]
        folds = patient_grouped_stratified_kfold(pids, cids, strat, n_splits=5, random_state=seed)
        _, val_idx = folds[0]
        val_set = set(val_idx.tolist())
        for pos, r in enumerate(id_pool):
            r["split"] = "val" if pos in val_set else "train"

    for r in processed_rows:
        if "split" not in r:
            r["split"] = "excluded_leakage" if r["preferred_split"] in ("id_pool", "excluded_vault") else r["preferred_split"]

    manifest_path = output_root / "manifest_v2_1.jsonl"
    with manifest_path.open("w", encoding="utf-8") as fh:
        for r in processed_rows:
            fh.write(json.dumps(r) + "\n")

    split_counts = Counter(r["split"] for r in processed_rows)
    source_counts = Counter(r["source"] for r in processed_rows)
    key_stat_labels = (
        "TB_ACT_INFILTRATE",
        "TB_ACT_CAVITATION",
        "TB_ACT_MILIARY",
        "TB_ACT_HILAR_ADENOPATHY",
        "CA_MASS",
        "CA_SPN_NODULE",
        "AIR_HYPERINFLATION",
        "CARDIO_CARDIOMEGALY",
        "TB_INACT_FIBROSIS",
    )
    per_source_stats: Dict[str, Dict[str, Any]] = {}
    for src_name in sorted(source_counts.keys()):
        s_rows = [r for r in processed_rows if r["source"] == src_name]
        pos_map = {lbl: sum(1 for r in s_rows if int(r["targets"].get(lbl, -9)) == LABEL_POSITIVE) for lbl in key_stat_labels}
        per_source_stats[src_name] = {
            "total": len(s_rows),
            "train": sum(1 for r in s_rows if r["split"] == "train"),
            "val": sum(1 for r in s_rows if r["split"] == "val"),
            "with_boxes": sum(1 for r in s_rows if r.get("box_npz_path")),
            "with_seg": sum(1 for r in s_rows if r.get("seg_npz_path")),
            "positive_key_classes": {k: v for k, v in pos_map.items() if v > 0},
        }

    per_class_summary: Dict[str, Dict[str, Dict[str, int]]] = {}
    for sp in ("train", "val", "local_test", "ood_vault"):
        sp_rows = [r for r in processed_rows if r["split"] == sp]
        per_class_summary[sp] = {}
        for lbl in ALL_LABELS:
            c = Counter(int(r["targets"].get(lbl, LABEL_UNANNOTATED)) for r in sp_rows)
            per_class_summary[sp][lbl] = {"pos": c[1], "neg": c[0], "unc": c[-1], "unann": c[-9]}

    total_seg = sum(1 for r in processed_rows if r.get("seg_npz_path"))
    train_seg = sum(1 for r in processed_rows if r["split"] == "train" and r.get("seg_npz_path"))
    val_seg = sum(1 for r in processed_rows if r["split"] == "val" and r.get("seg_npz_path"))

    summary = {
        "manifest_path": str(manifest_path),
        "img_size": img_size,
        "total_curated_records": len(processed_rows),
        "exact_md5_dups_skipped": exact_dups_removed,
        "mirrored_or_near_linked_clusters": mirrored_clusters,
        "exclusion_vault_blocked": vault_hits,
        "split_counts": dict(split_counts),
        "source_counts": dict(source_counts),
        "per_source_stats": per_source_stats,
        "with_seg_masks": total_seg,
        "train_with_seg_masks": train_seg,
        "val_with_seg_masks": val_seg,
        "with_box_masks": sum(1 for r in processed_rows if r["box_npz_path"]),
        "per_class_counts": per_class_summary,
    }
    summary_path = output_root / "curation_summary_v2_1.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if backup_meta_dir is not None:
        backup_meta_dir.mkdir(parents=True, exist_ok=True)
        for src_f in (manifest_path, summary_path, vault_path):
            if src_f.exists():
                shutil.copy2(src_f, backup_meta_dir / src_f.name)
        print(f"[BACKUP_META] Synced manifest & summary -> {backup_meta_dir}", flush=True)

    print("\n=== PER-DATASET CURATION SUMMARY (v2.1) ===")
    for s_name, st in per_source_stats.items():
        print(
            f"  {s_name:22s} | total={st['total']:5d} (train={st['train']:5d}, val={st['val']:4d}, "
            f"boxes={st['with_boxes']:4d}, seg={st['with_seg']:4d}) | pos={st['positive_key_classes']}"
        )
    print("\n=== KEY LHI & SEG SUMMARY (v2.1) ===")
    print(f"  Anatomical Seg Masks: total={total_seg} | train={train_seg} | val={val_seg}")
    for lbl in (
        "TB_ACT_CAVITATION",
        "AIR_HYPERINFLATION",
        "TB_ACT_HILAR_ADENOPATHY",
        "CA_MASS",
        "CA_SPN_NODULE",
        "CARDIO_CARDIOMEGALY",
        "TB_INACT_FIBROSIS",
    ):
        tr_p = per_class_summary["train"][lbl]["pos"]
        va_p = per_class_summary["val"][lbl]["pos"]
        print(f"  {lbl:25s}: train_pos={tr_p:4d} | val_pos={va_p:4d}")

    if require_expert_data and source_counts.get("VinDr_CXR", 0) == 0 and source_counts.get("TBX11K", 0) == 0:
        raise RuntimeError(
            "ANTI-SILENT-SKIP GUARD: Kedua-dua dataset pakar VinDr_CXR dan TBX11K ialah 0! "
            "Sila sahkan KAGGLE_API_TOKEN / access_token / kaggle.json atau sediakan folder Drive sebelum latihan GPU."
        )
    if require_seg_masks and (total_seg < int(min_seg_masks) or val_seg < int(min_val_seg_masks)):
        raise RuntimeError(
            f"ANTI-ZERO-SEG GUARD: Bilangan topeng segmentasi tidak mencukupi "
            f"(total={total_seg} < {min_seg_masks} atau val={val_seg} < {min_val_seg_masks})! "
            "Hentikan sebelum latihan GPU supaya seg_mean_dice tidak menjadi null."
        )
    return manifest_path


def _main() -> None:
    parser = argparse.ArgumentParser(description="SPECTRA-LHI v2.1 Multi-Source Leakage-Free Dataset Curating")
    parser.add_argument("--l4-preset", action="store_true", help="NVIDIA L4 preset: img=512, CheXmask=120MB, NIH=6000, Ped=800, Local=2500, IEEE=600")
    parser.add_argument("--fetch-base", action="store_true", help="Fetch NIH14 + CheXmask + Pediatric + IEEE8023 + Montgomery")
    parser.add_argument("--output-dir", type=Path, default=CURATED_ROOT_V2_1)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--chexmask-mb", type=int, default=16)
    parser.add_argument("--nih-count", type=int, default=1600)
    parser.add_argument("--pediatric-count", type=int, default=240)
    parser.add_argument("--local-per-class", type=int, default=750)
    parser.add_argument("--ieee-count", type=int, default=320)
    parser.add_argument("--vindr-dir", type=Path, default=None)
    parser.add_argument("--tbx11k-dir", type=Path, default=None)
    parser.add_argument("--shenzhen-dir", type=Path, default=None)
    parser.add_argument("--belarus-dir", type=Path, default=None)
    parser.add_argument("--padchest-dir", type=Path, default=None)
    parser.add_argument("--montgomery-dir", type=Path, default=None)
    parser.add_argument("--auto-download", action="store_true", help="Attempt Kaggle resized-PNG + public HF PadChest-GR acquisition")
    parser.add_argument("--require-expert-data", action="store_true", help="Fail if both VinDr_CXR and TBX11K have 0 records (anti-silent-skip)")
    parser.add_argument("--require-seg-masks", action="store_true", help="Fail if total/val segmentation masks fall below minimum before GPU training")
    parser.add_argument("--min-seg-masks", type=int, default=100)
    parser.add_argument("--backup-meta-dir", type=Path, default=None, help="Copy manifest/summary/vault JSONs to persistent Drive dir")
    parser.add_argument("--exclude-dir", type=Path, action="append", default=[])
    parser.add_argument("--exclude-gcs-bucket", type=str, action="append", default=[])
    args = parser.parse_args()

    vindr_dir = args.vindr_dir
    tbx11k_dir = args.tbx11k_dir
    shenzhen_dir = args.shenzhen_dir
    belarus_dir = args.belarus_dir
    padchest_dir = args.padchest_dir
    montgomery_dir = args.montgomery_dir

    chexmask_mb = max(args.chexmask_mb, 120) if args.l4_preset else args.chexmask_mb
    nih_count = 6000 if (args.l4_preset and args.nih_count == 1600) else args.nih_count
    ped_count = 800 if (args.l4_preset and args.pediatric_count == 240) else args.pediatric_count
    local_cap = 2500 if (args.l4_preset and args.local_per_class == 750) else args.local_per_class
    ieee_count = 600 if (args.l4_preset and args.ieee_count == 320) else args.ieee_count
    img_size = 512 if (args.l4_preset and args.img_size == 512) else args.img_size

    k_env: Dict[str, str] = dict(os.environ)
    auth_mode: Optional[str] = None
    if args.auto_download:
        k_env, auth_mode = resolve_kaggle_auth_env(
            extra_search_dirs=(Path("/content"), Path("/content/drive/MyDrive"), Path("/content/drive/MyDrive/SPECTRA_DATASETS"))
        )
        print(f"[AUTO_DL] Kaggle auth mode detected: {auth_mode or 'NONE'}", flush=True)
        # Public Resized PNG Kaggle Datasets ONLY (no Accept Competition Rules required)
        kaggle_specs: List[Tuple[str, List[str], Path]] = [
            ("vindr", ["awsaf49/vinbigdata-512-image-dataset", "xhlulu/vinbigdata-chest-xray-resized-png-512x512"], RAW_ROOT_V2 / "vindr_images"),
            ("tbx11k", ["vbookshelf/tbx11k-simplified"], RAW_ROOT_V2 / "tbx11k"),
            ("shenzhen", ["raddar/tuberculosis-chest-xrays-shenzhen"], RAW_ROOT_V2 / "shenzhen"),
        ]
        for kind, slugs, dest_dir in kaggle_specs:
            cur_val = {"vindr": vindr_dir, "tbx11k": tbx11k_dir, "shenzhen": shenzhen_dir}[kind]
            if cur_val is not None and cur_val.exists() and any(cur_val.rglob("*.png")):
                continue
            if dest_dir.exists() and any(dest_dir.rglob("*.png")):
                if kind == "vindr":
                    vindr_dir = dest_dir
                elif kind == "tbx11k":
                    tbx11k_dir = dest_dir
                else:
                    shenzhen_dir = dest_dir
                continue
            if auth_mode is None:
                print(f"[AUTO_DL] Skipping Kaggle {kind} (no KAGGLE_API_TOKEN / access_token / kaggle.json found).", flush=True)
                continue
            for slug in slugs:
                try:
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    print(f"[AUTO_DL] Downloading public PNG dataset `{slug}` -> {dest_dir}...", flush=True)
                    subprocess.run(
                        ["kaggle", "datasets", "download", "-d", slug, "-p", str(dest_dir), "--unzip"],
                        env=k_env,
                        check=True,
                    )
                    if kind == "vindr":
                        vindr_dir = dest_dir
                    elif kind == "tbx11k":
                        tbx11k_dir = dest_dir
                    else:
                        shenzhen_dir = dest_dir
                    break
                except Exception as exc:
                    print(f"[AUTO_DL] Fallback/skip for `{slug}` ({exc})", flush=True)

        if padchest_dir is None or not padchest_dir.exists():
            pc_out = fetch_padchest_gr_hf_streaming(target_total=3200, normal_cap=900, img_size=img_size)
            if pc_out is not None:
                padchest_dir = pc_out

    chex_idx = None
    chex_vindr_idx = None
    if args.fetch_base or args.l4_preset:
        chex_idx = fetch_chexmask_nih_index(mb_limit=chexmask_mb, min_dice=0.84)
        chex_vindr_idx = fetch_chexmask_vindr_index(mb_limit=80 if args.l4_preset else 24, min_dice=0.86)
        if args.l4_preset:
            fetch_nih14_v2_1_streaming(target_total=nih_count, chexmask_index=chex_idx)
        else:
            fetch_nih14_stratified_subset(target_total=nih_count, chexmask_index=chex_idx)
        if chex_idx:
            try:
                supplement_nih_chexmask_studies(chex_idx, target_extra=450 if args.l4_preset else 200)
            except Exception as exc:
                print(f"[CheXmask+NIH] Supplement note ({exc})", flush=True)
        fetch_pediatric_pneumonia_subset(target_total=ped_count, use_hf_datasets=args.l4_preset)
        fetch_ieee8023_direct(max_records=ieee_count)
        fetch_montgomery_and_heart()

        mont_nlm_ready = (RAW_ROOT_V2 / "montgomery_nlm" / "MontgomerySet" / "CXR_png").exists()
        if args.auto_download and not mont_nlm_ready and montgomery_dir is None:
            mk_dir = RAW_ROOT_V2 / "montgomery_kaggle"
            if mk_dir.exists() and any(mk_dir.rglob("*.png")):
                montgomery_dir = mk_dir
            elif auth_mode is not None:
                for slug in ("raddar/tuberculosis-chest-xrays-montgomery", "nikhilpandey360/chest-xray-masks-and-labels"):
                    try:
                        mk_dir.mkdir(parents=True, exist_ok=True)
                        print(f"[AUTO_DL] Downloading public Montgomery masks `{slug}` -> {mk_dir}...", flush=True)
                        subprocess.run(
                            ["kaggle", "datasets", "download", "-d", slug, "-p", str(mk_dir), "--unzip"],
                            env=k_env,
                            check=True,
                        )
                        montgomery_dir = mk_dir
                        break
                    except Exception as exc:
                        print(f"[AUTO_DL] Montgomery fallback `{slug}` ({exc})", flush=True)

    assemble_curated_dataset_v2_1(
        output_root=args.output_dir,
        img_size=img_size,
        max_local_per_class=local_cap,
        max_ieee=ieee_count,
        vindr_dir=vindr_dir,
        tbx11k_dir=tbx11k_dir,
        shenzhen_dir=shenzhen_dir,
        belarus_dir=belarus_dir,
        padchest_dir=padchest_dir,
        montgomery_dir=montgomery_dir,
        exclude_dirs=args.exclude_dir,
        exclude_gcs_prefixes=args.exclude_gcs_bucket,
        chexmask_index=chex_idx,
        chexmask_vindr_index=chex_vindr_idx,
        require_expert_data=bool(args.require_expert_data),
        require_seg_masks=bool(args.require_seg_masks),
        min_seg_masks=int(args.min_seg_masks),
        backup_meta_dir=args.backup_meta_dir,
    )


if __name__ == "__main__":
    _main()
