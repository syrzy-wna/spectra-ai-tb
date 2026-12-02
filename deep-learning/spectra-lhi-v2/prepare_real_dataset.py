"""Multi-Source Real Clinical CXR Acquisition, Harmonization & Leakage-Free Curation."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
import json
from pathlib import Path
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

if __package__ in (None, ""):
    import importlib.util

    _pkg_dir = Path(__file__).resolve().parent
    _spec = importlib.util.spec_from_file_location(
        "spectra_lhi_v2",
        str(_pkg_dir / "__init__.py"),
        submodule_search_locations=[str(_pkg_dir)],
    )
    if _spec and _spec.loader and "spectra_lhi_v2" not in sys.modules:
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules["spectra_lhi_v2"] = _mod
        _spec.loader.exec_module(_mod)
    __package__ = "spectra_lhi_v2"

from .dataset_curate import (
    compute_dhash256,
    compute_md5,
    patient_grouped_stratified_kfold,
)
from .dicom_windowing_and_cr_restore import letterbox_1to1
from .ontology_v2 import (
    ALL_LABELS,
    LABEL_NEGATIVE,
    LABEL_POSITIVE,
    LABEL_UNANNOTATED,
    LABEL_UNCERTAIN,
    PATHOLOGY_LABELS,
    QA_LABELS,
    SEG_ANATOMICAL_MASKS,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
V2_ROOT = Path(__file__).resolve().parent
RAW_ROOT = V2_ROOT / "raw_datasets"
CURATED_ROOT = V2_ROOT / "data_curated"

NIH_IDX_TO_NAME: Tuple[str, ...] = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Emphysema",
    "Fibrosis",
    "Hernia",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pleural_Thickening",
    "Pneumonia",
    "Pneumothorax",
)

NIH_LABEL_MAP: Dict[str, str] = {
    "Infiltration": "TB_ACT_INFILTRATE",
    "Consolidation": "TB_ACT_CONSOLIDATION",
    "Pneumonia": "TB_ACT_CONSOLIDATION",
    "Nodule": "CA_SPN_NODULE",
    "Mass": "CA_MASS",
    "Pneumothorax": "CRIT_PNEUMOTHORAX",
    "Cardiomegaly": "CARDIO_CARDIOMEGALY",
    "Emphysema": "AIR_HYPERINFLATION",
    "Fibrosis": "TB_INACT_FIBROSIS",
}


def fetch_chexmask_nih_index(mb_limit: int = 16, min_dice: float = 0.84) -> Dict[str, Dict[str, Any]]:
    """Download/cache a slice (or full stream) of PhysioNet CheXmask RLE lung+heart annotations for NIH ChestX-ray14."""
    out_dir = RAW_ROOT / "chexmask_nih"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_file = out_dir / "chexmask_index.jsonl"
    meta_file = out_dir / "chexmask_meta.json"

    cached_mb = 0
    if meta_file.exists():
        try:
            cached_mb = int(json.loads(meta_file.read_text(encoding="utf-8")).get("mb_limit", 0))
        except Exception:
            cached_mb = 0
    elif cache_file.exists() and cache_file.stat().st_size > 100_000:
        cached_mb = 16

    if cache_file.exists() and cache_file.stat().st_size > 100_000 and cached_mb >= int(mb_limit):
        idx_map: Dict[str, Dict[str, Any]] = {}
        for line in cache_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                idx_map[rec["image_id"]] = rec
        print(f"[CheXmask] Using cached index ({cached_mb}MB): {len(idx_map)} NIH anatomical masks (Dice>={min_dice}).")
        return idx_map

    url = "https://physionet.org/files/chexmask-cxr-segmentation-data/0.4/OriginalResolution/ChestX-Ray8.csv"
    chunk_bytes = 4_000_000
    n_chunks = max(1, (int(mb_limit) + 3) // 4)
    ranges = [(i * chunk_bytes, (i + 1) * chunk_bytes - 1) for i in range(n_chunks)]

    def _fetch_range(ab: Tuple[int, int]) -> bytes:
        a, b = ab
        req = urllib.request.Request(
            url,
            headers={"Range": f"bytes={a}-{b}", "User-Agent": "Mozilla/5.0 spectra-lhi"},
        )
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 416:
                return b""
            raise

    print(f"[CheXmask] Streaming up to {mb_limit} MB ({n_chunks} Range chunks) of PhysioNet ChestX-Ray8.csv...")
    with ThreadPoolExecutor(max_workers=4) as ex:
        raw_parts = [p for p in ex.map(_fetch_range, ranges) if p]
    text = b"".join(raw_parts).decode("utf-8", errors="ignore")
    lines = text.splitlines()
    if len(lines) < 3:
        return {}

    header = lines[0]
    valid_lines = [header] + [ln for ln in lines[1:-1] if re.match(r"^\d{8}_\d{3}\.png,", ln)]
    reader = csv.DictReader(io.StringIO("\n".join(valid_lines)))
    idx_map = {}
    with cache_file.open("w", encoding="utf-8") as fh:
        for row in reader:
            try:
                dice = float(row.get("Dice RCA (Mean)") or 0.0)
                if dice < min_dice:
                    continue
                img_id = Path(str(row["Image Index"]).strip()).stem
                rec = {
                    "image_id": img_id,
                    "dice": round(dice, 4),
                    "h": int(row["Height"]),
                    "w": int(row["Width"]),
                    "rl": str(row.get("Right Lung") or ""),
                    "ll": str(row.get("Left Lung") or ""),
                    "heart": str(row.get("Heart") or ""),
                }
                if rec["rl"] and rec["ll"] and rec["heart"]:
                    idx_map[img_id] = rec
                    fh.write(json.dumps(rec) + "\n")
            except Exception:
                continue
    meta_file.write_text(json.dumps({"mb_limit": int(mb_limit), "min_dice": min_dice, "count": len(idx_map)}), encoding="utf-8")
    print(f"[CheXmask] Indexed {len(idx_map)} high-quality anatomical masks (Dice>={min_dice}).")
    return idx_map


def _empty_targets(default_val: int = LABEL_UNANNOTATED) -> Dict[str, int]:
    return {lbl: default_val for lbl in ALL_LABELS}


def _save_letterboxed_png(arr_gray_u8: np.ndarray, out_path: Path, size: int = 384) -> Tuple[int, int]:
    """Save 1:1 letterboxed uint8 grayscale image while returning original (H, W)."""
    orig_h, orig_w = arr_gray_u8.shape[:2]
    lb = letterbox_1to1(arr_gray_u8, target_size=size, pad_value=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), lb)
    return orig_h, orig_w


def _bbox_to_letterbox_mask(
    bbox_xywh: Sequence[float],
    orig_w: int,
    orig_h: int,
    grid_size: int = 48,
) -> np.ndarray:
    """Convert original `(x, y, w, h)` box into `(grid_size, grid_size)` letterbox mask."""
    mask = np.zeros((grid_size, grid_size), dtype=np.float32)
    if orig_w <= 0 or orig_h <= 0:
        return mask

    bx, by, bw, bh = [float(v) for v in bbox_xywh]
    scale = float(grid_size) / float(max(orig_h, orig_w))
    new_h = orig_h * scale
    new_w = orig_w * scale
    pad_y = (grid_size - new_h) * 0.5
    pad_x = (grid_size - new_w) * 0.5

    x0 = max(0, min(grid_size - 1, int(np.floor(bx * scale + pad_x))))
    y0 = max(0, min(grid_size - 1, int(np.floor(by * scale + pad_y))))
    x1 = max(x0 + 1, min(grid_size, int(np.ceil((bx + bw) * scale + pad_x))))
    y1 = max(y0 + 1, min(grid_size, int(np.ceil((by + bh) * scale + pad_y))))
    mask[y0:y1, x0:x1] = 1.0
    return mask


def fetch_nih14_stratified_subset(
    target_total: int = 1600,
    seed: int = 42,
    chexmask_index: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Fetch balanced multi-pathology NIH ChestX-ray14 subset + BBoxes + CheXmask overlap via datasets-server."""
    out_dir = RAW_ROOT / "nih14_subset"
    img_dir = out_dir / "images"
    meta_file = out_dir / "metadata.jsonl"
    img_dir.mkdir(parents=True, exist_ok=True)

    existing_rows: List[Dict[str, Any]] = []
    if meta_file.exists():
        for line in meta_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                existing_rows.append(json.loads(line))
        if len(existing_rows) >= int(target_total * 0.85):
            print(f"[NIH14] Using cached subset: {len(existing_rows)} records.")
            return meta_file

    # Poll test evenly (for official BBox_List_2017) + CheXmask window (00024736..00028171) + train evenly
    offsets: List[Tuple[str, int]] = []
    for off in range(0, 25500, 650):  # ~40 test slices
        offsets.append(("test", off))
    for off in range(20000, 22700, 450):  # dense CheXmask window in test
        if ("test", off) not in offsets:
            offsets.append(("test", off))
    for off in range(0, 74000, 5000):  # 15 early train slices
        offsets.append(("train", off))
    for off in range(75200, 83200, 500):  # 16 dense CheXmask window slices in train
        offsets.append(("train", off))

    candidate_rows: List[Dict[str, Any]] = []

    def _fetch_chunk(split: str, offset: int) -> List[Dict[str, Any]]:
        url = (
            f"https://datasets-server.huggingface.co/rows?"
            f"dataset=timm%2Fnih-chest-xray-14&config=default&split={split}&offset={offset}&length=100"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 spectra-lhi"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        out = []
        for item in payload.get("rows", []):
            row = dict(item["row"])
            row["_hf_split"] = split
            out.append(row)
        return out

    print(f"[NIH14] Polling {len(offsets)} stratified metadata slices (~{len(offsets)*100} candidate studies)...")
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_fetch_chunk, sp, off): (sp, off) for sp, off in offsets}
        for fut in as_completed(futs):
            try:
                candidate_rows.extend(fut.result())
            except Exception as exc:
                print(f"[NIH14] Chunk warn {futs[fut]}: {exc}")

    # Stratified selection balancing bounding boxes, CheXmask seg overlap, and rare diseases
    rng = np.random.default_rng(seed)
    rng.shuffle(candidate_rows)
    chex_ids = set(chexmask_index.keys()) if chexmask_index else set()

    selected: List[Dict[str, Any]] = []
    seen_ids = set()
    quotas: Dict[str, int] = {
        "Pneumothorax": 180,
        "Cardiomegaly": 200,
        "Effusion": 280,
        "Consolidation": 160,
        "Pneumonia": 120,
        "Nodule": 180,
        "Mass": 160,
        "Emphysema": 130,
        "Fibrosis": 130,
        "Infiltration": 200,
        "No Finding": 360,
    }
    counts: Dict[str, int] = {k: 0 for k in quotas}

    # Pass 1: Keep all rows with BBox_List_2017 annotations first
    for r in candidate_rows:
        img_id = str(r.get("image_id", ""))
        if not img_id or img_id in seen_ids:
            continue
        if r.get("bboxes"):
            selected.append(r)
            seen_ids.add(img_id)
            for lbl in (r.get("label_names") or ["No Finding"]):
                if lbl in counts:
                    counts[lbl] += 1

    # Pass 2: Prioritize rows matched in PhysioNet CheXmask (up to 320 high-value seg studies)
    chex_kept = 0
    for r in candidate_rows:
        if len(selected) >= target_total or chex_kept >= 320:
            break
        img_id = str(r.get("image_id", ""))
        if not img_id or img_id in seen_ids or img_id not in chex_ids:
            continue
        selected.append(r)
        seen_ids.add(img_id)
        chex_kept += 1
        for lbl in (r.get("label_names") or ["No Finding"]):
            if lbl in counts:
                counts[lbl] += 1

    # Pass 3: Fill remaining disease class quotas
    for r in candidate_rows:
        if len(selected) >= target_total:
            break
        img_id = str(r.get("image_id", ""))
        if not img_id or img_id in seen_ids:
            continue
        lbls = r.get("label_names") or ["No Finding"]
        needed = any(counts.get(l, 9999) < quotas.get(l, 0) for l in lbls)
        if needed:
            selected.append(r)
            seen_ids.add(img_id)
            for l in lbls:
                if l in counts:
                    counts[l] += 1

    print(f"[NIH14] Selected {len(selected)} studies (chexmask_overlap={chex_kept}); counts={counts}. Downloading JPEGs...")

    def _download_one(r: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        img_id = str(r["image_id"])
        img_obj = r.get("image") or {}
        src = img_obj.get("src") if isinstance(img_obj, dict) else None
        if not src:
            return None
        dest = img_dir / f"{img_id}.jpg"
        if not dest.exists() or dest.stat().st_size < 1000:
            req = urllib.request.Request(src, headers={"User-Agent": "Mozilla/5.0 spectra-lhi"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                dest.write_bytes(resp.read())
        rec = dict(r)
        rec["img_w"] = int(img_obj.get("width") or 1024)
        rec["img_h"] = int(img_obj.get("height") or 1024)
        rec.pop("image", None)
        rec["local_path"] = str(dest)
        return rec

    saved_records: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_download_one, r) for r in selected]
        for fut in as_completed(futs):
            try:
                res = fut.result()
                if res is not None:
                    saved_records.append(res)
            except Exception:
                pass

    with meta_file.open("w", encoding="utf-8") as fh:
        for rec in saved_records:
            fh.write(json.dumps(rec) + "\n")
    print(f"[NIH14] Saved {len(saved_records)} images + metadata to {meta_file}")
    return meta_file


def _normalize_hf_bboxes(raw_boxes: Any) -> List[Dict[str, Any]]:
    """Normalize HuggingFace BBox field (list-of-dicts or Parquet dict-of-lists) into clean JSON records."""
    if not raw_boxes:
        return []
    out: List[Dict[str, Any]] = []
    if isinstance(raw_boxes, list):
        for item in raw_boxes:
            if not isinstance(item, Mapping):
                continue
            clean = {k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in item.items()}
            out.append(clean)
        return out
    if isinstance(raw_boxes, Mapping):
        keys = list(raw_boxes.keys())
        if not keys:
            return []
        lengths = [len(raw_boxes[k]) for k in keys if isinstance(raw_boxes[k], (list, tuple))]
        n = min(lengths) if lengths else 0
        for i in range(n):
            item: Dict[str, Any] = {}
            for k in keys:
                seq = raw_boxes[k]
                if isinstance(seq, (list, tuple)) and i < len(seq):
                    v = seq[i]
                    item[k] = list(v) if isinstance(v, (list, tuple)) else v
            out.append(item)
    return out


def fetch_nih14_hf_streaming(
    target_total: int = 6000,
    seed: int = 42,
    chexmask_index: Optional[Mapping[str, Any]] = None,
) -> Path:
    """High-volume Colab streaming acquisition via HuggingFace `datasets` for `timm/nih-chest-xray-14`."""
    out_dir = RAW_ROOT / "nih14_subset"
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
        if len(saved_records) >= int(target_total * 0.9):
            print(f"[NIH14-HF] Using cached subset: {len(saved_records)} records.")
            return meta_file

    try:
        from datasets import load_dataset
    except Exception as exc:
        print(f"[NIH14-HF] `datasets` unavailable ({exc}); falling back to datasets-server API.")
        return fetch_nih14_stratified_subset(target_total=target_total, seed=seed, chexmask_index=chexmask_index)

    scale = max(1.0, float(target_total) / 1600.0)
    quotas: Dict[str, int] = {
        "Pneumothorax": int(180 * scale),
        "Cardiomegaly": int(200 * scale),
        "Effusion": int(280 * scale),
        "Consolidation": int(160 * scale),
        "Pneumonia": int(120 * scale),
        "Nodule": int(180 * scale),
        "Mass": int(160 * scale),
        "Emphysema": int(130 * scale),
        "Fibrosis": int(130 * scale),
        "Infiltration": int(200 * scale),
        "No Finding": int(420 * scale),
    }
    counts: Dict[str, int] = {k: 0 for k in quotas}
    chex_ids = set(chexmask_index.keys()) if chexmask_index else set()
    chex_kept = 0
    chex_cap = max(800, target_total // 2)
    for r in saved_records:
        for l in (r.get("label_names") or ["No Finding"]):
            if l in counts:
                counts[l] += 1
        if str(r.get("image_id", "")) in chex_ids:
            chex_kept += 1

    print(
        f"[NIH14-HF] Streaming `timm/nih-chest-xray-14` via HuggingFace (target={target_total}, existing={len(saved_records)})...",
        flush=True,
    )
    split_plans = [
        ("test", min(target_total, max(1600, int(target_total * 0.55))), min(25596, max(8000, target_total * 3))),
        ("train", target_total, max(10000, target_total * 3)),
    ]

    try:
        for sp, phase_cap, max_scan in split_plans:
            if len(saved_records) >= target_total:
                break
            ds = load_dataset("timm/nih-chest-xray-14", split=sp, streaming=True)
            for scanned, row in enumerate(ds, 1):
                if len(saved_records) >= phase_cap or scanned > max_scan:
                    break
                img_id = str(row.get("image_id") or "").strip()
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
                quota_hit = any(counts.get(l, 999999) < quotas.get(l, 0) for l in lbl_names)
                if not (is_bbox or is_chex or quota_hit):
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
                    print(
                        f"[NIH14-HF:{sp}] scanned={scanned} kept={len(saved_records)}/{target_total} chexmask={chex_kept}",
                        flush=True,
                    )
    except Exception as exc:
        print(f"[NIH14-HF] Streaming interrupted ({exc}); saving {len(saved_records)} partial records...")
        if len(saved_records) < 200:
            return fetch_nih14_stratified_subset(target_total=target_total, seed=seed, chexmask_index=chexmask_index)

    with meta_file.open("w", encoding="utf-8") as fh:
        for rec in saved_records:
            fh.write(json.dumps(rec) + "\n")
    print(f"[NIH14-HF] Saved {len(saved_records)} studies (chexmask_overlap={chex_kept}) -> {meta_file}")
    return meta_file


def fetch_montgomery_and_heart(timeout_sec: int = 45) -> bool:
    """Download NLM Montgomery PA CXR set + Zenodo 8108809 heart masks safely with non-fatal timeout guard."""
    heart_dir = RAW_ROOT / "montgomery_heart_masks"
    heart_zip = RAW_ROOT / "masksheart.zip"
    if not (heart_dir.exists() and any(heart_dir.rglob("*.png"))):
        try:
            url_heart = "https://zenodo.org/records/8108809/files/masksheart.zip?download=1"
            req = urllib.request.Request(url_heart, headers={"User-Agent": "curl/8.0 spectra-lhi"})
            print("[Montgomery] Downloading Zenodo heart masks (~2.1 MB)...", flush=True)
            with urllib.request.urlopen(req, timeout=timeout_sec) as r:
                heart_zip.parent.mkdir(parents=True, exist_ok=True)
                heart_zip.write_bytes(r.read())
            heart_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(heart_zip, "r") as zf:
                zf.extractall(heart_dir)
            print(f"[Montgomery] Heart masks extracted to {heart_dir}", flush=True)
        except Exception as exc:
            print(f"[Montgomery] Zenodo heart mask download skipped cleanly ({exc}).", flush=True)

    mont_zip = RAW_ROOT / "NLM-MontgomeryCXRSet.zip"
    mont_base = RAW_ROOT / "montgomery_nlm" / "MontgomerySet" / "CXR_png"
    if mont_base.exists() or (mont_zip.exists() and mont_zip.stat().st_size > 500_000_000):
        print("[Montgomery] NLM Montgomery archive/directory already ready.")
        return True

    part_zip = RAW_ROOT / "NLM-MontgomeryCXRSet.zip.part"
    url_mont = "https://openi.nlm.nih.gov/imgs/collections/NLM-MontgomeryCXRSet.zip"
    try:
        print("[Montgomery] Streaming NLM-MontgomeryCXRSet.zip (~540 MB) from OpenI...", flush=True)
        req = urllib.request.Request(url_mont, headers={"User-Agent": "Mozilla/5.0 spectra-lhi"})
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            part_zip.parent.mkdir(parents=True, exist_ok=True)
            downloaded = 0
            with part_zip.open("wb") as fh:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
                    downloaded += len(chunk)
                    if downloaded % (64 * 1024 * 1024) == 0:
                        print(f"[Montgomery] Downloaded {downloaded // (1024*1024)} MB...", flush=True)
        if part_zip.stat().st_size > 500_000_000:
            part_zip.replace(mont_zip)
            print(f"[Montgomery] Saved {mont_zip} cleanly ({downloaded // (1024*1024)} MB).")
            return True
        print("[Montgomery] Downloaded file smaller than expected; skipping extract.")
        return False
    except Exception as exc:
        print(f"[Montgomery] OpenI download skipped cleanly ({exc}); continuing with NIH/CheXmask/Local/Pediatric/IEEE.")
        if part_zip.exists():
            part_zip.unlink(missing_ok=True)
        return False


def supplement_nih_chexmask_studies(
    chexmask_index: Mapping[str, Any],
    target_extra: int = 240,
) -> int:
    """Politely fetch NIH14 studies overlapping PhysioNet CheXmask (rate-limit safe)."""
    out_dir = RAW_ROOT / "nih14_subset"
    img_dir = out_dir / "images"
    meta_file = out_dir / "metadata.jsonl"
    existing: List[Dict[str, Any]] = []
    seen_ids = set()
    if meta_file.exists():
        for line in meta_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                existing.append(r)
                seen_ids.add(str(r.get("image_id", "")))

    chex_ids = set(chexmask_index.keys())
    already_chex = sum(1 for r in existing if str(r.get("image_id", "")) in chex_ids)
    if already_chex >= target_extra:
        print(f"[CheXmask+NIH] Already have {already_chex} overlapping studies.")
        return 0

    def _poll_polite(split: str, offset: int) -> List[Dict[str, Any]]:
        url = (
            f"https://datasets-server.huggingface.co/rows?"
            f"dataset=timm%2Fnih-chest-xray-14&config=default&split={split}&offset={offset}&length=100"
        )
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 spectra-lhi"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                out = []
                for item in payload.get("rows", []):
                    row = dict(item["row"])
                    row["_hf_split"] = split
                    out.append(row)
                return out
            except Exception as exc:
                wait_s = 0.8 * (attempt + 1)
                if attempt == 3:
                    print(f"[CheXmask+NIH] skip ({split}, {offset}): {exc}")
                time.sleep(wait_s)
        return []

    # Probe exact range 00024736..00028171 (train 74800..83600 + test 19800..22700) sequentially/politely
    candidates: List[Dict[str, Any]] = []
    needed = target_extra - already_chex
    probe_slices: List[Tuple[str, int]] = [
        ("test", off) for off in range(19800, 22700, 200)
    ] + [
        ("train", off) for off in range(74800, 83600, 300)
    ]
    for sp, off in probe_slices:
        rows = _poll_polite(sp, off)
        for r in rows:
            img_id = str(r.get("image_id", ""))
            if img_id in chex_ids and img_id not in seen_ids:
                candidates.append(r)
                seen_ids.add(img_id)
        if len(candidates) >= needed:
            break
        time.sleep(0.25)

    to_dl = candidates[:needed]
    print(f"[CheXmask+NIH] Matched {len(to_dl)} new NIH+CheXmask studies. Downloading JPEGs...")

    def _dl_one(r: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        img_id = str(r["image_id"])
        img_obj = r.get("image") or {}
        src = img_obj.get("src") if isinstance(img_obj, dict) else None
        if not src:
            return None
        dest = img_dir / f"{img_id}.jpg"
        try:
            if not dest.exists() or dest.stat().st_size < 1000:
                req = urllib.request.Request(src, headers={"User-Agent": "Mozilla/5.0 spectra-lhi"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    dest.write_bytes(resp.read())
            rec = dict(r)
            rec["img_w"] = int(img_obj.get("width") or 1024)
            rec["img_h"] = int(img_obj.get("height") or 1024)
            rec.pop("image", None)
            rec["local_path"] = str(dest)
            return rec
        except Exception:
            return None

    added: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_dl_one, to_dl):
            if res is not None:
                added.append(res)

    if added:
        with meta_file.open("a", encoding="utf-8") as fh:
            for rec in added:
                fh.write(json.dumps(rec) + "\n")
    print(f"[CheXmask+NIH] Added {len(added)} CheXmask-annotated NIH studies!")
    return len(added)


def _collect_local_tb_cohort(max_train_per_class: int = 750, seed: int = 42) -> List[Dict[str, Any]]:
    """Collect deduplicated Local Normal + TB cohort plus Local_Test_Benchmark."""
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
                    for lbl in PATHOLOGY_LABELS:
                        targets[lbl] = LABEL_NEGATIVE
                    for q_lbl in QA_LABELS:
                        targets[q_lbl] = LABEL_NEGATIVE
                else:
                    # Strictly mark TB infiltrate positive and keep unknown co-pathologies as -9
                    targets["TB_ACT_INFILTRATE"] = LABEL_POSITIVE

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
                        "bboxes": [],
                        "seg_info": None,
                    }
                )
    return records


def _collect_nih14_records(
    nih_meta: Path,
    chexmask_index: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Map NIH ChestX-ray14 multi-label records, BBoxes & CheXmask seg onto 4-state v2 ontology."""
    if not nih_meta.exists():
        return []
    chex_map = chexmask_index or {}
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
        for lbl in nih_covered:
            targets[lbl] = LABEL_NEGATIVE

        for nih_lbl, v2_lbl in NIH_LABEL_MAP.items():
            if nih_lbl in label_names:
                targets[v2_lbl] = LABEL_POSITIVE

        # BBox_List_2017 coordinates are defined in the 1024x1024 PNG pixel frame, not raw PACS DICOM dims
        box_frame_w = float(r.get("img_w") or 1024.0)
        mapped_boxes: List[Dict[str, Any]] = []
        effusion_sides: set[str] = set()

        for b in bboxes:
            raw_lbl = b.get("label", "")
            if isinstance(raw_lbl, int) and 0 <= raw_lbl < len(NIH_IDX_TO_NAME):
                b_lbl = NIH_IDX_TO_NAME[raw_lbl]
            else:
                b_lbl = str(raw_lbl)
            if "bbox" in b and isinstance(b["bbox"], (list, tuple)) and len(b["bbox"]) == 4:
                bx, by, bw, bh = [float(v) for v in b["bbox"]]
            else:
                bx = float(b.get("x", 0.0))
                by = float(b.get("y", 0.0))
                bw = float(b.get("w", 0.0))
                bh = float(b.get("h", 0.0))
            cx_norm = (bx + bw * 0.5) / max(box_frame_w, 1.0)
            if b_lbl == "Effusion":
                side = "PLEURA_EFFUSION_RIGHT" if cx_norm < 0.5 else "PLEURA_EFFUSION_LEFT"
                effusion_sides.add(side)
                mapped_boxes.append({"label": side, "xywh": [bx, by, bw, bh]})
            elif b_lbl in NIH_LABEL_MAP:
                mapped_boxes.append({"label": NIH_LABEL_MAP[b_lbl], "xywh": [bx, by, bw, bh]})

        if "Effusion" in label_names:
            if effusion_sides:
                for side in effusion_sides:
                    targets[side] = LABEL_POSITIVE
            else:
                targets["PLEURA_EFFUSION_RIGHT"] = LABEL_UNCERTAIN
                targets["PLEURA_EFFUSION_LEFT"] = LABEL_UNCERTAIN

        view = str(r.get("view_position") or "PA").upper()
        targets["QA_PORTABLE_AP_LOW_INSP"] = LABEL_POSITIVE if view == "AP" else LABEL_NEGATIVE

        img_id = str(r.get("image_id") or p.stem)
        chex_rec = chex_map.get(img_id)
        seg_info = {"chexmask": chex_rec} if chex_rec is not None else None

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
                "bboxes": mapped_boxes,
                "seg_info": seg_info,
            }
        )
    return records


def fetch_pediatric_pneumonia_subset(target_total: int = 240, use_hf_datasets: bool = False) -> Path:
    """Fetch balanced pediatric Normal + Pneumonia controls via HuggingFace (`datasets` streaming or `datasets-server`)."""
    out_dir = RAW_ROOT / "pediatric_subset"
    img_dir = out_dir / "images"
    meta_file = out_dir / "metadata.jsonl"
    img_dir.mkdir(parents=True, exist_ok=True)

    if meta_file.exists():
        rows = [json.loads(l) for l in meta_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(rows) >= int(target_total * 0.85):
            print(f"[Pediatric] Using cached subset: {len(rows)} records.")
            return meta_file

    per_cls = max(1, target_total // 2)
    if use_hf_datasets:
        try:
            from datasets import load_dataset

            print(f"[Pediatric-HF] Streaming `hf-vision/chest-xray-pneumonia` (target={target_total})...", flush=True)
            ds = load_dataset("hf-vision/chest-xray-pneumonia", split="train", streaming=True)
            saved_hf: List[Dict[str, Any]] = []
            c_norm = 0
            c_pneu = 0
            for ridx, row in enumerate(ds):
                lbl = int(row.get("label", -1))
                if lbl == 0 and c_norm >= per_cls:
                    continue
                if lbl == 1 and c_pneu >= per_cls:
                    continue
                if lbl not in (0, 1):
                    continue
                pil_img = row.get("image")
                if pil_img is None:
                    continue
                dest = img_dir / f"ped_{ridx:05d}.jpg"
                if not dest.exists() or dest.stat().st_size < 1000:
                    pil_img.convert("L").save(dest, format="JPEG", quality=92)
                saved_hf.append({"row_idx": ridx, "label": lbl, "local_path": str(dest)})
                if lbl == 0:
                    c_norm += 1
                else:
                    c_pneu += 1
                if c_norm >= per_cls and c_pneu >= per_cls:
                    break
            with meta_file.open("w", encoding="utf-8") as fh:
                for rec in saved_hf:
                    fh.write(json.dumps(rec) + "\n")
            print(f"[Pediatric-HF] Saved {len(saved_hf)} studies (normal={c_norm}, pneumonia={c_pneu}).")
            return meta_file
        except Exception as exc:
            print(f"[Pediatric-HF] Streaming fallback to datasets-server ({exc})...")

    # Sample evenly across train (0..5200) to capture both NORMAL (0) & PNEUMONIA (1)
    offsets = list(range(0, 5100, 350))
    candidates: List[Tuple[int, Dict[str, Any]]] = []

    def _fetch(off: int) -> List[Tuple[int, Dict[str, Any]]]:
        u = (
            f"https://datasets-server.huggingface.co/rows?"
            f"dataset=hf-vision%2Fchest-xray-pneumonia&config=default&split=train&offset={off}&length=100"
        )
        with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=15) as r:
            d = json.loads(r.read().decode())
        return [(item["row_idx"], item["row"]) for item in d.get("rows", [])]

    with ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_fetch, offsets):
            candidates.extend(res)

    norm_rows = [x for x in candidates if int(x[1].get("label", -1)) == 0][:per_cls]
    pneu_rows = [x for x in candidates if int(x[1].get("label", -1)) == 1][:per_cls]
    chosen = norm_rows + pneu_rows

    def _dl(item: Tuple[int, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        ridx, row = item
        src = (row.get("image") or {}).get("src")
        if not src:
            return None
        dest = img_dir / f"ped_{ridx:05d}.jpg"
        if not dest.exists() or dest.stat().st_size < 1000:
            with urllib.request.urlopen(urllib.request.Request(src, headers={"User-Agent": "Mozilla/5.0"}), timeout=15) as r:
                dest.write_bytes(r.read())
        return {"row_idx": ridx, "label": int(row["label"]), "local_path": str(dest)}

    saved: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_dl, chosen):
            if res is not None:
                saved.append(res)

    with meta_file.open("w", encoding="utf-8") as fh:
        for rec in saved:
            fh.write(json.dumps(rec) + "\n")
    print(f"[Pediatric] Saved {len(saved)} studies (normal={len(norm_rows)}, pneumonia={len(pneu_rows)}).")
    return meta_file


def _collect_pediatric_records(meta_file: Path) -> List[Dict[str, Any]]:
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
            for k in PATHOLOGY_LABELS:
                targets[k] = LABEL_NEGATIVE
        else:
            targets["TB_ACT_CONSOLIDATION"] = LABEL_POSITIVE
            targets["TB_ACT_INFILTRATE"] = LABEL_POSITIVE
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
                "bboxes": [],
                "seg_info": None,
            }
        )
    return records


def fetch_ieee8023_direct(max_records: int = 320, seed: int = 42) -> Path:
    """Fetch global multi-hospital IEEE8023 frontal CXRs directly via raw.githubusercontent.com."""
    repo = RAW_ROOT / "ieee8023_repo"
    img_dir = repo / "images"
    meta_dst = repo / "metadata.csv"
    img_dir.mkdir(parents=True, exist_ok=True)

    src_csv = RAW_ROOT / "ieee8023_metadata.csv"
    if not meta_dst.exists() and src_csv.exists():
        shutil.copy2(src_csv, meta_dst)
    if not meta_dst.exists():
        url_csv = "https://raw.githubusercontent.com/ieee8023/covid-chestxray-dataset/master/metadata.csv"
        with urllib.request.urlopen(urllib.request.Request(url_csv, headers={"User-Agent": "Mozilla/5.0"}), timeout=20) as r:
            meta_dst.write_bytes(r.read())

    df = pd.read_csv(meta_dst)
    df = df[(df["modality"] == "X-ray") & (df["view"].isin(["PA", "AP", "AP Supine"]))]
    df = df[df["finding"].notna() & (~df["finding"].astype(str).str.lower().str.contains("todo"))]
    if len(df) > max_records:
        df = df.sample(n=max_records, random_state=seed)

    fnames = [str(x).strip() for x in df["filename"].tolist() if str(x).strip()]
    base_url = "https://raw.githubusercontent.com/ieee8023/covid-chestxray-dataset/master/images/"

    def _dl(fname: str) -> int:
        dest = img_dir / fname
        if dest.exists() and dest.stat().st_size > 1000:
            return 1
        try:
            u = base_url + urllib.parse.quote(fname)
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=15) as r:
                dest.write_bytes(r.read())
            return 1
        except Exception:
            return 0

    with ThreadPoolExecutor(max_workers=8) as ex:
        ok = sum(ex.map(_dl, fnames))
    print(f"[IEEE8023] Direct frontal CXRs ready: {ok}/{len(fnames)} images in {img_dir}")
    return repo


def _collect_montgomery_records() -> List[Dict[str, Any]]:
    """Collect Montgomery PA CXRs + Manual Left/Right Lung Masks + Zenodo Heart Masks."""
    mont_zip = RAW_ROOT / "NLM-MontgomeryCXRSet.zip"
    mont_dir = RAW_ROOT / "montgomery_nlm"
    if mont_zip.exists() and mont_zip.stat().st_size > 500_000_000 and not (mont_dir / "MontgomerySet").exists():
        try:
            mont_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(mont_zip, "r") as zf:
                zf.extractall(mont_dir)
        except Exception as exc:
            print(f"[Montgomery] Zip extract skipped: {exc}")

    base = mont_dir / "MontgomerySet"
    if not (base / "CXR_png").exists():
        return []

    heart_dir = RAW_ROOT / "montgomery_heart_masks"
    heart_lookup = {p.name: p for p in heart_dir.rglob("*.png")} if heart_dir.exists() else {}

    records: List[Dict[str, Any]] = []
    for cxr_p in sorted((base / "CXR_png").glob("*.png")):
        stem = cxr_p.stem
        read_p = base / "ClinicalReadings" / f"{stem}.txt"
        l_mask = base / "ManualMask" / "leftMask" / cxr_p.name
        r_mask = base / "ManualMask" / "rightMask" / cxr_p.name
        h_mask = heart_lookup.get(cxr_p.name)

        sex = None
        age = None
        txt_lower = ""
        if read_p.exists():
            txt = read_p.read_text(encoding="utf-8", errors="ignore")
            txt_lower = txt.lower()
            m_sex = re.search(r"patient's sex:\s*([MF])", txt, re.IGNORECASE)
            m_age = re.search(r"patient's age:\s*(\d+)", txt, re.IGNORECASE)
            if m_sex:
                sex = m_sex.group(1).upper()
            if m_age:
                age = int(m_age.group(1))

        is_normal = "normal" in txt_lower or cxr_p.stem.endswith("_0")
        targets = _empty_targets(LABEL_UNANNOTATED)
        if is_normal:
            for lbl in PATHOLOGY_LABELS:
                targets[lbl] = LABEL_NEGATIVE
        else:
            targets["TB_ACT_INFILTRATE"] = LABEL_POSITIVE if any(k in txt_lower for k in ("infiltrat", "active", "tb", "tubercul", "opacit")) else LABEL_UNCERTAIN
            if "cavit" in txt_lower:
                targets["TB_ACT_CAVITATION"] = LABEL_POSITIVE
            if "effusion" in txt_lower or "blunting" in txt_lower:
                if "right" in txt_lower:
                    targets["PLEURA_EFFUSION_RIGHT"] = LABEL_POSITIVE
                if "left" in txt_lower:
                    targets["PLEURA_EFFUSION_LEFT"] = LABEL_POSITIVE
                if "right" not in txt_lower and "left" not in txt_lower:
                    targets["PLEURA_EFFUSION_RIGHT"] = LABEL_UNCERTAIN
                    targets["PLEURA_EFFUSION_LEFT"] = LABEL_UNCERTAIN
            if "fibro" in txt_lower or "scar" in txt_lower or "atelect" in txt_lower:
                targets["TB_INACT_FIBROSIS"] = LABEL_POSITIVE
            if "nodul" in txt_lower:
                targets["CA_SPN_NODULE"] = LABEL_POSITIVE
            if "calcif" in txt_lower:
                targets["TB_INACT_CALCIFICATION"] = LABEL_POSITIVE
            if "pneumothorax" in txt_lower:
                targets["CRIT_PNEUMOTHORAX"] = LABEL_POSITIVE

        targets["QA_PORTABLE_AP_LOW_INSP"] = LABEL_NEGATIVE  # Montgomery is PA erect

        seg_info = None
        if r_mask.exists() and l_mask.exists():
            seg_info = {
                "right_lung": str(r_mask),
                "left_lung": str(l_mask),
                "heart": str(h_mask) if h_mask is not None else None,
            }

        records.append(
            {
                "raw_path": cxr_p,
                "source": "Montgomery_NLM",
                "hospital_site": "Montgomery_USA",
                "preferred_split": "id_pool",
                "patient_id": f"mcu_{stem}",
                "age_years": age,
                "sex": sex,
                "view_position": "PA",
                "targets": targets,
                "bboxes": [],
                "seg_info": seg_info,
            }
        )
    return records


def _collect_ieee8023_records(max_records: int = 360, seed: int = 42) -> List[Dict[str, Any]]:
    """Collect global multi-hospital IEEE8023 CXRs (PA / AP / AP Supine) as Leave-Hospital-Out OOD."""
    repo = RAW_ROOT / "ieee8023_repo"
    meta_csv = repo / "metadata.csv"
    img_dir = repo / "images"
    if not meta_csv.exists() or not img_dir.exists():
        return []

    df = pd.read_csv(meta_csv)
    df = df[(df["modality"] == "X-ray") & (df["view"].isin(["PA", "AP", "AP Supine"]))]
    rng = np.random.default_rng(seed)
    records: List[Dict[str, Any]] = []

    for _, row in df.iterrows():
        fname = str(row.get("filename") or "").strip()
        p = img_dir / fname
        if not fname or not p.exists():
            continue
        finding = str(row.get("finding") or "").lower()
        if "todo" in finding or not finding:
            continue

        targets = _empty_targets(LABEL_UNANNOTATED)
        if "no finding" in finding:
            for lbl in PATHOLOGY_LABELS:
                targets[lbl] = LABEL_NEGATIVE
        else:
            if "tuberculosis" in finding:
                targets["TB_ACT_INFILTRATE"] = LABEL_POSITIVE
            if any(k in finding for k in ("pneumonia", "covid", "sars", "bacterial", "viral", "klebsiella", "streptococcus", "legionella", "aspergillosis")):
                targets["TB_ACT_CONSOLIDATION"] = LABEL_POSITIVE
                targets["TB_ACT_INFILTRATE"] = LABEL_POSITIVE

        view = str(row.get("view") or "PA").strip()
        targets["QA_PORTABLE_AP_LOW_INSP"] = LABEL_POSITIVE if view.startswith("AP") else LABEL_NEGATIVE

        site_raw = str(row.get("location") or "Global_Unknown")
        site_clean = re.sub(r"[^A-Za-z0-9]+", "_", site_raw)[:32] or "Global"
        age = row.get("age")
        age_int = int(float(age)) if pd.notna(age) else None
        sex = str(row.get("sex")).upper() if pd.notna(row.get("sex")) else None
        pid = str(row.get("patientid") or row.get("filename"))

        records.append(
            {
                "raw_path": p,
                "source": "IEEE8023_Global",
                "hospital_site": f"IEEE_{site_clean}",
                "preferred_split": "ood_vault",
                "patient_id": f"ieee_{pid}",
                "age_years": age_int,
                "sex": sex,
                "view_position": view,
                "targets": targets,
                "bboxes": [],
                "seg_info": None,
            }
        )

    if len(records) > max_records:
        idxs = rng.choice(len(records), size=max_records, replace=False)
        records = [records[i] for i in sorted(idxs)]
    return records


def _decode_chexmask_rle_bin(rle_str: str, orig_h: int, orig_w: int, mask_size: int = 96) -> Optional[np.ndarray]:
    if not rle_str:
        return None
    parts = [int(x) for x in rle_str.split()]
    if len(parts) < 2:
        return None
    flat = np.zeros(orig_h * orig_w, dtype=np.uint8)
    for st, ln in zip(parts[0::2], parts[1::2]):
        lo = max(0, st - 1)
        hi = min(flat.size, lo + ln)
        flat[lo:hi] = 255
    img_2d = flat.reshape((orig_h, orig_w), order="C")
    lb = letterbox_1to1(img_2d, target_size=mask_size, pad_value=0)
    return (lb > 127).astype(np.float32)


def _build_montgomery_6mask_npz(seg_info: Mapping[str, Any], out_npz: Path, mask_size: int = 96) -> None:
    """Build `(6, mask_size, mask_size)` float32 segmentation masks + `(6,)` channel validity."""
    masks = np.zeros((len(SEG_ANATOMICAL_MASKS), mask_size, mask_size), dtype=np.float32)
    ch_valid = np.zeros(len(SEG_ANATOMICAL_MASKS), dtype=np.bool_)

    if "chexmask" in seg_info and isinstance(seg_info["chexmask"], Mapping):
        cm = seg_info["chexmask"]
        oh, ow = int(cm["h"]), int(cm["w"])
        r_lung = _decode_chexmask_rle_bin(str(cm.get("rl") or ""), oh, ow, mask_size)
        l_lung = _decode_chexmask_rle_bin(str(cm.get("ll") or ""), oh, ow, mask_size)
        heart = _decode_chexmask_rle_bin(str(cm.get("heart") or ""), oh, ow, mask_size)
        if r_lung is not None:
            masks[0] = r_lung
            ch_valid[0] = True
        if l_lung is not None:
            masks[1] = l_lung
            ch_valid[1] = True
        if heart is not None:
            masks[2] = heart
            ch_valid[2] = True
        # Channels 3..5 (mediastinum, right/left costophrenic) remain unannotated (False) to prevent synthetic supervision
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_npz, masks=masks, channel_valid=ch_valid)
        return

    def _read_bin(path_str: Optional[str]) -> Optional[np.ndarray]:
        if not path_str:
            return None
        m = cv2.imread(path_str, cv2.IMREAD_GRAYSCALE)
        if m is None:
            return None
        lb = letterbox_1to1((m > 127).astype(np.uint8) * 255, target_size=mask_size, pad_value=0)
        return (lb > 127).astype(np.float32)

    r_lung = _read_bin(seg_info.get("right_lung"))
    l_lung = _read_bin(seg_info.get("left_lung"))
    heart = _read_bin(seg_info.get("heart"))

    if r_lung is not None:
        masks[0] = r_lung
        ch_valid[0] = True
    if l_lung is not None:
        masks[1] = l_lung
        ch_valid[1] = True
    if heart is not None:
        masks[2] = heart
        ch_valid[2] = True

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, masks=masks, channel_valid=ch_valid)


def assemble_curated_dataset(
    img_size: int = 256,
    max_local_per_class: int = 750,
    max_ieee: int = 320,
    seed: int = 42,
    chexmask_index: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Harvest all real cohorts, deduplicate across MD5/256-bit dHash, split & write manifest."""
    CURATED_ROOT.mkdir(parents=True, exist_ok=True)
    img_out_dir = CURATED_ROOT / "images"
    seg_out_dir = CURATED_ROOT / "seg_masks"
    box_out_dir = CURATED_ROOT / "box_masks"

    if chexmask_index is None:
        cm_cache = RAW_ROOT / "chexmask_nih" / "chexmask_index.jsonl"
        if cm_cache.exists():
            chexmask_index = {
                json.loads(l)["image_id"]: json.loads(l)
                for l in cm_cache.read_text(encoding="utf-8").splitlines()
                if l.strip()
            }

    raw_records: List[Dict[str, Any]] = []
    raw_records.extend(_collect_local_tb_cohort(max_train_per_class=max_local_per_class, seed=seed))
    raw_records.extend(_collect_nih14_records(RAW_ROOT / "nih14_subset" / "metadata.jsonl", chexmask_index=chexmask_index))
    raw_records.extend(_collect_pediatric_records(RAW_ROOT / "pediatric_subset" / "metadata.jsonl"))
    raw_records.extend(_collect_montgomery_records())
    raw_records.extend(_collect_ieee8023_records(max_records=max_ieee, seed=seed))

    print(f"[CURATE] Collected {len(raw_records)} raw candidate records across sources. Running 3-stage deduplication...")

    # Fast hash-bucket MD5 & 256-bit dHash dedup (linear/exact + near-dup window check)
    md5_to_cluster: Dict[str, int] = {}
    dhash_entries: List[Tuple[int, int, int]] = []  # (dhash, hflip_dhash, cluster_id)
    processed_rows: List[Dict[str, Any]] = []
    exact_dups_removed = 0
    mirrored_clusters = 0

    for idx, rec in enumerate(raw_records):
        p = Path(rec["raw_path"])
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue

        md5 = compute_md5(p)
        if md5 in md5_to_cluster:
            exact_dups_removed += 1
            continue

        dh = compute_dhash256(gray, horizontal_flip=False)
        dh_flip = compute_dhash256(gray, horizontal_flip=True)

        matched_cluster = None
        for prev_dh, prev_flip, prev_cid in dhash_entries:
            if (dh ^ prev_dh).bit_count() <= 10 or (dh ^ prev_flip).bit_count() <= 10:
                matched_cluster = prev_cid
                mirrored_clusters += 1
                break

        cid = matched_cluster if matched_cluster is not None else len(processed_rows)
        md5_to_cluster[md5] = cid
        if matched_cluster is None:
            dhash_entries.append((dh, dh_flip, cid))

        sample_id = f"{rec['source'].lower()}_{idx:05d}"
        curated_img_path = img_out_dir / f"{sample_id}.png"
        orig_h, orig_w = _save_letterboxed_png(gray, curated_img_path, size=img_size)

        seg_path_str = None
        if rec.get("seg_info"):
            seg_npz = seg_out_dir / f"{sample_id}.npz"
            _build_montgomery_6mask_npz(rec["seg_info"], seg_npz, mask_size=96)
            seg_path_str = str(seg_npz)

        box_path_str = None
        if rec.get("bboxes"):
            box_arr = np.zeros((len(PATHOLOGY_LABELS), 48, 48), dtype=np.float32)
            has_b = np.zeros(len(PATHOLOGY_LABELS), dtype=np.bool_)
            for b in rec["bboxes"]:
                lbl = b["label"]
                if lbl in PATHOLOGY_LABELS:
                    c_idx = PATHOLOGY_LABELS.index(lbl)
                    box_arr[c_idx] = np.maximum(
                        box_arr[c_idx],
                        _bbox_to_letterbox_mask(b["xywh"], orig_w=orig_w, orig_h=orig_h, grid_size=48),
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
                "preferred_split": rec["preferred_split"],
                "patient_id": rec["patient_id"],
                "cluster_id": cid,
                "age_years": rec["age_years"],
                "sex": rec["sex"],
                "view_position": rec["view_position"],
                "targets": rec["targets"],
            }
        )

    # Leakage-free grouping & split assignment:
    # Ensure any perceptual cluster shared with `local_test` or `ood_vault` stays strictly separated from train!
    test_clusters = {r["cluster_id"] for r in processed_rows if r["preferred_split"] == "local_test"}
    ood_clusters = {r["cluster_id"] for r in processed_rows if r["preferred_split"] == "ood_vault"}

    id_pool = [
        r for r in processed_rows
        if r["preferred_split"] == "id_pool" and r["cluster_id"] not in test_clusters and r["cluster_id"] not in ood_clusters
    ]

    if len(id_pool) >= 10:
        pids = [r["patient_id"] for r in id_pool]
        cids = [r["cluster_id"] for r in id_pool]
        strat = [
            1 if any(r["targets"][l] == LABEL_POSITIVE for l in PATHOLOGY_LABELS) else 0
            for r in id_pool
        ]
        folds = patient_grouped_stratified_kfold(pids, cids, strat, n_splits=5, random_state=seed)
        train_idx, val_idx = folds[0]
        train_set = set(train_idx.tolist())
        val_set = set(val_idx.tolist())
        for pos, r in enumerate(id_pool):
            r["split"] = "val" if pos in val_set else "train"

    for r in processed_rows:
        if "split" not in r:
            r["split"] = "excluded_leakage" if r["preferred_split"] == "id_pool" else r["preferred_split"]

    manifest_path = CURATED_ROOT / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as fh:
        for r in processed_rows:
            fh.write(json.dumps(r) + "\n")

    # Summary stats
    split_counts: Dict[str, int] = {}
    source_counts: Dict[str, int] = {}
    pos_counts: Dict[str, int] = {lbl: 0 for lbl in ALL_LABELS}
    seg_cnt = sum(1 for r in processed_rows if r["seg_npz_path"])
    box_cnt = sum(1 for r in processed_rows if r["box_npz_path"])

    for r in processed_rows:
        split_counts[r["split"]] = split_counts.get(r["split"], 0) + 1
        source_counts[r["source"]] = source_counts.get(r["source"], 0) + 1
        for lbl in ALL_LABELS:
            if r["targets"].get(lbl) == LABEL_POSITIVE:
                pos_counts[lbl] += 1

    summary = {
        "manifest_path": str(manifest_path),
        "total_curated_records": len(processed_rows),
        "exact_md5_dups_skipped": exact_dups_removed,
        "mirrored_or_near_linked_clusters": mirrored_clusters,
        "split_counts": split_counts,
        "source_counts": source_counts,
        "with_seg_masks": seg_cnt,
        "with_box_masks": box_cnt,
        "positive_label_counts": {k: v for k, v in pos_counts.items() if v > 0},
    }
    (CURATED_ROOT / "curation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return manifest_path


def _main() -> None:
    parser = argparse.ArgumentParser(description="Acquire & Curate Multi-Source Clinical CXR Dataset")
    parser.add_argument("--colab-preset", action="store_true", help="Colab Pro scale: CheXmask=120MB, NIH=6000, Pediatric=800, Local=3000, IEEE=600, img=384px, HF streaming + Montgomery")
    parser.add_argument("--fetch-nih", action="store_true", help="Fetch stratified NIH ChestX-ray14 + CheXmask + Pediatric + IEEE8023")
    parser.add_argument("--supplement-chexmask", type=int, default=0, help="Fetch extra CheXmask-overlapping NIH studies politely")
    parser.add_argument("--chexmask-mb", type=int, default=16, help="PhysioNet CheXmask CSV byte stream limit in MB")
    parser.add_argument("--nih-count", type=int, default=1600, help="Target NIH studies count")
    parser.add_argument("--pediatric-count", type=int, default=240, help="Target pediatric Normal/Pneumonia count")
    parser.add_argument("--ieee-count", type=int, default=320, help="Max IEEE8023 global OOD studies")
    parser.add_argument("--use-hf-datasets", action="store_true", help="Use HuggingFace `datasets` streaming for high-volume acquisition")
    parser.add_argument("--fetch-montgomery", action="store_true", help="Attempt NLM Montgomery + Zenodo heart mask download")
    parser.add_argument("--assemble", action="store_true", help="Deduplicate & assemble curated manifest")
    parser.add_argument("--local-per-class", type=int, default=750, help="Local TB/Normal cap per train split")
    parser.add_argument("--img-size", type=int, default=256, help="Letterboxed output image size")
    args = parser.parse_args()

    chexmask_mb = args.chexmask_mb
    nih_count = args.nih_count
    pediatric_count = args.pediatric_count
    local_per_class = args.local_per_class
    ieee_count = args.ieee_count
    img_size = args.img_size
    use_hf = bool(args.use_hf_datasets)
    fetch_mont = bool(args.fetch_montgomery)

    if args.colab_preset:
        chexmask_mb = max(chexmask_mb, 120)
        nih_count = 6000 if nih_count == 1600 else nih_count
        pediatric_count = 800 if pediatric_count == 240 else pediatric_count
        local_per_class = 3000 if local_per_class == 750 else local_per_class
        ieee_count = 600 if ieee_count == 320 else ieee_count
        img_size = 384 if img_size == 256 else img_size
        use_hf = True
        fetch_mont = True
        print(
            f"[COLAB_PRESET] chexmask_mb={chexmask_mb}, nih={nih_count}, ped={pediatric_count}, "
            f"local_cap={local_per_class}, ieee={ieee_count}, img={img_size}, hf_stream={use_hf}",
            flush=True,
        )

    chex_idx: Optional[Dict[str, Dict[str, Any]]] = None
    explicit_mode = args.fetch_nih or args.assemble or args.supplement_chexmask > 0 or args.colab_preset
    run_fetch = args.fetch_nih or args.colab_preset or not explicit_mode
    run_assemble = args.assemble or args.colab_preset or not explicit_mode

    if run_fetch or args.supplement_chexmask > 0:
        chex_idx = fetch_chexmask_nih_index(mb_limit=chexmask_mb, min_dice=0.84)
    if run_fetch:
        if use_hf:
            fetch_nih14_hf_streaming(target_total=nih_count, chexmask_index=chex_idx)
        else:
            fetch_nih14_stratified_subset(target_total=nih_count, chexmask_index=chex_idx)
        fetch_pediatric_pneumonia_subset(target_total=pediatric_count, use_hf_datasets=use_hf)
        fetch_ieee8023_direct(max_records=ieee_count)
        if fetch_mont:
            fetch_montgomery_and_heart()
    if args.supplement_chexmask > 0 and chex_idx is not None:
        supplement_nih_chexmask_studies(chex_idx, target_extra=args.supplement_chexmask)
    if run_assemble:
        assemble_curated_dataset(
            img_size=img_size,
            max_local_per_class=local_per_class,
            max_ieee=ieee_count,
            chexmask_index=chex_idx,
        )


if __name__ == "__main__":
    _main()

