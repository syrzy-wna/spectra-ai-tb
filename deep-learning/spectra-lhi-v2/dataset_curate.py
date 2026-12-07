"""SPECTRA-LHI v2 3-Stage Deduplication, 4-State Label Harmonizer & Leakage-Free Splits."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

if __package__ in (None, ""):
    import importlib.util
    import sys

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

from .ontology_v2 import (
    ALL_LABELS,
    LABEL_NEGATIVE,
    LABEL_POSITIVE,
    LABEL_UNANNOTATED,
    LABEL_UNCERTAIN,
    PATHOLOGY_LABELS,
)

SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".dcm"}


def compute_md5(path: Path) -> str:
    """Compute exact MD5 hex digest over raw file bytes."""
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_gray_for_hash(path: Path) -> Optional[np.ndarray]:
    """Load PNG/JPG/DICOM image as uint8 grayscale for fast perceptual hashing."""
    if path.suffix.lower() == ".dcm":
        try:
            import pydicom

            ds = pydicom.dcmread(str(path))
            arr = ds.pixel_array.astype(np.float32)
            slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
            intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
            arr = arr * slope + intercept
            try:
                from pydicom.pixel_data_handlers.util import apply_voi_lut

                arr = apply_voi_lut(arr, ds).astype(np.float32)
            except Exception:
                pass
            photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).upper()
            if photometric == "MONOCHROME1":
                arr = float(np.max(arr)) - arr
            p1, p99 = np.percentile(arr, [1.0, 99.0])
            denom = max(p99 - p1, 1e-6)
            norm = np.clip((arr - p1) / denom, 0.0, 1.0)
            return (norm * 255.0).astype(np.uint8)
        except Exception:
            return None
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return img


def compute_dhash256(gray: np.ndarray, horizontal_flip: bool = False, hash_size: int = 16) -> int:
    """Compute high-precision 256-bit difference hash (17x16) preserving macro PA CXR distinctions."""
    work = cv2.flip(gray, 1) if horizontal_flip else gray
    resized = cv2.resize(work, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def hamming_distance(a: int, b: int) -> int:
    """Return Hamming distance between two integer perceptual hashes."""
    return (a ^ b).bit_count()


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


@dataclass
class DeduplicationResult:
    unique_cluster_ids: List[int]
    exact_md5_duplicates: List[Tuple[str, str]]
    perceptual_clusters: Dict[int, List[str]]
    unreadable_files: List[str]


def deduplicate_image_paths(
    paths: Sequence[Path],
    hamming_threshold: int = 10,
    check_horizontal_flip: bool = True,
) -> DeduplicationResult:
    """Perform 3-stage deduplication: (1) MD5, (2) 256-bit dHash, (3) hflip-dHash grouping."""
    ordered = [Path(p) for p in paths]
    n = len(ordered)
    uf = _UnionFind(n)

    md5_first_seen: Dict[str, int] = {}
    exact_dups: List[Tuple[str, str]] = []
    dhashes: List[Optional[int]] = [None] * n
    hflip_hashes: List[Optional[int]] = [None] * n
    unreadable: List[str] = []

    for idx, p in enumerate(ordered):
        digest = compute_md5(p)
        if digest in md5_first_seen:
            first_idx = md5_first_seen[digest]
            uf.union(first_idx, idx)
            exact_dups.append((str(ordered[first_idx]), str(p)))
        else:
            md5_first_seen[digest] = idx

        gray = _load_gray_for_hash(p)
        if gray is None:
            unreadable.append(str(p))
            continue
        dhashes[idx] = compute_dhash256(gray, horizontal_flip=False)
        if check_horizontal_flip:
            hflip_hashes[idx] = compute_dhash256(gray, horizontal_flip=True)

    # Compare unique hashes across samples to link near-identical & mirrored pairs
    valid_indices = [i for i, h in enumerate(dhashes) if h is not None]
    for pos_a, idx_a in enumerate(valid_indices):
        ha = dhashes[idx_a]
        assert ha is not None
        for idx_b in valid_indices[pos_a + 1 :]:
            hb = dhashes[idx_b]
            assert hb is not None
            same = hamming_distance(ha, hb) <= hamming_threshold
            if not same and check_horizontal_flip and hflip_hashes[idx_b] is not None:
                same = hamming_distance(ha, hflip_hashes[idx_b]) <= hamming_threshold
            if same:
                uf.union(idx_a, idx_b)

    clusters: Dict[int, List[str]] = defaultdict(list)
    cluster_ids: List[int] = []
    for idx, p in enumerate(ordered):
        root = uf.find(idx)
        cluster_ids.append(root)
        clusters[root].append(str(p))

    return DeduplicationResult(
        unique_cluster_ids=cluster_ids,
        exact_md5_duplicates=exact_dups,
        perceptual_clusters=dict(clusters),
        unreadable_files=unreadable,
    )


def harmonize_source_record(
    raw_labels: Mapping[str, Any],
    source_name: str,
    reported_as_normal: bool = False,
) -> Dict[str, int]:
    """Map heterogeneous dataset labels onto the 4-state SPECTRA ontology.

    CRITICAL CLINICAL RULES:
    1. Missing/unannotated diseases MUST be `-9` (LABEL_UNANNOTATED), NEVER `0`.
    2. Controls marked Normal/Healthy MUST NOT contain `"others"` non-TB pathology tags.
    """
    if reported_as_normal and raw_labels.get("others", 0) in (1, True, "1", "true", "True"):
        raise ValueError(
            f"[{source_name}] Rejected normal sample contaminated with 'others' pathology tag."
        )

    out: Dict[str, int] = {lbl: LABEL_UNANNOTATED for lbl in ALL_LABELS}

    # Explicit negative baseline ONLY when source asserts an explicit disease panel or clean normal
    if reported_as_normal:
        for lbl in PATHOLOGY_LABELS:
            out[lbl] = LABEL_NEGATIVE

    for key, val in raw_labels.items():
        if key not in out:
            continue
        if val is None or (isinstance(val, float) and np.isnan(val)):
            out[key] = LABEL_UNANNOTATED
        elif int(val) in (LABEL_NEGATIVE, LABEL_POSITIVE, LABEL_UNCERTAIN, LABEL_UNANNOTATED):
            out[key] = int(val)
        else:
            raise ValueError(f"Invalid 4-state value {val!r} for label {key} in {source_name}.")

    return out


def patient_grouped_stratified_kfold(
    patient_ids: Sequence[str],
    cluster_ids: Sequence[Any],
    stratify_targets: Sequence[int],
    n_splits: int = 5,
    random_state: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Generate leakage-free splits grouping BOTH by patient_id AND dHash cluster_id."""
    if not (len(patient_ids) == len(cluster_ids) == len(stratify_targets)):
        raise ValueError("patient_ids, cluster_ids, and stratify_targets must share length.")

    n = len(patient_ids)
    # Merge patient_id and perceptual cluster_id via Union-Find so transitive links stay together
    uf = _UnionFind(n)
    by_patient: Dict[str, int] = {}
    by_cluster: Dict[Any, int] = {}
    for i in range(n):
        pid = str(patient_ids[i])
        cid = cluster_ids[i]
        if pid in by_patient:
            uf.union(by_patient[pid], i)
        else:
            by_patient[pid] = i
        if cid in by_cluster:
            uf.union(by_cluster[cid], i)
        else:
            by_cluster[cid] = i

    groups = np.array([uf.find(i) for i in range(n)], dtype=np.int64)
    y = np.array(stratify_targets, dtype=np.int64)

    n_unique_groups = len(set(groups.tolist()))
    eff_splits = min(n_splits, n_unique_groups)
    if eff_splits < 2:
        raise ValueError("Need at least 2 distinct patient/cluster groups for splitting.")

    splitter = StratifiedGroupKFold(n_splits=eff_splits, shuffle=True, random_state=random_state)
    return [(train_idx, val_idx) for train_idx, val_idx in splitter.split(np.zeros(n), y, groups)]


def build_leave_hospital_out_splits(
    records: Sequence[Mapping[str, Any]],
    hospital_key: str = "hospital_site",
    ood_sites: Optional[Sequence[str]] = None,
) -> Dict[str, List[Mapping[str, Any]]]:
    """Partition dataset into ID development pool and unseen Leave-Hospital-Out OOD vault."""
    ood_set = set(ood_sites or ())
    if not ood_set:
        # Automatically hold out the smallest non-trivial external site if none explicitly named
        counts: Dict[str, int] = defaultdict(int)
        for rec in records:
            counts[str(rec.get(hospital_key, "UNKNOWN"))] += 1
        if len(counts) > 1:
            smallest_site = min(counts.items(), key=lambda kv: kv[1])[0]
            ood_set.add(smallest_site)

    in_dist: List[Mapping[str, Any]] = []
    ood_vault: List[Mapping[str, Any]] = []
    for rec in records:
        site = str(rec.get(hospital_key, "UNKNOWN"))
        if site in ood_set:
            ood_vault.append(rec)
        else:
            in_dist.append(rec)

    return {
        "in_distribution": in_dist,
        "ood_vault": ood_vault,
        "held_out_sites": sorted(ood_set),
    }


def stratify_pediatric_controls(
    records: Sequence[Mapping[str, Any]],
    pediatric_age_cutoff: int = 15,
    age_key: str = "age_years",
    tb_key: str = "TB_ACT_INFILTRATE",
    seed: int = 42,
) -> List[Mapping[str, Any]]:
    """Keep age-matched pediatric controls to prevent spurious age/thoracic-size shortcuts."""
    rng = np.random.default_rng(seed)
    adult_records: List[Mapping[str, Any]] = []
    ped_pos: List[Mapping[str, Any]] = []
    ped_neg: List[Mapping[str, Any]] = []

    for rec in records:
        age = rec.get(age_key)
        if age is not None and int(age) < pediatric_age_cutoff:
            if int(rec.get(tb_key, 0)) == LABEL_POSITIVE:
                ped_pos.append(rec)
            else:
                ped_neg.append(rec)
        else:
            adult_records.append(rec)

    if ped_pos and len(ped_neg) > len(ped_pos) * 2:
        chosen = rng.choice(len(ped_neg), size=len(ped_pos) * 2, replace=False)
        ped_neg = [ped_neg[i] for i in chosen]
    elif ped_neg and not ped_pos:
        # Maintain pediatric controls rather than discarding them unevenly
        ped_neg = list(ped_neg)

    return adult_records + ped_pos + ped_neg


def audit_directory(root_dir: Path, hamming_threshold: int = 10) -> Dict[str, Any]:
    """Run deduplication and resolution audit across all images under `root_dir`."""
    all_paths = sorted(
        p for p in root_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
    )
    res = deduplicate_image_paths(all_paths, hamming_threshold=hamming_threshold)
    multi_clusters = {k: v for k, v in res.perceptual_clusters.items() if len(v) > 1}

    widths: List[int] = []
    heights: List[int] = []
    for p in all_paths:
        img = _load_gray_for_hash(p)
        if img is not None:
            h, w = img.shape[:2]
            heights.append(int(h))
            widths.append(int(w))

    return {
        "audited_dir": str(root_dir),
        "total_images": len(all_paths),
        "unique_perceptual_clusters": len(res.perceptual_clusters),
        "exact_md5_duplicate_pairs": len(res.exact_md5_duplicates),
        "near_or_mirrored_clusters": len(multi_clusters),
        "unreadable_files": len(res.unreadable_files),
        "min_hw": [min(heights), min(widths)] if heights else None,
        "median_hw": [int(np.median(heights)), int(np.median(widths))] if heights else None,
        "max_hw": [max(heights), max(widths)] if heights else None,
        "sample_duplicate_clusters": list(multi_clusters.values())[:5],
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description="SPECTRA-LHI v2 Dataset Curation & Deduplication Auditor")
    parser.add_argument("--audit-dir", type=Path, required=True, help="Directory of CXR images to audit")
    parser.add_argument("--hamming-threshold", type=int, default=10, help="256-bit dHash Hamming threshold")
    args = parser.parse_args()
    summary = audit_directory(args.audit_dir, hamming_threshold=args.hamming_threshold)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    _main()
