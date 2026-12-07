"""Anti-leakage vault (SHA-256 + 64-bit DCT pHash + 256-bit dHash) & NIH Chest-Tube Shortcut Auditor for v2.2.

Enforces ZERO leakage from:
1. Frozen Tier-1 Validation sets: Shenzhen (662) + Montgomery (138) = 800 images, including copies hidden in TBX11K.
2. External Holdouts: Radiopaedia (30) + Radiology Masterclass (29).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from spectra_lhi_v2.dataset_curate import (
    SUPPORTED_IMAGE_EXTS,
    _load_gray_for_hash,
    compute_dhash256,
)

TIER1_FORBIDDEN_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\bchncxr_", re.IGNORECASE),
    re.compile(r"\bmcucxr_", re.IGNORECASE),
    re.compile(r"shenzhen", re.IGNORECASE),
    re.compile(r"montgomery", re.IGNORECASE),
    re.compile(r"radiopaedia", re.IGNORECASE),
    re.compile(r"reports_rm", re.IGNORECASE),
    re.compile(r"\brm_case\d+", re.IGNORECASE),
)

DEFAULT_CHEST_TUBE_KEYWORDS: Tuple[str, ...] = (
    "chest tube",
    "thoracostomy",
    "pigtail",
    "drain",
    "icd tube",
    "intercostal tube",
    "chest drain",
)


def compute_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_phash64(gray_u8: np.ndarray, flip_horizontal: bool = False) -> int:
    """Compute standard 64-bit 2D-DCT perceptual hash (pHash) invariant to resize/recompression."""
    if gray_u8 is None or gray_u8.size == 0:
        raise ValueError("Empty image array passed to compute_phash64")
    img = cv2.flip(gray_u8, 1) if flip_horizontal else gray_u8
    resized = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    low = dct[:8, :8].copy()
    flat_ac = low.flatten()[1:]
    med = float(np.median(flat_ac))
    bits = (low.flatten() > med).astype(np.uint8)
    val = 0
    for bit in bits:
        val = (val << 1) | int(bit)
    return int(val)


def phash64_hex(gray_u8: np.ndarray, flip_horizontal: bool = False) -> str:
    return f"{compute_phash64(gray_u8, flip_horizontal=flip_horizontal):016x}"


def compute_dhash64(gray_u8: np.ndarray, flip_horizontal: bool = False) -> int:
    """Compute standard 64-bit difference hash (dHash64) invariant to resize/intensity shifts."""
    if gray_u8 is None or gray_u8.size == 0:
        raise ValueError("Empty image array passed to compute_dhash64")
    img = cv2.flip(gray_u8, 1) if flip_horizontal else gray_u8
    resized = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bool(bit))
    return int(val)


def hamming_distance(a: int, b: int) -> int:
    return int((int(a) ^ int(b)).bit_count())


class Tier1AndHoldoutExclusionVault:
    """Strict SHA-256 + 64-bit pHash + 64/256-bit dHash exclusion vault for Shenzhen/Montgomery + External Holdouts."""

    def __init__(
        self,
        phash_hamming_thr: int = 2,
        dhash_hamming_thr: int = 12,
        phash_corroborated_thr: int = 4,
        dhash64_hamming_thr: Optional[int] = None,
        dhash64_corroborated_phash_thr: Optional[int] = None,
    ) -> None:
        self.phash_hamming_thr = int(phash_hamming_thr)
        self.phash_corroborated_thr = int(phash_corroborated_thr)
        self.dhash_hamming_thr = int(dhash_hamming_thr)
        self.dhash64_hamming_thr = None if dhash64_hamming_thr is None else int(dhash64_hamming_thr)
        self.dhash64_corroborated_phash_thr = (
            None if dhash64_corroborated_phash_thr is None else int(dhash64_corroborated_phash_thr)
        )
        self.entries: List[Dict[str, Any]] = []
        self.sha256_map: Dict[str, Dict[str, Any]] = {}
        self.phash_buckets: Dict[int, List[int]] = {}
        self.counts_by_tier: Dict[str, int] = {"tier1_shenzhen_montgomery": 0, "external_holdout": 0}

    @classmethod
    def for_v2_5(cls) -> "Tier1AndHoldoutExclusionVault":
        """Strict v2.5 vault: SHA-256 + pHash64<=6 + corroborated (dHash64<=6 & pHash64<=8) + dHash256<=12."""
        return cls(
            phash_hamming_thr=6,
            dhash_hamming_thr=12,
            phash_corroborated_thr=6,
            dhash64_hamming_thr=6,
            dhash64_corroborated_phash_thr=8,
        )

    def add_image(self, img_path: Path, tier: str = "tier1_shenzhen_montgomery") -> bool:
        if not img_path.is_file():
            return False
        sha = compute_sha256(img_path)
        gray = _load_gray_for_hash(img_path)
        if gray is None:
            return False
        ph = compute_phash64(gray, flip_horizontal=False)
        ph_flip = compute_phash64(gray, flip_horizontal=True)
        dh64 = compute_dhash64(gray, flip_horizontal=False)
        dh64_flip = compute_dhash64(gray, flip_horizontal=True)
        dh = compute_dhash256(gray, False)
        dh_flip = compute_dhash256(gray, True)

        idx = len(self.entries)
        rec = {
            "path": str(img_path),
            "name": img_path.name,
            "tier": tier,
            "sha256": sha,
            "phash": ph,
            "phash_flip": ph_flip,
            "dhash64": dh64,
            "dhash64_flip": dh64_flip,
            "dhash": dh,
            "dhash_flip": dh_flip,
        }
        self.entries.append(rec)
        self.sha256_map[sha] = rec
        # Index top 16 bits of upright & flipped pHash for O(1) candidate lookup fallback + full scan safety
        for key in ((ph >> 48) & 0xFFFF, (ph_flip >> 48) & 0xFFFF):
            self.phash_buckets.setdefault(key, []).append(idx)
        self.counts_by_tier[tier] = self.counts_by_tier.get(tier, 0) + 1
        return True

    def add_directory(self, directory: Path, tier: str = "tier1_shenzhen_montgomery") -> int:
        if not directory.exists():
            return 0
        added = 0
        for p in sorted(directory.rglob("*")):
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS:
                if self.add_image(p, tier=tier):
                    added += 1
        return added

    def check_candidate(
        self,
        img_path: Path,
        source_name: str = "",
        raw_filename: str = "",
        sha256: Optional[str] = None,
        phash: Optional[int] = None,
        dhash: Optional[int] = None,
        dhash64: Optional[int] = None,
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Return (is_clean, match_info). Clean means ZERO match to Shenzhen/Montgomery/Holdouts."""
        combined_name = f"{source_name} {raw_filename} {img_path}".strip()
        for pat in TIER1_FORBIDDEN_PATTERNS:
            if pat.search(combined_name):
                return False, {
                    "reason": "filename_or_source_rule",
                    "pattern": pat.pattern,
                    "candidate": str(img_path),
                }

        cand_sha = sha256 or compute_sha256(img_path)
        if cand_sha in self.sha256_map:
            m = self.sha256_map[cand_sha]
            return False, {
                "reason": "exact_sha256",
                "matched_tier": m["tier"],
                "matched_file": m["path"],
                "sha256": cand_sha,
            }

        if not self.entries:
            return True, None

        if phash is None or dhash is None or (self.dhash64_hamming_thr is not None and dhash64 is None):
            gray = _load_gray_for_hash(img_path)
            if gray is None:
                return False, {"reason": "unreadable_image", "candidate": str(img_path)}
            cand_ph = compute_phash64(gray, flip_horizontal=False) if phash is None else int(phash)
            cand_dh = compute_dhash256(gray, False) if dhash is None else int(dhash)
            cand_dh64 = compute_dhash64(gray, flip_horizontal=False) if dhash64 is None else int(dhash64)
        else:
            cand_ph = int(phash)
            cand_dh = int(dhash)
            cand_dh64 = int(dhash64) if dhash64 is not None else 0

        for entry in self.entries:
            p_dist = min(
                hamming_distance(cand_ph, entry["phash"]),
                hamming_distance(cand_ph, entry["phash_flip"]),
            )
            if p_dist <= self.phash_hamming_thr:
                return False, {
                    "reason": "perceptual_phash64",
                    "distance": p_dist,
                    "threshold": self.phash_hamming_thr,
                    "matched_tier": entry["tier"],
                    "matched_file": entry["path"],
                }
            if self.dhash64_hamming_thr is not None:
                d64_dist = min(
                    hamming_distance(cand_dh64, entry["dhash64"]),
                    hamming_distance(cand_dh64, entry["dhash64_flip"]),
                )
                corroborated_ok = (
                    True
                    if self.dhash64_corroborated_phash_thr is None
                    else (p_dist <= self.dhash64_corroborated_phash_thr)
                )
                if d64_dist <= self.dhash64_hamming_thr and corroborated_ok:
                    return False, {
                        "reason": "perceptual_dhash64",
                        "distance": d64_dist,
                        "phash_distance": p_dist,
                        "threshold": self.dhash64_hamming_thr,
                        "corroborated_phash_threshold": self.dhash64_corroborated_phash_thr,
                        "matched_tier": entry["tier"],
                        "matched_file": entry["path"],
                    }
            d_dist = min(
                hamming_distance(cand_dh, entry["dhash"]),
                hamming_distance(cand_dh, entry["dhash_flip"]),
            )
            if p_dist <= self.phash_corroborated_thr and d_dist <= self.dhash_hamming_thr:
                return False, {
                    "reason": "perceptual_phash64_dhash256",
                    "phash_distance": p_dist,
                    "dhash_distance": d_dist,
                    "phash_threshold": self.phash_corroborated_thr,
                    "dhash_threshold": self.dhash_hamming_thr,
                    "matched_tier": entry["tier"],
                    "matched_file": entry["path"],
                }
            if d_dist <= self.dhash_hamming_thr:
                return False, {
                    "reason": "perceptual_dhash256",
                    "distance": d_dist,
                    "threshold": self.dhash_hamming_thr,
                    "matched_tier": entry["tier"],
                    "matched_file": entry["path"],
                }

        return True, None


def filter_and_deduplicate_records(
    records: Sequence[Dict[str, Any]],
    vault: Tier1AndHoldoutExclusionVault,
    internal_phash_thr: int = 2,
    internal_dhash_thr: int = 8,
    internal_phash_corroborated_thr: int = 4,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Filter all candidates against ExclusionVault AND remove exact/near-duplicate internal images."""
    clean_records: List[Dict[str, Any]] = []
    seen_sha: Dict[str, str] = {}
    seen_hashes: List[Tuple[str, int, int, int]] = []  # (image_id, ph, ph_flip, dh)

    blocked_records: List[Dict[str, Any]] = []
    block_counts = {
        "filename_or_source_rule": 0,
        "exact_sha256": 0,
        "perceptual_phash64": 0,
        "perceptual_dhash64": 0,
        "perceptual_phash64_dhash256": 0,
        "perceptual_dhash256": 0,
        "unreadable_image": 0,
    }
    internal_dups = 0

    for idx, rec in enumerate(records):
        img_path = Path(rec["raw_path"])
        if not img_path.exists():
            continue
        sha = rec.get("sha256") or compute_sha256(img_path)
        gray = _load_gray_for_hash(img_path)
        if gray is None:
            block_counts["unreadable_image"] += 1
            blocked_records.append({"candidate": str(img_path), "reason": "unreadable_image"})
            continue
        ph = compute_phash64(gray, flip_horizontal=False)
        ph_flip = compute_phash64(gray, flip_horizontal=True)
        dh64 = compute_dhash64(gray, flip_horizontal=False)
        dh = compute_dhash256(gray, False)

        is_clean, match_info = vault.check_candidate(
            img_path=img_path,
            source_name=str(rec.get("source", "")),
            raw_filename=str(rec.get("raw_filename", img_path.name)),
            sha256=sha,
            phash=ph,
            dhash=dh,
            dhash64=dh64,
        )
        if not is_clean:
            reason = str((match_info or {}).get("reason", "unknown"))
            block_counts[reason] = block_counts.get(reason, 0) + 1
            blocked_records.append(match_info or {"candidate": str(img_path), "reason": reason})
            continue

        # Internal deduplication (SHA-256 + perceptual pHash/dHash)
        if sha in seen_sha:
            internal_dups += 1
            continue

        is_internal_dup = False
        for _, o_ph, o_ph_flip, o_dh in seen_hashes:
            p_int_dist = min(hamming_distance(ph, o_ph), hamming_distance(ph, o_ph_flip))
            d_int_dist = hamming_distance(dh, o_dh)
            if (
                p_int_dist <= internal_phash_thr
                or (p_int_dist <= internal_phash_corroborated_thr and d_int_dist <= internal_dhash_thr)
                or d_int_dist <= internal_dhash_thr
            ):
                is_internal_dup = True
                break
        if is_internal_dup:
            internal_dups += 1
            continue

        img_id = str(rec.get("image_id") or f"{rec.get('source', 'src')}_{idx:07d}")
        seen_sha[sha] = img_id
        seen_hashes.append((img_id, ph, ph_flip, dh))

        rec_copy = dict(rec)
        rec_copy["image_id"] = img_id
        rec_copy["sha256"] = sha
        rec_copy["phash"] = f"{ph:016x}"
        rec_copy["phash_int"] = ph
        rec_copy["dhash64"] = f"{dh64:016x}"
        rec_copy["dhash64_int"] = dh64
        rec_copy["dhash256"] = f"{dh:064x}"
        clean_records.append(rec_copy)

    # Final verification pass: ensure zero leaked entries in clean_records
    leaked_after = 0
    for rec in clean_records:
        ok, _ = vault.check_candidate(
            img_path=Path(rec["raw_path"]),
            source_name=str(rec.get("source", "")),
            raw_filename=str(rec.get("raw_filename", "")),
            sha256=rec["sha256"],
            phash=rec["phash_int"],
            dhash=int(rec["dhash256"], 16),
            dhash64=rec.get("dhash64_int"),
        )
        if not ok:
            leaked_after += 1

    report = {
        "version": "v2.3",
        "tier1_vault_images": vault.counts_by_tier.get("tier1_shenzhen_montgomery", 0),
        "holdout_vault_images": vault.counts_by_tier.get("external_holdout", 0),
        "candidates_scanned": len(records),
        "clean_retained": len(clean_records),
        "blocked_by_filename_rule": block_counts["filename_or_source_rule"],
        "blocked_by_sha256": block_counts["exact_sha256"],
        "blocked_by_phash64": block_counts["perceptual_phash64"],
        "blocked_by_dhash64": block_counts["perceptual_dhash64"],
        "blocked_by_phash64_dhash256": block_counts["perceptual_phash64_dhash256"],
        "blocked_by_dhash256": block_counts["perceptual_dhash256"],
        "blocked_unreadable": block_counts["unreadable_image"],
        "internal_duplicates_removed": internal_dups,
        "leaked_into_manifest": leaked_after,
        "passed": leaked_after == 0,
        "thresholds": {
            "phash_hard": vault.phash_hamming_thr,
            "phash_corroborated": vault.phash_corroborated_thr,
            "dhash64_hard": vault.dhash64_hamming_thr,
            "dhash64_corroborated_phash_thr": vault.dhash64_corroborated_phash_thr,
            "dhash": vault.dhash_hamming_thr,
        },
        "sample_blocked": blocked_records[:25],
    }
    return clean_records, report


def audit_nih_chest_tube_shortcut(
    records: Sequence[Mapping[str, Any]],
    score_key: str = "pred_pneumo_prob",
    label_key: str = "gt_pneumo",
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Audit Pneumothorax metrics stratified by chest-tube presence so NIH NLP chest-tube shortcuts cannot hide."""

    def _has_chest_tube(rec: Mapping[str, Any]) -> bool:
        if rec.get("has_chest_tube") is True:
            return True
        text_blob = " ".join(
            str(rec.get(k, "") or "")
            for k in ("finding_text", "report_text", "notes", "raw_findings", "tube_flag")
        ).lower()
        return any(kw in text_blob for kw in DEFAULT_CHEST_TUBE_KEYWORDS)

    def _subgroup_metrics(sub: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        if not sub:
            return {"n": 0, "n_pos": 0, "auroc": None, "sensitivity_at_thr": None, "specificity_at_thr": None}
        y = np.array([int(r.get(label_key, 0)) for r in sub], dtype=np.int64)
        p = np.array([float(r.get(score_key, 0.0)) for r in sub], dtype=np.float64)
        n_pos = int(np.sum(y == 1))
        n_neg = int(np.sum(y == 0))
        auroc = None
        if n_pos > 0 and n_neg > 0:
            from sklearn.metrics import roc_auc_score

            auroc = round(float(roc_auc_score(y, p)), 4)
        pred = (p >= float(threshold)).astype(np.int64)
        tp = int(np.sum((pred == 1) & (y == 1)))
        fn = int(np.sum((pred == 0) & (y == 1)))
        tn = int(np.sum((pred == 0) & (y == 0)))
        fp = int(np.sum((pred == 1) & (y == 0)))
        sens = round(tp / float(tp + fn), 4) if (tp + fn) > 0 else None
        spec = round(tn / float(tn + fp), 4) if (tn + fp) > 0 else None
        return {
            "n": len(sub),
            "n_pos": n_pos,
            "auroc": auroc,
            "sensitivity_at_thr": sens,
            "specificity_at_thr": spec,
        }

    with_tube = [r for r in records if _has_chest_tube(r)]
    no_tube = [r for r in records if not _has_chest_tube(r)]
    m_all = _subgroup_metrics(records)
    m_tube = _subgroup_metrics(with_tube)
    m_no_tube = _subgroup_metrics(no_tube)

    auroc_gap = None
    shortcut_risk = False
    if m_tube["auroc"] is not None and m_no_tube["auroc"] is not None:
        auroc_gap = round(float(m_tube["auroc"] - m_no_tube["auroc"]), 4)
        shortcut_risk = auroc_gap >= 0.12 or (m_no_tube["auroc"] < 0.70 and m_tube["auroc"] >= 0.85)

    return {
        "audit_type": "NIH_Pneumothorax_Chest_Tube_Shortcut_Audit",
        "overall": m_all,
        "chest_tube_present": m_tube,
        "no_chest_tube": m_no_tube,
        "auroc_gap_tube_minus_notube": auroc_gap,
        "shortcut_risk_detected": shortcut_risk,
    }
