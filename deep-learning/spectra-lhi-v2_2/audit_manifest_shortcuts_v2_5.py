"""Pre-training hospital shortcut & distribution forensics for SPECTRA-LHI v2.5 manifests."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import cv2
import numpy as np

if __package__ in (None, ""):
    from pathlib import Path as _P
    import sys as _S
    _S.path.insert(0, str(_P(__file__).resolve().parent))
    import _bootstrap  # noqa: F401
    __package__ = "spectra_lhi_v2_2"

from spectra_lhi_v2.ontology_v2 import LABEL_NEGATIVE, LABEL_POSITIVE, PATHOLOGY_LABELS


def _load_manifest_rows(manifest_path: Path) -> List[Dict[str, Any]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    if manifest_path.suffix.lower() == ".jsonl":
        return [json.loads(ln) for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    rows: List[Dict[str, Any]] = []
    with open(manifest_path, "r", encoding="utf-8") as cf:
        for r in csv.DictReader(cf):
            labels_set = {x.strip() for x in str(r.get("labels") or "").split("|") if x.strip()}
            targets = {lbl: (LABEL_POSITIVE if lbl in labels_set else -9) for lbl in PATHOLOGY_LABELS}
            rows.append(
                {
                    "image_id": r.get("image_id"),
                    "patient_id": r.get("patient_id"),
                    "source": r.get("source"),
                    "split": r.get("split"),
                    "targets": targets,
                    "is_ptb_hard_negative": False,
                }
            )
    return rows


def _image_pixel_stats(img_path: Path) -> Optional[Dict[str, float]]:
    if not img_path.is_file():
        return None
    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.size == 0:
        return None
    h, w = gray.shape[:2]
    aspect = float(w) / float(max(1, h))
    g01 = gray.astype(np.float32) / 255.0
    m = max(1, int(round(0.05 * min(h, w))))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:m, :] = True
    border_mask[-m:, :] = True
    border_mask[:, :m] = True
    border_mask[:, -m:] = True
    dark_border_ratio = float(np.mean(g01[border_mask] <= (8.0 / 255.0)))
    p05, p50, p95 = [float(v) for v in np.percentile(g01, [5.0, 50.0, 95.0])]
    return {
        "aspect_ratio": aspect,
        "dark_border_ratio": dark_border_ratio,
        "p05": p05,
        "p50": p50,
        "p95": p95,
    }


def audit_manifest_shortcuts(
    manifest_path: Path,
    sample_images_per_source: int = 200,
    output_json: Optional[Path] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Audit per-source & per-split TB supervision, single-class domain confounders, borders & intensities."""
    rows = _load_manifest_rows(manifest_path)
    by_source: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_source[str(r.get("source") or "UNKNOWN")].append(r)

    rng = np.random.default_rng(seed)
    source_reports: Dict[str, Any] = {}
    shortcut_warnings: List[str] = []

    for src, src_rows in sorted(by_source.items()):
        split_stats: Dict[str, Dict[str, int]] = {}
        for sp in ("train", "val", "internal_test"):
            sp_rows = [r for r in src_rows if str(r.get("split") or "") == sp]
            pos = sum(1 for r in sp_rows if int((r.get("targets") or {}).get("TB_ACT_INFILTRATE", -9)) == LABEL_POSITIVE)
            neg_rows = [r for r in sp_rows if int((r.get("targets") or {}).get("TB_ACT_INFILTRATE", -9)) == LABEL_NEGATIVE]
            neg_hard = sum(1 for r in neg_rows if bool(r.get("is_ptb_hard_negative", False)))
            neg_healthy = len(neg_rows) - neg_hard
            masked = len(sp_rows) - pos - len(neg_rows)
            split_stats[sp] = {
                "total": len(sp_rows),
                "tb_pos": pos,
                "tb_neg_hard": neg_hard,
                "tb_neg_healthy": neg_healthy,
                "tb_neg_total": len(neg_rows),
                "tb_masked": masked,
            }

        tot_pos = sum(s["tb_pos"] for s in split_stats.values())
        tot_neg = sum(s["tb_neg_total"] for s in split_stats.values())
        val_pos_frac = round(split_stats["val"]["tb_pos"] / float(max(1, tot_pos)), 4) if tot_pos > 0 else 0.0
        single_class_risk = bool((tot_pos > 0 and tot_neg == 0) or (tot_neg > 0 and tot_pos == 0))
        if single_class_risk:
            shortcut_warnings.append(
                f"SINGLE_CLASS_TB_SHORTCUT:{src} (pos={tot_pos}, neg={tot_neg})"
            )

        # Optional on-disk image radiometric & border stats
        idxs = np.arange(len(src_rows))
        if len(idxs) > int(sample_images_per_source):
            idxs = np.sort(rng.choice(idxs, size=int(sample_images_per_source), replace=False))
        aspects: List[float] = []
        borders: List[float] = []
        p05s: List[float] = []
        p50s: List[float] = []
        p95s: List[float] = []
        for idx in idxs:
            rec = src_rows[int(idx)]
            img_s = rec.get("image_path") or rec.get("raw_path")
            if not img_s:
                continue
            st = _image_pixel_stats(Path(str(img_s)))
            if st is not None:
                aspects.append(st["aspect_ratio"])
                borders.append(st["dark_border_ratio"])
                p05s.append(st["p05"])
                p50s.append(st["p50"])
                p95s.append(st["p95"])

        img_summary: Dict[str, Any] = {"sampled_images": len(aspects)}
        if aspects:
            img_summary.update(
                {
                    "aspect_ratio_p10_p50_p90": [round(float(x), 4) for x in np.percentile(aspects, [10, 50, 90])],
                    "dark_border_ratio_p50_p90": [round(float(x), 4) for x in np.percentile(borders, [50, 90])],
                    "intensity_p05_median": round(float(np.median(p05s)), 4),
                    "intensity_p50_median": round(float(np.median(p50s)), 4),
                    "intensity_p95_median": round(float(np.median(p95s)), 4),
                }
            )
            if float(np.percentile(borders, 90)) > 0.65:
                shortcut_warnings.append(
                    f"HEAVY_DARK_BORDER:{src} (p90_dark_border={float(np.percentile(borders, 90)):.3f})"
                )

        # Class coverage summary across pathology heads
        cls_pos_counts = Counter()
        for r in src_rows:
            t = r.get("targets") or {}
            for lbl in PATHOLOGY_LABELS:
                if int(t.get(lbl, -9)) == LABEL_POSITIVE:
                    cls_pos_counts[lbl] += 1

        source_reports[src] = {
            "total_records": len(src_rows),
            "tb_total_pos": tot_pos,
            "tb_total_neg": tot_neg,
            "val_tb_pos_fraction": val_pos_frac,
            "single_class_tb_shortcut_risk": single_class_risk,
            "splits": split_stats,
            "image_stats": img_summary,
            "pathology_positive_counts": dict(cls_pos_counts),
        }

    report = {
        "manifest_path": str(manifest_path),
        "total_records": len(rows),
        "sources": source_reports,
        "shortcut_warnings": shortcut_warnings,
        "passed": not any(w.startswith("SINGLE_CLASS_TB_SHORTCUT:") for w in shortcut_warnings),
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _cli() -> None:
    p = argparse.ArgumentParser(description="Forensic pre-training shortcut audit for SPECTRA-LHI v2.5 manifests")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--sample-images", type=int, default=200)
    p.add_argument("--output-json", type=Path, default=None)
    args = p.parse_args()
    rep = audit_manifest_shortcuts(
        manifest_path=args.manifest,
        sample_images_per_source=args.sample_images,
        output_json=args.output_json,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    _cli()
