"""Pre-resize CXR images to 512px (or 768px) and pack into sharded .tar archives for fast Colab SSD extraction."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import tarfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

if __package__ in (None, ""):
    from pathlib import Path as _P
    import sys as _S
    _S.path.insert(0, str(_P(__file__).resolve().parent))
    import _bootstrap  # noqa: F401
    __package__ = "spectra_lhi_v2_2"

from spectra_lhi_v2.dicom_windowing_and_cr_restore import (
    letterbox_1to1,
    load_cxr_array,
    trim_dark_borders_safe,
)


def _read_cxr_u8(src: Path) -> Optional[np.ndarray]:
    if src.suffix.lower() == ".dcm":
        try:
            arr = load_cxr_array(src)
            lo, hi = np.percentile(arr, [0.1, 99.9])
            denom = max(float(hi - lo), 1e-6)
            return np.clip((arr - float(lo)) / denom * 255.0, 0, 255).astype(np.uint8)
        except Exception:
            return None
    return cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)


def pack_manifest_into_sharded_tars(
    manifest_jsonl: Path,
    output_dir: Path,
    image_size: int = 512,
    shard_size: int = 2000,
    prefix: str = "spectra_v2_2",
    workers: int = 4,
    trim_dark_borders: bool = False,
    version: str = "v2.2",
) -> Dict[str, Any]:
    """Pre-resize manifest images into 1:1 letterboxed PNGs and pack into sharded `.tar` archives.

    Rewrites image paths relative to the shard root in `manifest_ssd_v2.2.jsonl` so Colab extracts
    the `.tar` files to `/content/spectra_v2_2_ssd` in 2-3 minutes without touching Drive FUSE per image.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    records = [json.loads(ln) for ln in manifest_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not records:
        raise ValueError(f"Empty manifest: {manifest_jsonl}")

    def _encode_item(rec: Mapping[str, Any]) -> Tuple[str, bytes, Dict[str, Any]]:
        src = Path(rec.get("image_path") or rec["raw_path"])
        gray = _read_cxr_u8(src)
        if gray is None:
            raise FileNotFoundError(f"Cannot read CXR image: {src}")
        if trim_dark_borders:
            gray = trim_dark_borders_safe(gray)
        lb = letterbox_1to1(gray, target_size=int(image_size), pad_value=0)
        ok, buf = cv2.imencode(".png", lb)
        if not ok:
            raise RuntimeError(f"Failed PNG encode for {src}")
        rel_name = f"images/{rec['split']}/{rec['image_id']}.png"
        updated = dict(rec)
        updated["shard_rel_path"] = rel_name
        updated["image_size"] = int(image_size)
        if trim_dark_borders:
            updated["borders_pretrimmed"] = True
        return rel_name, buf.tobytes(), updated

    shard_paths: List[str] = []
    updated_records: List[Dict[str, Any]] = []
    n_shards = (len(records) + shard_size - 1) // shard_size

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        for s_idx in range(n_shards):
            chunk = records[s_idx * shard_size : (s_idx + 1) * shard_size]
            tar_name = f"{prefix}_{image_size}_shard_{s_idx:04d}.tar"
            tar_path = output_dir / tar_name
            encoded = list(ex.map(_encode_item, chunk))
            with tarfile.open(tar_path, "w") as tf:
                for rel_name, png_bytes, upd in encoded:
                    ti = tarfile.TarInfo(name=rel_name)
                    ti.size = len(png_bytes)
                    tf.addfile(ti, io.BytesIO(png_bytes))
                    upd_copy = dict(upd)
                    upd_copy["shard_file"] = tar_name
                    updated_records.append(upd_copy)
            shard_paths.append(str(tar_path))

    ssd_manifest = output_dir / f"manifest_sharded_{image_size}_v2.2.jsonl"
    with open(ssd_manifest, "w", encoding="utf-8") as mf:
        for r in updated_records:
            mf.write(json.dumps(r) + "\n")

    index = {
        "version": str(version),
        "image_size": int(image_size),
        "trim_dark_borders": bool(trim_dark_borders),
        "total_images": len(updated_records),
        "shard_size": int(shard_size),
        "num_shards": len(shard_paths),
        "shards": shard_paths,
        "manifest_sharded_jsonl": str(ssd_manifest),
    }
    idx_path = output_dir / f"shards_index_{image_size}_v2.2.json"
    idx_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    return index


def unpack_shards_to_ssd(
    shards_index_json: Path,
    ssd_root: Path = Path("/content/spectra_v2_2_ssd"),
) -> Path:
    """Extract all sharded `.tar` archives to fast local SSD and write SSD-local JSONL manifest."""
    idx = json.loads(shards_index_json.read_text(encoding="utf-8"))
    ssd_root.mkdir(parents=True, exist_ok=True)
    shard_dir = shards_index_json.parent
    for sp in idx["shards"]:
        tar_p = Path(sp)
        if not tar_p.exists():
            tar_p = shard_dir / Path(sp).name
        with tarfile.open(tar_p, "r") as tf:
            tf.extractall(path=ssd_root)

    src_manifest = Path(idx["manifest_sharded_jsonl"])
    if not src_manifest.exists():
        src_manifest = shard_dir / src_manifest.name

    ssd_manifest = ssd_root / "dataset_manifest_ssd_v2.2.jsonl"
    with open(ssd_manifest, "w", encoding="utf-8") as out_f:
        for ln in src_manifest.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            r["image_path"] = str(ssd_root / r["shard_rel_path"])
            out_f.write(json.dumps(r) + "\n")
    return ssd_manifest


def _cli() -> None:
    p = argparse.ArgumentParser(description="Pack SPECTRA-LHI v2.2 CXRs into sharded .tar archives for Colab Pro SSD")
    p.add_argument("--manifest-jsonl", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--image-size", type=int, default=512, choices=[512, 768])
    p.add_argument("--shard-size", type=int, default=2000)
    args = p.parse_args()
    res = pack_manifest_into_sharded_tars(
        manifest_jsonl=args.manifest_jsonl,
        output_dir=args.output_dir,
        image_size=args.image_size,
        shard_size=args.shard_size,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    _cli()
