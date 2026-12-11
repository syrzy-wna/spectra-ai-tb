"""Locked Tier-1 External Validation (Shenzhen 662 + Montgomery 138 = 800 CXRs) for SPECTRA-LHI v2.2.

Strictly evaluates the exported TorchScript model (`spectra_lhi_v2_2.ts`), locked per-class calibrator
(`calibrator_v2_2.npz`), and locked validation thresholds (`config/thresholds_v2.2.yaml`) with ZERO
test-set refitting or threshold retuning.

Disk-safe streaming mode: downloads one public dataset archive at a time into `tier1_vault_readonly/`,
decodes CXRs directly from the ZIP archive in memory, runs batched inference, and deletes the temporary
ZIP immediately so local SSD free space remains protected.
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
import concurrent.futures
import csv
import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
import urllib.request
import zipfile
import zlib
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import requests
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_MOVIL_DIR = REPO_ROOT / "app-movil"
BACKEND_CNN_DIR = APP_MOVIL_DIR / "backend-cnn"
V2_2_DIR = Path(__file__).resolve().parent

for _p in (str(V2_2_DIR), str(BACKEND_CNN_DIR), str(APP_MOVIL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _bootstrap  # noqa: F401, E402
from dicom_windowing_and_cr_restore import build_3ch_radiological_tensor, letterbox_1to1, trim_dark_borders_safe  # noqa: E402
from ontology_v2 import PATHOLOGY_LABELS  # noqa: E402
from spectra_lhi_v2_runtime import IMAGENET_MEAN, IMAGENET_STD, load_v2_2_calibration_policy  # noqa: E402

TIER1_COHORT_SOURCES: Dict[str, Dict[str, Any]] = {
    "Montgomery": {
        "pattern": re.compile(r"^MCUCXR_\d+_([01])\.(?:png|jpg|jpeg)$", re.IGNORECASE),
        "expected_total": 138,
        "expected_pos": 58,
        "expected_neg": 80,
        "urls": [
            "https://www.kaggle.com/api/v1/datasets/download/raddar/tuberculosis-chest-xrays-montgomery",
            "https://openi.nlm.nih.gov/imgs/collections/NLM-MontgomeryCXRSet.zip",
        ],
        "zip_name": "montgomery_tmp.zip",
    },
    "Shenzhen": {
        "pattern": re.compile(r"^CHNCXR_\d+_([01])\.(?:png|jpg|jpeg)$", re.IGNORECASE),
        "expected_total": 662,
        "expected_pos": 336,
        "expected_neg": 326,
        "urls": [
            "https://www.kaggle.com/api/v1/datasets/download/raddar/tuberculosis-chest-xrays-shenzhen",
            "https://openi.nlm.nih.gov/imgs/collections/ChinaSet_AllFiles.zip",
        ],
        "zip_name": "shenzhen_tmp.zip",
    },
}


def _sigmoid_np(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def _compute_binary_auc_ap(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    if len(np.unique(y_true)) < 2:
        return float("nan"), float("nan")
    return float(roc_auc_score(y_true, y_score)), float(average_precision_score(y_true, y_score))


def _compute_ece10(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> Tuple[float, float]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(max(1, len(y_true)))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        in_bin = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(in_bin):
            ece += (float(np.sum(in_bin)) / n) * abs(float(np.mean(y_true[in_bin])) - float(np.mean(probs[in_bin])))
    brier = float(np.mean((probs - y_true) ** 2)) if len(y_true) else 0.0
    return float(ece), brier


def compute_stratified_bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    thr: float,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute stratified 1,000-iteration bootstrap 95% CIs for AUROC, Sens, Spec, PPV, NPV, and ECE10."""
    from sklearn.metrics import roc_auc_score

    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    pos_idx = np.where(yt == 1)[0]
    neg_idx = np.where(yt == 0)[0]
    if len(pos_idx) < 2 or len(neg_idx) < 2 or int(n_boot) <= 0:
        return {"n_boot": 0}

    rng = np.random.default_rng(seed)
    metrics_buf: Dict[str, List[float]] = {k: [] for k in ("auroc", "sensitivity", "specificity", "ppv", "npv", "ece10")}
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)

    for _ in range(int(n_boot)):
        bp = rng.choice(pos_idx, size=n_pos, replace=True)
        bn = rng.choice(neg_idx, size=n_neg, replace=True)
        idx = np.concatenate([bp, bn])
        y_b = yt[idx]
        p_b = ys[idx]
        metrics_buf["auroc"].append(float(roc_auc_score(y_b, p_b)))
        pred = p_b >= float(thr)
        tp = int(np.sum(pred & (y_b == 1)))
        fp = int(np.sum(pred & (y_b == 0)))
        tn = int(np.sum((~pred) & (y_b == 0)))
        fn = int(np.sum((~pred) & (y_b == 1)))
        metrics_buf["sensitivity"].append(tp / float(max(1, tp + fn)))
        metrics_buf["specificity"].append(tn / float(max(1, tn + fp)))
        metrics_buf["ppv"].append(tp / float(max(1, tp + fp)) if (tp + fp) > 0 else 0.0)
        metrics_buf["npv"].append(tn / float(max(1, tn + fn)) if (tn + fn) > 0 else 0.0)
        ece_b, _ = _compute_ece10(p_b, y_b)
        metrics_buf["ece10"].append(ece_b)

    out: Dict[str, Any] = {"n_boot": int(n_boot)}
    for k, vals in metrics_buf.items():
        lo, hi = np.percentile(vals, [2.5, 97.5])
        rnd = 5 if k == "ece10" else 4
        out[k] = [round(float(lo), rnd), round(float(hi), rnd)]
    return out


def _threshold_confusion_metrics(y_true: np.ndarray, y_score: np.ndarray, thr: float) -> Dict[str, Any]:
    pred = y_score >= float(thr)
    tp = int(np.sum(pred & (y_true == 1)))
    fp = int(np.sum(pred & (y_true == 0)))
    tn = int(np.sum((~pred) & (y_true == 0)))
    fn = int(np.sum((~pred) & (y_true == 1)))
    sens = tp / float(max(1, tp + fn))
    spec = tn / float(max(1, tn + fp))
    ppv = tp / float(max(1, tp + fp)) if (tp + fp) > 0 else 0.0
    npv = tn / float(max(1, tn + fn)) if (tn + fn) > 0 else 0.0
    f1 = (2.0 * tp) / float(max(1, 2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    acc = (tp + tn) / float(max(1, tp + fp + tn + fn))
    return {
        "threshold": round(float(thr), 4),
        "threshold_pct": round(float(thr) * 100.0, 2),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "ppv": round(ppv, 4),
        "npv": round(npv, 4),
        "f1": round(f1, 4),
        "accuracy": round(acc, 4),
    }


def _operating_point_summaries(y_true: np.ndarray, y_score: np.ndarray) -> Dict[str, float]:
    from sklearn.metrics import roc_curve

    if len(np.unique(y_true)) < 2:
        return {"sens_at_90spec": float("nan"), "sens_at_95spec": float("nan"), "spec_at_90sens": float("nan")}
    fpr, tpr, _ = roc_curve(y_true, y_score)
    spec = 1.0 - fpr
    sens_90 = float(np.max(tpr[spec >= 0.90])) if np.any(spec >= 0.90) else 0.0
    sens_95 = float(np.max(tpr[spec >= 0.95])) if np.any(spec >= 0.95) else 0.0
    spec_90 = float(np.max(spec[tpr >= 0.90])) if np.any(tpr >= 0.90) else 0.0
    return {
        "sens_at_90spec": round(sens_90, 4),
        "sens_at_95spec": round(sens_95, 4),
        "spec_at_90sens": round(spec_90, 4),
    }


def _saturation_summary(probs: Sequence[float]) -> Dict[str, Any]:
    pcts_1dp = [round(float(p) * 100.0, 1) for p in probs]
    n = max(1, len(pcts_1dp))
    counts = Counter(pcts_1dp)
    top_val, top_cnt = counts.most_common(1)[0]
    ceil_cnt = sum(1 for v in pcts_1dp if v in (88.0, 99.0))
    return {
        "n": len(pcts_1dp),
        "unique_1dp_scores": len(counts),
        "most_common_1dp_score_pct": top_val,
        "max_identical_1dp_count": int(top_cnt),
        "max_identical_1dp_pct": round((top_cnt / float(n)) * 100.0, 2),
        "passes_le_5pct_saturation_guard": bool((top_cnt / float(n)) <= 0.05),
        "ceiling_88_99_count": int(ceil_cnt),
        "ceiling_88_99_pct": round((ceil_cnt / float(n)) * 100.0, 2),
    }


_RANGE_USER_AGENT = "SPECTRA-LHI-Tier1-Validator/2.5"
_THREAD_LOCAL_HTTP = threading.local()


def _get_thread_requests_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL_HTTP, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"User-Agent": _RANGE_USER_AGENT})
        _THREAD_LOCAL_HTTP.session = sess
    return sess


def _resolve_range_target(session: requests.Session, url: str, timeout: Tuple[int, int] = (15, 30)) -> Tuple[str, int]:
    resp = session.get(url, headers={"Range": "bytes=0-15"}, timeout=timeout, allow_redirects=True)
    try:
        if resp.status_code != 206:
            raise RuntimeError(f"HTTP Range not supported (status={resp.status_code}) for {url}")
        content_range = str(resp.headers.get("Content-Range") or "")
        m = re.search(r"/(\d+)$", content_range.strip())
        if not m:
            raise RuntimeError(f"Missing total size in Content-Range '{content_range}' for {url}")
        return str(resp.url), int(m.group(1))
    finally:
        resp.close()


class _HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file-like object backed by HTTP 206 Range requests."""

    def __init__(self, orig_url: str, final_url: str, total_size: int, session: Optional[requests.Session] = None) -> None:
        super().__init__()
        self.orig_url = orig_url
        self.final_url = final_url
        self.total_size = int(total_size)
        self.pos = 0
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": _RANGE_USER_AGENT})

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = int(offset)
        elif whence == io.SEEK_CUR:
            new_pos = self.pos + int(offset)
        elif whence == io.SEEK_END:
            new_pos = self.total_size + int(offset)
        else:
            raise ValueError(f"Unsupported whence={whence}")
        if new_pos < 0:
            raise ValueError(f"Negative seek position: {new_pos}")
        self.pos = new_pos
        return self.pos

    def tell(self) -> int:
        return self.pos

    def readinto(self, b: bytearray | memoryview) -> int:
        if self.pos >= self.total_size:
            return 0
        req_len = len(b)
        if req_len <= 0:
            return 0
        end = min(self.total_size - 1, self.pos + req_len - 1)
        last_exc: Optional[Exception] = None
        for attempt in range(4):
            try:
                resp = self.session.get(
                    self.final_url,
                    headers={"Range": f"bytes={self.pos}-{end}"},
                    timeout=(15, 60),
                )
                try:
                    if resp.status_code in (401, 403, 410):
                        self.final_url, _ = _resolve_range_target(self.session, self.orig_url)
                        continue
                    if resp.status_code not in (200, 206):
                        raise RuntimeError(f"Range read failed: HTTP {resp.status_code}")
                    data = resp.content
                finally:
                    resp.close()
                n = min(len(data), req_len)
                b[:n] = data[:n]
                self.pos += n
                return n
            except Exception as exc:
                last_exc = exc
                if attempt < 3:
                    time.sleep(min(6.0, 0.75 * (2 ** attempt)))
        raise RuntimeError(f"HTTP Range read failed after retries: {last_exc}")


def _inspect_remote_zip(
    url: str,
    filename_re: re.Pattern[str],
) -> Tuple[str, int, List[Tuple[str, int, str, int, int, int, int]]]:
    sess = requests.Session()
    sess.headers.update({"User-Agent": _RANGE_USER_AGENT})
    try:
        final_url, total_size = _resolve_range_target(sess, url)
        range_f = _HTTPRangeFile(url, final_url, total_size, session=sess)
        with zipfile.ZipFile(io.BufferedReader(range_f, buffer_size=262144), "r") as zf:
            seen: Dict[str, Tuple[int, str, int, int, int, int]] = {}
            for info in sorted(zf.infolist(), key=lambda x: x.filename):
                if info.is_dir():
                    continue
                low = info.filename.lower()
                if "__macosx" in low or "mask" in low or "manualmask" in low:
                    continue
                base = Path(info.filename).name
                m = filename_re.match(base)
                if not m:
                    continue
                if base not in seen:
                    seen[base] = (
                        int(m.group(1)),
                        info.filename,
                        int(info.header_offset),
                        int(info.compress_size),
                        int(info.compress_type),
                        int(info.CRC) & 0xFFFFFFFF,
                    )
        entries = [(k, *seen[k]) for k in sorted(seen.keys())]
        return final_url, total_size, entries
    finally:
        sess.close()


def _fetch_remote_zip_entry(
    orig_url: str,
    state: Dict[str, Any],
    state_lock: threading.Lock,
    entry: Tuple[str, int, str, int, int, int, int],
) -> Tuple[str, int, bytes]:
    basename, label, member_name, header_offset, compress_size, compress_type, expected_crc = entry
    sess = _get_thread_requests_session()
    total_size = int(state["total_size"])
    est_header = 30 + len(member_name.encode("utf-8", errors="ignore")) + 512
    fetch_end = min(total_size - 1, header_offset + est_header + compress_size)

    def _range_get(start_byte: int, end_byte: int) -> bytes:
        last_exc: Optional[Exception] = None
        for attempt in range(4):
            with state_lock:
                target_url = str(state["final_url"])
            try:
                resp = sess.get(
                    target_url,
                    headers={"Range": f"bytes={start_byte}-{end_byte}"},
                    timeout=(15, 60),
                )
                try:
                    if resp.status_code in (401, 403, 410):
                        new_url, new_size = _resolve_range_target(sess, orig_url)
                        with state_lock:
                            state["final_url"] = new_url
                            state["total_size"] = new_size
                        continue
                    if resp.status_code not in (200, 206):
                        raise RuntimeError(f"HTTP {resp.status_code} fetching {basename}")
                    return resp.content
                finally:
                    resp.close()
            except Exception as exc:
                last_exc = exc
                if attempt < 3:
                    time.sleep(min(6.0, 0.75 * (2 ** attempt)))
        raise RuntimeError(f"Failed fetching remote ZIP entry {basename} after retries: {last_exc}")

    buf = _range_get(header_offset, fetch_end)
    if len(buf) < 30 or buf[:4] != b"PK\x03\x04":
        raise RuntimeError(f"Invalid local ZIP header signature for {basename}")
    fname_len = int.from_bytes(buf[26:28], "little")
    extra_len = int.from_bytes(buf[28:30], "little")
    data_start = 30 + fname_len + extra_len
    need_end = data_start + compress_size
    if len(buf) < need_end:
        tail_start = header_offset + len(buf)
        tail_end = min(total_size - 1, header_offset + need_end - 1)
        buf = buf + _range_get(tail_start, tail_end)

    comp_bytes = buf[data_start : data_start + compress_size]
    if len(comp_bytes) != compress_size:
        raise RuntimeError(f"Truncated payload for {basename}: {len(comp_bytes)} != {compress_size}")

    if compress_type == zipfile.ZIP_STORED:
        raw_bytes = comp_bytes
    elif compress_type == zipfile.ZIP_DEFLATED:
        raw_bytes = zlib.decompress(comp_bytes, -zlib.MAX_WBITS)
    else:
        raise RuntimeError(f"Unsupported ZIP compression method {compress_type} for {basename}")

    actual_crc = zlib.crc32(raw_bytes) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise RuntimeError(f"CRC32 mismatch for {basename}: got 0x{actual_crc:08x}, expected 0x{expected_crc:08x}")
    return basename, label, raw_bytes


def _prepare_remote_zip_stream(
    urls: Sequence[str],
    filename_re: re.Pattern[str],
    expected_total: int,
    expected_pos: int,
    expected_neg: int,
    max_workers: int = 2,
) -> Tuple[str, Iterable[Tuple[str, int, bytes]]]:
    last_err: Optional[Exception] = None
    for url in urls:
        try:
            final_url, total_size, entries = _inspect_remote_zip(url, filename_re)
            if len(entries) != expected_total:
                raise RuntimeError(f"Expected {expected_total} remote ZIP entries, got {len(entries)}")
            n_pos = sum(1 for e in entries if e[1] == 1)
            n_neg = sum(1 for e in entries if e[1] == 0)
            if n_pos != expected_pos or n_neg != expected_neg:
                raise RuntimeError(f"Remote ZIP count mismatch: pos={n_pos}, neg={n_neg}")
            print(
                f"[STREAM] Streaming {len(entries)} entries ({total_size / (1024 * 1024):.1f} MB remote ZIP) "
                f"via HTTP 206 Range requests from {url} (0 disk bytes)...",
                flush=True,
            )
            state: Dict[str, Any] = {"final_url": final_url, "total_size": total_size}
            state_lock = threading.Lock()

            def _gen() -> Iterable[Tuple[str, int, bytes]]:
                max_in_flight = max(max_workers * 4, 8)
                with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                    pending: deque = deque()
                    idx = 0
                    while idx < len(entries) and len(pending) < max_in_flight:
                        pending.append(pool.submit(_fetch_remote_zip_entry, url, state, state_lock, entries[idx]))
                        idx += 1
                    while pending:
                        fut = pending.popleft()
                        item = fut.result()
                        if idx < len(entries):
                            pending.append(pool.submit(_fetch_remote_zip_entry, url, state, state_lock, entries[idx]))
                            idx += 1
                        yield item

            return f"stream:{url}", _gen()
        except Exception as exc:
            last_err = exc
            print(f"[WARN] Remote Range inspection failed for {url}: {exc}", flush=True)
    raise RuntimeError(f"Remote HTTP Range streaming unavailable across all mirrors: {last_err}")


def _download_with_fallback(urls: Sequence[str], dest_zip: Path) -> str:
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    last_err: Optional[Exception] = None
    for url in urls:
        tmp_part = dest_zip.with_suffix(".part")
        try:
            if tmp_part.exists():
                tmp_part.unlink()
            print(f"[DOWNLOAD] Fetching {url} -> {dest_zip.name}", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "SPECTRA-LHI-Tier1-Validator/2.2"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                downloaded = 0
                next_log_mb = 250
                with open(tmp_part, "wb") as out_f:
                    while True:
                        chunk = resp.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        out_f.write(chunk)
                        downloaded += len(chunk)
                        mb = downloaded / (1024 * 1024)
                        if mb >= next_log_mb:
                            pct_s = f" ({downloaded / total * 100.0:.0f}%)" if total > 0 else ""
                            print(f"  ... {mb:.0f} MB{pct_s}", flush=True)
                            next_log_mb += 250
            tmp_part.replace(dest_zip)
            # Verify ZIP signature
            with open(dest_zip, "rb") as f:
                if f.read(4) != b"PK\x03\x04":
                    raise RuntimeError(f"Downloaded file is not a valid ZIP archive: {url}")
            print(f"[OK] Downloaded {dest_zip.stat().st_size / (1024*1024):.1f} MB from {url}", flush=True)
            return url
        except Exception as exc:
            last_err = exc
            print(f"[WARN] Download failed for {url}: {exc}", flush=True)
            if tmp_part.exists():
                tmp_part.unlink()
            if dest_zip.exists():
                dest_zip.unlink()
    raise RuntimeError(f"All mirror URLs failed for {dest_zip.name}: {last_err}")


class LockedV22Evaluator:
    """Deterministic locked-weight v2.2 inference runner (strictly zero refitting)."""

    def __init__(self, artifact_dir: Path, thresholds_yaml: Path) -> None:
        self.artifact_dir = Path(artifact_dir).resolve()
        self.thresholds_yaml = Path(thresholds_yaml).resolve()
        self.ts_path = self.artifact_dir / "spectra_lhi_v2_2.ts"
        self.cal_path = self.artifact_dir / "calibrator_v2_2.npz"
        self.exp_log_path = self.artifact_dir / "experiment_log.json"
        self.dedup_path = self.artifact_dir / "dedup_verification_report_v2.2.json"

        for req in (self.ts_path, self.cal_path, self.thresholds_yaml):
            if not req.is_file():
                raise FileNotFoundError(f"Missing required locked v2.2 artifact: {req}")

        self.policy = load_v2_2_calibration_policy(
            str(self.artifact_dir), thresholds_yaml_path=str(self.thresholds_yaml)
        )
        self.thresholds_cfg = self.policy["thresholds_cfg"]
        if not str(self.thresholds_cfg.get("status") or "").startswith("LOCKED_VALIDATION_V2_"):
            raise RuntimeError(f"Thresholds YAML is not locked: {self.thresholds_cfg.get('status')}")

        self.calibrated_set = set(self.policy["calibrated_classes"])
        self.suppressed_classes = list(self.policy["suppressed_classes"])
        self.banner_threshold_pneumo_pct = float(self.policy["banner_threshold_pneumo_pct"])
        self.banner_threshold_pneumo = float(
            (self.thresholds_cfg.get("safety_banners") or {}).get("banner_threshold_pneumo")
            or (self.banner_threshold_pneumo_pct / 100.0)
        )

        self.exp_log = json.loads(self.exp_log_path.read_text(encoding="utf-8")) if self.exp_log_path.is_file() else {}
        self.input_size = int((self.exp_log.get("config") or {}).get("image_size", 512))
        self.trim_dark_borders = bool((self.exp_log.get("config") or {}).get("trim_dark_borders", False))

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cpu":
            torch.set_num_threads(max(4, os.cpu_count() or 4))

        self.model = torch.jit.load(str(self.ts_path), map_location=self.device).eval()
        self._mean = IMAGENET_MEAN.to(self.device)
        self._std = IMAGENET_STD.to(self.device)

        with np.load(self.cal_path, allow_pickle=False) as cal:
            cal_labels = [str(x) for x in cal["labels"].tolist()]
            if cal_labels != list(PATHOLOGY_LABELS):
                raise ValueError(f"Label mismatch: {cal_labels}")
            self.scales = np.asarray(cal["scales"], dtype=np.float32)
            self.biases = np.asarray(cal["biases"], dtype=np.float32)
            self.methods = [str(x) for x in cal["method_per_class"].tolist()]
            self.iso_x = np.asarray(cal["iso_x"], dtype=np.float32)
            self.iso_y = np.asarray(cal["iso_y"], dtype=np.float32)
            self.iso_lengths = np.asarray(cal["iso_lengths"], dtype=np.int32)

    def _preprocess_gray(self, gray_u8: np.ndarray) -> torch.Tensor:
        work = trim_dark_borders_safe(gray_u8) if self.trim_dark_borders else gray_u8
        lb = letterbox_1to1(work, target_size=self.input_size, pad_value=0)
        ten_3ch = build_3ch_radiological_tensor(
            lb.astype(np.float32), target_size=self.input_size, is_monitor_photo=False
        )
        return torch.from_numpy(ten_3ch)

    def _calibrate_batch(self, logits_np: np.ndarray) -> np.ndarray:
        p_raw = _sigmoid_np(logits_np)
        p_cal = _sigmoid_np(logits_np * self.scales[None, :] + self.biases[None, :]).astype(np.float64)
        for c_idx, lbl in enumerate(PATHOLOGY_LABELS):
            if lbl not in self.calibrated_set:
                p_cal[:, c_idx] = 0.0
                continue
            if self.methods[c_idx] == "isotonic":
                n_pts = int(self.iso_lengths[c_idx])
                if n_pts >= 2:
                    xp = self.iso_x[c_idx, :n_pts]
                    yp = self.iso_y[c_idx, :n_pts]
                    p_cal[:, c_idx] = np.interp(p_raw[:, c_idx], xp, yp)
        return np.clip(p_cal, 0.0, 1.0)

    def _forward_logits_batch(self, gray_images: Sequence[np.ndarray]) -> np.ndarray:
        tensors = torch.stack([self._preprocess_gray(g) for g in gray_images], dim=0).to(self.device)
        tensors = (tensors - self._mean) / self._std
        with torch.inference_mode():
            path_logits, _, _, _ = self.model(tensors)
        return path_logits.detach().cpu().numpy().astype(np.float64)

    def predict_batch(self, gray_images: Sequence[np.ndarray]) -> np.ndarray:
        return self._calibrate_batch(self._forward_logits_batch(gray_images))

    def predict_batch_tta_2view(self, gray_images: Sequence[np.ndarray], center_frac: float = 0.94) -> np.ndarray:
        """Read-only 2-view diagnostic TTA (1.00x + mild 0.94x center scale averaged in logit space)."""
        z1 = self._forward_logits_batch(gray_images)
        cropped: List[np.ndarray] = []
        for g in gray_images:
            h, w = g.shape[:2]
            dy = max(0, int(round((1.0 - float(center_frac)) * 0.5 * h)))
            dx = max(0, int(round((1.0 - float(center_frac)) * 0.5 * w)))
            if h - 2 * dy >= 16 and w - 2 * dx >= 16:
                cropped.append(g[dy : h - dy, dx : w - dx])
            else:
                cropped.append(g)
        z2 = self._forward_logits_batch(cropped)
        return self._calibrate_batch(0.5 * (z1 + z2))


def _iter_cohort_from_zip(zip_path: Path, filename_re: re.Pattern[str]) -> List[Tuple[str, int, bytes]]:
    seen: Dict[str, Tuple[int, bytes]] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in sorted(zf.infolist(), key=lambda x: x.filename):
            if info.is_dir():
                continue
            low = info.filename.lower()
            if "__macosx" in low or "mask" in low or "manualmask" in low:
                continue
            base = Path(info.filename).name
            m = filename_re.match(base)
            if not m:
                continue
            if base not in seen:
                label = int(m.group(1))
                seen[base] = (label, zf.read(info.filename))
    return [(k, seen[k][0], seen[k][1]) for k in sorted(seen.keys())]


def _iter_cohort_from_dir(root_dir: Path, filename_re: re.Pattern[str]) -> List[Tuple[str, int, bytes]]:
    seen: Dict[str, Tuple[int, bytes]] = {}
    for p in sorted(root_dir.rglob("*")):
        if not p.is_file():
            continue
        low = str(p).lower()
        if "mask" in low or "manualmask" in low:
            continue
        m = filename_re.match(p.name)
        if not m:
            continue
        if p.name not in seen:
            seen[p.name] = (int(m.group(1)), p.read_bytes())
    return [(k, seen[k][0], seen[k][1]) for k in sorted(seen.keys())]


def evaluate_cohort_records(
    cohort_name: str,
    samples: Iterable[Tuple[str, int, bytes]],
    evaluator: LockedV22Evaluator,
    batch_size: int = 8,
    n_boot: int = 1000,
    eval_tta: bool = False,
    total_expected: Optional[int] = None,
) -> Dict[str, Any]:
    tb_idx = PATHOLOGY_LABELS.index("TB_ACT_INFILTRATE")
    ptx_idx = PATHOLOGY_LABELS.index("CRIT_PNEUMOTHORAX")
    sup_idxs = [PATHOLOGY_LABELS.index(c) for c in evaluator.suppressed_classes]

    if total_expected is None and isinstance(samples, Sequence):
        total_expected = len(samples)

    y_tb_list: List[int] = []
    p_tb_list: List[float] = []
    p_tb_tta_list: List[float] = []
    p_ptx_list: List[float] = []
    sup_max_val = 0.0
    hashes: List[str] = []

    buf_imgs: List[np.ndarray] = []
    t0 = datetime.datetime.now(datetime.timezone.utc)
    seen_count = 0

    def _flush_batch() -> None:
        nonlocal sup_max_val
        if not buf_imgs:
            return
        cal_probs = evaluator.predict_batch(buf_imgs)
        p_tb_list.extend(cal_probs[:, tb_idx].tolist())
        p_ptx_list.extend(cal_probs[:, ptx_idx].tolist())
        if eval_tta:
            tta_probs = evaluator.predict_batch_tta_2view(buf_imgs)
            p_tb_tta_list.extend(tta_probs[:, tb_idx].tolist())
        if sup_idxs:
            sup_max_val = max(sup_max_val, float(np.max(np.abs(cal_probs[:, sup_idxs]))))
        buf_imgs.clear()

    for idx, (fname, lbl, raw_bytes) in enumerate(samples, start=1):
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise RuntimeError(f"Failed to decode CXR bytes for {cohort_name}/{fname}")
        hashes.append(hashlib.sha256(raw_bytes).hexdigest())
        y_tb_list.append(int(lbl))
        buf_imgs.append(gray)
        seen_count = idx

        if len(buf_imgs) >= batch_size:
            _flush_batch()
        if idx % 50 == 0 or (total_expected is not None and idx == total_expected):
            denom_s = str(total_expected) if total_expected is not None else "?"
            print(f"  [{cohort_name}] {idx}/{denom_s} evaluated...", flush=True)

    _flush_batch()
    if total_expected is not None and seen_count != total_expected:
        raise RuntimeError(f"Expected {total_expected} streamed {cohort_name} CXRs, got {seen_count}")
    if total_expected is None and seen_count > 0 and seen_count % 50 != 0:
        print(f"  [{cohort_name}] {seen_count}/{seen_count} evaluated...", flush=True)

    elapsed_s = (datetime.datetime.now(datetime.timezone.utc) - t0).total_seconds()
    y_tb = np.asarray(y_tb_list, dtype=np.int64)
    p_tb = np.asarray(p_tb_list, dtype=np.float64)
    p_ptx = np.asarray(p_ptx_list, dtype=np.float64)
    p_tb_tta = np.asarray(p_tb_tta_list, dtype=np.float64) if eval_tta else None

    metrics = summarize_cohort_arrays(
        cohort_name=cohort_name,
        y_tb=y_tb,
        p_tb=p_tb,
        p_ptx=p_ptx,
        evaluator=evaluator,
        sup_max_val=sup_max_val,
        elapsed_s=elapsed_s,
        n_boot=n_boot,
        p_tb_tta=p_tb_tta,
    )
    return {
        "metrics": metrics,
        "arrays": {"y_tb": y_tb, "p_tb": p_tb, "p_ptx": p_ptx, "p_tb_tta": p_tb_tta, "sha256s": hashes},
    }


def summarize_cohort_arrays(
    cohort_name: str,
    y_tb: np.ndarray,
    p_tb: np.ndarray,
    p_ptx: np.ndarray,
    evaluator: LockedV22Evaluator,
    sup_max_val: float = 0.0,
    elapsed_s: Optional[float] = None,
    n_boot: int = 1000,
    p_tb_tta: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    tb_thr = float(evaluator.thresholds_cfg["classes"]["TB_ACT_INFILTRATE"]["threshold"])
    ptx_clin_thr = float(evaluator.thresholds_cfg["classes"]["CRIT_PNEUMOTHORAX"]["threshold"])
    ptx_ban_thr = float(evaluator.banner_threshold_pneumo)

    auroc, auprc = _compute_binary_auc_ap(y_tb, p_tb)
    ece10, brier = _compute_ece10(p_tb, y_tb)
    cm = _threshold_confusion_metrics(y_tb, p_tb, tb_thr)
    ops = _operating_point_summaries(y_tb, p_tb)
    sat = _saturation_summary(p_tb.tolist())
    boot_ci = compute_stratified_bootstrap_ci(y_tb, p_tb, thr=tb_thr, n_boot=n_boot)

    tta_diag: Optional[Dict[str, Any]] = None
    if p_tb_tta is not None and len(p_tb_tta) == len(y_tb):
        t_auc, t_ap = _compute_binary_auc_ap(y_tb, p_tb_tta)
        t_ece, _ = _compute_ece10(p_tb_tta, y_tb)
        t_cm = _threshold_confusion_metrics(y_tb, p_tb_tta, tb_thr)
        tta_diag = {
            "auroc": round(t_auc, 4),
            "auprc": round(t_ap, 4),
            "ece10": round(t_ece, 5),
            "sensitivity": t_cm["sensitivity"],
            "specificity": t_cm["specificity"],
        }

    def _ptx_fp_stats(mask: np.ndarray) -> Dict[str, Any]:
        sub = p_ptx[mask]
        n_sub = int(len(sub))
        if n_sub == 0:
            return {"n": 0}
        fp_ban = int(np.sum(sub >= ptx_ban_thr))
        fp_clin = int(np.sum(sub >= ptx_clin_thr))
        return {
            "n": n_sub,
            "banner_fp_count_at_locked_pct": fp_ban,
            "banner_fp_rate_pct": round((fp_ban / float(n_sub)) * 100.0, 2),
            "clinical_fp_count_at_locked_pct": fp_clin,
            "clinical_fp_rate_pct": round((fp_clin / float(n_sub)) * 100.0, 2),
            "median_pct": round(float(np.median(sub)) * 100.0, 2),
            "p90_pct": round(float(np.percentile(sub, 90)) * 100.0, 2),
            "p95_pct": round(float(np.percentile(sub, 95)) * 100.0, 2),
            "max_pct": round(float(np.max(sub)) * 100.0, 2),
        }

    diagnostic_ops = {
        f"thr_{int(round(t * 100))}pct": _threshold_confusion_metrics(y_tb, p_tb, t)
        for t in (0.50, 0.30, 0.20)
    }

    out = {
        "cohort": cohort_name,
        "n_total": int(len(y_tb)),
        "n_tb_pos": int(np.sum(y_tb == 1)),
        "n_tb_neg": int(np.sum(y_tb == 0)),
        "tb_prevalence_pct": round(float(np.mean(y_tb)) * 100.0, 2),
        "ptb_metrics": {
            "auroc": round(auroc, 4),
            "auprc": round(auprc, 4),
            "ece10": round(ece10, 5),
            "brier_score": round(brier, 5),
            **cm,
            **ops,
            "bootstrap_95ci": boot_ci,
        },
        "diagnostic_operating_points_readonly": diagnostic_ops,
        "saturation_check": sat,
        "pneumothorax_false_positive_banner": {
            "locked_banner_threshold_pct": round(ptx_ban_thr * 100.0, 2),
            "locked_clinical_threshold_pct": round(ptx_clin_thr * 100.0, 2),
            "all_non_ptx_cohort": _ptx_fp_stats(np.ones(len(y_tb), dtype=bool)),
            "normal_only": _ptx_fp_stats(y_tb == 0),
            "tb_positive_only": _ptx_fp_stats(y_tb == 1),
        },
        "suppressed_uncalibrated_max_prob": float(sup_max_val),
        "elapsed_sec": round(float(elapsed_s), 2) if elapsed_s is not None else None,
    }
    if tta_diag is not None:
        out["tta_2view_diagnostic_readonly"] = tta_diag
    return out


def _evaluate_go_no_go_gate(
    combined: Dict[str, Any],
    exp_log: Dict[str, Any],
    dedup_report: Dict[str, Any],
    v21_baseline: Dict[str, Any],
) -> Dict[str, Any]:
    ptb = combined["ptb_metrics"]
    sat = combined["saturation_check"]
    ptx_fp = combined["pneumothorax_false_positive_banner"]
    best_val_auroc = float(exp_log.get("best_val_macro_auroc") or 0.0)
    last_hist = (exp_log.get("history") or [{}])[-1]
    val_spn = max((float(h.get("val_spn_auroc") or 0.0) for h in (exp_log.get("history") or [])), default=0.0)
    val_ptx = max((float(h.get("val_pneumo_auroc") or 0.0) for h in (exp_log.get("history") or [])), default=0.0)

    checks = {
        "zero_tier1_leakage": bool(dedup_report.get("passed") and dedup_report.get("leaked_into_manifest", -1) == 0),
        "combined_tier1_ptb_auroc_ge_0_88": bool(ptb["auroc"] >= 0.88),
        "combined_tier1_ptb_sens_ge_0_85": bool(ptb["sensitivity"] >= 0.85),
        "combined_tier1_ptb_spec_ge_0_75": bool(ptb["specificity"] >= 0.75),
        "combined_tier1_ptb_ppv_ge_0_75": bool(ptb["ppv"] >= 0.75),
        "combined_tier1_ptb_ece10_lt_0_08": bool(ptb["ece10"] < 0.08),
        "anti_saturation_max_identical_le_5pct": bool(sat["passes_le_5pct_saturation_guard"]),
        "zero_88_99_ceiling_clamps": bool(sat["ceiling_88_99_count"] == 0),
        "normal_ptx_banner_fp_rate_le_15pct": bool(ptx_fp["normal_only"]["banner_fp_rate_pct"] <= 15.0),
        "val_ptx_auroc_ge_0_90": bool(val_ptx >= 0.90),
        "val_spn_auroc_ge_0_75": bool(val_spn >= 0.75),
        "all_6_uncalibrated_heads_suppressed": bool(combined["suppressed_uncalibrated_max_prob"] == 0.0),
        "beats_v2_1_1_blind_audit_ppv_0_20": bool(ptb["ppv"] > 0.20),
    }
    mandatory_core = (
        checks["zero_tier1_leakage"]
        and checks["combined_tier1_ptb_auroc_ge_0_88"]
        and checks["combined_tier1_ptb_sens_ge_0_85"]
        and checks["anti_saturation_max_identical_le_5pct"]
        and checks["all_6_uncalibrated_heads_suppressed"]
        and checks["val_ptx_auroc_ge_0_90"]
    )
    all_passed = all(checks.values())
    if all_passed:
        verdict = "CONDITIONAL_GO_FOR_SHADOW_STAGING (Pending Radiopaedia/RM Holdout Spot-Check & 6-Head Retraining in v2.3)"
    elif mandatory_core:
        verdict = "CONDITIONAL_GO_PILOT_WITH_MO_REVIEW (Strong PTB AUROC/Anti-Saturation/Suppression; Check Calibration/Specificity Tradeoff)"
    else:
        verdict = "NO_GO (Core Tier-1 Threshold Gate Not Met)"

    return {
        "verdict": verdict,
        "all_checks_passed": all_passed,
        "mandatory_core_passed": mandatory_core,
        "checks": checks,
        "v2_1_1_reference": v21_baseline,
        "colab_best_val_macro_auroc": best_val_auroc,
    }


def _load_v21_baseline() -> Dict[str, Any]:
    rep_p = REPO_ROOT / "deep-learning" / "spectra-lhi-v2" / "artifacts_v2_1_512_convnext_tiny" / "training_report_v2_1.json"
    gate_p = REPO_ROOT / "deep-learning" / "spectra-lhi-v2" / "artifacts_v2_1_512_convnext_tiny" / "gate_report_v2_1.json"
    v21_rep = json.loads(rep_p.read_text(encoding="utf-8")) if rep_p.is_file() else {}
    v21_gate = json.loads(gate_p.read_text(encoding="utf-8")) if gate_p.is_file() else {}
    sub_src = ((v21_rep.get("subgroup_fairness_val_tb") or {}).get("by_source") or {}).get("subgroups") or {}
    return {
        "val_macro_auroc": (v21_rep.get("id_val_metrics") or {}).get("macro_auroc"),
        "val_ece10_platt": ((v21_rep.get("calibration_comparison_val") or {}).get("vector_platt_scaling") or {}).get("ece10"),
        "shenzhen_leakage_contaminated_val_n": (sub_src.get("Shenzhen_Hospital") or {}).get("n"),
        "montgomery_leakage_contaminated_val_n": (sub_src.get("Montgomery_NLM") or {}).get("n"),
        "external_ood_ieee8023_auroc": ((v21_gate.get("checks") or {}).get("2_external_ood_ieee8023") or {}).get("v2_1_auroc"),
        "blind_audit_clinical_notes": "PTB PPV=0.20 (false-positive inflation), missed Miliary TB, Pneumothorax 0/3, SPN 0/2, score saturation at 88.0/99.0",
    }


def _build_markdown_report(payload: Dict[str, Any]) -> str:
    cal_rows = payload["calibration_summary_11_vs_6"]
    comb = payload["cohorts"]["Combined_Tier1_800"]
    sz = payload["cohorts"]["Shenzhen"]
    mc = payload["cohorts"]["Montgomery"]
    ptx = comb["pneumothorax_false_positive_banner"]
    gate = payload["go_no_go_gate"]
    dedup = payload["dedup_verification_report"]
    exp = payload["colab_training_summary"]
    ver = str(payload.get("version_label") or "v2.2")
    th_name = Path(str(payload.get("thresholds_yaml") or f"config/thresholds_{ver}.yaml")).name
    best_epoch = exp.get("best_epoch") or 23
    v22_ref = payload.get("v2_2_reference") or {}

    lines = [
        f"# SPECTRA-LHI {ver} — Locked Tier-1 External Validation & Production Gate Report",
        "",
        f"- **Generated (UTC):** `{payload['evaluated_at_utc']}`",
        f"- **Evaluated Model:** `spectra_lhi_v2_2.ts` (`ConvNeXt-Tiny + FPN 512px`, Colab Pro Epoch {best_epoch} best, `{ver}`)",
        f"- **Threshold Policy:** `LOCKED_VALIDATION_{ver.upper().replace('.', '_')}` (`config/{th_name}` — zero test-set refitting/retuning)",
        f"- **Go / No-Go Gate Verdict:** **{gate['verdict']}**",
        "",
        "---",
        "",
        "## 1. Anti-Leakage & Training Provenance (Colab Pro + Tier-1 Exclusion Vault)",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Tier-1 Vault Excluded (`Shenzhen 662 + Montgomery 138`) | `{dedup.get('tier1_vault_images')}` images |",
        f"| Candidates Scanned (Multi-Source Pool) | `{dedup.get('candidates_scanned')}` |",
        f"| Clean Images Retained | `{dedup.get('clean_retained')}` |",
        f"| Blocked via Perceptual Hash (`pHash64` / `pHash+dHash` / `dHash256`) | `{dedup.get('blocked_by_phash64', 0)}` / `{dedup.get('blocked_by_phash64_dhash256', 0)}` / `{dedup.get('blocked_by_dhash256', 0)}` |",
        f"| Internal Duplicates Removed | `{dedup.get('internal_duplicates_removed')}` |",
        f"| Tier-1 Leaked into Manifest | `{dedup.get('leaked_into_manifest')}` (`passed={dedup.get('passed')}`) |",
        f"| Colab Pro Best Val Macro-AUROC | `{exp.get('best_val_macro_auroc')}` (Early-stop enabled, epoch best {best_epoch}) |",
        f"| Colab Pro Best Val PTB / PTX / SPN AUROC | `{exp.get('best_val_tb_auroc')}` / `{exp.get('best_val_pneumo_auroc')}` / `{exp.get('best_val_spn_auroc')}` |",
        f"| Calibrated vs Suppressed Heads | `{len(cal_rows['calibrated'])}` calibrated (`ECE10 < 0.05`) / `{len(cal_rows['suppressed'])}` suppressed |",
        f"| Suppressed Uncalibrated Heads (forced `0.0`, suppressed from UI/PDF) | `{', '.join(cal_rows['suppressed'])}` |",
        "",
        "---",
        "",
        "## 2. Locked Tier-1 PTB (`TB_ACT_INFILTRATE`) Performance (Zero Refitting)",
        "",
        f"Locked validation clinical threshold (`sensitivity >= 0.90` on val): **`{comb['ptb_metrics']['threshold_pct']:.1f}%`** (`{comb['ptb_metrics']['threshold']}`).",
        "",
        "| Cohort | N (TB+ / Normal) | AUROC | AUPRC | Sens | Spec | PPV | NPV | ECE10 | Sens@95Spec | Sp@90Se | Max 1-dp Repeat % |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cname, cdata in (("Shenzhen", sz), ("Montgomery", mc), ("Combined Tier-1", comb)):
        m = cdata["ptb_metrics"]
        s = cdata["saturation_check"]
        lines.append(
            f"| **{cname}** | {cdata['n_total']} ({cdata['n_tb_pos']} / {cdata['n_tb_neg']}) | "
            f"{m['auroc']:.4f} | {m['auprc']:.4f} | {m['sensitivity']:.4f} | {m['specificity']:.4f} | "
            f"{m['ppv']:.4f} | {m['npv']:.4f} | {m['ece10']:.5f} | {m['sens_at_95spec']:.4f} | "
            f"{m['spec_at_90sens']:.4f} | {s['max_identical_1dp_pct']:.2f}% ({s['most_common_1dp_score_pct']}%) |"
        )

    lines.extend(
        [
            "",
            f"- **Saturation Guard (`<= 5.0%` identical 1-d.p. scores):** Combined max identical 1-d.p. rate is **`{comb['saturation_check']['max_identical_1dp_pct']:.2f}%`** (`{comb['saturation_check']['unique_1dp_scores']}` unique 1-d.p. values across 800 images; `88.0%`/`99.0%` ceiling count = `{comb['saturation_check']['ceiling_88_99_count']}`).",
            "",
            "### 2a. Stratified 1,000-Iteration Bootstrap 95% Confidence Intervals",
            "",
            "| Cohort | AUROC [95% CI] | Sens [95% CI] | Spec [95% CI] | PPV [95% CI] | NPV [95% CI] | ECE10 [95% CI] |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for cname, cdata in (("Shenzhen", sz), ("Montgomery", mc), ("Combined Tier-1", comb)):
        m = cdata["ptb_metrics"]
        ci = m.get("bootstrap_95ci") or {}

        def _fmt_ci(key: str, dec: int = 4) -> str:
            vals = ci.get(key)
            if not vals or len(vals) != 2:
                return f"`{m.get(key, 0.0):.{dec}f}`"
            return f"`{m.get(key, 0.0):.{dec}f}` (`{vals[0]:.{dec}f}`–`{vals[1]:.{dec}f}`)"

        lines.append(
            f"| **{cname}** | {_fmt_ci('auroc')} | {_fmt_ci('sensitivity')} | {_fmt_ci('specificity')} | "
            f"{_fmt_ci('ppv')} | {_fmt_ci('npv')} | {_fmt_ci('ece10', 5)} |"
        )
    if comb.get("tta_2view_diagnostic_readonly"):
        t_c = comb["tta_2view_diagnostic_readonly"]
        lines.extend(
            [
                "",
                f"- **Read-Only 2-View TTA Diagnostic (Combined):** AUROC=`{t_c['auroc']:.4f}`, ECE10=`{t_c['ece10']:.5f}`, Sens=`{t_c['sensitivity']:.4f}`, Spec=`{t_c['specificity']:.4f}`.",
            ]
        )

    lines.extend(
        [
            "",
            "### 2b. Read-Only Diagnostic Operating Points (Informational Only — Gate Graded at Locked Threshold)",
            "",
            "| Cohort | Locked Thr (`{:.1f}%`) Sens / Spec | Read-Only `50%` Sens / Spec | Read-Only `30%` Sens / Spec | Read-Only `20%` Sens / Spec |".format(
                comb["ptb_metrics"]["threshold_pct"]
            ),
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for cname, cdata in (("Shenzhen", sz), ("Montgomery", mc), ("Combined Tier-1", comb)):
        m = cdata["ptb_metrics"]
        d = cdata.get("diagnostic_operating_points_readonly") or {}
        d50 = d.get("thr_50pct") or {}
        d30 = d.get("thr_30pct") or {}
        d20 = d.get("thr_20pct") or {}
        lines.append(
            f"| **{cname}** | `{m['sensitivity']:.4f}` / `{m['specificity']:.4f}` | "
            f"`{d50.get('sensitivity', 0.0):.4f}` / `{d50.get('specificity', 0.0):.4f}` | "
            f"`{d30.get('sensitivity', 0.0):.4f}` / `{d30.get('specificity', 0.0):.4f}` | "
            f"`{d20.get('sensitivity', 0.0):.4f}` / `{d20.get('specificity', 0.0):.4f}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Pneumothorax False-Positive Banner Rate on Non-Pneumothorax Tier-1 Cohorts",
            "",
            f"Locked validation `banner_threshold_pneumo` (`val sensitivity >= 0.95`): **`{ptx['locked_banner_threshold_pct']:.1f}%`** (replaces `v2.1.1` interim `20.0%`). Locked clinical threshold: **`{ptx['locked_clinical_threshold_pct']:.1f}%`**.",
            "",
            f"| Cohort Subset | N | Banner FP Count (`>= {ptx['locked_banner_threshold_pct']:.1f}%`) | Banner FP Rate | Clinical FP Rate (`>= {ptx['locked_clinical_threshold_pct']:.1f}%`) | Median PTX % | p95 PTX % | Max PTX % |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for cname, cdata in (("Shenzhen (All)", sz), ("Montgomery (All)", mc), ("Combined Tier-1 (All)", comb)):
        st = cdata["pneumothorax_false_positive_banner"]["all_non_ptx_cohort"]
        lines.append(
            f"| {cname} | {st['n']} | {st['banner_fp_count_at_locked_pct']} | {st['banner_fp_rate_pct']:.2f}% | "
            f"{st['clinical_fp_rate_pct']:.2f}% | {st['median_pct']:.2f}% | {st['p95_pct']:.2f}% | {st['max_pct']:.2f}% |"
        )
    lines.append(
        f"| **Combined Normal-Only (`y_tb=0`)** | {ptx['normal_only']['n']} | {ptx['normal_only']['banner_fp_count_at_locked_pct']} | "
        f"**{ptx['normal_only']['banner_fp_rate_pct']:.2f}%** | {ptx['normal_only']['clinical_fp_rate_pct']:.2f}% | "
        f"{ptx['normal_only']['median_pct']:.2f}% | {ptx['normal_only']['p95_pct']:.2f}% | {ptx['normal_only']['max_pct']:.2f}% |"
    )
    lines.append(
        f"| **Combined TB-Positive (`y_tb=1`)** | {ptx['tb_positive_only']['n']} | {ptx['tb_positive_only']['banner_fp_count_at_locked_pct']} | "
        f"{ptx['tb_positive_only']['banner_fp_rate_pct']:.2f}% | {ptx['tb_positive_only']['clinical_fp_rate_pct']:.2f}% | "
        f"{ptx['tb_positive_only']['median_pct']:.2f}% | {ptx['tb_positive_only']['p95_pct']:.2f}% | {ptx['tb_positive_only']['max_pct']:.2f}% |"
    )

    lines.extend(["", "---", ""])
    sat_cell = (
        f"**No Saturation (`PASS`)** (`max_1dp={comb['saturation_check']['max_identical_1dp_pct']:.2f}%`, `unique_1dp={comb['saturation_check']['unique_1dp_scores']}`, `88/99={comb['saturation_check']['ceiling_88_99_count']}`)"
        if comb["saturation_check"]["passes_le_5pct_saturation_guard"]
        else f"**Ceiling Clamps Eliminated (`88/99={comb['saturation_check']['ceiling_88_99_count']}`), Low-End Collapse (`FAIL`)** (`max_1dp={comb['saturation_check']['max_identical_1dp_pct']:.2f}%` at `{comb['saturation_check']['most_common_1dp_score_pct']}%`, `unique_1dp={comb['saturation_check']['unique_1dp_scores']}`)"
    )

    v23_ref = payload.get("v2_3_reference") or {}
    v24_ref = payload.get("v2_4_reference") or {}

    if ver not in ("v2.2", "v2.3", "v2.4") and v22_ref and v23_ref and v24_ref:
        def _ref_cols5(ref_obj: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
            co = ref_obj.get("cohorts") or {}
            cb = co.get("Combined_Tier1_800") or {}
            return (
                cb,
                co.get("Shenzhen") or {},
                co.get("Montgomery") or {},
                cb.get("ptb_metrics") or {},
                cb.get("saturation_check") or {},
                cb.get("pneumothorax_false_positive_banner") or {},
                ref_obj.get("colab_training_summary") or {},
                ref_obj.get("dedup_verification_report") or {},
            )

        _, v22_sz, v22_mc, v22_ptb, v22_sat, v22_ptx, v22_exp, v22_dedup = _ref_cols5(v22_ref)
        _, v23_sz, v23_mc, v23_ptb, v23_sat, v23_ptx, v23_exp, v23_dedup = _ref_cols5(v23_ref)
        _, v24_sz, v24_mc, v24_ptb, v24_sat, v24_ptx, v24_exp, v24_dedup = _ref_cols5(v24_ref)
        lines.extend(
            [
                f"## 4. Benchmark Comparison: `{ver}` vs `v2.4` vs `v2.3` vs `v2.2` vs `v2.1.1`",
                "",
                f"| Dimension | `v2.1.1` (Baseline) | `v2.2` (No-Go) | `v2.3` (No-Go) | `v2.4` (No-Go) | **`{ver}` (Current)** |",
                "| :--- | :--- | :--- | :--- | :--- | :--- |",
                f"| Tier-1 Leakage (`SZ+MC`) | Contaminated (`129+27`) | `0` leaked (`{v22_dedup.get('blocked_by_phash64')}` pruned) | `0` leaked (clean=`{v23_dedup.get('clean_retained')}`) | `0` leaked (clean=`{v24_dedup.get('clean_retained')}`) | **`0` leaked** (clean=`{dedup.get('clean_retained')}`) |",
                f"| Val Macro / PTB AUROC | ID Macro `0.9165` | `0.9088` / `0.9360` | `{v23_exp.get('best_val_macro_auroc')}` / `{v23_exp.get('best_val_tb_auroc')}` | `{v24_exp.get('best_val_macro_auroc')}` / `{v24_exp.get('best_val_tb_auroc')}` | **`{exp.get('best_val_macro_auroc')}` / `{exp.get('best_val_tb_auroc')}`** |",
                f"| Combined Tier-1 AUROC / ECE10 | PPV `0.20` | `{v22_ptb.get('auroc', 0.0):.4f}` / `{v22_ptb.get('ece10', 0.0):.5f}` | `{v23_ptb.get('auroc', 0.0):.4f}` / `{v23_ptb.get('ece10', 0.0):.5f}` | `{v24_ptb.get('auroc', 0.0):.4f}` / `{v24_ptb.get('ece10', 0.0):.5f}` | **`{comb['ptb_metrics']['auroc']:.4f}`** / **`{comb['ptb_metrics']['ece10']:.5f}`** |",
                f"| Combined Sens / Spec / PPV | PPV `0.20` | `{v22_ptb.get('sensitivity', 0.0):.4f}` / `{v22_ptb.get('specificity', 0.0):.4f}` / `{v22_ptb.get('ppv', 0.0):.4f}` | `{v23_ptb.get('sensitivity', 0.0):.4f}` / `{v23_ptb.get('specificity', 0.0):.4f}` / `{v23_ptb.get('ppv', 0.0):.4f}` | `{v24_ptb.get('sensitivity', 0.0):.4f}` / `{v24_ptb.get('specificity', 0.0):.4f}` / `{v24_ptb.get('ppv', 0.0):.4f}` | **`{comb['ptb_metrics']['sensitivity']:.4f}` / `{comb['ptb_metrics']['specificity']:.4f}` / `{comb['ptb_metrics']['ppv']:.4f}`** (`{comb['ptb_metrics']['threshold_pct']:.1f}%`) |",
                f"| Montgomery / Shenzhen AUROC | Contaminated | `{(v22_mc.get('ptb_metrics') or {}).get('auroc', 0.0):.4f}` / `{(v22_sz.get('ptb_metrics') or {}).get('auroc', 0.0):.4f}` | `{(v23_mc.get('ptb_metrics') or {}).get('auroc', 0.0):.4f}` / `{(v23_sz.get('ptb_metrics') or {}).get('auroc', 0.0):.4f}` | `{(v24_mc.get('ptb_metrics') or {}).get('auroc', 0.0):.4f}` / `{(v24_sz.get('ptb_metrics') or {}).get('auroc', 0.0):.4f}` | **`{mc['ptb_metrics']['auroc']:.4f}` / `{sz['ptb_metrics']['auroc']:.4f}`** |",
                f"| PTX Val / Normal Banner FP | `0/3`, `20%` banner | Val `{v22_exp.get('best_val_pneumo_auroc')}`, FP `{(v22_ptx.get('normal_only') or {}).get('banner_fp_rate_pct', 0.0):.2f}%` | Val `{v23_exp.get('best_val_pneumo_auroc')}`, FP `{(v23_ptx.get('normal_only') or {}).get('banner_fp_rate_pct', 0.0):.2f}%` | Val `{v24_exp.get('best_val_pneumo_auroc')}`, FP `{(v24_ptx.get('normal_only') or {}).get('banner_fp_rate_pct', 0.0):.2f}%` | Val **`{exp.get('best_val_pneumo_auroc')}`**, FP **`{ptx['normal_only']['banner_fp_rate_pct']:.2f}%`** (`{ptx['locked_banner_threshold_pct']:.1f}%`) |",
                f"| SPN Val AUROC | `0/2` missed | `{v22_exp.get('best_val_spn_auroc')}` | `{v23_exp.get('best_val_spn_auroc')}` | `{v24_exp.get('best_val_spn_auroc')}` | **`{exp.get('best_val_spn_auroc')}`** (ECE `{cal_rows['spn_ece10']}`) |",
                f"| Saturation / Max 1-dp | `88/99` clamps | `FAIL` (`{v22_sat.get('max_identical_1dp_pct', 0.0):.2f}%`) | `FAIL` (`{v23_sat.get('max_identical_1dp_pct', 0.0):.2f}%`) | `FAIL` (`{v24_sat.get('max_identical_1dp_pct', 0.0):.2f}%`, 88/99=`{v24_sat.get('ceiling_88_99_count', 0)}`) | {sat_cell} |",
                "| Uncalibrated Heads | Noisy scores | 6 suppressed | 6 suppressed | 6 suppressed | **6 heads strictly suppressed (`0.0`/`None`)** |",
                "",
            ]
        )
    elif ver not in ("v2.2", "v2.3") and v22_ref and v23_ref:
        def _ref_cols(ref_obj: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
            co = ref_obj.get("cohorts") or {}
            cb = co.get("Combined_Tier1_800") or {}
            return (
                cb,
                co.get("Shenzhen") or {},
                co.get("Montgomery") or {},
                cb.get("ptb_metrics") or {},
                cb.get("saturation_check") or {},
                cb.get("pneumothorax_false_positive_banner") or {},
                ref_obj.get("colab_training_summary") or {},
                ref_obj.get("dedup_verification_report") or {},
            )

        _, v22_sz, v22_mc, v22_ptb, v22_sat, v22_ptx, v22_exp, v22_dedup = _ref_cols(v22_ref)
        _, v23_sz, v23_mc, v23_ptb, v23_sat, v23_ptx, v23_exp, v23_dedup = _ref_cols(v23_ref)
        lines.extend(
            [
                f"## 4. Benchmark Comparison: `{ver}` vs `v2.3` vs `v2.2` vs `v2.1.1`",
                "",
                f"| Dimension | `SPECTRA-LHI v2.1.1` (Baseline) | `SPECTRA-LHI v2.2` (No-Go) | `SPECTRA-LHI v2.3` (No-Go) | **`SPECTRA-LHI {ver}` (Current)** |",
                "| :--- | :--- | :--- | :--- | :--- |",
                f"| Tier-1 Leakage (`SZ 662 + MC 138`) | Contaminated (`129` SZ + `27` MC) | `0` leaked (`{v22_dedup.get('blocked_by_phash64')}` pruned at `pHash<=6`) | `0` leaked (`{v23_dedup.get('blocked_by_phash64', 0)}` pruned at `pHash<=2`; clean=`{v23_dedup.get('clean_retained')}`) | **`0` leaked** (`{dedup.get('blocked_by_phash64', 0)}` pruned; clean=`{dedup.get('clean_retained')}`) |",
                f"| Colab Val Macro / PTB AUROC | ID Macro `0.9165` | `0.9088` / `0.9360` | `{v23_exp.get('best_val_macro_auroc')}` / `{v23_exp.get('best_val_tb_auroc')}` | **`{exp.get('best_val_macro_auroc')}` / `{exp.get('best_val_tb_auroc')}`** |",
                f"| Combined Tier-1 PTB AUROC / ECE10 | Blind Audit PPV `0.20` | `{v22_ptb.get('auroc', 0.0):.4f}` / `{v22_ptb.get('ece10', 0.0):.5f}` | `{v23_ptb.get('auroc', 0.0):.4f}` / `{v23_ptb.get('ece10', 0.0):.5f}` | **`{comb['ptb_metrics']['auroc']:.4f}`** / **`{comb['ptb_metrics']['ece10']:.5f}`** |",
                f"| Combined PTB Sens / Spec / PPV (Locked) | Blind Audit PPV `0.20` | `{v22_ptb.get('sensitivity', 0.0):.4f}` / `{v22_ptb.get('specificity', 0.0):.4f}` / `{v22_ptb.get('ppv', 0.0):.4f}` (`21.1%`) | `{v23_ptb.get('sensitivity', 0.0):.4f}` / `{v23_ptb.get('specificity', 0.0):.4f}` / `{v23_ptb.get('ppv', 0.0):.4f}` (`{v23_ptb.get('threshold_pct', 0.0):.1f}%`) | **`{comb['ptb_metrics']['sensitivity']:.4f}` / `{comb['ptb_metrics']['specificity']:.4f}` / `{comb['ptb_metrics']['ppv']:.4f}`** (`{comb['ptb_metrics']['threshold_pct']:.1f}%`) |",
                f"| Montgomery / Shenzhen PTB AUROC | Contaminated | `{(v22_mc.get('ptb_metrics') or {}).get('auroc', 0.0):.4f}` / `{(v22_sz.get('ptb_metrics') or {}).get('auroc', 0.0):.4f}` | `{(v23_mc.get('ptb_metrics') or {}).get('auroc', 0.0):.4f}` / `{(v23_sz.get('ptb_metrics') or {}).get('auroc', 0.0):.4f}` | **`{mc['ptb_metrics']['auroc']:.4f}` / `{sz['ptb_metrics']['auroc']:.4f}`** |",
                f"| Pneumothorax (`CRIT_PNEUMOTHORAX`) | `0/3` missed; interim `20%` banner | Val `{v22_exp.get('best_val_pneumo_auroc')}`, Normal FP `{(v22_ptx.get('normal_only') or {}).get('banner_fp_rate_pct', 0.0):.2f}%` | Val `{v23_exp.get('best_val_pneumo_auroc')}`, Normal FP `{(v23_ptx.get('normal_only') or {}).get('banner_fp_rate_pct', 0.0):.2f}%` | Val **`{exp.get('best_val_pneumo_auroc')}`**, Normal FP **`{ptx['normal_only']['banner_fp_rate_pct']:.2f}%`** (`{ptx['locked_banner_threshold_pct']:.1f}%`) |",
                f"| SPN / Nodule (`CA_SPN_NODULE`) | `0/2` missed | Val `{v22_exp.get('best_val_spn_auroc')}` | Val `{v23_exp.get('best_val_spn_auroc')}` | Val **`{exp.get('best_val_spn_auroc')}`** (ECE `{cal_rows['spn_ece10']}`) |",
                f"| Score Saturation / Max 1-dp Repeat | Frequent `88/99` clamps | `FAIL` (`{v22_sat.get('max_identical_1dp_pct', 0.0):.2f}%` at `0.0%`) | `FAIL` (`{v23_sat.get('max_identical_1dp_pct', 0.0):.2f}%` at `{v23_sat.get('most_common_1dp_score_pct', 0.0)}%`) | {sat_cell} |",
                "| Uncalibrated Heads | Emitted noisy scores | 6 heads suppressed (`0.0`/`None`) | 6 heads suppressed (`0.0`/`None`) | **6 heads strictly suppressed (`0.0`/`None`)** |",
                "",
            ]
        )
    elif ver != "v2.2" and v22_ref:
        v22_comb = (v22_ref.get("cohorts") or {}).get("Combined_Tier1_800") or {}
        v22_sz = (v22_ref.get("cohorts") or {}).get("Shenzhen") or {}
        v22_mc = (v22_ref.get("cohorts") or {}).get("Montgomery") or {}
        v22_ptb = v22_comb.get("ptb_metrics") or {}
        v22_sat = v22_comb.get("saturation_check") or {}
        v22_ptx = v22_comb.get("pneumothorax_false_positive_banner") or {}
        v22_exp = v22_ref.get("colab_training_summary") or {}
        v22_dedup = v22_ref.get("dedup_verification_report") or {}
        lines.extend(
            [
                f"## 4. Benchmark Comparison: `v2.3` vs `v2.2` vs `v2.1.1`",
                "",
                "| Dimension | `SPECTRA-LHI v2.1.1` (Baseline) | `SPECTRA-LHI v2.2` (No-Go) | **`SPECTRA-LHI v2.3` (Current)** |",
                "| :--- | :--- | :--- | :--- |",
                f"| Tier-1 Leakage (`SZ 662 + MC 138`) | Contaminated (`129` SZ + `27` MC in val; IEEE OOD `0.7441`) | `0` leaked (`{v22_dedup.get('blocked_by_phash64')}` pruned at `pHash<=6`) | **`0` leaked** (`{dedup.get('blocked_by_phash64', 0)}` pruned at `pHash<=2`; clean=`{dedup.get('clean_retained')}`) |",
                f"| Combined Tier-1 PTB AUROC / ECE10 | Blind Audit PPV `0.20` | `{v22_ptb.get('auroc', 0.0):.4f}` / ECE10 `{v22_ptb.get('ece10', 0.0):.5f}` | **`{comb['ptb_metrics']['auroc']:.4f}`** / ECE10 **`{comb['ptb_metrics']['ece10']:.5f}`** |",
                f"| Combined PTB Sens / Spec / PPV (Locked) | Blind Audit PPV `0.20` | `{v22_ptb.get('sensitivity', 0.0):.4f}` / `{v22_ptb.get('specificity', 0.0):.4f}` / `{v22_ptb.get('ppv', 0.0):.4f}` (`21.1%`) | **`{comb['ptb_metrics']['sensitivity']:.4f}` / `{comb['ptb_metrics']['specificity']:.4f}` / `{comb['ptb_metrics']['ppv']:.4f}`** (`{comb['ptb_metrics']['threshold_pct']:.1f}%`) |",
                f"| Montgomery / Shenzhen PTB AUROC | Contaminated | `{(v22_mc.get('ptb_metrics') or {}).get('auroc', 0.0):.4f}` / `{(v22_sz.get('ptb_metrics') or {}).get('auroc', 0.0):.4f}` | **`{mc['ptb_metrics']['auroc']:.4f}` / `{sz['ptb_metrics']['auroc']:.4f}`** |",
                f"| Pneumothorax (`CRIT_PNEUMOTHORAX`) | `0/3` missed; interim `20%` banner | Val AUROC `{v22_exp.get('best_val_pneumo_auroc')}`, Normal FP `{(v22_ptx.get('normal_only') or {}).get('banner_fp_rate_pct', 0.0):.2f}%` (`6.4%`) | Val AUROC **`{exp.get('best_val_pneumo_auroc')}`**, Normal FP **`{ptx['normal_only']['banner_fp_rate_pct']:.2f}%`** (`{ptx['locked_banner_threshold_pct']:.1f}%`) |",
                f"| SPN / Nodule (`CA_SPN_NODULE`) | `0/2` missed | Val AUROC `{v22_exp.get('best_val_spn_auroc')}` | Val AUROC **`{exp.get('best_val_spn_auroc')}`** (ECE `{cal_rows['spn_ece10']}`) |",
                f"| Score Saturation / Max 1-dp Repeat | Frequent `88.0%` / `99.0%` clamps | `FAIL` (`{v22_sat.get('max_identical_1dp_pct', 0.0):.2f}%` at `0.0%` Isotonic) | {sat_cell} |",
                "| Uncalibrated Heads | Emitted uncalibrated noisy scores | 6 heads strictly suppressed (`0.0`/`None`) | **6 heads strictly suppressed (`0.0`/`None`)** |",
                "",
            ]
        )
    else:
        lines.extend(
            [
                f"## 4. Benchmark Comparison: `{ver}` (Leak-Free Tier-1) vs `v2.1.1`",
                "",
                f"| Dimension | `SPECTRA-LHI v2.1.1` (Baseline) | `SPECTRA-LHI {ver}` (Locked Round 3) |",
                "| :--- | :--- | :--- |",
                f"| Tier-1 Leakage (`Shenzhen + Montgomery`) | Contaminated (`129` SZ + `27` MC inside val; IEEE OOD AUROC `0.7441`) | **Zero Leakage** (`800` Tier-1 images blocked; `{dedup.get('blocked_by_phash64')}` clones stripped) |",
                f"| Active PTB Clinical Discrimination | Blind Audit PPV `0.20` (severe false-positive inflation) | **Combined Tier-1 AUROC `{comb['ptb_metrics']['auroc']:.4f}`**, PPV **`{comb['ptb_metrics']['ppv']:.4f}`**, Spec **`{comb['ptb_metrics']['specificity']:.4f}`**, Sens **`{comb['ptb_metrics']['sensitivity']:.4f}`** |",
                f"| Pneumothorax Detection (`CRIT_PNEUMOTHORAX`) | `0/3` missed; interim `20%` banner threshold | Val AUROC **`{exp.get('best_val_pneumo_auroc')}`** (SIIM+VinDr), locked banner threshold **`{ptx['locked_banner_threshold_pct']:.1f}%`**, Normal FP rate **`{ptx['normal_only']['banner_fp_rate_pct']:.2f}%`** |",
                f"| SPN / Nodule (`CA_SPN_NODULE`) | `0/2` missed | Val AUROC **`{exp.get('best_val_spn_auroc')}`** (ECE `{cal_rows['spn_ece10']}`) |",
                f"| Output Score Saturation | Frequent `88.0%` / `99.0%` saturation clamps | {sat_cell} |",
                "| Uncalibrated Heads | Emitted noisy scores without strict runtime cutoff | **6 Uncalibrated Heads Strictly Masked/Suppressed to `0.0` / `None`** |",
                "",
            ]
        )

    failed_checks = [k for k, v in gate["checks"].items() if not v]
    lines.extend(
        [
            "---",
            "",
            "## 5. External Holdout Sets (Radiopaedia 30 & Radiology Masterclass 29)",
            "",
            f"- **Radiopaedia Holdout:** `{payload['external_holdouts']['radiopaedia']['status']}`",
            f"- **Radiology Masterclass Holdout:** `{payload['external_holdouts']['radiology_masterclass']['status']}`",
            "",
            "## 6. Automated Gate Checks",
            "",
            "| Check | Result |",
            "| :--- | :---: |",
        ]
    )
    for k, passed in gate["checks"].items():
        lines.append(f"| `{k}` | `{'PASS' if passed else 'FAIL'}` |")
    lines.extend(["", f"## 7. Automated `{ver}` Diagnostic Summary & Governance Note", ""])
    if ver == "v2.2":
        lines.extend(
            [
                f"- **Isotonic Piecewise-Constant Collapse (`ECE10={comb['ptb_metrics']['ece10']:.5f}`):** On `TB_ACT_INFILTRATE`, step-function Isotonic calibration selected on validation collapsed `{sz['saturation_check']['max_identical_1dp_count']}/{sz['n_total']}` (`{sz['saturation_check']['max_identical_1dp_pct']:.2f}%`) Shenzhen and `{comb['saturation_check']['max_identical_1dp_count']}/{comb['n_total']}` (`{comb['saturation_check']['max_identical_1dp_pct']:.2f}%`) Combined Tier-1 scores identically onto `0.0%` (`29` unique 1-d.p. values total; `spec_at_90sens = 0.0000`).",
                f"- **Shenzhen vs Montgomery Domain Shift (`{sz['ptb_metrics']['auroc']:.4f}` vs `{mc['ptb_metrics']['auroc']:.4f}` AUROC):** `dedup_verification_report_v2.2.json` blocked `{dedup.get('blocked_by_phash64')}` candidates at `pHash64 <= 6` against Shenzhen/Montgomery PA scans.",
            ]
        )
    else:
        lines.extend(
            [
                f"- **Tier-1 Generalization & Platt Calibration:** Combined 800-image AUROC = `{comb['ptb_metrics']['auroc']:.4f}` (Montgomery `{mc['ptb_metrics']['auroc']:.4f}`, Shenzhen `{sz['ptb_metrics']['auroc']:.4f}`), ECE10 = `{comb['ptb_metrics']['ece10']:.5f}`, `max_identical_1dp` = `{comb['saturation_check']['max_identical_1dp_pct']:.2f}%` across `{comb['saturation_check']['unique_1dp_scores']}` unique 1-d.p. bins.",
                f"- **Failed Gate Items (if any):** `{', '.join(failed_checks) if failed_checks else 'NONE (All 13 automated checks passed!)'}`",
            ]
        )
    lines.extend(
        [
            "- **Production Governance Decision:** Live `v2.1.1-prod` on Cloud Run (`spectrapkdkn-00024-g6q`) remains untouched until shadow/holdout review completes.",
            "",
        ]
    )
    return "\n".join(lines)


def run_tier1_validation(
    artifact_dir: Path,
    thresholds_yaml: Path,
    vault_dir: Path,
    output_json: Path,
    output_md: Path,
    batch_size: int = 8,
    radiopaedia_dir: Optional[Path] = None,
    rm_dir: Optional[Path] = None,
    version_label: str = "v2.2",
    v22_baseline_json: Optional[Path] = None,
    v23_baseline_json: Optional[Path] = None,
    v24_baseline_json: Optional[Path] = None,
    n_boot: int = 1000,
    eval_tta: bool = False,
) -> Dict[str, Any]:
    evaluator = LockedV22Evaluator(artifact_dir=artifact_dir, thresholds_yaml=thresholds_yaml)
    dedup_report = (
        json.loads((artifact_dir / "dedup_verification_report_v2.2.json").read_text(encoding="utf-8"))
        if (artifact_dir / "dedup_verification_report_v2.2.json").is_file()
        else {}
    )

    cohort_results: Dict[str, Dict[str, Any]] = {}
    cohort_arrays: Dict[str, Dict[str, Any]] = {}

    for cname, spec in TIER1_COHORT_SOURCES.items():
        local_dir = vault_dir / cname.lower()
        samples_iter: Iterable[Tuple[str, int, bytes]] = []
        source_used = "local_cache"
        expected_total = int(spec["expected_total"])
        expected_pos = int(spec["expected_pos"])
        expected_neg = int(spec["expected_neg"])
        used_stream = False

        if local_dir.exists():
            local_samples = _iter_cohort_from_dir(local_dir, spec["pattern"])
            if len(local_samples) == expected_total:
                n_pos = sum(1 for _, l, _ in local_samples if l == 1)
                n_neg = sum(1 for _, l, _ in local_samples if l == 0)
                if n_pos != expected_pos or n_neg != expected_neg:
                    raise RuntimeError(f"{cname} count mismatch: pos={n_pos}, neg={n_neg}")
                samples_iter = local_samples

        if not samples_iter:
            try:
                source_used, samples_iter = _prepare_remote_zip_stream(
                    spec["urls"],
                    spec["pattern"],
                    expected_total=expected_total,
                    expected_pos=expected_pos,
                    expected_neg=expected_neg,
                    max_workers=2,
                )
                used_stream = True
            except Exception as exc:
                print(f"[WARN] Remote Range stream fallback to full ZIP download for {cname}: {exc}", flush=True)
                zip_p = vault_dir / spec["zip_name"]
                source_used = _download_with_fallback(spec["urls"], zip_p)
                try:
                    full_samples = _iter_cohort_from_zip(zip_p, spec["pattern"])
                finally:
                    if zip_p.exists():
                        zip_p.unlink()
                        print(f"[CLEANUP] Deleted temporary archive {zip_p.name} to preserve SSD space.", flush=True)
                if len(full_samples) != expected_total:
                    raise RuntimeError(f"Expected {expected_total} {cname} CXRs, got {len(full_samples)}")
                n_pos = sum(1 for _, l, _ in full_samples if l == 1)
                n_neg = sum(1 for _, l, _ in full_samples if l == 0)
                if n_pos != expected_pos or n_neg != expected_neg:
                    raise RuntimeError(f"{cname} count mismatch: pos={n_pos}, neg={n_neg}")
                samples_iter = full_samples

        print(
            f"[EVAL] Running locked {version_label} inference on {cname} "
            f"({expected_total} CXRs: {expected_pos} TB / {expected_neg} Normal"
            f"{', zero-disk stream' if used_stream else ''})...",
            flush=True,
        )
        res = evaluate_cohort_records(
            cname,
            samples_iter,
            evaluator=evaluator,
            batch_size=batch_size,
            n_boot=n_boot,
            eval_tta=eval_tta,
            total_expected=expected_total,
        )
        res["metrics"]["source_url_or_dir"] = source_used
        cohort_results[cname] = res["metrics"]
        cohort_arrays[cname] = res["arrays"]

    # Combined Tier-1 (Shenzhen 662 + Montgomery 138 = 800)
    y_comb = np.concatenate([cohort_arrays["Shenzhen"]["y_tb"], cohort_arrays["Montgomery"]["y_tb"]])
    p_tb_comb = np.concatenate([cohort_arrays["Shenzhen"]["p_tb"], cohort_arrays["Montgomery"]["p_tb"]])
    p_ptx_comb = np.concatenate([cohort_arrays["Shenzhen"]["p_ptx"], cohort_arrays["Montgomery"]["p_ptx"]])
    p_tb_tta_comb = (
        np.concatenate([cohort_arrays["Shenzhen"]["p_tb_tta"], cohort_arrays["Montgomery"]["p_tb_tta"]])
        if (eval_tta and cohort_arrays["Shenzhen"].get("p_tb_tta") is not None and cohort_arrays["Montgomery"].get("p_tb_tta") is not None)
        else None
    )
    comb_metrics = summarize_cohort_arrays(
        cohort_name="Combined_Tier1_800",
        y_tb=y_comb,
        p_tb=p_tb_comb,
        p_ptx=p_ptx_comb,
        evaluator=evaluator,
        sup_max_val=max(
            cohort_results["Shenzhen"]["suppressed_uncalibrated_max_prob"],
            cohort_results["Montgomery"]["suppressed_uncalibrated_max_prob"],
        ),
        elapsed_s=(cohort_results["Shenzhen"].get("elapsed_sec") or 0.0) + (cohort_results["Montgomery"].get("elapsed_sec") or 0.0),
        n_boot=n_boot,
        p_tb_tta=p_tb_tta_comb,
    )
    cohort_results["Combined_Tier1_800"] = comb_metrics

    hist = evaluator.exp_log.get("history") or []
    best_ep = max(hist, key=lambda h: float(h.get("composite_score") or h.get("val_macro_auroc") or 0.0)) if hist else {}
    cal_rows = evaluator.policy.get("cal_rows") or {}
    v22_ref_data = {}
    if v22_baseline_json and v22_baseline_json.is_file() and version_label != "v2.2":
        v22_ref_data = json.loads(v22_baseline_json.read_text(encoding="utf-8"))
    v23_ref_data = {}
    if v23_baseline_json and v23_baseline_json.is_file() and version_label not in ("v2.2", "v2.3"):
        v23_ref_data = json.loads(v23_baseline_json.read_text(encoding="utf-8"))
    v24_ref_data = {}
    if v24_baseline_json and v24_baseline_json.is_file() and version_label not in ("v2.2", "v2.3", "v2.4"):
        v24_ref_data = json.loads(v24_baseline_json.read_text(encoding="utf-8"))

    payload: Dict[str, Any] = {
        "schema_version": f"spectra-{version_label}-tier1-validation",
        "version_label": version_label,
        "evaluated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "artifact_dir": str(artifact_dir),
        "thresholds_yaml": str(thresholds_yaml),
        "zero_test_set_refitting": True,
        "colab_training_summary": {
            "best_epoch": best_ep.get("epoch"),
            "best_val_macro_auroc": evaluator.exp_log.get("best_val_macro_auroc"),
            "best_val_tb_auroc": best_ep.get("val_tb_auroc"),
            "best_val_pneumo_auroc": best_ep.get("val_pneumo_auroc"),
            "best_val_spn_auroc": best_ep.get("val_spn_auroc"),
        },
        "calibration_summary_11_vs_6": {
            "calibrated": evaluator.policy["calibrated_classes"],
            "suppressed": evaluator.policy["suppressed_classes"],
            "spn_ece10": (cal_rows.get("CA_SPN_NODULE") or {}).get("selected_ece10"),
        },
        "dedup_verification_report": dedup_report,
        "cohorts": cohort_results,
        "external_holdouts": {
            "radiopaedia": {
                "status": "EVALUATED" if (radiopaedia_dir and radiopaedia_dir.exists()) else "NOT_CACHED_LOCALLY (Awaiting offline upload of 30 Radiopaedia cases; excluded from Round 2 training/val)",
            },
            "radiology_masterclass": {
                "status": "EVALUATED" if (rm_dir and rm_dir.exists()) else "NOT_CACHED_LOCALLY (Awaiting raw 29 RM CXR images; only rendered PDFs present locally; excluded from Round 2)",
            },
        },
    }
    if v22_ref_data:
        payload["v2_2_reference"] = {
            "colab_training_summary": v22_ref_data.get("colab_training_summary"),
            "dedup_verification_report": {
                k: (v22_ref_data.get("dedup_verification_report") or {}).get(k)
                for k in ("candidates_scanned", "clean_retained", "blocked_by_phash64", "leaked_into_manifest")
            },
            "cohorts": v22_ref_data.get("cohorts"),
        }
    if v23_ref_data:
        payload["v2_3_reference"] = {
            "colab_training_summary": v23_ref_data.get("colab_training_summary"),
            "dedup_verification_report": {
                k: (v23_ref_data.get("dedup_verification_report") or {}).get(k)
                for k in ("candidates_scanned", "clean_retained", "blocked_by_phash64", "leaked_into_manifest")
            },
            "cohorts": v23_ref_data.get("cohorts"),
        }
    if v24_ref_data:
        payload["v2_4_reference"] = {
            "colab_training_summary": v24_ref_data.get("colab_training_summary"),
            "dedup_verification_report": {
                k: (v24_ref_data.get("dedup_verification_report") or {}).get(k)
                for k in ("candidates_scanned", "clean_retained", "blocked_by_phash64", "leaked_into_manifest")
            },
            "cohorts": v24_ref_data.get("cohorts"),
        }
    payload["go_no_go_gate"] = _evaluate_go_no_go_gate(
        combined=comb_metrics,
        exp_log=evaluator.exp_log,
        dedup_report=dedup_report,
        v21_baseline=_load_v21_baseline(),
    )

    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    output_md.write_text(_build_markdown_report(payload), encoding="utf-8")
    return payload


def _cli() -> None:
    p = argparse.ArgumentParser(description="Run Locked Tier-1 External Validation (Shenzhen + Montgomery) on SPECTRA-LHI v2.2 - v2.5")
    p.add_argument("--artifact-dir", type=Path, default=V2_2_DIR / "artifacts_v2_2")
    p.add_argument("--thresholds-yaml", type=Path, default=REPO_ROOT / "config" / "thresholds_v2.2.yaml")
    p.add_argument("--vault-dir", type=Path, default=V2_2_DIR / "tier1_vault_readonly")
    p.add_argument("--output-json", type=Path, default=V2_2_DIR / "tier1_validation_metrics_v2.2.json")
    p.add_argument("--output-md", type=Path, default=V2_2_DIR / "tier1_validation_report_v2.2.md")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--radiopaedia-dir", type=Path, default=None)
    p.add_argument("--rm-dir", type=Path, default=None)
    p.add_argument("--version-label", "--version", dest="version_label", type=str, default="v2.2")
    p.add_argument("--v22-baseline-json", type=Path, default=V2_2_DIR / "tier1_validation_metrics_v2.2.json")
    p.add_argument("--v23-baseline-json", type=Path, default=V2_2_DIR / "tier1_validation_metrics_v2.3.json")
    p.add_argument("--v24-baseline-json", type=Path, default=V2_2_DIR / "tier1_validation_metrics_v2.4.json")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--eval-tta", action="store_true")
    args = p.parse_args()

    res = run_tier1_validation(
        artifact_dir=args.artifact_dir,
        thresholds_yaml=args.thresholds_yaml,
        vault_dir=args.vault_dir,
        output_json=args.output_json,
        output_md=args.output_md,
        batch_size=args.batch_size,
        radiopaedia_dir=args.radiopaedia_dir,
        rm_dir=args.rm_dir,
        version_label=args.version_label,
        v22_baseline_json=args.v22_baseline_json,
        v23_baseline_json=args.v23_baseline_json,
        v24_baseline_json=args.v24_baseline_json,
        n_boot=args.n_boot,
        eval_tta=args.eval_tta,
    )
    print(json.dumps({"cohorts": res["cohorts"], "go_no_go_gate": res["go_no_go_gate"]}, indent=2))


if __name__ == "__main__":
    _cli()
