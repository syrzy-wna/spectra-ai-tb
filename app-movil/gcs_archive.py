"""
Modul Arkib Radiologi Peribadi Google Cloud Storage (Dev-Only) — SPECTRA AI-TB.

Mengarkibkan imej Chest X-Ray (`original.png`, `annotated.png`), laporan klinikal
HTML (`report.html`), dan telemetri inferens (`metadata.json`) ke dalam bucket GCS
peribadi secara tidak menyekat (non-blocking) tanpa mengubah respons pengguna biasa.

Sekiranya `GCS_ARCHIVE_BUCKET` / `SPECTRA_ARCHIVE_BUCKET` tidak ditetapkan (cth.
semasa ujian unit tempatan luar talian), semua fungsi kembali dalam < 0.01 ms tanpa
mengimport atau menghubungi Google Cloud.
"""

from __future__ import annotations

import atexit
import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import hashlib
from io import BytesIO
import json
import os
import sys
import threading
from typing import Any, Dict, List, Optional, Tuple
import uuid

_MYT = timezone(timedelta(hours=8))
_CLIENT_LOCK = threading.Lock()
_STORAGE_CLIENT = None
_GCS_BUCKET = None

# Kawal RAM & konkurensi arkib latar supaya kontena 4 GiB Cloud Run kekal stabil
_ARCHIVE_SEM = threading.BoundedSemaphore(value=8)
_ARCHIVE_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="gcs-archive")
atexit.register(_ARCHIVE_EXECUTOR.shutdown, wait=True)


def get_archive_bucket_name() -> str:
    """Mengembalikan nama bucket GCS arkib pembangun jika dikonfigurasikan."""
    return (
        os.getenv("GCS_ARCHIVE_BUCKET", "").strip()
        or os.getenv("SPECTRA_ARCHIVE_BUCKET", "").strip()
    )


def is_archive_enabled() -> bool:
    """Semak sama ada arkib GCS diaktifkan secara eksplisit."""
    if not get_archive_bucket_name():
        return False
    flag = os.getenv("GCS_ARCHIVE_ENABLED", "1").strip().lower()
    return flag not in ("0", "false", "no", "off")


def get_gcs_bucket():
    """Inisialisasi lazy & thread-safe bagi klien serta objek Bucket GCS."""
    global _STORAGE_CLIENT, _GCS_BUCKET
    bucket_name = get_archive_bucket_name()
    if not bucket_name:
        return None
    if _GCS_BUCKET is not None and getattr(_GCS_BUCKET, "name", "") == bucket_name:
        return _GCS_BUCKET
    with _CLIENT_LOCK:
        if _GCS_BUCKET is not None and getattr(_GCS_BUCKET, "name", "") == bucket_name:
            return _GCS_BUCKET
        from google.cloud import storage  # lazy import supaya ujian luar talian bebas GCS

        _STORAGE_CLIENT = storage.Client()
        _GCS_BUCKET = _STORAGE_CLIENT.bucket(bucket_name)
        return _GCS_BUCKET


def _decode_data_url_bytes(raw_val: Optional[str]) -> bytes:
    """Menyahkod Data URL PNG/JPG Base64 kepada bait mentah secara selamat."""
    if not raw_val or not isinstance(raw_val, str):
        return b""
    s = raw_val.strip()
    if s.startswith("data:") and "," in s:
        s = s.split(",", 1)[1]
    s = s.replace("\n", "").replace("\r", "")
    missing = (-len(s)) % 4
    if missing:
        s += "=" * missing
    try:
        return base64.b64decode(s, validate=False)
    except Exception:
        return b""


def _compute_user_hash(user_ctx: Optional[Dict[str, Any]]) -> str:
    """Penghasilan hash 12-aksara bebas PII untuk laluan objek GCS."""
    if not isinstance(user_ctx, dict):
        return "anon"
    raw_id = str(
        user_ctx.get("email_normalized")
        or user_ctx.get("email")
        or user_ctx.get("user_id")
        or ""
    ).strip().lower()
    if not raw_id:
        return "anon"
    return hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:12]


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest() if data else ""


def _build_uploader_summary(user_ctx: Optional[Dict[str, Any]], user_hash: str) -> Dict[str, Any]:
    if not isinstance(user_ctx, dict) or not user_ctx.get("user_id"):
        return {
            "auth_verified": False,
            "user_hash": user_hash,
            "user_id": None,
            "email": None,
            "full_name": None,
            "facility": None,
            "auth_provider": None,
        }
    return {
        "auth_verified": True,
        "user_hash": user_hash,
        "user_id": user_ctx.get("user_id"),
        "email": user_ctx.get("email"),
        "full_name": user_ctx.get("full_name"),
        "facility": user_ctx.get("facility"),
        "designation": user_ctx.get("designation"),
        "auth_provider": user_ctx.get("last_login_method") or user_ctx.get("auth_provider"),
    }


def _redact_burned_in_corner_phi_png(png_bytes: bytes) -> Tuple[bytes, bool]:
    """Lindungi privasi PDPA dengan menghitamkan teks PHI PACS pada bucu kiri-atas sebelum arkib GCS."""
    if not png_bytes:
        return png_bytes, False
    flag = os.getenv("SPECTRA_GCS_REDACT_CORNER_PHI", "1").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return png_bytes, False
    try:
        import numpy as np
        from PIL import Image

        with Image.open(BytesIO(png_bytes)) as im:
            rgb = im.convert("RGB")
            arr = np.asarray(rgb, dtype=np.uint8).copy()
        h, w = arr.shape[:2]
        if h < 100 or w < 100:
            return png_bytes, False
        y_end = max(1, int(round(0.075 * h)))
        x_end = max(1, int(round(0.38 * w)))
        strip = arr[:y_end, :x_end]
        bright_frac = float(np.mean(strip.max(axis=2) >= 235))
        if bright_frac < 0.0020:
            return png_bytes, False
        arr[:y_end, :x_end] = 0
        out = BytesIO()
        Image.fromarray(arr, mode="RGB").save(out, format="PNG")
        return out.getvalue(), True
    except Exception:
        return png_bytes, False


def _upload_blob(
    bucket: Any,
    object_name: str,
    data: bytes,
    content_type: str,
    custom_meta: Optional[Dict[str, str]] = None,
) -> None:
    blob = bucket.blob(object_name)
    blob.cache_control = "private, no-store, max-age=0"
    if custom_meta:
        blob.metadata = custom_meta
    blob.upload_from_string(data, content_type=content_type, timeout=15)


def archive_analysis_async(
    original_b64: Optional[str],
    annotated_b64: Optional[str],
    report_html: Optional[str],
    metadata: Optional[Dict[str, Any]] = None,
    user_ctx: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, str]]:
    """
    Menjadualkan muat naik kes radiologi (imej asal, anotasi AI, laporan HTML, metadata)
    ke bucket GCS peribadi di benang latar tanpa menyekat `/analyze-image`.
    Mengembalikan `{"case_id": ..., "prefix": ...}` atau `None` jika dimatikan.
    """
    if not is_archive_enabled():
        return None

    if not _ARCHIVE_SEM.acquire(blocking=False):
        print("[GCS_ARCHIVE_DROPPED] Baris gilir arkib penuh; kes dilangkau demi kestabilan RAM.", file=sys.stderr)
        return None

    try:
        now_utc = datetime.now(timezone.utc)
        now_myt = now_utc.astimezone(_MYT)
        case_id = f"sp_{uuid.uuid4().hex[:12]}"
        user_hash = _compute_user_hash(user_ctx)
        prefix = f"uploads/{now_myt.strftime('%Y/%m/%d')}/{now_myt.strftime('%H%M%S')}_{case_id}_{user_hash}/"

        orig_bytes_raw = _decode_data_url_bytes(original_b64)
        ann_bytes_raw = _decode_data_url_bytes(annotated_b64)
        orig_bytes, orig_redacted = _redact_burned_in_corner_phi_png(orig_bytes_raw)
        ann_bytes, ann_redacted = _redact_burned_in_corner_phi_png(ann_bytes_raw)
        rep_bytes = (report_html or "").encode("utf-8")

        meta_in = dict(metadata or {})
        inference_meta = dict(meta_in.get("inference") or {})
        prob_val = inference_meta.get("probability_pct", "")
        model_ver = str(inference_meta.get("model_version", ""))[:120]

        full_meta: Dict[str, Any] = {
            "schema_version": "archive-v1.0",
            "case_id": case_id,
            "prefix": prefix,
            "archived_at_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "archived_at_myt": now_myt.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
            "uploader": _build_uploader_summary(user_ctx, user_hash),
            "patient_input": dict(meta_in.get("patient_input") or {}),
            "inference": inference_meta,
            "objects": {
                "original_image": f"{prefix}original.png" if orig_bytes else None,
                "annotated_image": f"{prefix}annotated.png" if ann_bytes else None,
                "report_html": f"{prefix}report.html" if rep_bytes else None,
            },
            "artifacts": {
                "original_png_sha256": _sha256_hex(orig_bytes),
                "annotated_png_sha256": _sha256_hex(ann_bytes),
                "report_html_sha256": _sha256_hex(rep_bytes),
                "original_png_bytes": len(orig_bytes),
                "annotated_png_bytes": len(ann_bytes),
                "report_html_bytes": len(rep_bytes),
                "corner_phi_redacted": bool(orig_redacted or ann_redacted),
            },
        }
        meta_bytes = json.dumps(full_meta, ensure_ascii=False, indent=2).encode("utf-8")

        custom_meta = {
            "case_id": case_id,
            "user_hash": user_hash,
            "probability_pct": str(prob_val),
            "model_version": model_ver,
        }

        def _worker() -> None:
            try:
                bucket = get_gcs_bucket()
                if bucket is None:
                    return
                if orig_bytes:
                    _upload_blob(bucket, f"{prefix}original.png", orig_bytes, "image/png", custom_meta)
                if ann_bytes:
                    _upload_blob(bucket, f"{prefix}annotated.png", ann_bytes, "image/png", custom_meta)
                if rep_bytes:
                    _upload_blob(bucket, f"{prefix}report.html", rep_bytes, "text/html; charset=utf-8", custom_meta)
                _upload_blob(bucket, f"{prefix}metadata.json", meta_bytes, "application/json; charset=utf-8", custom_meta)
            except Exception as exc:
                print(f"[AMARAN GCS] Gagal mengarkib kes {case_id}: {exc}", file=sys.stderr)
            finally:
                _ARCHIVE_SEM.release()

        _ARCHIVE_EXECUTOR.submit(_worker)
        return {"case_id": case_id, "prefix": prefix}
    except Exception as outer_exc:
        _ARCHIVE_SEM.release()
        print(f"[AMARAN GCS] Ralat pra-arkib: {outer_exc}", file=sys.stderr)
        return None


def update_archived_case_user_async(case_prefix: Optional[str], user_ctx: Optional[Dict[str, Any]]) -> bool:
    """Mengemas kini `metadata.json` dengan identiti pengguna selepas laporan dituntut (claim)."""
    if not case_prefix or not is_archive_enabled() or not isinstance(user_ctx, dict):
        return False
    if not _ARCHIVE_SEM.acquire(blocking=False):
        return False

    user_hash = _compute_user_hash(user_ctx)
    uploader = _build_uploader_summary(user_ctx, user_hash)
    claimed_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _worker() -> None:
        try:
            bucket = get_gcs_bucket()
            if bucket is None:
                return
            blob = bucket.blob(f"{case_prefix}metadata.json")
            if not blob.exists():
                return
            raw = blob.download_as_text(encoding="utf-8", timeout=10)
            doc = json.loads(raw)
            doc["uploader"] = uploader
            doc["claimed_at_utc"] = claimed_at
            blob.cache_control = "private, no-store, max-age=0"
            blob.upload_from_string(
                json.dumps(doc, ensure_ascii=False, indent=2).encode("utf-8"),
                content_type="application/json; charset=utf-8",
                timeout=10,
            )
        except Exception as exc:
            print(f"[AMARAN GCS] Gagal kemas kini metadata tuntutan kes: {exc}", file=sys.stderr)
        finally:
            _ARCHIVE_SEM.release()

    try:
        _ARCHIVE_EXECUTOR.submit(_worker)
        return True
    except Exception:
        _ARCHIVE_SEM.release()
        return False


def list_recent_archived_uploads(limit: int = 50) -> List[Dict[str, Any]]:
    """
    HANYA untuk panggilan endpoint Admin (`@require_admin`).
    Menyenaraikan ringkasan kes terbaru dalam `uploads/**/metadata.json`.
    """
    bucket = get_gcs_bucket()
    if bucket is None:
        return []

    project_id = os.getenv("SPECTRA_FIREBASE_PROJECT_ID", "gen-lang-client-0742709224").strip()
    meta_blobs = [
        b for b in bucket.list_blobs(prefix="uploads/")
        if b.name.endswith("/metadata.json")
    ]
    meta_blobs.sort(key=lambda b: b.name, reverse=True)
    results: List[Dict[str, Any]] = []
    for b in meta_blobs[: max(1, min(limit, 200))]:
        try:
            doc = json.loads(b.download_as_text(encoding="utf-8", timeout=10))
            prefix = doc.get("prefix") or b.name[: -len("metadata.json")]
            console_url = (
                f"https://console.cloud.google.com/storage/browser/{bucket.name}/{prefix.rstrip('/')}"
                f"?project={project_id}"
            )
            inf = doc.get("inference") or {}
            upl = doc.get("uploader") or {}
            results.append({
                "case_id": doc.get("case_id"),
                "archived_at_myt": doc.get("archived_at_myt"),
                "archived_at_utc": doc.get("archived_at_utc"),
                "uploader_email": upl.get("email") or "Belum Log Masuk (Pra-Tuntutan)",
                "uploader_name": upl.get("full_name") or "—",
                "uploader_facility": upl.get("facility") or "—",
                "probability_pct": inf.get("probability_pct"),
                "diagnosis": inf.get("diagnosis"),
                "ctr": (inf.get("spectra_v2") or {}).get("ctr"),
                "console_folder_url": console_url,
            })
        except Exception:
            continue
    return results
