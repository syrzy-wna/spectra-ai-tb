"""
Lapisan Storan Pengguna & Laporan Terlindung Persisten — SPECTRA AI-TB.

Menyokong dua pemacu tanpa mengubah kontrak API:
  1. `GCSUserStore`: Menulis 1 objek JSON bagi setiap pengguna (`users/<email_hash>.json`),
     laporan tertangguh (`pending_reports/<token_hash>.json`), dan log audit dalam bucket
     GCS peribadi (`GCS_ARCHIVE_BUCKET`) menggunakan kunci optimistik (`if_generation_match`).
  2. `LocalJsonUserStore`: Storan fail JSON tempatan dengan `threading.RLock()` dan
     penggantian fail atomik (`os.replace`) untuk pembangunan tempatan dan ujian unit.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Set
import uuid

_MYT = timezone(timedelta(hours=8))
_APP_MOVIL_DIR = os.path.dirname(os.path.abspath(__file__))
_STORE_LOCK = threading.Lock()
_STORE_INSTANCE: Optional["BaseUserStore"] = None
_STORE_KEY: Optional[tuple] = None


def normalize_email(email: Optional[str]) -> str:
    """Menormalkan alamat e-mel kepada huruf kecil tanpa ruang kosong."""
    return str(email or "").strip().lower()


def email_key(email: str) -> str:
    """Mengembalikan hash SHA-256 hex bagi e-mel ternormal untuk nama fail bebas PII."""
    return hashlib.sha256(normalize_email(email).encode("utf-8")).hexdigest()


def hash_token(raw_token: str) -> str:
    return hashlib.sha256(str(raw_token).encode("utf-8")).hexdigest()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sanitize_user(doc: Optional[Dict[str, Any]], admin_emails: Set[str]) -> Optional[Dict[str, Any]]:
    """Membuang medan sensitif (`password_hash`, `google_sub`) sebelum dihantar ke klien."""
    if not isinstance(doc, dict):
        return None
    norm = normalize_email(doc.get("email_normalized") or doc.get("email"))
    return {
        "user_id": doc.get("user_id"),
        "email": doc.get("email"),
        "full_name": doc.get("full_name") or "",
        "auth_provider": doc.get("auth_provider") or "email",
        "auth_methods": list(doc.get("auth_methods") or []),
        "avatar_url": doc.get("avatar_url"),
        "facility": doc.get("facility") or "",
        "designation": doc.get("designation") or "",
        "is_active": bool(doc.get("is_active", True)),
        "email_verified": bool(doc.get("email_verified", False)),
        "is_admin": norm in admin_emails,
        "created_at": doc.get("created_at"),
        "last_login_at": doc.get("last_login_at"),
        "last_login_method": doc.get("last_login_method"),
        "login_count": int(doc.get("login_count", 0) or 0),
        "scan_count": int(doc.get("scan_count", 0) or 0),
        "report_access_count": int(doc.get("report_access_count", 0) or 0),
        "last_scan_at": doc.get("last_scan_at"),
    }


class BaseUserStore:
    """Antara muka storan akaun pengguna, laporan tertangguh dan log audit."""

    backend_name = "base"

    def get_user_by_email(self, email: str) -> Optional[Dict[str, Any]]:
        raise NotImplementedError

    def create_user(self, user_doc: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError

    def update_user(
        self,
        email: str,
        updater_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        raise NotImplementedError

    def list_users(self) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def save_pending_report(
        self,
        report_token: str,
        report_html: str,
        archive_prefix: Optional[str] = None,
        ttl_seconds: int = 1800,
    ) -> None:
        raise NotImplementedError

    def pop_pending_report(self, report_token: str) -> Optional[Dict[str, Any]]:
        raise NotImplementedError

    def write_audit_event(self, event_type: str, detail: Dict[str, Any]) -> None:
        raise NotImplementedError


class LocalJsonUserStore(BaseUserStore):
    """Storan JSON atomik tempatan untuk pembangunan & ujian luar talian."""

    backend_name = "local_json"

    def __init__(self, base_dir: str) -> None:
        self.base_dir = os.path.abspath(base_dir)
        self.users_dir = os.path.join(self.base_dir, "users")
        self.pending_dir = os.path.join(self.base_dir, "pending_reports")
        self.audit_dir = os.path.join(self.base_dir, "audit")
        self._lock = threading.RLock()
        os.makedirs(self.users_dir, exist_ok=True)
        os.makedirs(self.pending_dir, exist_ok=True)
        os.makedirs(self.audit_dir, exist_ok=True)

    def _user_path(self, email: str) -> str:
        return os.path.join(self.users_dir, f"{email_key(email)}.json")

    def _atomic_write_json(self, target_path: str, payload: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        tmp_path = f"{target_path}.{uuid.uuid4().hex[:8]}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, target_path)

    def get_user_by_email(self, email: str) -> Optional[Dict[str, Any]]:
        path = self._user_path(email)
        with self._lock:
            if not os.path.isfile(path):
                return None
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)

    def create_user(self, user_doc: Dict[str, Any]) -> Dict[str, Any]:
        email = normalize_email(user_doc.get("email_normalized") or user_doc.get("email"))
        path = self._user_path(email)
        with self._lock:
            if os.path.exists(path):
                raise FileExistsError("Akaun e-mel telah wujud.")
            self._atomic_write_json(path, user_doc)
            return dict(user_doc)

    def update_user(
        self,
        email: str,
        updater_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        path = self._user_path(email)
        with self._lock:
            if not os.path.isfile(path):
                return None
            with open(path, "r", encoding="utf-8") as f:
                current = json.load(f)
            updated = updater_fn(dict(current))
            self._atomic_write_json(path, updated)
            return dict(updated)

    def list_users(self) -> List[Dict[str, Any]]:
        with self._lock:
            if not os.path.isdir(self.users_dir):
                return []
            users: List[Dict[str, Any]] = []
            for fname in sorted(os.listdir(self.users_dir)):
                if not fname.endswith(".json"):
                    continue
                fpath = os.path.join(self.users_dir, fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        users.append(json.load(f))
                except Exception:
                    continue
            return users

    def save_pending_report(
        self,
        report_token: str,
        report_html: str,
        archive_prefix: Optional[str] = None,
        ttl_seconds: int = 1800,
    ) -> None:
        t_hash = hash_token(report_token)
        target = os.path.join(self.pending_dir, f"{t_hash}.json")
        payload = {
            "report_html": report_html,
            "archive_prefix": archive_prefix,
            "created_at": utc_now_iso(),
            "expires_at_epoch": time.time() + max(60, int(ttl_seconds)),
        }
        with self._lock:
            self._atomic_write_json(target, payload)

    def pop_pending_report(self, report_token: str) -> Optional[Dict[str, Any]]:
        t_hash = hash_token(report_token)
        target = os.path.join(self.pending_dir, f"{t_hash}.json")
        with self._lock:
            if not os.path.isfile(target):
                return None
            try:
                with open(target, "r", encoding="utf-8") as f:
                    payload = json.load(f)
            finally:
                try:
                    os.remove(target)
                except OSError:
                    pass
            if float(payload.get("expires_at_epoch", 0)) < time.time():
                return None
            return payload

    def write_audit_event(self, event_type: str, detail: Dict[str, Any]) -> None:
        now_myt = datetime.now(timezone.utc).astimezone(_MYT)
        day_dir = os.path.join(self.audit_dir, now_myt.strftime("%Y"), now_myt.strftime("%m"), now_myt.strftime("%d"))
        fname = f"{now_myt.strftime('%H%M%S')}_{uuid.uuid4().hex[:8]}.json"
        record = {"event_type": event_type, "timestamp_utc": utc_now_iso(), **detail}
        with self._lock:
            self._atomic_write_json(os.path.join(day_dir, fname), record)


class GCSUserStore(BaseUserStore):
    """Storan GCS persisten (1 objek JSON setiap pengguna) dengan kunci optimistik."""

    backend_name = "gcs"

    def __init__(self, bucket_name: str) -> None:
        from google.cloud import storage

        self.bucket_name = bucket_name
        self._client = storage.Client()
        self._bucket = self._client.bucket(bucket_name)

    def _user_blob(self, email: str):
        return self._bucket.blob(f"users/{email_key(email)}.json")

    def get_user_by_email(self, email: str) -> Optional[Dict[str, Any]]:
        blob = self._user_blob(email)
        try:
            raw = blob.download_as_text(encoding="utf-8", timeout=10)
            return json.loads(raw)
        except Exception as exc:
            from google.api_core.exceptions import NotFound

            if isinstance(exc, NotFound):
                return None
            raise

    def create_user(self, user_doc: Dict[str, Any]) -> Dict[str, Any]:
        from google.api_core.exceptions import PreconditionFailed

        email = normalize_email(user_doc.get("email_normalized") or user_doc.get("email"))
        blob = self._user_blob(email)
        blob.cache_control = "private, no-store, max-age=0"
        try:
            blob.upload_from_string(
                json.dumps(user_doc, ensure_ascii=False, indent=2).encode("utf-8"),
                content_type="application/json; charset=utf-8",
                if_generation_match=0,
                timeout=10,
            )
            return dict(user_doc)
        except PreconditionFailed as exc:
            raise FileExistsError("Akaun e-mel telah wujud.") from exc

    def update_user(
        self,
        email: str,
        updater_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        from google.api_core.exceptions import NotFound, PreconditionFailed

        blob = self._user_blob(email)
        for _ in range(4):
            try:
                blob.reload(timeout=10)
                gen = blob.generation
                raw = blob.download_as_text(encoding="utf-8", timeout=10)
            except NotFound:
                return None
            current = json.loads(raw)
            updated = updater_fn(dict(current))
            blob.cache_control = "private, no-store, max-age=0"
            try:
                blob.upload_from_string(
                    json.dumps(updated, ensure_ascii=False, indent=2).encode("utf-8"),
                    content_type="application/json; charset=utf-8",
                    if_generation_match=gen,
                    timeout=10,
                )
                return dict(updated)
            except PreconditionFailed:
                continue
        raise RuntimeError("Kemas kini akaun gagal selepas beberapa cubaan semula.")

    def list_users(self) -> List[Dict[str, Any]]:
        blobs = list(self._bucket.list_blobs(prefix="users/"))
        users: List[Dict[str, Any]] = []
        for b in blobs:
            if not b.name.endswith(".json"):
                continue
            try:
                users.append(json.loads(b.download_as_text(encoding="utf-8", timeout=10)))
            except Exception:
                continue
        return users

    def save_pending_report(
        self,
        report_token: str,
        report_html: str,
        archive_prefix: Optional[str] = None,
        ttl_seconds: int = 1800,
    ) -> None:
        t_hash = hash_token(report_token)
        blob = self._bucket.blob(f"pending_reports/{t_hash}.json")
        blob.cache_control = "private, no-store, max-age=0"
        payload = {
            "report_html": report_html,
            "archive_prefix": archive_prefix,
            "created_at": utc_now_iso(),
            "expires_at_epoch": time.time() + max(60, int(ttl_seconds)),
        }
        blob.upload_from_string(
            json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            content_type="application/json; charset=utf-8",
            timeout=15,
        )

    def pop_pending_report(self, report_token: str) -> Optional[Dict[str, Any]]:
        from google.api_core.exceptions import NotFound

        t_hash = hash_token(report_token)
        blob = self._bucket.blob(f"pending_reports/{t_hash}.json")
        try:
            raw = blob.download_as_text(encoding="utf-8", timeout=15)
        except NotFound:
            return None
        try:
            blob.delete(timeout=10)
        except Exception:
            pass
        payload = json.loads(raw)
        if float(payload.get("expires_at_epoch", 0)) < time.time():
            return None
        return payload

    def write_audit_event(self, event_type: str, detail: Dict[str, Any]) -> None:
        now_myt = datetime.now(timezone.utc).astimezone(_MYT)
        obj_name = (
            f"audit/{now_myt.strftime('%Y/%m/%d')}/{now_myt.strftime('%H%M%S')}_{uuid.uuid4().hex[:8]}.json"
        )
        record = {"event_type": event_type, "timestamp_utc": utc_now_iso(), **detail}
        blob = self._bucket.blob(obj_name)
        blob.cache_control = "private, no-store, max-age=0"
        try:
            blob.upload_from_string(
                json.dumps(record, ensure_ascii=False).encode("utf-8"),
                content_type="application/json; charset=utf-8",
                timeout=10,
            )
        except Exception:
            pass


def get_user_store() -> BaseUserStore:
    """Memilih storan GCS (Cloud Run) atau JSON tempatan secara automatik."""
    global _STORE_INSTANCE, _STORE_KEY
    mode = os.getenv("SPECTRA_AUTH_STORAGE", "").strip().lower()
    bucket_name = (
        os.getenv("GCS_ARCHIVE_BUCKET", "").strip()
        or os.getenv("SPECTRA_ARCHIVE_BUCKET", "").strip()
    )
    local_dir = os.getenv("SPECTRA_LOCAL_AUTH_DIR", "").strip() or os.path.join(_APP_MOVIL_DIR, ".local_auth_data")

    use_gcs = bool(bucket_name) and mode != "local"
    desired_key = ("gcs", bucket_name) if use_gcs else ("local", os.path.abspath(local_dir))

    with _STORE_LOCK:
        if _STORE_INSTANCE is not None and _STORE_KEY == desired_key:
            return _STORE_INSTANCE
        if use_gcs:
            _STORE_INSTANCE = GCSUserStore(bucket_name)
        else:
            _STORE_INSTANCE = LocalJsonUserStore(local_dir)
        _STORE_KEY = desired_key
        return _STORE_INSTANCE


def reset_user_store() -> None:
    """Menetapkan semula cache storan (berguna untuk ujian unit berasingan)."""
    global _STORE_INSTANCE, _STORE_KEY
    with _STORE_LOCK:
        _STORE_INSTANCE = None
        _STORE_KEY = None
