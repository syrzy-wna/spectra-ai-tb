"""
Perkhidmatan Pengesahan Identiti (E-mel + Google/Firebase Auth), Gerbang Laporan & Panel Pembangun.

Laluan API:
  - `GET  /api/auth/config`            : Konfigurasi awam Firebase/Google Sign-In & status gerbang laporan
  - `POST /api/auth/register`          : Daftar akaun baharu dengan E-mel & Kata Laluan
  - `POST /api/auth/login`             : Log masuk E-mel & Kata Laluan
  - `POST /api/auth/google`            : Log masuk pantas melalui Token ID Google / Firebase Auth
  - `GET  /api/auth/me`                : Semak sesi pengguna semasa
  - `PATCH /api/auth/profile`          : Kemas kini nama penuh, fasiliti & jawatan
  - `POST /api/auth/logout`            : Log keluar & padam kuki sesi
  - `POST /api/reports/claim`          : Tebus laporan HTML penuh selepas pengguna log masuk
  - `POST /api/reports/audit`          : Rekod audit capaian laporan (`view`, `download`, `share`, `copy`)
  - `GET  /api/admin/users`            : Panel Pembangun — senarai akaun berdaftar + KPI (Dev-Only)
  - `GET  /api/admin/users/export.csv` : Panel Pembangun — eksport CSV akaun pengguna (Dev-Only)
  - `GET  /api/admin/uploads`          : Panel Pembangun — senarai kes arkib GCS terkini (Dev-Only)
"""

from __future__ import annotations

from collections import deque
import csv
from datetime import datetime, timedelta, timezone
from functools import wraps
import io
import os
import re
import secrets
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
import uuid

from flask import Blueprint, Request, Response, g, jsonify, make_response, request
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from werkzeug.security import check_password_hash, generate_password_hash

from auth_store import (
    email_key,
    get_user_store,
    normalize_email,
    sanitize_user,
    utc_now_iso,
)
from gcs_archive import (
    get_archive_bucket_name,
    list_recent_archived_uploads,
    update_archived_case_user_async,
)

auth_bp = Blueprint("spectra_auth", __name__)

_SESSION_COOKIE = "spectra_session"
_SESSION_SALT = "spectra-pkdkn-session-v1"
_SESSION_MAX_AGE = 12 * 3600  # 12 jam (1 syif klinikal KKM)

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
_RATE_LOCK = threading.Lock()
_LOGIN_ATTEMPTS: Dict[str, deque] = {}
_RATE_LIMIT_MAX_BUCKETS = 2048
_GOOGLE_REQ_LOCK = threading.Lock()
_GOOGLE_REQ_SESSION: Optional[Any] = None
_DEV_RUNTIME_SECRET: Optional[str] = None
_SECRET_LOCK = threading.Lock()


def get_admin_emails() -> Set[str]:
    raw = os.getenv("SPECTRA_ADMIN_EMAILS", "zero4eleven@gmail.com")
    return {normalize_email(e) for e in raw.split(",") if normalize_email(e)}


def is_admin_email(email: Optional[str]) -> bool:
    return normalize_email(email) in get_admin_emails()


def is_report_gate_enabled() -> bool:
    flag = os.getenv("SPECTRA_AUTH_ENFORCE_REPORT", "1").strip().lower()
    return flag not in ("0", "false", "no", "off")


def is_analyze_auth_enabled() -> bool:
    flag = os.getenv("SPECTRA_AUTH_ENFORCE_ANALYZE", "1").strip().lower()
    return flag not in ("0", "false", "no", "off")


_NRIC_RE = re.compile(r"\b\d{6}[-]?\d{2}[-]?\d{4}\b")


def sanitize_audit_detail(detail: Dict[str, Any]) -> Dict[str, Any]:
    """Pastikan log audit hanya menyimpan identiti akaun (`uid`/`email`/`ref_id`) dan TIDAK mengandungi No. IC penuh."""
    cleaned: Dict[str, Any] = {}
    for k, v in (detail or {}).items():
        if isinstance(v, str):
            cleaned[k] = _NRIC_RE.sub("[REDACTED-IC]", v)
        else:
            cleaned[k] = v
    return cleaned


def _get_auth_secret() -> str:
    global _DEV_RUNTIME_SECRET
    env_sec = os.getenv("SPECTRA_AUTH_SECRET", "").strip()
    if env_sec:
        return env_sec
    with _SECRET_LOCK:
        if _DEV_RUNTIME_SECRET:
            return _DEV_RUNTIME_SECRET
        # Untuk pembangunan tempatan, simpan rahsia setempat supaya sesi bertahan antara muat semula
        local_dir = os.getenv("SPECTRA_LOCAL_AUTH_DIR", "").strip() or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), ".local_auth_data"
        )
        sec_file = os.path.join(local_dir, ".dev_auth_secret")
        try:
            os.makedirs(local_dir, exist_ok=True)
            if os.path.isfile(sec_file):
                existing = open(sec_file, "r", encoding="utf-8").read().strip()
                if len(existing) >= 32:
                    _DEV_RUNTIME_SECRET = existing
                    return _DEV_RUNTIME_SECRET
            generated = secrets.token_hex(32)
            with open(sec_file, "w", encoding="utf-8") as f:
                f.write(generated)
            _DEV_RUNTIME_SECRET = generated
            return _DEV_RUNTIME_SECRET
        except Exception:
            _DEV_RUNTIME_SECRET = secrets.token_hex(32)
            return _DEV_RUNTIME_SECRET


def _get_serializer() -> URLSafeTimedSerializer:
    return URLSafeTimedSerializer(_get_auth_secret(), salt=_SESSION_SALT)


def issue_session_token(user_doc: Dict[str, Any]) -> str:
    payload = {
        "sub": user_doc["user_id"],
        "email": normalize_email(user_doc["email"]),
        "tv": int(user_doc.get("token_version", 1) or 1),
    }
    return _get_serializer().dumps(payload)


def verify_session_token(token: Optional[str]) -> Optional[Dict[str, Any]]:
    if not token or not isinstance(token, str):
        return None
    try:
        data = _get_serializer().loads(token.strip(), max_age=_SESSION_MAX_AGE)
    except (BadSignature, SignatureExpired, Exception):
        return None
    email = normalize_email(data.get("email"))
    if not email:
        return None
    store = get_user_store()
    user_doc = store.get_user_by_email(email)
    if not user_doc or not user_doc.get("is_active", True):
        return None
    if int(user_doc.get("token_version", 1) or 1) != int(data.get("tv", 1) or 1):
        return None
    return user_doc


def _extract_bearer_or_cookie(req: Request) -> Optional[str]:
    auth_hdr = (req.headers.get("Authorization") or "").strip()
    if auth_hdr.lower().startswith("bearer "):
        tok = auth_hdr[7:].strip()
        if tok:
            return tok
    cookie_tok = req.cookies.get(_SESSION_COOKIE)
    return cookie_tok.strip() if cookie_tok else None


def _upsert_google_user_from_claims(claims: Dict[str, Any], record_login: bool = False) -> Dict[str, Any]:
    """Cipta atau kemas kini rekod pengguna daripada tuntutan Token ID Google / Firebase yang sah."""
    email_raw = str(claims.get("email") or "").strip()
    email_norm = normalize_email(email_raw)
    email_verified = bool(claims.get("email_verified", False))
    google_sub = str(claims.get("sub") or claims.get("user_id") or "").strip()
    full_name = str(claims.get("name") or "").strip()[:120]
    avatar_url = str(claims.get("picture") or "").strip()[:500] or None

    if not _EMAIL_RE.match(email_norm) or not email_verified:
        raise PermissionError("Akaun Google ini tidak mempunyai e-mel yang disahkan.")

    store = get_user_store()
    now_iso = utc_now_iso()
    existing = store.get_user_by_email(email_norm)

    if existing:
        if not existing.get("is_active", True):
            raise PermissionError("Akaun ini tidak aktif.")
        existing_sub = str(existing.get("google_sub") or "").strip()
        if existing_sub and google_sub and existing_sub != google_sub:
            raise PermissionError("Identiti Google tidak sepadan dengan akaun sedia ada.")

        def _link_google(d: Dict[str, Any]) -> Dict[str, Any]:
            methods = list(d.get("auth_methods") or [])
            # Cegah prarampas (pre-hijack): jika akaun e-mel asal belum disahkan tetapi ada kata laluan,
            # batalkan kata laluan & sesi lama apabila pemilik sah Google mengesahkan e-mel ini.
            prehijack_takeover = bool(d.get("password_hash")) and not bool(d.get("email_verified", False))
            if prehijack_takeover:
                methods = [m for m in methods if m != "email"]
            if "google" not in methods:
                methods.append("google")
            updated_doc = {
                **d,
                "auth_methods": methods,
                "google_sub": d.get("google_sub") or google_sub,
                "avatar_url": avatar_url or d.get("avatar_url"),
                "full_name": d.get("full_name") or full_name or email_norm.split("@")[0],
                "email_verified": True,
            }
            if prehijack_takeover:
                updated_doc["password_hash"] = None
                updated_doc["token_version"] = int(d.get("token_version", 1) or 1) + 1
            if record_login:
                updated_doc["last_login_at"] = now_iso
                updated_doc["last_login_method"] = "google"
                updated_doc["login_count"] = int(d.get("login_count", 0) or 0) + 1
            return updated_doc

        if record_login or "google" not in (existing.get("auth_methods") or []) or not existing.get("google_sub"):
            return store.update_user(email_norm, _link_google) or existing
        return existing

    new_doc: Dict[str, Any] = {
        "user_id": f"usr_{uuid.uuid4().hex[:16]}",
        "email": email_raw or email_norm,
        "email_normalized": email_norm,
        "full_name": full_name or email_norm.split("@")[0],
        "auth_provider": "google",
        "auth_methods": ["google"],
        "password_hash": None,
        "google_sub": google_sub,
        "avatar_url": avatar_url,
        "facility": "",
        "designation": "",
        "is_active": True,
        "email_verified": True,
        "created_at": now_iso,
        "last_login_at": now_iso,
        "last_login_method": "google",
        "login_count": 1,
        "scan_count": 0,
        "report_access_count": 0,
        "last_scan_at": None,
        "token_version": 1,
    }
    try:
        return store.create_user(new_doc)
    except FileExistsError:
        return store.get_user_by_email(email_norm) or new_doc


def get_authenticated_user(req: Optional[Request] = None) -> Optional[Dict[str, Any]]:
    if getattr(g, "_auth_checked", False):
        return getattr(g, "current_user", None)
    req_obj = req or request
    tok = _extract_bearer_or_cookie(req_obj)
    if not tok:
        g._auth_checked = True
        g.current_user = None
        return None
    user_doc = verify_session_token(tok)
    if user_doc is None and tok.count(".") == 2:
        try:
            claims = _verify_google_or_firebase_token(tok)
            user_doc = _upsert_google_user_from_claims(claims, record_login=False)
        except Exception:
            user_doc = None
    g._auth_checked = True
    g.current_user = user_doc
    return user_doc


def _is_https_request(req: Request) -> bool:
    proto = (req.headers.get("X-Forwarded-Proto") or req.scheme or "").lower()
    return proto == "https"


def _attach_session_cookie(resp: Response, token: str, req: Request) -> Response:
    resp.set_cookie(
        _SESSION_COOKIE,
        token,
        max_age=_SESSION_MAX_AGE,
        httponly=True,
        secure=_is_https_request(req),
        samesite="Lax",
        path="/",
    )
    return resp


def _clear_session_cookie(resp: Response, req: Request) -> Response:
    resp.delete_cookie(_SESSION_COOKIE, path="/", samesite="Lax", secure=_is_https_request(req))
    return resp


def _client_ip(req: Request) -> str:
    # Cloud Run appends the genuine external client IP at the rightmost hop
    xff = req.headers.get("X-Forwarded-For") or ""
    parts = [p.strip() for p in xff.split(",") if p.strip()]
    return (parts[-1] if parts else "") or (req.remote_addr or "unknown")


def _check_rate_limit(bucket_key: str, limit: int = 10, window_sec: int = 900) -> bool:
    now = time.time()
    with _RATE_LOCK:
        if len(_LOGIN_ATTEMPTS) >= _RATE_LIMIT_MAX_BUCKETS and bucket_key not in _LOGIN_ATTEMPTS:
            stale_keys = [
                k for k, q in _LOGIN_ATTEMPTS.items()
                if not q or (now - q[-1]) > window_sec
            ]
            for k in stale_keys:
                _LOGIN_ATTEMPTS.pop(k, None)
            while len(_LOGIN_ATTEMPTS) >= _RATE_LIMIT_MAX_BUCKETS:
                oldest_k = next(iter(_LOGIN_ATTEMPTS))
                _LOGIN_ATTEMPTS.pop(oldest_k, None)
        dq = _LOGIN_ATTEMPTS.setdefault(bucket_key, deque())
        while dq and (now - dq[0]) > window_sec:
            dq.popleft()
        if len(dq) >= limit:
            return False
        dq.append(now)
        return True


def _hash_password(password: str) -> str:
    try:
        return generate_password_hash(password, method="scrypt")
    except Exception:
        return generate_password_hash(password, method="pbkdf2:sha256:600000")


def _validate_password_policy(password: str) -> Optional[str]:
    if not isinstance(password, str) or len(password) < 8:
        return "Kata laluan mestilah sekurang-kurangnya 8 aksara."
    if len(password) > 128:
        return "Kata laluan melebihi had maksimum 128 aksara."
    if not any(ch.isalpha() for ch in password) or not any(ch.isdigit() for ch in password):
        return "Kata laluan perlu mengandungi sekurang-kurangnya 1 huruf dan 1 nombor."
    return None


def _get_google_request_adapter():
    global _GOOGLE_REQ_SESSION
    from google.auth.transport import requests as google_requests

    with _GOOGLE_REQ_LOCK:
        if _GOOGLE_REQ_SESSION is None:
            _GOOGLE_REQ_SESSION = google_requests.Request()
        return _GOOGLE_REQ_SESSION


def _verify_google_or_firebase_token(raw_token: str) -> Dict[str, Any]:
    """
    Mengesahkan Token ID Firebase Auth (atau Google Identity Services OAuth2) secara kriptografi.
    """
    from google.oauth2 import id_token as google_id_token

    req_adapter = _get_google_request_adapter()
    firebase_pid = os.getenv("SPECTRA_FIREBASE_PROJECT_ID", "gen-lang-client-0742709224").strip()
    google_cid = os.getenv("GOOGLE_CLIENT_ID", "").strip()

    last_err: Optional[Exception] = None
    if firebase_pid:
        try:
            claims = google_id_token.verify_firebase_token(
                raw_token,
                req_adapter,
                audience=firebase_pid,
                clock_skew_in_seconds=10,
            )
            if claims:
                return claims
        except Exception as err:
            last_err = err

    if google_cid:
        try:
            claims = google_id_token.verify_oauth2_token(
                raw_token,
                req_adapter,
                audience=google_cid,
                clock_skew_in_seconds=10,
            )
            iss = str(claims.get("iss") or "")
            if iss not in ("accounts.google.com", "https://accounts.google.com"):
                raise ValueError("Penerbit token Google tidak sah.")
            return claims
        except Exception as err:
            last_err = err

    raise ValueError(f"Pengesahan token Google gagal: {last_err or 'Token tidak sah.'}")


def require_auth(fn: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(fn)
    def _wrapped(*args: Any, **kwargs: Any):
        user_doc = get_authenticated_user(request)
        if not user_doc:
            return jsonify({
                "ok": False,
                "code": "AUTH_REQUIRED",
                "error": "Sila log masuk akaun pengguna dahulu untuk meneruskan tindakan ini.",
            }), 401
        return fn(*args, **kwargs)

    return _wrapped


def require_admin(fn: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(fn)
    def _wrapped(*args: Any, **kwargs: Any):
        user_doc = get_authenticated_user(request)
        if not user_doc:
            return jsonify({
                "ok": False,
                "code": "AUTH_REQUIRED",
                "error": "Log masuk pembangun diperlukan.",
            }), 401

        email = normalize_email(user_doc.get("email"))
        bypass_verified = (
            os.getenv("SPECTRA_ALLOW_LOCAL_ADMIN_BYPASS", "0") == "1"
            and not os.getenv("K_SERVICE")
        )
        is_allowed = (
            bool(user_doc.get("is_active", True))
            and is_admin_email(email)
            and (bool(user_doc.get("email_verified", False)) or bypass_verified)
        )
        if not is_allowed:
            try:
                get_user_store().write_audit_event("ADMIN_ACCESS_DENIED", {
                    "actor_email_hash": email_key(email),
                    "path": request.path,
                    "ip": _client_ip(request),
                })
            except Exception:
                pass
            return jsonify({
                "ok": False,
                "code": "FORBIDDEN",
                "error": "Akses ditolak. Panel ini terhad kepada pembangun aplikasi sahaja.",
            }), 403
        return fn(*args, **kwargs)

    return _wrapped


def _safe_csv_cell(val: Any) -> str:
    txt = str(val if val is not None else "")
    if txt.startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + txt
    return txt


@auth_bp.route("/api/auth/config", methods=["GET"])
def auth_config():
    firebase_pid = os.getenv("SPECTRA_FIREBASE_PROJECT_ID", "gen-lang-client-0742709224").strip()
    firebase_api_key = os.getenv("SPECTRA_FIREBASE_API_KEY", "AIzaSyDqhhOLOoB6ZwvEvprruIQBXPtB_CF1oAM").strip()
    firebase_auth_domain = os.getenv(
        "SPECTRA_FIREBASE_AUTH_DOMAIN",
        f"{firebase_pid}.firebaseapp.com" if firebase_pid else "",
    ).strip()
    firebase_app_id = os.getenv(
        "SPECTRA_FIREBASE_APP_ID",
        "1:290203327893:web:b4125151cbae6608d26a9c",
    ).strip()

    google_enabled = bool(firebase_pid and firebase_api_key)
    return jsonify({
        "ok": True,
        "google_enabled": google_enabled,
        "analyze_auth_enabled": is_analyze_auth_enabled(),
        "report_gate_enabled": is_report_gate_enabled(),
        "firebase": {
            "apiKey": firebase_api_key,
            "authDomain": firebase_auth_domain,
            "projectId": firebase_pid,
            "appId": firebase_app_id,
        } if google_enabled else None,
    }), 200


@auth_bp.route("/api/auth/register", methods=["POST"])
def auth_register():
    data = request.get_json(silent=True) or {}
    email_raw = str(data.get("email") or "").strip()
    email_norm = normalize_email(email_raw)
    password = str(data.get("password") or "")
    full_name = str(data.get("full_name") or "").strip()[:120]
    facility = str(data.get("facility") or "").strip()[:140]
    designation = str(data.get("designation") or "").strip()[:100]

    if not _EMAIL_RE.match(email_norm):
        return jsonify({"ok": False, "error": "Sila masukkan alamat e-mel yang sah."}), 400

    pw_err = _validate_password_policy(password)
    if pw_err:
        return jsonify({"ok": False, "error": pw_err}), 400

    # Cegah pendaftaran awal tanpa pengesahan ke atas e-mel pembangun
    if is_admin_email(email_norm):
        bootstrap = os.getenv("SPECTRA_ADMIN_BOOTSTRAP_CODE", "").strip()
        supplied = str(data.get("bootstrap_code") or "").strip()
        if not (bootstrap and supplied and secrets.compare_digest(supplied, bootstrap)):
            return jsonify({
                "ok": False,
                "code": "ADMIN_GOOGLE_REQUIRED",
                "error": "Akaun pembangun wajib log masuk melalui Akaun Google untuk pengesahan pemilikan.",
            }), 403

    ip_key = f"reg:{_client_ip(request)}:{email_norm}"
    if not _check_rate_limit(ip_key, limit=12, window_sec=900):
        return jsonify({"ok": False, "error": "Terlalu banyak cubaan pendaftaran. Sila cuba sebentar lagi."}), 429

    store = get_user_store()
    now_iso = utc_now_iso()
    display_name = full_name or email_norm.split("@")[0]

    new_doc: Dict[str, Any] = {
        "user_id": f"usr_{uuid.uuid4().hex[:16]}",
        "email": email_raw if email_raw else email_norm,
        "email_normalized": email_norm,
        "full_name": display_name,
        "auth_provider": "email",
        "auth_methods": ["email"],
        "password_hash": _hash_password(password),
        "google_sub": None,
        "avatar_url": None,
        "facility": facility,
        "designation": designation,
        "is_active": True,
        "email_verified": False,
        "created_at": now_iso,
        "last_login_at": now_iso,
        "last_login_method": "email",
        "login_count": 1,
        "scan_count": 0,
        "report_access_count": 0,
        "last_scan_at": None,
        "token_version": 1,
    }

    try:
        created = store.create_user(new_doc)
    except FileExistsError:
        return jsonify({
            "ok": False,
            "code": "EMAIL_EXISTS",
            "error": "Alamat e-mel ini telah didaftarkan. Sila log masuk.",
        }), 409

    try:
        store.write_audit_event("REGISTER", {
            "user_id": created["user_id"],
            "email_hash": email_key(email_norm),
            "method": "email",
        })
    except Exception:
        pass

    token = issue_session_token(created)
    resp = make_response(jsonify({
        "ok": True,
        "token": token,
        "user": sanitize_user(created, get_admin_emails()),
    }), 201)
    return _attach_session_cookie(resp, token, request)


@auth_bp.route("/api/auth/login", methods=["POST"])
def auth_login():
    data = request.get_json(silent=True) or {}
    email_norm = normalize_email(data.get("email"))
    password = str(data.get("password") or "")

    if not _EMAIL_RE.match(email_norm) or not password:
        return jsonify({"ok": False, "error": "Alamat e-mel atau kata laluan tidak sah."}), 401

    ip_key = f"login:{_client_ip(request)}:{email_norm}"
    if not _check_rate_limit(ip_key, limit=10, window_sec=900):
        return jsonify({
            "ok": False,
            "error": "Terlalu banyak percubaan log masuk gagal. Sila cuba semula selepas 15 minit.",
        }), 429

    store = get_user_store()
    user_doc = store.get_user_by_email(email_norm)
    pw_hash = (user_doc or {}).get("password_hash") or ""
    if not user_doc or not pw_hash or not check_password_hash(pw_hash, password):
        return jsonify({"ok": False, "error": "Alamat e-mel atau kata laluan tidak tepat."}), 401

    if not user_doc.get("is_active", True):
        return jsonify({"ok": False, "error": "Akaun ini tidak aktif."}), 403

    now_iso = utc_now_iso()
    updated = store.update_user(email_norm, lambda d: {
        **d,
        "last_login_at": now_iso,
        "last_login_method": "email",
        "login_count": int(d.get("login_count", 0) or 0) + 1,
    }) or user_doc

    try:
        store.write_audit_event("LOGIN", {
            "user_id": updated["user_id"],
            "email_hash": email_key(email_norm),
            "method": "email",
        })
    except Exception:
        pass

    token = issue_session_token(updated)
    resp = make_response(jsonify({
        "ok": True,
        "token": token,
        "user": sanitize_user(updated, get_admin_emails()),
    }), 200)
    return _attach_session_cookie(resp, token, request)


@auth_bp.route("/api/auth/google", methods=["POST"])
def auth_google():
    data = request.get_json(silent=True) or {}
    raw_token = str(data.get("id_token") or data.get("credential") or "").strip()
    if not raw_token:
        return jsonify({"ok": False, "error": "Token pengesahan Google tidak dibekalkan."}), 400

    try:
        claims = _verify_google_or_firebase_token(raw_token)
    except Exception as exc:
        print(f"[AUTH GOOGLE GAGAL] {exc}", file=sys.stderr)
        return jsonify({
            "ok": False,
            "error": "Pengesahan Akaun Google tidak sah atau telah tamat tempoh. Sila cuba semula.",
        }), 401

    try:
        user_doc = _upsert_google_user_from_claims(claims, record_login=True)
    except PermissionError as perr:
        status = 403
        return jsonify({"ok": False, "error": str(perr)}), status

    email_norm = normalize_email(user_doc.get("email"))
    store = get_user_store()
    try:
        store.write_audit_event("GOOGLE_LOGIN", sanitize_audit_detail({
            "uid": user_doc["user_id"],
            "user_id": user_doc["user_id"],
            "email": email_norm,
            "email_hash": email_key(email_norm),
            "method": "google",
        }))
    except Exception:
        pass

    token = issue_session_token(user_doc)
    resp = make_response(jsonify({
        "ok": True,
        "token": token,
        "user": sanitize_user(user_doc, get_admin_emails()),
    }), 200)
    return _attach_session_cookie(resp, token, request)


@auth_bp.route("/api/auth/me", methods=["GET"])
def auth_me():
    user_doc = get_authenticated_user(request)
    if not user_doc:
        return jsonify({"ok": True, "authenticated": False, "user": None}), 200
    return jsonify({
        "ok": True,
        "authenticated": True,
        "user": sanitize_user(user_doc, get_admin_emails()),
    }), 200


@auth_bp.route("/api/auth/profile", methods=["PATCH"])
@require_auth
def auth_update_profile():
    user_doc = g.current_user
    email_norm = normalize_email(user_doc["email"])
    data = request.get_json(silent=True) or {}

    full_name = str(data.get("full_name") if "full_name" in data else user_doc.get("full_name") or "").strip()[:120]
    facility = str(data.get("facility") if "facility" in data else user_doc.get("facility") or "").strip()[:140]
    designation = str(data.get("designation") if "designation" in data else user_doc.get("designation") or "").strip()[:100]

    updated = get_user_store().update_user(email_norm, lambda d: {
        **d,
        "full_name": full_name or d.get("full_name") or email_norm.split("@")[0],
        "facility": facility,
        "designation": designation,
    }) or user_doc

    return jsonify({"ok": True, "user": sanitize_user(updated, get_admin_emails())}), 200


@auth_bp.route("/api/auth/logout", methods=["POST"])
def auth_logout():
    user_doc = get_authenticated_user(request)
    if user_doc and user_doc.get("email"):
        email_norm = normalize_email(user_doc["email"])
        try:
            get_user_store().update_user(
                email_norm,
                lambda d: {**d, "token_version": int(d.get("token_version", 1) or 1) + 1},
            )
        except Exception:
            pass
    resp = make_response(jsonify({"ok": True}), 200)
    return _clear_session_cookie(resp, request)


@auth_bp.route("/api/reports/claim", methods=["POST"])
@require_auth
def claim_pending_report():
    user_doc = g.current_user
    email_norm = normalize_email(user_doc["email"])
    data = request.get_json(silent=True) or {}
    report_token = str(data.get("report_token") or "").strip()
    action = str(data.get("action") or "view").strip()[:24]

    if not report_token:
        return jsonify({"ok": False, "error": "Token laporan tidak sah."}), 400

    store = get_user_store()
    claimed = store.pop_pending_report(report_token)
    if not claimed or not claimed.get("report_html"):
        return jsonify({
            "ok": False,
            "code": "REPORT_TOKEN_EXPIRED",
            "error": "Sesi laporan ini telah tamat tempoh atau sudah ditebus. Sila jalankan analisis semula.",
        }), 404

    now_iso = utc_now_iso()
    updated = store.update_user(email_norm, lambda d: {
        **d,
        "scan_count": int(d.get("scan_count", 0) or 0) + 1,
        "report_access_count": int(d.get("report_access_count", 0) or 0) + 1,
        "last_scan_at": now_iso,
    }) or user_doc

    # Kemas kini identiti pemilik di metadata GCS jika kes ini telah diarkibkan sebelum log masuk
    archive_prefix = claimed.get("archive_prefix")
    if archive_prefix:
        update_archived_case_user_async(archive_prefix, updated)

    try:
        store.write_audit_event("REPORT_CLAIM", {
            "user_id": updated["user_id"],
            "email_hash": email_key(email_norm),
            "action": action,
        })
    except Exception:
        pass

    return jsonify({
        "ok": True,
        "report_locked": False,
        "report": claimed["report_html"],
        "user": sanitize_user(updated, get_admin_emails()),
    }), 200


@auth_bp.route("/api/reports/audit", methods=["POST"])
@require_auth
def audit_report_access():
    user_doc = g.current_user
    email_norm = normalize_email(user_doc["email"])
    data = request.get_json(silent=True) or {}
    action = str(data.get("action") or "view").strip().lower()[:24]
    if action not in ("view", "download", "share", "copy"):
        action = "view"

    store = get_user_store()
    updated = store.update_user(email_norm, lambda d: {
        **d,
        "report_access_count": int(d.get("report_access_count", 0) or 0) + 1,
    }) or user_doc

    try:
        store.write_audit_event(f"REPORT_{action.upper()}", {
            "user_id": updated["user_id"],
            "email_hash": email_key(email_norm),
            "action": action,
        })
    except Exception:
        pass

    return jsonify({"ok": True, "user": sanitize_user(updated, get_admin_emails())}), 200


def _build_admin_console_links() -> Dict[str, Optional[str]]:
    bucket = get_archive_bucket_name()
    pid = os.getenv("SPECTRA_FIREBASE_PROJECT_ID", "gen-lang-client-0742709224").strip()
    if not bucket:
        return {"bucket_name": None, "uploads_url": None, "users_url": None, "bucket_url": None}
    return {
        "bucket_name": bucket,
        "bucket_url": f"https://console.cloud.google.com/storage/browser/{bucket}?project={pid}",
        "uploads_url": f"https://console.cloud.google.com/storage/browser/{bucket}/uploads?project={pid}",
        "users_url": f"https://console.cloud.google.com/storage/browser/{bucket}/users?project={pid}",
    }


def _filter_and_sort_users(users: List[Dict[str, Any]], q: str, provider: str) -> List[Dict[str, Any]]:
    admins = get_admin_emails()
    sanitized = [u for u in (sanitize_user(doc, admins) for doc in users) if u is not None]
    q_low = q.strip().lower()
    prov_low = provider.strip().lower()

    filtered = []
    for u in sanitized:
        if prov_low and prov_low != "all":
            methods = [str(m).lower() for m in (u.get("auth_methods") or [])]
            if prov_low not in methods and str(u.get("auth_provider", "")).lower() != prov_low:
                continue
        if q_low:
            hay = f"{u.get('email', '')} {u.get('full_name', '')} {u.get('facility', '')} {u.get('designation', '')}".lower()
            if q_low not in hay:
                continue
        filtered.append(u)

    filtered.sort(key=lambda u: str(u.get("last_login_at") or u.get("created_at") or ""), reverse=True)
    return filtered


@auth_bp.route("/api/admin/users", methods=["GET"])
@require_admin
def admin_list_users():
    store = get_user_store()
    all_raw = store.list_users()
    q = str(request.args.get("q") or "")
    provider = str(request.args.get("provider") or "all")
    users_filtered = _filter_and_sort_users(all_raw, q=q, provider=provider)

    admins = get_admin_emails()
    all_sanitized = [u for u in (sanitize_user(doc, admins) for doc in all_raw) if u is not None]
    cutoff_7d = (datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%SZ")

    summary = {
        "total_users": len(all_sanitized),
        "google_users": sum(1 for u in all_sanitized if "google" in (u.get("auth_methods") or [])),
        "email_users": sum(1 for u in all_sanitized if "email" in (u.get("auth_methods") or [])),
        "active_last_7d": sum(1 for u in all_sanitized if str(u.get("last_login_at") or "") >= cutoff_7d),
        "total_scans": sum(int(u.get("scan_count", 0) or 0) for u in all_sanitized),
        "total_report_accesses": sum(int(u.get("report_access_count", 0) or 0) for u in all_sanitized),
        "storage_backend": store.backend_name,
    }

    try:
        store.write_audit_event("ADMIN_VIEW_USERS", {
            "admin_email_hash": email_key(g.current_user["email"]),
            "returned": len(users_filtered),
        })
    except Exception:
        pass

    return jsonify({
        "ok": True,
        "summary": summary,
        "gcs_console": _build_admin_console_links(),
        "users": users_filtered,
    }), 200


@auth_bp.route("/api/admin/users/export.csv", methods=["GET"])
@require_admin
def admin_export_users_csv():
    store = get_user_store()
    users = _filter_and_sort_users(
        store.list_users(),
        q=str(request.args.get("q") or ""),
        provider=str(request.args.get("provider") or "all"),
    )

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "User ID", "Nama Penuh", "E-mel", "Kaedah Log Masuk",
        "Fasiliti / Klinik", "Jawatan", "Admin",
        "Tarikh Daftar (UTC)", "Log Masuk Terakhir (UTC)", "Jumlah Imbasan", "Akses Laporan",
    ])
    for u in users:
        writer.writerow([
            _safe_csv_cell(u.get("user_id")),
            _safe_csv_cell(u.get("full_name")),
            _safe_csv_cell(u.get("email")),
            _safe_csv_cell("+".join(u.get("auth_methods") or [u.get("auth_provider") or ""])),
            _safe_csv_cell(u.get("facility")),
            _safe_csv_cell(u.get("designation")),
            "Ya" if u.get("is_admin") else "Tidak",
            _safe_csv_cell(u.get("created_at")),
            _safe_csv_cell(u.get("last_login_at")),
            int(u.get("scan_count", 0) or 0),
            int(u.get("report_access_count", 0) or 0),
        ])

    return Response(
        buf.getvalue().encode("utf-8-sig"),
        status=200,
        mimetype="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="spectra_users_registry.csv"',
            "Cache-Control": "no-store",
        },
    )


@auth_bp.route("/api/admin/uploads", methods=["GET"])
@require_admin
def admin_list_uploads():
    limit = 50
    try:
        limit = max(1, min(int(request.args.get("limit", 50)), 150))
    except (TypeError, ValueError):
        limit = 50

    uploads = list_recent_archived_uploads(limit=limit)
    return jsonify({
        "ok": True,
        "gcs_console": _build_admin_console_links(),
        "uploads": uploads,
    }), 200
