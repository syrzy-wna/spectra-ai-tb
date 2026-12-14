"""
Pintu Masuk WSGI Tunggal Google Cloud Run (SPECTRA AI-TB / spectrapkdkn).

Menggabungkan kesemua 4 komponen dalam satu servis tanpa kehilangan sebarang ciri:
  1. Frontend Statik Ionic Angular (`app-movil/frontend/www`) pada `/`
  2. Enjin Analisis CNN SPECTRA-LHI v2 + TFLite & Laporan (`backend-cnn`) pada `/api/cnn/*` & `/*`
  3. Pengesah Modaliti CXR OpenAI CLIP ViT-B/32 (`backend-validate-xrays`) pada `/api/validate/*` & `/*`
  4. Pembantu Klinikal RAG FAISS + OpenRouter/DeepSeek (`backend-chat`) pada `/api/chat/*` & `/*`
"""

from __future__ import annotations

import importlib.util
import os
import secrets
import sys
from types import ModuleType

from flask import Flask, g, jsonify, request, send_from_directory
from flask_cors import CORS

APP_MOVIL_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(APP_MOVIL_DIR, ".."))
WWW_DIR = os.path.join(APP_MOVIL_DIR, "frontend", "www")

for _path in (
    APP_MOVIL_DIR,
    os.path.join(APP_MOVIL_DIR, "backend-cnn"),
    os.path.join(APP_MOVIL_DIR, "backend-validate-xrays"),
    os.path.join(APP_MOVIL_DIR, "backend-chat"),
    os.path.join(REPO_ROOT, "deep-learning", "spectra-lhi-v2"),
):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from auth_service import (  # noqa: E402
    auth_bp,
    get_authenticated_user,
    is_analyze_auth_enabled,
    is_report_gate_enabled,
    sanitize_audit_detail,
)
from auth_store import email_key, get_user_store, normalize_email, utc_now_iso  # noqa: E402
from gcs_archive import archive_analysis_async  # noqa: E402


def _load_service_module(module_alias: str, rel_folder: str) -> ModuleType:
    """Memuatkan modul `server.py` secara terasing tanpa konflik nama global `app`."""
    svc_dir = os.path.join(APP_MOVIL_DIR, rel_folder)
    file_path = os.path.join(svc_dir, "server.py")
    spec = importlib.util.spec_from_file_location(module_alias, file_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Gagal memuatkan modul pelayan: {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_alias] = mod
    prev_cwd = os.getcwd()
    try:
        os.chdir(svc_dir)
        spec.loader.exec_module(mod)
    finally:
        os.chdir(prev_cwd)
    return mod


cnn_mod = _load_service_module("spectra_cnn_server", "backend-cnn")
validate_mod = _load_service_module("spectra_validate_server", "backend-validate-xrays")
chat_mod = _load_service_module("spectra_chat_server", "backend-chat")

app = Flask(__name__, static_folder=None)
_raw_cors = os.getenv("SPECTRA_CORS_ORIGINS", "").strip()
_cors_origins = [o.strip() for o in _raw_cors.split(",") if o.strip()] if _raw_cors else "*"
CORS(app, resources={r"/*": {"origins": _cors_origins}})
# Menyokong fail DICOM sehingga 50 MB berserta overhed Base64 (~68 MB)
app.config["MAX_CONTENT_LENGTH"] = 75 * 1024 * 1024
app.register_blueprint(auth_bp)


@app.after_request
def _add_security_headers(response):
    # Diperlukan supaya pop-up Log Masuk Google (Firebase Auth / GIS) boleh berkomunikasi semula
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin-allow-popups"
    response.headers["X-Content-Type-Options"] = "nosniff"
    if request.path.startswith(("/api/auth/", "/api/reports/", "/api/admin/")):
        response.headers["Cache-Control"] = "no-store, max-age=0"
    return response


def analyze_image_gateway():
    """
    Pembalut gerbang Cloud Run untuk `/api/cnn/analyze-image`:
      1. Mengesahkan pengguna yang telah log masuk sebelum membenarkan inferens AI.
      2. Menjalankan inferens penuh SPECTRA-LHI v2 (`cnn_mod.analyze_image`).
      3. Mengarkibkan imej CXR (asal + anotasi), laporan HTML & metadata ke bucket GCS peribadi.
      4. Merekod log audit (`uid`, `email`, `ref_id`) dan memulangkan laporan penuh terus kepada pengguna.
    """
    user_doc = get_authenticated_user(request)
    if is_analyze_auth_enabled() and user_doc is None:
        return jsonify({
            "ok": False,
            "code": "AUTH_REQUIRED",
            "error": "Sila log masuk menggunakan akaun Google untuk meneruskan analisis X-Ray AI.",
            "error_en": "Please sign in with your Google account to run AI X-Ray analysis.",
        }), 401

    g.current_user = user_doc
    g.audit_analyze_written = True
    raw_resp = cnn_mod.analyze_image()
    resp = app.make_response(raw_resp)
    if resp.status_code != 200 or not resp.is_json:
        return resp

    payload = resp.get_json(silent=True)
    if not isinstance(payload, dict):
        return resp

    req_json = request.get_json(silent=True) or {}

    patient_input = {
        "patient_name": req_json.get("patient_name"),
        "patient_age": req_json.get("patient_age"),
        "patient_gender": req_json.get("patient_gender"),
        "patient_category": req_json.get("patient_category"),
        "lhi_setting": req_json.get("lhi_setting"),
        "risk_factors": req_json.get("risk_factors") or [],
        "symptoms": req_json.get("symptoms") or [],
        "spirometry_status": req_json.get("spirometry_status"),
    }
    inference_meta = {
        "schema_version": payload.get("schema_version"),
        "model_version": payload.get("model_version"),
        "lang": payload.get("lang"),
        "ref_id": payload.get("ref_id"),
        "probability_pct": payload.get("probability"),
        "raw_probability": payload.get("raw_probability"),
        "diagnosis": payload.get("diagnosis"),
        "detail_scores": payload.get("detail_scores"),
        "detected_zones": payload.get("detected_zones"),
        "quality_assessment": payload.get("quality_assessment"),
        "calibration_bayes": payload.get("calibration_bayes"),
        "lhi_triage": payload.get("lhi_triage"),
        "spectra_v2": payload.get("spectra_v2"),
    }

    report_html = payload.get("report") or ""
    archive_analysis_async(
        original_b64=payload.get("original_image"),
        annotated_b64=payload.get("annotated_image"),
        report_html=report_html,
        metadata={"patient_input": patient_input, "inference": inference_meta},
        user_ctx=user_doc,
    )

    if user_doc is not None:
        store = get_user_store()
        email_norm = normalize_email(user_doc.get("email"))
        now_iso = utc_now_iso()
        try:
            store.update_user(email_norm, lambda d: {
                **d,
                "scan_count": int(d.get("scan_count", 0) or 0) + 1,
                "last_scan_at": now_iso,
            })
            store.write_audit_event("SCAN_COMPLETED", sanitize_audit_detail({
                "uid": user_doc.get("user_id"),
                "user_id": user_doc.get("user_id"),
                "email": email_norm,
                "email_hash": email_key(email_norm),
                "ref_id": payload.get("ref_id"),
            }))
        except Exception:
            pass

    payload["report_locked"] = False
    payload["report_token"] = None
    return jsonify(payload), 200


# ── 1. Backend CNN (SPECTRA-LHI v2 ConvNeXt-Tiny 384px + TFLite Fallback + Report) ──
app.add_url_rule("/api/cnn/analyze-image", "api_cnn_analyze", analyze_image_gateway, methods=["POST"])
app.add_url_rule("/analyze-image", "root_cnn_analyze", analyze_image_gateway, methods=["POST"])
app.add_url_rule("/api/cnn/ping", "api_cnn_ping", cnn_mod.ping, methods=["GET"])
app.add_url_rule("/api/reports/<ref_id>", "api_get_stored_report", cnn_mod.get_stored_report, methods=["GET"])
app.add_url_rule("/reports/<ref_id>", "root_get_stored_report", cnn_mod.get_stored_report, methods=["GET"])
app.add_url_rule("/api/cnn/report-pdf", "api_cnn_report_pdf", cnn_mod.export_report_pdf, methods=["POST"])
app.add_url_rule("/report-pdf", "root_cnn_report_pdf", cnn_mod.export_report_pdf, methods=["POST"])
app.add_url_rule("/api/reports/<ref_id>/pdf", "api_get_stored_report_pdf", cnn_mod.get_stored_report_pdf, methods=["GET"])
app.add_url_rule("/reports/<ref_id>/pdf", "root_get_stored_report_pdf", cnn_mod.get_stored_report_pdf, methods=["GET"])

# ── 2. Backend Pengesahan X-Ray (OpenAI CLIP ViT-B/32 + Pratonton DICOM) ─────────────
app.add_url_rule("/api/validate/validate-xray", "api_val_xray", validate_mod.validate_xray, methods=["POST"])
app.add_url_rule("/validate-xray", "root_val_xray", validate_mod.validate_xray, methods=["POST"])
app.add_url_rule("/api/validate/preview-image", "api_val_preview", validate_mod.preview_image, methods=["POST"])
app.add_url_rule("/preview-image", "root_val_preview", validate_mod.preview_image, methods=["POST"])
app.add_url_rule("/api/validate/ping", "api_val_ping", validate_mod.ping, methods=["GET"])

# ── 3. Backend Pembantu Klinikal AI v2 (Discovery Engine + Gemini + Verified Q&A) ─────
app.add_url_rule("/api/chat/recommendation", "api_chat_rec", chat_mod.recommendation, methods=["POST"])
app.add_url_rule("/recommendation", "root_chat_rec", chat_mod.recommendation, methods=["POST"])
app.add_url_rule("/api/chat/chat", "api_chat_chat", chat_mod.recommendation, methods=["POST"])
app.add_url_rule("/chat", "root_chat_chat", chat_mod.recommendation, methods=["POST"])
app.add_url_rule("/api/chat/stream", "api_chat_stream", chat_mod.stream_recommendation, methods=["POST"])
app.add_url_rule("/chat/stream", "root_chat_stream", chat_mod.stream_recommendation, methods=["POST"])
app.add_url_rule("/api/chat/recommendation/stream", "api_chat_rec_stream", chat_mod.stream_recommendation, methods=["POST"])
app.add_url_rule("/recommendation/stream", "root_chat_rec_stream", chat_mod.stream_recommendation, methods=["POST"])
app.add_url_rule("/api/chat/verified-qa", "api_chat_verified_qa", chat_mod.verified_qa, methods=["GET"])
app.add_url_rule("/verified-qa", "root_chat_verified_qa", chat_mod.verified_qa, methods=["GET"])
app.add_url_rule("/api/chat/ping", "api_chat_ping", chat_mod.ping, methods=["GET"])


# ── 4. Titik Akhir Semakan Kesihatan Bersepadu ───────────────────────────────────────
@app.route("/ping", methods=["GET"])
@app.route("/api/ping", methods=["GET"])
@app.route("/healthz", methods=["GET"])
def unified_ping():
    """Mengagregatkan status kesihatan semua sub-enjin AI dalam kontena Cloud Run."""
    v2_eng = getattr(cnn_mod, "SPECTRA_V2_ENGINE", None)
    cnn_v2_ready = v2_eng is not None
    cnn_ready = bool(getattr(cnn_mod, "MODEL_AVAILABLE", False))
    clip_ready = getattr(validate_mod, "model", None) is not None
    assistant_fn = getattr(chat_mod, "get_clinical_assistant", None)
    clinical_ai_ready = False
    verified_qa_count = 0
    if callable(assistant_fn):
        try:
            asst = assistant_fn()
            clinical_ai_ready = asst is not None
            qa_cache = getattr(asst, "qa_cache", None)
            if qa_cache is not None:
                verified_qa_count = int(qa_cache.count())
        except Exception:
            clinical_ai_ready = False

    resp = {
        "status": "ok" if (cnn_ready and clip_ready) else "degraded",
        "service": "spectrapkdkn",
        "message": "Pelayan Monolitik Hibrid SPECTRA AI-TB (Cloud Run) Aktif [OK]",
        "engine": getattr(v2_eng, "engine_id", "spectra-lhi-v2") if cnn_v2_ready else "tflite-v1",
        "model_available": cnn_ready,
        "services": {
            "cnn": cnn_ready,
            "cnn_v2": cnn_v2_ready,
            "validate_clip": clip_ready,
            "clinical_ai_v2": clinical_ai_ready,
            "verified_qa_count": verified_qa_count,
        },
    }
    if cnn_v2_ready:
        resp["app_version"] = getattr(v2_eng, "app_version", "v2.6.4")
        resp["model_version"] = getattr(v2_eng, "model_display_name", "SPECTRA-LHI v2.6.4")
        resp["schema_version"] = getattr(v2_eng, "schema_version", "spectra-v2.0")
        resp["input_size"] = getattr(v2_eng, "input_size", 518)
        resp["weights_sha256_short"] = getattr(v2_eng, "model_sha256_short", None)
    status_code = 503 if (request.path == "/healthz" and not cnn_ready) else 200
    return jsonify(resp), status_code


# ── 5. Penghidang Fail Statik Ionic Angular SPA (`app-movil/frontend/www`) ──────────
@app.route("/", defaults={"path": ""}, methods=["GET"])
@app.route("/<path:path>", methods=["GET"])
def serve_angular_spa(path: str):
    """Menghidangkan fail statik Angular SPA serta fallback index.html untuk laluan klien."""
    clean_path = (path or "").lstrip("/")
    if clean_path.startswith("api/"):
        return jsonify({"error": f"Endpoint '/{clean_path}' tidak ditemui."}), 404

    if clean_path and os.path.isfile(os.path.join(WWW_DIR, clean_path)):
        return send_from_directory(WWW_DIR, clean_path)

    index_file = os.path.join(WWW_DIR, "index.html")
    if os.path.isfile(index_file):
        resp = send_from_directory(WWW_DIR, "index.html")
        resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        return resp

    return jsonify({
        "error": "Binaan frontend Angular belum dijana (`app-movil/frontend/www/index.html` tiada).",
    }), 404


if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8080"))
    app.run(host=host, port=port)
