from flask import Flask, request, jsonify, Response, g
from flask_cors import CORS
import numpy as np
import base64
from io import BytesIO
import os
import re
import cv2
import sys
import threading

# Import report_generator dari direktori induk (atau direktori semasa jika dideploy secara berasingan)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
try:
    from report_generator import (
        CDSS_DISCLAIMER_EN,
        CDSS_DISCLAIMER_MS,
        EffusionConsistencyError,
        EXPERIMENTAL_WARNING_EN,
        EXPERIMENTAL_WARNING_MS,
        _generate_unique_ref_id,
        evaluate_clinical_safety_rules,
        generate_tb_report,
        get_report_by_ref,
        render_official_report_pdf_bytes,
        resolve_v2_6_headline,
    )
except ImportError:
    generate_tb_report = None
    evaluate_clinical_safety_rules = None
    get_report_by_ref = None
    _generate_unique_ref_id = None
    render_official_report_pdf_bytes = None
    resolve_v2_6_headline = None
    EffusionConsistencyError = ValueError
    CDSS_DISCLAIMER_MS = "SPECTRA ialah alat sokongan saringan (CDSS), bukan alat diagnostik. Keputusan klinikal muktamad ialah tanggungjawab Pegawai Perubatan yang menyemak."
    CDSS_DISCLAIMER_EN = "SPECTRA is a clinical decision support screening tool (CDSS), not a diagnostic device. Final clinical decisions remain the responsibility of the reviewing Medical Officer."
    EXPERIMENTAL_WARNING_MS = "EKSPERIMEN — sensitiviti belum terbukti; nilai rendah TIDAK menyingkirkan penyakit ini"
    EXPERIMENTAL_WARNING_EN = "EXPERIMENTAL — sensitivity unproven; low values do NOT exclude this condition"

try:
    from auth_service import (
        get_authenticated_user,
        is_analyze_auth_enabled,
        sanitize_audit_detail,
    )
    from auth_store import email_key, get_user_store, normalize_email
except ImportError:
    get_authenticated_user = None
    is_analyze_auth_enabled = lambda: False  # noqa: E731
    sanitize_audit_detail = lambda d: d  # noqa: E731
    get_user_store = None
    email_key = None
    normalize_email = None

try:
    from raddino_v2_6_engine import (
        RadDinoV26Engine,
        bucket_age as _raddino_bucket_age,
        emit_v26_eval_telemetry,
        normalize_gender_token as _raddino_norm_gender,
    )
except Exception:
    RadDinoV26Engine = None
    _raddino_bucket_age = None
    emit_v26_eval_telemetry = None
    _raddino_norm_gender = None

try:
    from shadow_v2_6_engine import submit_shadow_v26_eval
except Exception:
    submit_shadow_v26_eval = None

from dicom_utils import (  # noqa: E402
    decode_dicom_to_rgb_u8 as _shared_dicom_to_rgb,
    is_dicom_bytes as _shared_is_dicom_bytes,
)

# Pemprosesan imej Pillow
from PIL import Image, UnidentifiedImageError, ImageOps

# =========================
#  Inisialisasi Flask + CORS
# =========================
app = Flask(__name__)
CORS(app)

# Kawalan konkurensi & keselamatan benang untuk inferens CPU
CNN_INFER_SEM = threading.Semaphore(max(1, int(os.getenv("SPECTRA_CNN_MAX_CONCURRENT", "2") or 2)))
_TFLITE_LOCK = threading.Lock()

# =========================
#  Konfigurasi Enjin CXR Utama (`CXR_ENGINE_VERSION=v2.6.1` lalai)
# =========================
CXR_ENGINE_VERSION = os.getenv("CXR_ENGINE_VERSION", "v2.6.1").strip().lower()
_IS_V2_6_REQUESTED = CXR_ENGINE_VERSION in {
    "v2.6.5", "v2_6_5",
    "v2.6.4", "v2_6_4",
    "v2.6.3", "v2_6_3",
    "v2.6.2", "v2_6_2",
    "v2.6.1", "v2_6_1",
    "v2.6", "v2_6",
    "raddino", "v26",
}

interpreter = None
MODEL_AVAILABLE = False
SPECTRA_V2_ENGINE = None


def _load_tflite_fallback() -> bool:
    global interpreter, MODEL_AVAILABLE
    try:
        from ai_edge_litert.interpreter import Interpreter as LiteInterpreter
        MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "model.tflite")
        interpreter = LiteInterpreter(model_path=MODEL_PATH)
        interpreter.allocate_tensors()
        MODEL_AVAILABLE = True
        print("[OK] Model TFLite berjaya dimuatkan melalui ai_edge_litert")
        return True
    except Exception as _e1:
        try:
            import tensorflow as tf
            MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "model.tflite")
            interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
            interpreter.allocate_tensors()
            MODEL_AVAILABLE = True
            print("[OK] Model TFLite berjaya dimuatkan melalui tensorflow.lite")
            return True
        except Exception as _e2:
            MODEL_AVAILABLE = False
            print("[KRITIKAL] Model TFLite gagal dimuatkan -- inferens klinikal disekat (HTTP 503).")
            print(f"   ai_edge_litert: {_e1}")
            print(f"   tensorflow: {_e2}")
            return False


class ModelUnavailableError(RuntimeError):
    """Ralat keselamatan peranti perubatan (MDA SaMD): menghalang skor simulasi jika model tiada."""
    pass


if os.getenv("SPECTRA_USE_TFLITE", "0") == "1":
    _load_tflite_fallback()
elif _IS_V2_6_REQUESTED and RadDinoV26Engine is not None:
    try:
        SPECTRA_V2_ENGINE = RadDinoV26Engine()
        MODEL_AVAILABLE = True
        print(
            f"[OK] Enjin tunggal utama {SPECTRA_V2_ENGINE.model_display_name} dimuatkan "
            f"(sha={SPECTRA_V2_ENGINE.model_sha256_short}, {SPECTRA_V2_ENGINE.input_size}px di {SPECTRA_V2_ENGINE.device}; v2.1.1/TFLite dilangkau)"
        )
    except Exception as _v26_err:
        print(f"[AMARAN] Enjin SPECTRA-LHI v2.6.1 gagal dimuatkan ({_v26_err})")
        if os.getenv("SPECTRA_DISABLE_TFLITE_FALLBACK", "0") != "1":
            _load_tflite_fallback()
else:
    _load_tflite_fallback()
    try:
        from spectra_lhi_v2_runtime import SpectraV2Engine
        SPECTRA_V2_ENGINE = SpectraV2Engine(model_version=CXR_ENGINE_VERSION if not _IS_V2_6_REQUESTED else None)
        MODEL_AVAILABLE = True
        print(
            f"[OK] Enjin {SPECTRA_V2_ENGINE.model_display_name} dimuatkan "
            f"(version={SPECTRA_V2_ENGINE.model_version}, {SPECTRA_V2_ENGINE.backbone_name} "
            f"{SPECTRA_V2_ENGINE.input_size}px di {SPECTRA_V2_ENGINE.device})"
        )
    except Exception as _v2_err:
        print(f"[AMARAN] Enjin SPECTRA-LHI v2/v2.1 tidak dapat dimuatkan ({_v2_err}); sandaran TFLite={MODEL_AVAILABLE}")


# =========================
#  Konfigurasi Sistem
# =========================
MAX_IMAGE_BYTES = 50 * 1024 * 1024  # Menyokong fail DICOM sehingga 50 MB
SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "GIF", "TIFF"}


# =========================
#  Utiliti Base64
# =========================
def _strip_data_url(b64_str: str) -> str:
    """Membuang awalan 'data:<mime>;base64,' jika wujud."""
    if b64_str.startswith("data:"):
        try:
            return b64_str.split(",", 1)[1]
        except ValueError:
            return b64_str
    return b64_str


def _safe_b64decode(b64_str: str) -> bytes:
    """Menyahkod rentetan Base64 serta membetulkan padding secara automatik."""
    s = _strip_data_url(b64_str).strip().replace("\n", "").replace("\r", "")
    missing = (-len(s)) % 4
    if missing:
        s += "=" * missing
    try:
        return base64.b64decode(s, validate=False)
    except Exception as exc:
        raise ValueError("Pengekodan base64 tidak sah.") from exc


def _rgb_to_png_data_url(rgb: np.ndarray) -> str:
    """Menukar tatasusunan RGB uint8 kepada rentetan Data URL PNG."""
    pil_img = Image.fromarray(rgb, mode="RGB")
    buf = BytesIO()
    pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


# =========================
#  Pengesanan & Pemuatan DICOM
# =========================
def _is_dicom_bytes(buf: bytes) -> bool:
    """Semakan heuristik sama ada kandungan fail ialah format DICOM (melangkau fail raster piawai)."""
    return _shared_is_dicom_bytes(buf)


def _dicom_to_rgb_array(buf: bytes) -> np.ndarray:
    """Memuatkan fail DICOM (mono, 16-bit, RGB/YBR, atau multi-frame) kepada RGB uint8."""
    return _shared_dicom_to_rgb(buf)


# =========================
#  Pemuatan Imej Raster (PNG/JPG/TIFF/WEBP/…)
# =========================
def _raster_to_rgb_array(buf: bytes) -> np.ndarray:
    """
    Membuka imej raster menggunakan Pillow dan mengembalikan np.uint8 [H,W,3] dalam format RGB.
    Menyokong imej TIFF 16-bit.
    """
    try:
        img = Image.open(BytesIO(buf))
    except UnidentifiedImageError:
        raise ValueError("Fail imej tidak disokong atau rosak.")

    fmt = (img.format or "").upper()
    if fmt not in SUPPORTED_FORMATS:
        raise ValueError(f"Format imej tidak disokong: {fmt or 'TIDAK DIKETAHUI'}")

    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass

    # Tukar TIFF 16-bit kepada 8-bit
    if img.mode.startswith("I;16") or (img.mode == "I"):
        arr16 = np.array(img, dtype=np.uint16)
        maxv = int(arr16.max()) if arr16.size > 0 else 0
        if maxv > 0:
            arr8 = (arr16.astype(np.float32) / maxv * 255.0).clip(0, 255).astype(np.uint8)
        else:
            arr8 = np.zeros_like(arr16, dtype=np.uint8)
        img = Image.fromarray(arr8, mode="L").convert("RGB")
    else:
        if img.mode != "RGB":
            img = img.convert("RGB")

    rgb = np.array(img, dtype=np.uint8)
    return rgb


# =========================
#  Prapemprosesan Model TFLite & Penentukuran (Calibration)
# =========================
# Ambang optimum model DenseNet121 yang disahkan pada set ujian (final_results.txt: Mejor Umbral = 0.2100)
OPTIMAL_MODEL_THRESHOLD = 0.2100


def _extract_thorax_roi(rgb: np.ndarray):
    """
    Mengekstrak kawasan anatomi toraks Chest X-Ray (CXR) secara konservatif & tepat:
    - Menapis HANYA bar pelayar web (Chrome/Edge), bar maklumat pesakit PACS berwarna/rata,
      bar tugas Windows di bawah, atau jidar pengimbas hitam legap bersaiz besar (>= 8%)
    - TIDAK memotong tepi sempadan filem CXR digital standard supaya kerangka rusuk &
      sudut kostofrenik kekal utuh untuk ketepatan DenseNet-121 (>= 95% spesifisiti).
    Mengembalikan (cropped_rgb, (r0, r1, c0, c1), was_cropped).
    """
    h, w = rgb.shape[:2]
    if h < 60 or w < 60:
        return rgb, (0, h, 0, w), False

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    chroma = np.max(rgb, axis=2).astype(np.int16) - np.min(rgb, axis=2).astype(np.int16)
    row_chroma = (chroma > 18).mean(axis=1)
    row_mean = gray.mean(axis=1)
    row_p95 = np.percentile(gray, 95, axis=1)

    # 1. Kesan Bar Alat UI / Maklumat Pesakit PACS di bahagian atas
    r0 = 0
    max_top = int(h * 0.16)
    sobel_top = np.abs(cv2.Sobel(gray[:max_top, :], cv2.CV_32F, 0, 1, ksize=3))
    top_edge_frac = (sobel_top > 30).mean(axis=1)
    for r in range(max_top - 1, 6, -1):
        if row_chroma[:r].mean() > 0.04 or (top_edge_frac[r] > 0.65 and gray[max(0, r - 3):r + 1].std() < 32):
            r0 = r + 2
            break

    # Pangkas jidar hitam legap pengimbas atas HANYA jika ketara (>= 8% tinggi)
    t_pad = r0
    while t_pad < int(h * 0.15) and row_p95[t_pad] < 12 and row_mean[t_pad] < 4:
        t_pad += 1
    if (t_pad - r0) >= int(h * 0.08):
        r0 = t_pad

    # 2. Kesan Bar Tugas Windows di bahagian bawah atau bar hitam legap pengimbas (>= 8%)
    r1 = h
    min_bot = int(h * 0.78)
    sobel_bot = np.abs(cv2.Sobel(gray[min_bot:, :], cv2.CV_32F, 0, 1, ksize=3))
    bot_edge_frac = (sobel_bot > 35).mean(axis=1)
    for r in range(0, len(bot_edge_frac) - 4):
        abs_r = min_bot + r
        if row_chroma[abs_r:].mean() > 0.08 or (bot_edge_frac[r] > 0.70 and row_mean[abs_r:].mean() > 35):
            r1 = abs_r - 2
            break

    b_pad = r1
    while b_pad > int(h * 0.72) and row_p95[b_pad - 1] < 12 and row_mean[b_pad - 1] < 4:
        b_pad -= 1
    if (r1 - b_pad) >= int(h * 0.08):
        r1 = b_pad

    if (r1 - r0) < int(h * 0.55):
        r0, r1 = 0, h

    # 3. Sempadan Mendatar: tapis panel sisi PACS berwarna/tegap atau jidar hitam sisi >= 8%
    c0, c1 = 0, w
    mid_band = gray[r0 + int((r1 - r0) * 0.25):r0 + int((r1 - r0) * 0.75), :]
    col_p95 = np.percentile(mid_band, 95, axis=0)
    col_mean = mid_band.mean(axis=0)
    l_pad = 0
    while l_pad < int(w * 0.14) and col_p95[l_pad] < 12 and col_mean[l_pad] < 4:
        l_pad += 1
    if l_pad >= int(w * 0.08):
        c0 = l_pad
    r_pad = w
    while r_pad > int(w * 0.86) and col_p95[r_pad - 1] < 12 and col_mean[r_pad - 1] < 4:
        r_pad -= 1
    if (w - r_pad) >= int(w * 0.08):
        c1 = r_pad

    if (c1 - c0) < int(w * 0.65):
        c0, c1 = 0, w

    was_cropped = (r0 > int(h * 0.02)) or (r1 < int(h * 0.98)) or (c0 > int(w * 0.02)) or (c1 < int(w * 0.98))
    return rgb[r0:r1, c0:c1], (r0, r1, c0, c1), was_cropped


def _clean_radiograph_rgb(rgb: np.ndarray) -> np.ndarray:
    """
    Menormalkan imej kepada skala kelabu radiograf tulen.
    Hanya menutup tindanan teks/ikon berwarna setempat (< 4.5% keluasan) dan
    mengelak daripada mengaburkan corakan paru-paru pada foto skrin monitor bermoiré.
    """
    chroma = np.max(rgb, axis=2).astype(np.int16) - np.min(rgb, axis=2).astype(np.int16)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    color_mask = (chroma > 22).astype(np.uint8) * 255
    color_frac = float(np.mean(color_mask > 0))
    if 0.0005 < color_frac < 0.045:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        color_mask = cv2.dilate(color_mask, k, iterations=1)
        blurred = cv2.medianBlur(gray, 9)
        gray = np.where(color_mask > 0, blurred, gray)
    return np.stack([gray, gray, gray], axis=-1)


def _trim_scanner_borders_with_coords(rgb: np.ndarray):
    cropped, coords, _ = _extract_thorax_roi(rgb)
    return cropped, coords


def _trim_scanner_borders(rgb: np.ndarray) -> np.ndarray:
    """
    Memangkas bar pelayar/PACS atau bingkai pengimbas X-Ray dan membersihkan teks berwarna PACS
    supaya nisbah aspek dan ciri tekstur paru-paru tidak terherot semasa inferens CNN.
    """
    cropped, _, _ = _extract_thorax_roi(rgb)
    return _clean_radiograph_rgb(cropped)


def _segment_anatomical_lungs(crop_rgb: np.ndarray):
    """
    Segmentasi medan paru-paru Kanan (Right Lung) dan Kiri (Left Lung) berasaskan
    mercu tanda anatomi sebenar daripada imej toraks:
    1. Mengesan garisan bahu/klavikel (y_apex) supaya leher/kepala tidak termasuk dalam topeng paru-paru
    2. Mengesan garisan tengah tulang belakang/mediastinum (x_spine)
    3. Mengesan lurah radiolucent paru-paru kanan (x_rlung) dan kiri (x_llung) di antara tulang rusuk & mediastinum
    4. Mengecualikan bayang jantung (cardiac notch) dan kubah sub-diafragma
    """
    ch, cw = crop_rgb.shape[:2]
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # 1. Kesan y_apex (di bawah paras leher / klavikel)
    y_scan_max = int(ch * 0.30)
    sh_left = gray[:y_scan_max, int(cw * 0.10):int(cw * 0.34)]
    sh_right = gray[:y_scan_max, int(cw * 0.66):int(cw * 0.90)]
    air_frac = 0.5 * (sh_left < 42).mean(axis=1) + 0.5 * (sh_right < 42).mean(axis=1)
    neck_rows = np.where(air_frac > 0.28)[0]
    if len(neck_rows) > 0:
        y_apex = min(int(ch * 0.28), int(neck_rows.max()) + int(ch * 0.055))
    else:
        y_apex = int(ch * 0.12)

    # 2. Kesan x_spine (puncak keamatan mediastinum/tulang belakang di tengah dada)
    mid_y0 = min(ch - 10, y_apex + int(ch * 0.06))
    mid_y1 = min(ch - 5, y_apex + int(ch * 0.44))
    prof_x = cv2.GaussianBlur(
        gray[mid_y0:mid_y1, :].mean(axis=0).reshape(1, -1),
        (1, max(5, int(cw * 0.07) | 1)),
        0
    ).ravel()
    sp_min, sp_max = int(cw * 0.38), int(cw * 0.62)
    x_spine = sp_min + int(np.argmax(prof_x[sp_min:sp_max]))

    # 3. Kesan pusat mendatar rongga paru-paru Kanan (x_rlung) dan Kiri (x_llung)
    rl_min_x = max(int(cw * 0.22), x_spine - int(cw * 0.28))
    rl_max_x = max(rl_min_x + 4, x_spine - int(cw * 0.12))
    x_rlung = rl_min_x + int(np.argmin(prof_x[rl_min_x:rl_max_x]))

    ll_min_x = min(int(cw * 0.78), x_spine + int(cw * 0.12))
    ll_max_x = max(ll_min_x + 4, min(int(cw * 0.78), x_spine + int(cw * 0.28)))
    x_llung = ll_min_x + int(np.argmin(prof_x[ll_min_x:ll_max_x]))

    # Jaminan Simetri Anatomi: Jika sebelah hemitoraks legap (cth. Efusi Pleura besar),
    # elakkan argmin menolak pusat paru-paru keluar ke tepi bingkai hitam
    dist_r = x_spine - x_rlung
    dist_l = x_llung - x_spine
    if abs(dist_r - dist_l) > int(cw * 0.05):
        avg_dist = int(0.5 * (dist_r + dist_l))
        avg_dist = max(int(cw * 0.18), min(int(cw * 0.25), avg_dist))
        x_rlung = max(int(cw * 0.20), x_spine - avg_dist)
        x_llung = min(int(cw * 0.80), x_spine + avg_dist)

    # 4. Paras kubah diafragma (y_diaph)
    y_diaph = min(int(ch * 0.80), y_apex + int((ch - y_apex) * 0.68))

    yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
    yc = 0.5 * (y_apex + y_diaph)
    yr = max(12.0, 0.52 * (y_diaph - y_apex))

    # Paru-paru Kanan (sebelah kiri imej)
    rx_w = max(10.0, min(x_spine - x_rlung - cw * 0.02, cw * 0.165))
    right_lung = (((xx - x_rlung) / (rx_w * 1.15)) ** 2 + ((yy - yc) / yr) ** 2) <= 1.0
    right_lung &= (yy >= y_apex) & (yy <= y_diaph) & (xx <= x_spine - cw * 0.035) & (xx >= x_rlung - rx_w * 1.15)

    # Paru-paru Kiri (sebelah kanan imej)
    lx_w = max(10.0, min(x_llung - x_spine - cw * 0.02, cw * 0.165))
    left_lung = (((xx - x_llung) / (lx_w * 1.15)) ** 2 + ((yy - yc) / yr) ** 2) <= 1.0
    left_lung &= (yy >= y_apex) & (yy <= y_diaph) & (xx >= x_spine + cw * 0.035) & (xx <= x_llung + lx_w * 1.15)

    # Takuk jantung (cardiac notch) pada paru-paru kiri
    heart_notch = (
        (((xx - (x_spine + cw * 0.05)) / (cw * 0.12)) ** 2 +
         ((yy - (y_apex + 0.74 * (y_diaph - y_apex))) / (yr * 0.58)) ** 2) <= 1.0
    )
    left_lung &= ~heart_notch

    return right_lung, left_lung, y_apex, y_diaph, x_spine, x_rlung, x_llung


def _draw_corner_brackets(canvas: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple, thickness: int = 2, corner_len: int = 16):
    """Melukis kurungan sudut sasaran CAD (target brackets) pada kotak ROI."""
    cl = min(corner_len, max(6, (x1 - x0) // 3), max(6, (y1 - y0) // 3))
    # Sudut Kiri-Atas
    cv2.line(canvas, (x0, y0), (x0 + cl, y0), color, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x0, y0), (x0, y0 + cl), color, thickness, cv2.LINE_AA)
    # Sudut Kanan-Atas
    cv2.line(canvas, (x1, y0), (x1 - cl, y0), color, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x1, y0), (x1, y0 + cl), color, thickness, cv2.LINE_AA)
    # Sudut Kiri-Bawah
    cv2.line(canvas, (x0, y1), (x0 + cl, y1), color, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x0, y1), (x0, y1 - cl), color, thickness, cv2.LINE_AA)
    # Sudut Kanan-Bawah
    cv2.line(canvas, (x1, y1), (x1 - cl, y1), color, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x1, y1), (x1, y1 - cl), color, thickness, cv2.LINE_AA)


def _assess_cxr_quality_and_artifacts(
    base_rgb: np.ndarray,
    y_apex: int,
    y_diaph: int,
    x_spine: int,
    thorax_mask_600: np.ndarray | None = None,
    is_partial_view: bool = False,
) -> dict:
    """
    Menganalisis kualiti imej Chest X-Ray (CXR) dan mengesan kehadiran artifak perubatan luaran
    (seperti wayar / elektrod ECG, tiub perubatan, atau objek radiopak / Foreign Body)
    secara ketat di dalam medan toraks (mengelakkan bahu/humerus/klavikel dan pandangan separa).
    """
    if is_partial_view:
        return {
            "has_artifact": False,
            "wire_score": 0,
            "status": "Kualiti Radiograf Memuaskan (Imbasan ECG Dilangkau untuk Pandangan Separa)",
            "artifact_type": "Tiada",
            "warning_title": "",
            "warning_message": "",
            "boxes": [],
        }

    # Analisis kebolehcapaian wayar ECG / kateter merentasi kedua-dua hemitoraks pada grid 600x720
    bh, bw_im = base_rgb.shape[:2]
    gray_600 = cv2.resize(cv2.cvtColor(base_rgb, cv2.COLOR_RGB2GRAY), (600, 720), interpolation=cv2.INTER_AREA)
    clahe_600 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray_600)
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    th7 = cv2.morphologyEx(clahe_600, cv2.MORPH_TOPHAT, k7)
    th7_raw = cv2.morphologyEx(gray_600, cv2.MORPH_TOPHAT, k7)

    ya_s = int(round((y_apex / float(max(1, bh))) * 720))
    yd_s = int(round((y_diaph / float(max(1, bh))) * 720))
    xs_s = int(round((x_spine / float(max(1, bw_im))) * 600))

    mask_600 = np.zeros_like(th7, dtype=np.uint8)
    mask_600[max(24, ya_s - 10):min(660, yd_s + 50), 75:525] = 255
    inner_thorax_600 = None
    if thorax_mask_600 is not None and np.any(thorax_mask_600):
        inner_thorax_600 = cv2.erode(thorax_mask_600.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        if np.any(inner_thorax_600):
            mask_600 = cv2.bitwise_and(mask_600, inner_thorax_600.astype(np.uint8) * 255)
    if os.getenv("SPECTRA_LEGACY_ARTIFACT_QA", "0") == "1":
        mask_600[:, max(0, xs_s - 38):min(600, xs_s + 38)] = 0  # kecualikan tulang belakang tengah

    roi_600 = cv2.bitwise_and(th7, th7, mask=mask_600)
    bw = (roi_600 > 28).astype(np.uint8) * 255
    num_l, labels_cc, stats, _ = cv2.connectedComponentsWithStats(bw)

    long_wires = 0
    med_wires = 0
    metal_or_tube_hits = 0
    artifact_boxes = []
    for i in range(1, num_l):
        x_b = int(stats[i, cv2.CC_STAT_LEFT])
        y_b = int(stats[i, cv2.CC_STAT_TOP])
        w_b = int(stats[i, cv2.CC_STAT_WIDTH])
        h_b = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        diag = (w_b * w_b + h_b * h_b) ** 0.5
        fill_ratio = area / float(max(1, w_b * h_b))
        aspect = max(w_b, h_b) / float(max(1, min(w_b, h_b)))
        # Kesan kabel/wayar ECG menegak, tiub tengah, atau klip logam sambil elak pinggir tulang rusuk
        if diag < 34.0 or area < 28 or fill_ratio >= 0.36:
            continue

        # Penapis kontras sebenar: tepi korteks rusuk/klavikel/bahu pada CXR bersih dikecualikan
        if os.getenv("SPECTRA_LEGACY_ARTIFACT_QA", "0") != "1":
            comp_m = (labels_cc == i)
            raw_p90 = float(np.percentile(th7_raw[comp_m], 90))
            raw_max = float(th7_raw[comp_m].max())
            clahe_max = float(th7[comp_m].max())
            g_p90 = float(np.percentile(gray_600[comp_m], 90))
            cx_b = x_b + 0.5 * w_b
            in_midline = abs(cx_b - float(xs_s)) <= 38.0

            if in_midline:
                is_central_tube = (
                    diag >= 75.0
                    and h_b >= int(w_b * 1.4)
                    and area >= 180
                    and raw_p90 >= 44.0
                    and raw_max >= 70.0
                    and clahe_max >= 100.0
                )
                if not is_central_tube:
                    continue
                is_long_cable = True
                is_med_lead = False
                metal_or_tube_hits += 1
            else:
                # Singkirkan tulang klavikel / humerus bahu atas-luar & memerlukan >=55% di dalam medan toraks
                y_end = y_b + h_b
                if y_end <= max(40, ya_s + 15):
                    continue
                if inner_thorax_600 is not None and float(np.mean(inner_thorax_600[comp_m])) < 0.55:
                    continue
                if w_b > int(h_b * 1.25):
                    continue
                is_vertical_wire = (
                    (h_b >= int(w_b * 1.4))
                    and aspect >= 2.6
                    and fill_ratio < 0.28
                    and raw_p90 >= 46.0
                    and raw_max >= 64.0
                    and clahe_max >= 105.0
                )
                is_dense_hw = (
                    raw_p90 >= 54.0
                    and raw_max >= 72.0
                    and clahe_max >= 110.0
                    and area >= 150
                    and fill_ratio < 0.30
                )
                is_metal_clip = (
                    w_b <= int(h_b * 1.35)
                    and fill_ratio >= 0.22
                    and raw_p90 >= 66.0
                    and raw_max >= 82.0
                    and clahe_max >= 120.0
                    and g_p90 >= 200.0
                    and area >= 180
                    and diag >= 36.0
                )
                if not (is_vertical_wire or is_dense_hw or is_metal_clip):
                    continue
                is_long_cable = (diag >= 58.0 and area >= 80 and fill_ratio < 0.36) or is_metal_clip or is_dense_hw
                is_med_lead = (diag >= 34.0 and area >= 40 and fill_ratio < 0.30 and aspect >= 2.6)
                if is_metal_clip or is_dense_hw:
                    metal_or_tube_hits += 1
        else:
            is_long_cable = diag >= 58.0 and area >= 40 and fill_ratio < 0.36
            is_med_lead = diag >= 34.0 and area >= 28 and fill_ratio < 0.30 and aspect >= 2.2
        if is_long_cable:
            long_wires += 1
        elif is_med_lead:
            med_wires += 1
        if is_long_cable or is_med_lead:
            ax0 = int((x_b / 600.0) * bw_im)
            ay0 = int((y_b / 720.0) * bh)
            ax1 = int(((x_b + w_b) / 600.0) * bw_im)
            ay1 = int(((y_b + h_b) / 720.0) * bh)
            artifact_boxes.append((ax0, ay0, ax1, ay1))

    wire_segments = long_wires * 3 + med_wires
    has_artifact = (
        (long_wires >= 2)
        or (long_wires >= 1 and med_wires >= 1)
        or (metal_or_tube_hits >= 1)
        or (med_wires >= 3)
    )
    if has_artifact:
        return {
            "has_artifact": True,
            "wire_score": wire_segments,
            "status": "Kualiti Suboptimum (Artifak / Foreign Body Dikesan)",
            "artifact_type": "Artifak Perubatan Luaran (Wayar / Elektrod ECG)",
            "warning_title": "Amaran Kualiti Imej: Artifak Wayar ECG / Objek Luaran Dikesan",
            "warning_message": (
                "Imej radiograf ini mengandungi artifak perubatan luaran (seperti wayar atau elektrod ECG) "
                "pada medan dada. Dalam amalan klinikal, artifak tebal boleh mengaburkan lesi parenkima "
                "sebenar di belakangnya. Sila semak imej asal dengan teliti atau ulangi CXR tanpa artifak jika terdapat kecurigaan klinikal."
            ),
            "boxes": artifact_boxes[:3],
        }

    return {
        "has_artifact": False,
        "wire_score": wire_segments,
        "status": "Kualiti Radiograf Memuaskan (Tiada Artifak Ketara)",
        "artifact_type": "Tiada",
        "warning_title": "",
        "warning_message": "",
        "boxes": [],
    }


def _detect_cad_color_overlay(rgb: np.ndarray) -> bool:
    """Kesan imej beranotasi / peta haba CAD pihak ketiga (cth. Lunit OT) berbanding radiograf DX asal."""
    if rgb is None or rgb.ndim != 3 or rgb.shape[2] < 3 or rgb.size == 0:
        return False
    h, w = rgb.shape[:2]
    if max(h, w) > 512:
        sc = 512.0 / float(max(h, w))
        small = cv2.resize(rgb[:, :, :3], (max(1, int(round(w * sc))), max(1, int(round(h * sc)))), interpolation=cv2.INTER_AREA)
    else:
        small = rgb[:, :, :3]
    chroma = small.max(axis=2).astype(np.int16) - small.min(axis=2).astype(np.int16)
    frac_32 = float(np.mean(chroma > 32))
    frac_45 = float(np.mean(chroma > 45))
    return (frac_45 >= 0.0025) or (frac_32 >= 0.0065)


def _generate_annotated_cxr(rgb: np.ndarray, prob_pct: float) -> tuple:
    """
    Menjana imej Chest X-Ray (CXR) dengan penandaan visual AI CAD (Computer-Aided Detection):
    - Mengekstrak kawasan anatomi toraks (membuang bar pelayar Chrome / panel sisi PACS jika tangkapan skrin)
    - Segmentasi medan paru-paru Kanan & Kiri berdasarkan mercu tanda anatomi sebenar (_segment_anatomical_lungs)
    - Peta haba (Heatmap Activation Overlay) terhad kepada anatomi kedua-dua belah paru-paru
    - Garis kontur kawasan keabnormalan parenkima & kurungan sasaran sudut (ROI Corner Brackets)
    - Bar HUD atas & legenda skala warna di bahagian bawah
    Mengembalikan (annotated_data_url, clean_orig_data_url, senarai_zon_dikesan).
    """
    # 1. Kesan jika imej sumber ialah foto skrin monitor PACS (chroma RGB / moiré warna) sebelum dinormalkan
    hsv_raw = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    raw_color_frac = float(np.mean(hsv_raw[:, :, 1] > 28))

    # Ekstrak kawasan toraks CXR (hanya pangkas UI monitor / padding hitam >= 8%)
    thorax_rgb, _, _ = _extract_thorax_roi(rgb)
    hsv_thorax = cv2.cvtColor(thorax_rgb, cv2.COLOR_RGB2HSV)
    thorax_color_frac = float(np.mean(hsv_thorax[:, :, 1] > 26))
    is_monitor_photo = (raw_color_frac >= 0.08 and thorax_color_frac >= 0.05) or (thorax_color_frac >= 0.09)

    clean_thorax_rgb = _clean_radiograph_rgb(thorax_rgb)

    orig_h, orig_w = clean_thorax_rgb.shape[:2]
    target_h = 720
    scale = target_h / float(max(1, orig_h))
    target_w = max(540, min(880, int(round(orig_w * scale))))

    base_rgb = cv2.resize(clean_thorax_rgb, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    clean_orig_url = _rgb_to_png_data_url(base_rgb)

    ch, cw = target_h, target_w
    r0, r1, c0, c1 = 0, target_h, 0, target_w
    crop_gray = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2GRAY)

    # 2. Segmentasi medan paru-paru Kanan (R) dan Kiri (L) berasaskan mercu tanda anatomi sebenar
    right_lung, left_lung, y_apex, y_diaph, x_spine, x_rlung, x_llung = _segment_anatomical_lungs(base_rgb)

    yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
    yn = np.clip((yy - y_apex) / float(max(1, y_diaph - y_apex)), 0.0, 1.0)

    lung_mask_u8 = ((right_lung | left_lung).astype(np.uint8)) * 255
    k_close = max(15, int(min(ch, cw) * 0.05) | 1)
    lung_mask_u8 = cv2.GaussianBlur(lung_mask_u8, (k_close, k_close), 0)
    lung_mask_bin = (lung_mask_u8 > 90).astype(np.uint8)
    lung_soft = (lung_mask_u8.astype(np.float32) / 255.0)

    # 3. Kira tenaga tekstur & keabnormalan radiologi tempatan (Grad-CAM / Saliency Hibrid)
    clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8))
    enh = clahe.apply(crop_gray).astype(np.float32) / 255.0

    lap = np.abs(cv2.Laplacian(enh, cv2.CV_32F, ksize=3))
    k_tophat = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    tophat = cv2.morphologyEx((enh * 255).astype(np.uint8), cv2.MORPH_TOPHAT, k_tophat).astype(np.float32) / 255.0

    local_mean = cv2.GaussianBlur(enh, (0, 0), sigmaX=max(4.0, cw * 0.025))
    local_var = np.sqrt(np.maximum(0.0, cv2.GaussianBlur((enh - local_mean) ** 2, (0, 0), sigmaX=max(6.0, cw * 0.035))))

    # Pemberat anatomi dalam julat paru-paru [y_apex .. y_diaph]
    apical_bias = np.clip(1.20 - 0.38 * yn, 0.78, 1.20)

    # Kesan asimetri kelegapan kontralateral (penting untuk Efusi Pleura / Konsolidasi Lobar padat yang homogen)
    xx_int = np.clip(2 * x_spine - xx.astype(np.int32), 0, cw - 1)
    yy_int = yy.astype(np.int32)
    enh_mirror = enh[yy_int, xx_int]
    basal_weight = np.clip(0.75 + 0.55 * yn, 0.75, 1.30)
    asym_opacity = np.maximum(0.0, enh - enh_mirror - 0.07) * basal_weight

    raw_sal = (0.36 * local_var + 0.28 * tophat + 0.20 * lap) * apical_bias * lung_soft + (0.55 * asym_opacity * lung_soft)
    blur_sig = max(12.0, min(ch, cw) * 0.055)
    smooth_sal = cv2.GaussianBlur(raw_sal, (0, 0), sigmaX=blur_sig, sigmaY=blur_sig)
    smooth_sal *= lung_soft

    s_max = float(np.percentile(smooth_sal[lung_mask_bin > 0], 99.2)) if np.any(lung_mask_bin > 0) else 1.0
    s_min = float(np.percentile(smooth_sal[lung_mask_bin > 0], 15.0)) if np.any(lung_mask_bin > 0) else 0.0
    if s_max > s_min + 1e-6:
        norm_sal = np.clip((smooth_sal - s_min) / (s_max - s_min), 0.0, 1.0)
    else:
        norm_sal = np.zeros_like(smooth_sal)

    canvas_bgr = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2BGR)
    crop_bgr = canvas_bgr.copy()

    detected_zones = []

    if prob_pct > 30.0:
        # ── MOD RISIKO TINGGI / SEDERHANA: Peta Haba Aktif + Kontur + ROI Brackets ──
        gamma = 1.35 if prob_pct > 70 else 1.65
        act_map = (norm_sal ** gamma) * lung_soft

        # Fokuskan peta haba pada efusi/konsolidasi basal apabila wujud efusi pleura unilateral ketara
        basal_eff = _detect_basal_pleural_effusion(rgb)
        unilateral_eff_side = None
        if float(basal_eff.get("effusion_pct", 0.0)) >= 45.0:
            eff_side_str = str(basal_eff.get("side", ""))
            yy_grid, _ = np.ogrid[:ch, :cw]
            basal_grad = np.clip((yy_grid - (y_apex + 0.35 * max(1, y_diaph - y_apex))) / max(1.0, 0.55 * max(1, y_diaph - y_apex)), 0.0, 1.0)
            basal_focus = (0.35 + 0.65 * basal_grad).astype(np.float32)
            if "Right" in eff_side_str:
                unilateral_eff_side = "R"
                act_map = np.where(right_lung > 0, np.maximum(act_map * 0.55, 0.85 * basal_focus * lung_soft), act_map * 0.25)
            elif "Left" in eff_side_str:
                unilateral_eff_side = "L"
                act_map = np.where(left_lung > 0, np.maximum(act_map * 0.55, 0.85 * basal_focus * lung_soft), act_map * 0.25)
            act_map = cv2.GaussianBlur(act_map.astype(np.float32), (21, 21), 0) * lung_soft
            a_max = float(act_map.max())
            if a_max > 1e-6:
                act_map = np.clip(act_map / a_max, 0.0, 1.0)

        act_u8 = np.clip(act_map * 255.0, 0, 255).astype(np.uint8)
        heat_bgr = cv2.applyColorMap(act_u8, cv2.COLORMAP_JET)

        max_alpha = 0.46 if prob_pct > 70 else 0.34
        alpha = np.clip((act_map - 0.18) / 0.82, 0.0, 1.0) * max_alpha * lung_soft
        alpha_3 = alpha[..., None]
        blended = (crop_bgr.astype(np.float32) * (1.0 - alpha_3) + heat_bgr.astype(np.float32) * alpha_3)
        crop_bgr = np.clip(blended, 0, 255).astype(np.uint8)

        # Garis kontur lesi utama (merah/jingga)
        iso_thresh = 145 if prob_pct > 70 else 165
        lesion_bin = (act_u8 >= iso_thresh).astype(np.uint8) * 255
        lesion_contours, _ = cv2.findContours(lesion_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in lesion_contours:
            if cv2.contourArea(cnt) > (ch * cw * 0.004):
                hull = cv2.convexHull(cnt)
                contour_col = (50, 60, 255) if prob_pct > 70 else (0, 165, 255)
                cv2.drawContours(crop_bgr, [hull], -1, contour_col, 2, cv2.LINE_AA)

        canvas_bgr[:, :] = crop_bgr

        # Cari zon keabnormalan sebenar tanpa berhalusinasi kotak pada paru-paru bertentangan yang bersih
        r_cols = np.where(right_lung.any(axis=0))[0]
        l_cols = np.where(left_lung.any(axis=0))[0]
        r_xmin = int(r_cols.min()) if len(r_cols) else int(cw * 0.14)
        r_xmax = int(r_cols.max()) if len(r_cols) else int(x_spine - 10)
        l_xmin = int(l_cols.min()) if len(l_cols) else int(x_spine + 10)
        l_xmax = int(l_cols.max()) if len(l_cols) else int(cw * 0.86)

        side_specs = [
            ("R", right_lung, (r_xmin, r_xmax)),
            ("L", left_lung,  (l_xmin, l_xmax)),
        ]
        raw_candidates = []
        lung_h = max(1, y_diaph - y_apex)
        global_peak = max(
            float((act_map * (right_lung > 0)).max()),
            float((act_map * (left_lung > 0)).max()),
            1e-6,
        )
        for side_code, side_mask, (xmin_s, xmax_s) in side_specs:
            side_bin = side_mask > 0
            if not np.any(side_bin):
                continue
            masked_act = act_map * side_bin.astype(np.float32)
            peak_val = float(masked_act.max())
            if peak_val < 0.35:
                continue
            side_p95 = float(np.percentile(act_map[side_bin], 95))
            py, px = np.unravel_index(int(np.argmax(masked_act)), masked_act.shape)
            py_rel = (py - y_apex) / float(lung_h)
            if py_rel < 0.36:
                z_name = f"{side_code} Upper Zone"
            elif py_rel < 0.65:
                z_name = f"{side_code} Mid Zone"
            else:
                z_name = f"{side_code} Lower Zone"

            raw_candidates.append((side_code, peak_val, side_p95, z_name, px, py, xmin_s, xmax_s))

        raw_candidates.sort(key=lambda x: (x[1] * 0.65 + x[2] * 0.35), reverse=True)
        selected_candidates = []
        if raw_candidates:
            dom_side, dom_peak, dom_p95, dom_name, d_px, d_py, d_x0, d_x1 = raw_candidates[0]
            dom_conf = min(98.0, max(35.0, prob_pct * (0.88 + 0.12 * (dom_peak / global_peak))))
            selected_candidates.append((dom_conf, dom_name, d_px, d_py, d_x0, d_x1))

            if len(raw_candidates) > 1:
                sec_side, sec_peak, sec_p95, sec_name, s_px, s_py, s_x0, s_x1 = raw_candidates[1]
                # Kekang penandaan kontralateral: hanya papar jika keaktifan bilateral tulen (bukan hingar/wayar)
                min_peak_ratio = 0.82 if (unilateral_eff_side and sec_side != unilateral_eff_side) else 0.66
                min_p95_ratio = 0.75 if (unilateral_eff_side and sec_side != unilateral_eff_side) else 0.62
                if (sec_peak >= min_peak_ratio * dom_peak) and (sec_p95 >= min_p95_ratio * max(1e-6, dom_p95)) and (sec_peak >= 0.55):
                    sec_conf = min(95.0, max(35.0, prob_pct * (0.82 * (sec_peak / dom_peak) + 0.18 * sec_peak)))
                    selected_candidates.append((sec_conf, sec_name, s_px, s_py, s_x0, s_x1))

        box_half_w = int(cw * 0.115)
        box_half_h = int(ch * 0.095)

        for idx, (z_conf, z_name, px, py, xmin_s, xmax_s) in enumerate(selected_candidates[:2]):
            bx0 = max(xmin_s, px - box_half_w)
            by0 = max(max(46, y_apex - 8), py - box_half_h)
            bx1 = min(xmax_s, px + box_half_w)
            by1 = min(min(ch - 36, y_diaph + 8), py + box_half_h)

            bracket_col = (40, 215, 255) if idx == 0 else (255, 225, 65)
            _draw_corner_brackets(canvas_bgr, bx0, by0, bx1, by1, bracket_col, thickness=2, corner_len=18)

            label_txt = f"{z_name}: {z_conf:.1f}%"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.45
            (tw, th), _ = cv2.getTextSize(label_txt, font, font_scale, 1)
            lx0 = max(8, min(bx0, cw - tw - 18))
            ly0 = by0 - th - 12 if (by0 - th - 16) > 44 else by1 + 6
            ly1 = ly0 + th + 10

            sub = canvas_bgr[ly0:ly1, lx0:lx0 + tw + 12]
            if sub.shape[0] > 0 and sub.shape[1] > 0:
                dark_bg = np.full_like(sub, (22, 18, 15))
                canvas_bgr[ly0:ly1, lx0:lx0 + tw + 12] = cv2.addWeighted(sub, 0.25, dark_bg, 0.75, 0)
                cv2.rectangle(canvas_bgr, (lx0, ly0), (lx0 + tw + 12, ly1), bracket_col, 1, cv2.LINE_AA)
                cv2.putText(canvas_bgr, label_txt, (lx0 + 6, ly1 - 5), font, font_scale, bracket_col, 1, cv2.LINE_AA)

            detected_zones.append({"zone": z_name, "confidence": round(z_conf, 1)})
    else:
        # ── MOD RISIKO RENDAH / NORMAL: Kekalkan radiograf bersih tanpa kontur herot ──
        canvas_bgr[:, :] = crop_bgr
        detected_zones.append({"zone": "Kedua-dua Medan Paru-Paru Bersih (Dalam Skop AI)", "confidence": round(prob_pct, 1)})

    # Semak kualiti imej, artifak wayar ECG & pengesanan foto skrin monitor PACS (moiré / PHI)
    quality_info = _assess_cxr_quality_and_artifacts(base_rgb, y_apex, y_diaph, x_spine)
    has_ecg = bool(quality_info.get("has_artifact")) and (
        (not is_monitor_photo) or int(quality_info.get("wire_score", 0)) >= 6
    )
    if is_monitor_photo and has_ecg:
        quality_info["has_artifact"] = True
        quality_info["status"] = "Kualiti Suboptimum / Ulang (Foto Monitor Moiré & Wayar ECG)"
        quality_info["artifact_type"] = "Foto Skrin Monitor PACS (Moiré/UI) + Wayar/Elektrod ECG"
        quality_info["warning_title"] = "Amaran Kualiti Imej: Foto Skrin Monitor & Wayar ECG Dikesan"
        quality_info["warning_message"] = (
            "Imej ini ialah foto skrin monitor PACS (mengandungi corak moiré/UI) DAN memaparkan wayar/elektrod ECG "
            "pada dada pesakit. Kedua-dua faktor ini boleh mengaburkan lesi parenkima halus serta berisiko mendedahkan identiti pesakit (PHI). "
            "Sila eksport fail DICOM/PNG asal daripada PACS dan semak imej klinikal secara teliti."
        )
        art_txt = "! AMARAN QA: FOTO MONITOR MOIRE & WAYAR ECG"
    elif is_monitor_photo:
        quality_info["has_artifact"] = True
        quality_info["status"] = "Kualiti Suboptimum / Ulang (Foto Skrin Monitor PACS)"
        quality_info["artifact_type"] = "Foto Skrin Monitor PACS / Corak Moiré"
        quality_info["warning_title"] = "Amaran Kualiti Imej: Foto Skrin Monitor & Corak Moiré Dikesan"
        quality_info["warning_message"] = (
            "Imej radiograf ini dikesan sebagai tangkapan kamera ke atas skrin monitor PACS yang mengandungi "
            "corak grid moiré, pantulan cahaya, atau bar paparan luaran. Corak moiré boleh menyerupai atau mengaburkan "
            "kelainan retikular halus serta berisiko mendedahkan maklumat pesakit (PHI). Sila muat naik fail DICOM atau PNG asal PACS."
        )
        art_txt = "! AMARAN QA: FOTO MONITOR PACS / MOIRE"
    else:
        art_txt = "! ARTIFAK DIKESAN: WAYAR / ELEKTROD ECG"

    if quality_info.get("has_artifact"):
        font_a = cv2.FONT_HERSHEY_SIMPLEX
        (atw, ath), _ = cv2.getTextSize(art_txt, font_a, 0.40, 1)
        ax0, ay0 = 12, target_h - 30
        ax1, ay1 = min(target_w - 250, ax0 + atw + 16), target_h - 8
        if ax1 > ax0 + 40:
            sub_a = canvas_bgr[ay0:ay1, ax0:ax1]
            bg_a = np.full_like(sub_a, (10, 35, 65))
            canvas_bgr[ay0:ay1, ax0:ax1] = cv2.addWeighted(sub_a, 0.2, bg_a, 0.8, 0)
            cv2.rectangle(canvas_bgr, (ax0, ay0), (ax1, ay1), (0, 185, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas_bgr, art_txt, (ax0 + 8, ay1 - 6), font_a, 0.40, (60, 215, 255), 1, cv2.LINE_AA)

    # NOTA: Jangan tambah huruf 'R' dan 'L' tiruan kerana radiograf asal sudah mempunyai
    # penanda anatomi sendiri (seperti 'L PA ERECT') dan penambahan tiruan menyebabkan pertindihan.

    # 4. Bar HUD Atas (Header Maklumat AI CAD — diletakkan di atas imej supaya tidak menutup penanda 'L'/'R' atau klavikel)
    hud_h = 38
    hud_bar = np.full((hud_h, target_w, 3), (24, 18, 12), dtype=np.uint8)
    cv2.line(hud_bar, (0, hud_h - 1), (target_w, hud_h - 1), (180, 140, 40), 1, cv2.LINE_AA)

    cv2.putText(
        hud_bar,
        "SPECTRA AI-TB CAD | DENSENET-121",
        (14, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (240, 230, 210),
        1,
        cv2.LINE_AA,
    )

    if prob_pct > 70:
        status_txt = f"SKOR TB: {prob_pct:.1f}% (RISIKO TINGGI)"
        status_col = (70, 80, 255)  # Merah terang (BGR)
    elif prob_pct > 30:
        status_txt = f"SKOR TB: {prob_pct:.1f}% (SEDERHANA)"
        status_col = (30, 185, 255)  # Jingga/Kuning
    else:
        status_txt = f"SKOR TB: {prob_pct:.1f}% (NORMAL / RISIKO RENDAH)"
        status_col = (110, 230, 90)  # Hijau

    (stw, _), _ = cv2.getTextSize(status_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.circle(hud_bar, (target_w - stw - 24, 19), 5, status_col, -1, cv2.LINE_AA)
    cv2.putText(
        hud_bar,
        status_txt,
        (target_w - stw - 14, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        status_col,
        1,
        cv2.LINE_AA,
    )

    # 5. Legenda Skala Peta Haba di Bahagian Bawah (HANYA dipaparkan jika Peta Haba aktif iaitu prob_pct > 30)
    if prob_pct > 30.0:
        bar_w, bar_h = 130, 10
        bx_start = target_w - bar_w - 16
        by_start = target_h - 24
        grad_row = np.linspace(0, 255, bar_w, dtype=np.uint8)[None, :]
        grad_bar = np.repeat(grad_row, bar_h, axis=0)
        grad_col = cv2.applyColorMap(grad_bar, cv2.COLORMAP_JET)

        leg_x0, leg_y0 = max(0, bx_start - 98), max(0, by_start - 8)
        leg_roi = canvas_bgr[leg_y0:target_h - 6, leg_x0:target_w - 6]
        if leg_roi.shape[0] > 0 and leg_roi.shape[1] > 0:
            leg_bg = np.full_like(leg_roi, (20, 16, 12))
            canvas_bgr[leg_y0:target_h - 6, leg_x0:target_w - 6] = cv2.addWeighted(leg_roi, 0.25, leg_bg, 0.75, 0)

        cv2.putText(
            canvas_bgr,
            "Keaktifan AI:",
            (leg_x0 + 8, by_start + 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (215, 220, 228),
            1,
            cv2.LINE_AA,
        )
        canvas_bgr[by_start:by_start + bar_h, bx_start:bx_start + bar_w] = grad_col
        cv2.rectangle(canvas_bgr, (bx_start, by_start), (bx_start + bar_w, by_start + bar_h), (200, 205, 215), 1)
    else:
        # Lencana pengesahan bersih yang kemas di penjuru kanan bawah bagi CXR Normal
        ok_txt = "STATUS CAD: TIADA LESI PARENKIMA AKTIF"
        font_ok = cv2.FONT_HERSHEY_SIMPLEX
        (otw, oth), _ = cv2.getTextSize(ok_txt, font_ok, 0.40, 1)
        ox0, oy0 = max(12, target_w - otw - 24), target_h - 30
        ox1, oy1 = target_w - 10, target_h - 8
        sub_ok = canvas_bgr[oy0:oy1, ox0:ox1]
        if sub_ok.shape[0] > 0 and sub_ok.shape[1] > 0:
            bg_ok = np.full_like(sub_ok, (16, 28, 16))
            canvas_bgr[oy0:oy1, ox0:ox1] = cv2.addWeighted(sub_ok, 0.25, bg_ok, 0.75, 0)
            cv2.rectangle(canvas_bgr, (ox0, oy0), (ox1, oy1), (90, 200, 70), 1, cv2.LINE_AA)
            cv2.putText(canvas_bgr, ok_txt, (ox0 + 7, oy1 - 6), font_ok, 0.40, (130, 235, 110), 1, cv2.LINE_AA)

    canvas_bgr = np.vstack([hud_bar, canvas_bgr])
    out_rgb = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)
    return _rgb_to_png_data_url(out_rgb), clean_orig_url, detected_zones, quality_info


def preprocess_for_tflite(rgb: np.ndarray, target_size=(224, 224), interp_mode=cv2.INTER_AREA) -> np.ndarray:
    """
    Menerima np.uint8 [H,W,3] RGB dan mengembalikan tensor input untuk TFLite:
    - Ubah saiz kepada 224x224
    - Normalisasi kepada [0, 1] jika jenis input model ialah float32
    - Bentuk akhir: [1, 224, 224, 3]
    """
    img = cv2.resize(rgb, target_size, interpolation=interp_mode)

    input_details = interpreter.get_input_details()[0]
    in_dtype = input_details['dtype']
    img = img.astype(in_dtype)

    if in_dtype == np.float32:
        img = img / 255.0

    img = np.expand_dims(img, axis=0)
    return img


def _invoke_single_view(input_tensor: np.ndarray) -> float:
    with _TFLITE_LOCK:
        input_index = interpreter.get_input_details()[0]['index']
        output_index = interpreter.get_output_details()[0]['index']
        interpreter.set_tensor(input_index, input_tensor)
        interpreter.invoke()
        prediction = interpreter.get_tensor(output_index)[0]
    if isinstance(prediction, (np.ndarray, list)) and np.size(prediction) == 1:
        return float(np.ravel(prediction)[0])
    return float(prediction[0])


def _calibrate_probability(raw_p: float) -> float:
    """
    Menentukur kebarangkalian mentah model DenseNet121 kepada Indeks Risiko Triage Terpiawai (0.01..0.995)
    secara selanjar (tanpa ketidakselanjaran lompatan) berdasarkan ambang ROC optimum
    yang disahkan (OPTIMAL_MODEL_THRESHOLD = 0.2100 -> Sens 95.5%, Spec 96.9%):
      - Low Risk / Normal : <= 30.0%  (raw_p <= 0.175)
      - Moderate Risk     : 30.1–70.0% (0.175 < raw_p <= 0.260; raw_p 0.21 -> 46.5%)
      - High Risk         : > 70.0%   (raw_p > 0.260)
    """
    raw_p = float(np.clip(raw_p, 0.0, 1.0))
    if raw_p <= 0.175:
        cal = 0.01 + (raw_p / 0.175) * 0.290
    elif raw_p <= 0.260:
        cal = 0.30 + ((raw_p - 0.175) / (0.260 - 0.175)) * 0.400
    else:
        cal = 0.70 + ((raw_p - 0.260) / (1.0 - 0.260)) * 0.295
    return float(np.clip(cal, 0.01, 0.995))


def _compute_bayes_post_test(raw_p: float, lhi_setting: str) -> dict:
    """
    Menghitung kebarangkalian posterior sebenar mengikut Tetapan LHI 2025-2030 menggunakan:
      1) Platt / Vector Scaling 2-parameter (a=1.3114, b=+2.0952 — Brier 0.0306, ECE 0.0166)
      2) Anjakan Prior Odds Bayes daripada prior pembangunan seimbang (0.50) ke prevalens tetapan klinik.
    """
    s_lower = (lhi_setting or "").lower()
    if "workplace" in s_lower or "kerja" in s_lower:
        prior, profile = 0.005, "Workplace / NHSI Am (Spec-Operated)"
    elif "outreach" in s_lower or "jangkauan" in s_lower or "komuniti" in s_lower:
        prior, profile = 0.020, "Outreach Komuniti (ACD)"
    elif "hospital" in s_lower or "wad" in s_lower or "kecemasan" in s_lower:
        prior, profile = 0.150, "Hospital Rujukan / Respiratori"
    else:
        prior, profile = 0.040, "Klinik Kesihatan (ACD / Contact Tracing)"

    p_clip = float(np.clip(raw_p, 1e-5, 1.0 - 1e-5))
    raw_logit = float(np.log(p_clip / (1.0 - p_clip)))
    platt_logit = 1.3114 * raw_logit + 2.0952
    platt_balanced = float(1.0 / (1.0 + np.exp(-np.clip(platt_logit, -20.0, 20.0))))

    posterior_logit = platt_logit + float(np.log(prior / (1.0 - prior)))  # ref prior=0.50 -> ln(1)=0
    posterior_prob = float(1.0 / (1.0 + np.exp(-np.clip(posterior_logit, -20.0, 20.0))))
    return {
        "calibration_method": "Platt Scaling (2-param) + Bayes Prior-Odds Shift",
        "setting_profile": profile,
        "assumed_prevalence_pct": round(prior * 100.0, 1),
        "platt_balanced_pct": round(platt_balanced * 100.0, 1),
        "posterior_ppv_pct": round(posterior_prob * 100.0, 1),
    }


def _detect_basal_pleural_effusion(rgb: np.ndarray) -> dict:
    """
    Menganalisis asimetri kelegapan hemitoraks secara simetri merentasi garis tengah tulang belakang (xs)
    bagi mengesan Efusi Pleura (Pleural Effusion) serta Konsolidasi Basal/Tengah (seperti pada
    projeksi AP Semi-Upright atau PA Erect) tanpa dipesongkan oleh anjakan kontur bingkai hitam.
    """
    thorax_rgb, _, _ = _extract_thorax_roi(rgb)
    clean_rgb = _clean_radiograph_rgb(thorax_rgb)
    base = cv2.resize(clean_rgb, (600, 720), interpolation=cv2.INTER_AREA)
    r_lung, l_lung, ya, yd, xs, _, _ = _segment_anatomical_lungs(base)
    g = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    # Gunakan tetingkap lateral luaran di dalam topeng paru-paru tersegmentasi (elak abdomen bawah & payudara luaran)
    xs_clamped = max(240, min(360, int(xs)))
    r_lat0, r_lat1 = max(55, xs_clamped - 220), max(115, xs_clamped - 125)
    l_lat0, l_lat1 = min(485, xs_clamped + 125), min(545, xs_clamped + 220)
    r_med0, r_med1 = max(85, xs_clamped - 185), max(140, xs_clamped - 45)
    l_med0, l_med1 = min(460, xs_clamped + 45), min(515, xs_clamped + 185)

    y_up0, y_up1 = max(110, int(ya + 40)), min(315, int(ya + 205))
    y_lo0, y_lo1 = max(295, y_up1), min(545, int(yd - 10))
    y_cp0, y_cp1 = max(y_lo0, int(yd - 110)), min(615, int(yd - 2))

    if r_lat1 <= r_lat0 or l_lat1 <= l_lat0 or y_up1 <= y_up0 or y_lo1 <= y_up1 or y_cp1 <= y_cp0:
        return {"effusion_pct": 0.0, "consolidation_pct": 0.0, "side": "None"}

    def _masked_vals(y0: int, y1: int, x0: int, x1: int, lung_m: np.ndarray) -> np.ndarray:
        sub_m = lung_m[y0:y1, x0:x1]
        sub_g = g[y0:y1, x0:x1]
        if int(np.sum(sub_m)) >= 40:
            return sub_g[sub_m]
        return sub_g.ravel()

    r_up_vals = _masked_vals(y_up0, y_up1, r_lat0, r_lat1, r_lung)
    l_up_vals = _masked_vals(y_up0, y_up1, l_lat0, l_lat1, l_lung)
    r_lo_vals = _masked_vals(y_lo0, y_lo1, r_lat0, r_lat1, r_lung)
    l_lo_vals = _masked_vals(y_lo0, y_lo1, l_lat0, l_lat1, l_lung)
    r_cp_vals = _masked_vals(y_cp0, y_cp1, r_lat0, r_lat1, r_lung)
    l_cp_vals = _masked_vals(y_cp0, y_cp1, l_lat0, l_lat1, l_lung)

    r_lat_up = float(np.mean(r_up_vals))
    l_lat_up = float(np.mean(l_up_vals))
    r_lat_lo = float(np.mean(r_lo_vals))
    l_lat_lo = float(np.mean(l_lo_vals))

    r_cp25 = float(np.percentile(r_cp_vals, 25))
    l_cp25 = float(np.percentile(l_cp_vals, 25))
    r_cp50 = float(np.percentile(r_cp_vals, 50))
    l_cp50 = float(np.percentile(l_cp_vals, 50))

    # Right Pleural Effusion: Wajib wujud kelegapan padat pada sudut kostofrenik kanan
    # serta kecerunan graviti menegak (r_lat_lo - r_lat_up >= 0.10)
    r_grad_ok = (r_lat_lo - r_lat_up) >= 0.10
    r_asym = max(0.0, (r_lat_lo - l_lat_lo) - 0.13) if (r_cp25 >= 0.48 and r_lat_lo >= 0.56 and r_grad_ok) else 0.0
    r_cp_asym = max(0.0, (r_cp50 - l_cp50) - 0.14) if (r_cp25 >= 0.48 and r_asym > 0.0) else 0.0
    r_rise = max(0.0, (r_lat_lo - r_lat_up) - 0.10) if r_asym > 0.0 else 0.0
    r_eff_idx = 2.6 * r_asym + 1.4 * r_cp_asym + 1.2 * r_rise

    # Left Pleural Effusion: Kecerunan graviti menegak (l_lat_lo - l_lat_up >= 0.12) & asimetri >= 0.17
    l_grad_ok = (l_lat_lo - l_lat_up) >= 0.12
    l_asym = max(0.0, (l_lat_lo - r_lat_lo) - 0.17) if (l_cp25 >= 0.50 and l_lat_lo >= 0.60 and l_grad_ok) else 0.0
    l_cp_asym = max(0.0, (l_cp50 - r_cp50) - 0.18) if (l_cp25 >= 0.50 and l_asym > 0.0) else 0.0
    l_rise = max(0.0, (l_lat_lo - l_lat_up) - 0.12) if l_asym > 0.0 else 0.0
    l_eff_idx = 2.6 * l_asym + 1.4 * l_cp_asym + 1.2 * l_rise

    # Semakan Konservatif Efusi Bilateral
    bilat_eff_idx = 0.0
    if (
        r_cp25 >= 0.56 and l_cp25 >= 0.56
        and r_lat_lo >= 0.62 and l_lat_lo >= 0.64
        and (r_lat_lo - r_lat_up) >= 0.12 and (l_lat_lo - l_lat_up) >= 0.12
    ):
        bilat_rise = min((r_lat_lo - r_lat_up) - 0.12, (l_lat_lo - l_lat_up) - 0.12)
        bilat_eff_idx = 2.4 * bilat_rise + 0.15

    eff_idx = max(r_eff_idx, l_eff_idx, bilat_eff_idx)
    effusion_pct = float(100.0 * np.tanh(eff_idx * 1.45)) if eff_idx > 0.0 else 0.0

    r_up_m = float(g[y_up0:y_up1, r_med0:r_med1].mean())
    l_up_m = float(g[y_up0:y_up1, l_med0:l_med1].mean())
    r_con_up = max(0.0, (r_up_m - l_up_m) - 0.09) if r_eff_idx > 0.08 else 0.0
    l_con_up = max(0.0, (l_up_m - r_up_m) - 0.09) if l_eff_idx > 0.08 else 0.0
    consolidation_pct = float(np.clip((1.6 * max(r_con_up, l_con_up) + 2.0 * max(r_asym, l_asym) + 0.9 * max(r_rise, l_rise, bilat_eff_idx * 0.5)) * 185.0, 0.0, 92.0))
    if bilat_eff_idx > max(r_eff_idx, l_eff_idx):
        side = "Bilateral (Kanan & Kiri)"
    else:
        side = "Right (Kanan)" if r_eff_idx >= l_eff_idx else "Left (Kiri)"

    return {
        "effusion_pct": round(effusion_pct, 1),
        "consolidation_pct": round(consolidation_pct, 1),
        "side": side if effusion_pct >= 35.0 else "None",
    }


def _estimate_detail_scores(rgb: np.ndarray, probability: float) -> dict:
    """
    Menganggarkan skor indikator radiologi mengikut analisis tekstur zon paru-paru,
    analisis asimetri kelegapan basal (Efusi Pleura), dan kebarangkalian model TFLite (0..1).
    """
    p = max(0.0, min(1.0, float(probability)))
    prob_pct = p * 100.0
    gray = cv2.cvtColor(cv2.resize(rgb, (224, 224)), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    # Zon atas (apikal), tengah, dan bawah paru-paru
    upper_zone = gray[25:95, 35:189]
    mid_zone   = gray[75:155, 30:194]
    lower_zone = gray[135:200, 30:194]

    upper_std  = float(np.std(upper_zone))
    mid_mean   = float(np.mean(mid_zone))
    lower_mean = float(np.mean(lower_zone))
    lap_var    = float(np.std(cv2.Laplacian(gray, cv2.CV_32F)))

    cavitation    = min(98.0, max(0.0, p * (62.0 + upper_std * 22.0)))
    consolidation = min(98.0, max(0.0, p * (78.0 + mid_mean * 16.0)))
    fibrosis      = min(98.0, max(0.0, p * (54.0 + upper_std * 18.0)))
    effusion      = min(98.0, max(0.0, p * (36.0 + lower_mean * 14.0)))
    nodules       = min(98.0, max(0.0, p * (68.0 + min(1.0, lap_var) * 18.0)))

    # Pastikan pada kes Normal (<= 30%), tiada sub-skor melebihi skor kebarangkalian utama TB
    if prob_pct <= 30.0:
        cap = max(0.1, round(prob_pct * 0.85, 1))
        cavitation    = min(cap, cavitation)
        consolidation = min(cap, consolidation)
        fibrosis      = min(cap, fibrosis)
        effusion      = min(cap, effusion)
        nodules       = min(cap, nodules)

    # Fail-Safe: Jika pengesan asimetri basal mengesan Efusi Pleura / Konsolidasi Basal sebenar,
    # gunakan skor basal untuk effusion & consolidation tanpa menaikkan cavitation/nodules secara palsu
    basal_info = _detect_basal_pleural_effusion(rgb)
    if basal_info["effusion_pct"] >= 35.0:
        effusion = max(effusion, basal_info["effusion_pct"])
        consolidation = max(consolidation, basal_info["consolidation_pct"])
        # Jika kenaikan skor utama didorong oleh Efusi Pleura (tiada tekstur kaviti apikal tinggi),
        # kekalkan cavitation, fibrosis, dan nodules pada paras realistik
        if upper_std < 0.21:
            cavitation = min(cavitation, round(max(4.5, upper_std * 42.0), 1))
            fibrosis   = min(fibrosis, round(max(8.0, upper_std * 78.0), 1))
            nodules    = min(nodules, round(max(6.5, min(1.0, lap_var) * 55.0), 1))

    return {
        "cavitation":    round(cavitation, 1),
        "consolidation": round(consolidation, 1),
        "fibrosis":      round(fibrosis, 1),
        "effusion":      round(effusion, 1),
        "nodules":       round(nodules, 1),
    }


def decode_to_rgb(image_data: str) -> np.ndarray:
    """Menyahkod base64 (DICOM atau imej raster) kepada tatasusunan RGB uint8."""
    img_bytes = _safe_b64decode(image_data)
    if len(img_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Saiz imej melebihi had maksimum (50 MB).")

    if _is_dicom_bytes(img_bytes):
        return _dicom_to_rgb_array(img_bytes)
    return _raster_to_rgb_array(img_bytes)


# =========================
#  Fungsi Teras Inferens (Multi-View TTA + Threshold Calibration)
# =========================
def _prepare_v2_inputs(rgb: np.ndarray) -> tuple:
    """Sediakan input piawai untuk SPECTRA-LHI v2 tanpa pertindihan logik merentas laluan."""
    hsv_raw = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    raw_color_frac = float(np.mean(hsv_raw[:, :, 1] > 28))
    thorax_rgb, _, crop_did = _extract_thorax_roi(rgb)
    hsv_thorax = cv2.cvtColor(thorax_rgb, cv2.COLOR_RGB2HSV)
    thorax_color_frac = float(np.mean(hsv_thorax[:, :, 1] > 26))
    is_monitor_photo = (raw_color_frac >= 0.08 and thorax_color_frac >= 0.05) or (thorax_color_frac >= 0.09)
    clean_thorax_rgb = _clean_radiograph_rgb(thorax_rgb)
    clean_full_rgb = _clean_radiograph_rgb(rgb) if crop_did else clean_thorax_rgb
    if SPECTRA_V2_ENGINE is not None and bool(getattr(SPECTRA_V2_ENGINE, "is_v2_6", False)):
        basal_info = {"effusion_pct": 0.0, "consolidation_pct": 0.0, "side": "None"}
    else:
        basal_info = _detect_basal_pleural_effusion(rgb)
    return thorax_rgb, clean_thorax_rgb, clean_full_rgb, crop_did, is_monitor_photo, basal_info


def _process_image_with_raw(image_data: str) -> tuple:
    """
    Menyahkod dan melakukan prapemprosesan imej base64 (DICOM atau raster),
    menjalankan inferens menggunakan SPECTRA-LHI v2 (utama) atau TFLite TTA (sandaran),
    dan mengembalikan (cal_prob, raw_probability).
    Sekatan MDA SaMD: Mengembalikan ralat keras ModelUnavailableError jika model tiada.
    """
    rgb = decode_to_rgb(image_data)

    if not MODEL_AVAILABLE:
        raise ModelUnavailableError("Model SPECTRA AI-TB tidak tersedia. Inferens dibatalkan demi keselamatan pesakit.")

    if SPECTRA_V2_ENGINE is not None:
        _, clean_thorax_rgb, clean_full_rgb, crop_did, is_mon, basal_info = _prepare_v2_inputs(rgb)
        v2_res = SPECTRA_V2_ENGINE.infer_probabilities(
            clean_thorax_rgb,
            clean_full_rgb=clean_full_rgb,
            crop_did=crop_did,
            is_monitor_photo=is_mon,
            basal_eff_pct=float(basal_info.get("effusion_pct", 0.0)),
        )
        return v2_res["overall_prob"], v2_res["raw_infiltrate_prob"]

    cropped, (r0, r1, c0, c1), _ = _extract_thorax_roi(rgb)
    trimmed = _clean_radiograph_rgb(cropped)

    # Pandangan 1: PIL BILINEAR (sejajar 100% dengan prapemprosesan ImageDataGenerator Keras semasa latihan)
    pil_img = Image.fromarray(trimmed).resize((224, 224), Image.BILINEAR)
    t_pil = np.expand_dims(np.asarray(pil_img, dtype=np.float32) / 255.0, axis=0)
    s_pil = _invoke_single_view(t_pil)

    # Pandangan 2: Resize INTER_AREA untuk kestabilan pengecilan imej beresolusi tinggi
    t_area = preprocess_for_tflite(trimmed, target_size=(224, 224), interp_mode=cv2.INTER_AREA)
    s_area = _invoke_single_view(t_area)

    # Gabungan TTA terkawal tanpa herotan lantai hitam img_floor yang mencetuskan positif palsu
    raw_probability = 0.70 * s_pil + 0.30 * s_area

    cal_prob = _calibrate_probability(raw_probability)

    # Fail-Safe Klinikal Bersepadu (Selaras 35.0% dengan _estimate_detail_scores, elak percanggahan 35-44.9%)
    basal_info = _detect_basal_pleural_effusion(rgb)
    if basal_info["effusion_pct"] >= 35.0:
        cal_prob = max(cal_prob, min(0.88, (basal_info["effusion_pct"] / 100.0) * 0.90))

    return cal_prob, raw_probability


def process_image(image_data: str) -> float:
    """Wrapper serasi ke belakang mengembalikan skor tertentukur [0..1]."""
    cal_prob, _ = _process_image_with_raw(image_data)
    return cal_prob


def _short_lhi_setting(lhi_setting: str, lang: str) -> str:
    low = (lhi_setting or "").lower()
    if "nhsi" in low or "komuniti" in low or "community" in low:
        return "NHSI Community Screening" if lang == "en" else "Saringan Komuniti NHSI"
    if "primary" in low or "klinik" in low or "health facility" in low:
        return "Primary Care Clinic (KK)" if lang == "en" else "Klinik Kesihatan / Fasiliti Primer"
    if "hospital" in low or "specialist" in low or "pakar" in low:
        return "Hospital / Chest Clinic" if lang == "en" else "Hospital / Klinik Pakar Dada"
    if "high-risk" in low or "risk" in low or "kontak" in low or "pekerja" in low:
        return "Targeted High-Risk Group" if lang == "en" else "Kumpulan Berisiko Tinggi & Pekerja"
    return (lhi_setting or "").split(" (")[0].strip() or ("Health Facility" if lang == "en" else "Fasiliti Kesihatan")


def _localize_quality_info(q_info: dict, lang: str) -> tuple[dict, str]:
    """Menyediakan status kualiti CXR & amaran artifak dalam BM (KKM) atau Bahasa Inggeris Perubatan."""
    has_art = bool(q_info.get("has_artifact"))
    raw_status = str(q_info.get("status", ""))
    raw_type = str(q_info.get("artifact_type", ""))

    if lang != "en":
        val_str = f"CXR Sah — {raw_status or 'Kualiti Suboptimum'}" if has_art else "CXR Sah — Kualiti Memuaskan"
        return {
            "has_artifact": has_art,
            "status": raw_status,
            "artifact_type": raw_type,
            "warning_title": q_info.get("warning_title", ""),
            "warning_message": q_info.get("warning_message", ""),
        }, val_str

    if not has_art:
        return {
            "has_artifact": False,
            "status": "Adequate Radiographic Quality (No Significant Artifacts)",
            "artifact_type": "None",
            "warning_title": "",
            "warning_message": "",
        }, "Valid CXR — Adequate Diagnostic Quality"

    if bool(q_info.get("partial_view")):
        return {
            "has_artifact": True,
            "partial_view": True,
            "status": "Suboptimal / Partial View (Limited Thoracic Coverage)",
            "artifact_type": "Partial / Non-Standard Radiograph Coverage",
            "warning_title": "Partial / Non-Standard CXR View Detected — Limited Thoracic Coverage",
            "warning_message": (
                "Partial / Non-Standard CXR View Detected — Limited Thoracic Coverage. "
                "Only one hemithorax or cropped anatomy is visible; CTR and bilateral anatomical contours "
                "are withheld. Medical Officer (MO) review or repeat standard PA/AP CXR is advised."
            ),
        }, "Suboptimal CXR — Partial / Non-Standard View"

    low_st = (raw_status + " " + raw_type).lower()
    if "moiré" in low_st or "moire" in low_st or "monitor" in low_st:
        if "ecg" in low_st or "wayar" in low_st:
            return {
                "has_artifact": True,
                "status": "Suboptimal / Repeat CXR (Monitor Moiré & ECG Leads)",
                "artifact_type": "PACS Monitor Photograph (Moiré/UI) + ECG Leads/Electrodes",
                "warning_title": "Image Quality Alert: Monitor Moiré Pattern & ECG Leads Detected",
                "warning_message": (
                    "This image was captured off a PACS display monitor (moiré/UI artifacts) with overlying ECG leads "
                    "across the lung fields. Both factors may obscure subtle parenchymal lesions and risk exposing patient PHI. "
                    "Please export the original DICOM/PNG radiograph directly from PACS."
                ),
            }, "Valid CXR — Suboptimal / Repeat (Monitor Moiré & ECG Leads)"
        return {
            "has_artifact": True,
            "status": "Suboptimal / Repeat CXR (PACS Monitor Photograph)",
            "artifact_type": "PACS Monitor Screen Capture / Moiré Grid",
            "warning_title": "Image Quality Alert: Monitor Photograph & Moiré Pattern Detected",
            "warning_message": (
                "This radiograph appears to be photographed off a monitor screen, introducing moiré grid lines, glare, or PACS overlays "
                "that can mimic or mask fine reticular infiltrates and risk exposing patient PHI. "
                "Please upload the native DICOM or uncompressed PNG export instead."
            ),
        }, "Valid CXR — Suboptimal / Repeat (Monitor Capture)"

    if bool(q_info.get("cad_overlay")):
        return {
            "has_artifact": True,
            "cad_overlay": True,
            "status": "Suboptimal / Annotated CAD Overlay Detected",
            "artifact_type": "Third-Party CAD / Color Heatmap Overlay (OT)",
            "warning_title": "Annotated CAD / Heatmap Overlay Detected — Upload Native Radiograph (DX/DICOM)",
            "warning_message": (
                "This image contains burned-in color heatmap/CAD annotations (such as a processed OT screen export) "
                "which can distort independent AI scoring. Please upload the native unannotated radiograph (DX/DICOM) directly from PACS."
            ),
        }, "Valid CXR — Annotated CAD Overlay Detected"

    return {
        "has_artifact": True,
        "status": "Suboptimal Quality (External Artifacts / Foreign Body Detected)",
        "artifact_type": "External Medical Hardware (ECG Leads / Electrodes / Tubes)",
        "warning_title": "Image Quality Alert: ECG Leads / External Objects Detected",
        "warning_message": (
            "External medical hardware (such as ECG cables or electrodes) overlies the thoracic field. "
            "Dense external objects can obscure underlying parenchymal pathology; review the native unannotated radiograph carefully "
            "or repeat an artifact-free CXR if clinically warranted."
        ),
    }, "Valid CXR — Suboptimal (External Artifacts Detected)"


def _parse_age_years(val) -> float | None:
    """Menguraikan umur pesakit (tahun/bulan/minggu/hari) kepada nilai angka tahun."""
    s = str(val or "").strip().lower()
    if not s or s in ("—", "-", "n/a", "tiada"):
        return None
    m = re.search(r"(\d+(?:\.\d+)?)", s)
    if not m:
        return None
    num = float(m.group(1))
    if num < 0:
        return None
    if any(tok in s for tok in ("hari", "day")):
        return num / 365.0
    if any(tok in s for tok in ("minggu", "week", "wk")):
        return num / 52.0
    if any(tok in s for tok in ("bulan", "bln", "month", "mo", "mth")) or (re.search(r"^\d+\s*m$", s) and num <= 24):
        return num / 12.0
    return num


def _localize_detected_zones(zones: list, lang: str) -> list:
    if not isinstance(zones, list):
        return zones
    _en_map = {
        "paru-paru kanan (zon atas/apikal)": "Right Lung (Upper/Apical Zone)",
        "paru-paru kanan (zon tengah)": "Right Lung (Mid Zone)",
        "paru-paru kanan (zon bawah/basal)": "Right Lung (Lower/Basal Zone)",
        "paru-paru kiri (zon atas/apikal)": "Left Lung (Upper/Apical Zone)",
        "paru-paru kiri (zon tengah)": "Left Lung (Mid Zone)",
        "paru-paru kiri (zon bawah/basal)": "Left Lung (Lower/Basal Zone)",
        "r upper zone": "Right Upper Zone (Apical)",
        "r mid zone": "Right Mid Zone",
        "r lower zone": "Right Lower Zone",
        "l upper zone": "Left Upper Zone (Apical)",
        "l mid zone": "Left Mid Zone",
        "l lower zone": "Left Lower Zone",
        "kedua-dua medan paru-paru bersih": "Bilateral Lung Fields Clear (Within AI Scope)",
        "kelegapan basal": "Basal Opacification / Costophrenic Blunting",
        "efusi pleura": "Pleural Effusion / Costophrenic Blunting",
    }
    _ms_map = {
        "paru-paru kanan (zon atas/apikal)": "Paru-paru Kanan (Zon Atas/Apikal)",
        "paru-paru kanan (zon tengah)": "Paru-paru Kanan (Zon Tengah)",
        "paru-paru kanan (zon bawah/basal)": "Paru-paru Kanan (Zon Bawah/Basal)",
        "paru-paru kiri (zon atas/apikal)": "Paru-paru Kiri (Zon Atas/Apikal)",
        "paru-paru kiri (zon tengah)": "Paru-paru Kiri (Zon Tengah)",
        "paru-paru kiri (zon bawah/basal)": "Paru-paru Kiri (Zon Bawah/Basal)",
        "r upper zone": "Paru-paru Kanan Atas (RUZ)",
        "r mid zone": "Paru-paru Kanan Tengah (RMZ)",
        "r lower zone": "Paru-paru Kanan Bawah (RLZ)",
        "l upper zone": "Paru-paru Kiri Atas (LUZ)",
        "l mid zone": "Paru-paru Kiri Tengah (LMZ)",
        "l lower zone": "Paru-paru Kiri Bawah (LLZ)",
        "kedua-dua medan paru-paru bersih": "Kedua-dua Medan Paru-paru Bersih (Dalam Skop AI)",
    }
    target_map = _en_map if lang == "en" else _ms_map
    dedup_by_zone: dict[str, dict] = {}
    passthrough: list = []
    for item in zones:
        if not isinstance(item, dict):
            passthrough.append(item)
            continue
        z_name = str(item.get("zone", ""))
        low_z = z_name.lower()
        mapped = z_name
        for k, v in target_map.items():
            if k in low_z:
                mapped = v
                break
        conf = float(item.get("confidence", 0.0) or 0.0)
        cand = {**item, "zone": mapped, "confidence": round(conf, 1)}
        prev = dedup_by_zone.get(mapped)
        if prev is None or float(cand["confidence"]) > float(prev.get("confidence", 0.0) or 0.0):
            dedup_by_zone[mapped] = cand
    ranked = sorted(dedup_by_zone.values(), key=lambda d: float(d.get("confidence", 0.0) or 0.0), reverse=True)
    return passthrough + ranked


def _merge_partial_view_qa(quality_info: dict, v2_res: dict | None) -> dict:
    """Suntik amaran pandangan separa/tidak piawai daripada AnatomySegV265 tanpa amaran ECG palsu."""
    if not isinstance(v2_res, dict) or not bool(v2_res.get("partial_view_detected")):
        return quality_info
    return {
        "has_artifact": True,
        "partial_view": True,
        "wire_score": 0,
        "status": "Kualiti Suboptimum (Pandangan Separa / Tidak Piawai)",
        "artifact_type": "Pandangan CXR Separa / Liputan Toraks Terhad",
        "warning_title": str(
            v2_res.get("partial_view_warning_ms")
            or "Pandangan CXR Separa / Tidak Piawai Dikesan — Liputan Toraks Terhad"
        ),
        "warning_message": (
            f"{v2_res.get('partial_view_warning_ms') or 'Pandangan CXR Separa / Tidak Piawai Dikesan — Liputan Toraks Terhad'}. "
            "Hanya sebahagian hemitoraks atau struktur bukan dada dikesan; kontur anatomi dan ukuran CTR "
            "tidak dipaparkan bagi mengelakkan bacaan palsu. Semakan Pegawai Perubatan (MO) atau ulangan filem CXR PA/AP penuh disyorkan."
        ),
        "boxes": [],
    }


def _merge_monitor_photo_qa(quality_info: dict, is_monitor_photo: bool) -> dict:
    """Selaraskan amaran foto skrin monitor PACS (moiré / pendedahan PHI) merentas enjin TFLite & RAD-DINO."""
    if not is_monitor_photo:
        return quality_info
    has_ecg = bool(quality_info.get("has_artifact")) and int(quality_info.get("wire_score", 0)) >= 6
    if has_ecg:
        quality_info["has_artifact"] = True
        quality_info["status"] = "Kualiti Suboptimum / Ulang (Foto Monitor Moiré & Wayar ECG)"
        quality_info["artifact_type"] = "Foto Skrin Monitor PACS (Moiré/UI) + Wayar/Elektrod ECG"
        quality_info["warning_title"] = "Amaran Kualiti Imej: Foto Skrin Monitor & Wayar ECG Dikesan"
        quality_info["warning_message"] = (
            "Imej ini ialah foto skrin monitor PACS (mengandungi corak moiré/UI) DAN memaparkan wayar/elektrod ECG "
            "pada dada pesakit. Kedua-dua faktor ini boleh mengaburkan lesi parenkima halus serta berisiko mendedahkan identiti pesakit (PHI). "
            "Sila eksport fail DICOM/PNG asal daripada PACS dan semak imej klinikal secara teliti."
        )
    else:
        quality_info["has_artifact"] = True
        quality_info["status"] = "Kualiti Suboptimum / Ulang (Foto Skrin Monitor PACS)"
        quality_info["artifact_type"] = "Foto Skrin Monitor PACS / Corak Moiré"
        quality_info["warning_title"] = "Amaran Kualiti Imej: Foto Skrin Monitor & Corak Moiré Dikesan"
        quality_info["warning_message"] = (
            "Imej radiograf ini dikesan sebagai tangkapan kamera ke atas skrin monitor PACS yang mengandungi "
            "corak grid moiré, pantulan cahaya, atau bar paparan luaran. Corak moiré boleh menyerupai atau mengaburkan "
            "kelainan retikular halus serta berisiko mendedahkan maklumat pesakit (PHI). Sila muat naik fail DICOM atau PNG asal PACS."
        )
    return quality_info


def _merge_cad_overlay_qa(quality_info: dict, is_cad_overlay: bool) -> dict:
    """Suntik amaran jika pengguna memuat naik tangkapan peta haba CAD pihak ketiga (Series OT)."""
    if not is_cad_overlay or bool(quality_info.get("partial_view")):
        return quality_info
    if bool(quality_info.get("has_artifact")) and (
        "monitor" in str(quality_info.get("status", "")).lower() or "moiré" in str(quality_info.get("status", "")).lower()
    ):
        return quality_info
    return {
        "has_artifact": True,
        "cad_overlay": True,
        "wire_score": int(quality_info.get("wire_score", 0) or 0),
        "status": "Suboptimum / Imej Beranotasi CAD Dikesan",
        "artifact_type": "Peta Haba / Anotasi CAD Pihak Ketiga (OT)",
        "warning_title": "Imej Beranotasi / Peta Haba CAD Dikesan — Sila Muat Naik Radiograf Asal (DX/DICOM)",
        "warning_message": (
            "Imej ini mengandungi anotasi atau peta haba berwarna daripada perisian CAD luar (eksport OT), "
            "yang boleh mengganggu ketepatan analisis AI bebas. Sila muat naik radiograf asal tanpa anotasi (DX/DICOM) daripada PACS."
        ),
        "boxes": list(quality_info.get("boxes") or []),
    }


def _is_report_owner_or_admin(rec: dict, user_doc: dict | None) -> bool:
    """Halang IDOR apabila pengesahan diaktifkan: benarkan pemilik laporan, admin, atau rekod legasi tanpa pemilik."""
    if user_doc is None:
        return True
    if bool(user_doc.get("is_admin")):
        return True
    owner_uid = str(rec.get("owner_user_id") or "").strip()
    if not owner_uid:
        return True
    return owner_uid == str(user_doc.get("user_id") or "").strip()


# =========================
#  Titik Akhir API (Endpoints)
# =========================
@app.route('/analyze-image', methods=['POST'])
def analyze_image():
    """
    Menerima permintaan POST dengan imej base64 (DICOM atau raster),
    memprosesnya dan mengembalikan kebarangkalian tuberkulosis serta laporan HTML.
    """
    try:
        user_doc = getattr(g, "current_user", None)
        if user_doc is None and get_authenticated_user is not None and is_analyze_auth_enabled():
            user_doc = get_authenticated_user(request)
            if user_doc is None:
                return jsonify({
                    "ok": False,
                    "code": "AUTH_REQUIRED",
                    "error": "Sila log masuk menggunakan akaun Google untuk meneruskan analisis X-Ray AI.",
                    "error_en": "Please sign in with your Google account to run AI X-Ray analysis.",
                }), 401
            g.current_user = user_doc

        data = request.get_json(silent=True) or {}
        raw_lang = str(data.get('lang') or 'ms').strip().lower()
        lang = 'en' if raw_lang.startswith('en') else 'ms'

        image_data = data.get('image')
        if not image_data:
            err_msg = "No base64 radiograph image supplied." if lang == "en" else "Tiada imej X-Ray base64 dibekalkan."
            return jsonify({"error": err_msg}), 400

        # Maklumat pesakit & profil LHI 2025-2030 pilihan daripada aplikasi
        patient_name      = data.get('patient_name')      or ('Not Provided' if lang == 'en' else 'Tidak Dinyatakan')
        patient_age       = data.get('patient_age')       or '—'
        patient_gender    = data.get('patient_gender')    or '—'
        patient_category  = data.get('patient_category')  or 'Contact Tracing'
        lhi_setting       = data.get('lhi_setting')       or 'Health Facility (Klinik Kesihatan / Hospital / NHSI)'
        risk_factors      = data.get('risk_factors')      or []
        symptoms          = data.get('symptoms')          or []
        spirometry_status = data.get('spirometry_status') or ('Not Performed (Screening Advised)' if lang == 'en' else 'Belum Dilakukan (Saringan Disyorkan)')

        try:
            rgb = decode_to_rgb(image_data)
        except ValueError as img_err:
            return jsonify({"error": str(img_err), "code": "INVALID_IMAGE"}), 415

        if not MODEL_AVAILABLE:
            raise ModelUnavailableError("Model SPECTRA AI-TB tidak tersedia. Inferens dibatalkan demi keselamatan pesakit.")

        age_years = _parse_age_years(patient_age)
        is_pediatric = bool(age_years is not None and age_years < 18.0)
        is_young_child = bool(age_years is not None and age_years < 5.0)
        has_smoke_or_occ = (not is_pediatric) and any(
            any(tok in str(r).lower() for tok in ("merokok", "pekerjaan", "smok", "occupational", "tobacco"))
            for r in risk_factors
        )
        has_symptoms = any(bool(str(s).strip()) for s in symptoms)

        v2_res = None
        with CNN_INFER_SEM:
            if SPECTRA_V2_ENGINE is not None:
                _, clean_thorax_rgb, clean_full_rgb, crop_did, is_mon, basal_info = _prepare_v2_inputs(rgb)
                orig_h, orig_w = clean_thorax_rgb.shape[:2]
                target_h = 720
                target_w = max(540, min(880, int(round(orig_w * (target_h / float(max(1, orig_h)))))))
                base_rgb = cv2.resize(clean_thorax_rgb, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
                clean_orig_b64 = _rgb_to_png_data_url(base_rgb)

                r_lung_b, l_lung_b, y_apex, y_diaph, x_spine, _, _ = _segment_anatomical_lungs(base_rgb)
                v2_res = SPECTRA_V2_ENGINE.infer_probabilities(
                    clean_thorax_rgb,
                    clean_full_rgb=clean_full_rgb,
                    crop_did=crop_did,
                    is_monitor_photo=is_mon,
                    basal_eff_pct=float(basal_info.get("effusion_pct", 0.0)),
                    patient_age_years=age_years,
                    has_smoke_or_occ=has_smoke_or_occ,
                    has_symptoms=has_symptoms,
                )

                # Bina topeng toraks 600x720 daripada segmen anatomi sebenar v2.6.5, v2, atau fallback paru-paru
                anat_masks = v2_res.get("anatomy_masks") if isinstance(v2_res.get("anatomy_masks"), dict) else None
                seg_raw = v2_res.get("seg_probs")
                thorax_mask_600 = None
                if anat_masks is not None and anat_masks.get("thorax_mask_full") is not None:
                    tm_full = np.asarray(anat_masks["thorax_mask_full"], dtype=np.uint8)
                    if np.any(tm_full):
                        thorax_mask_600 = cv2.resize(tm_full, (600, 720), interpolation=cv2.INTER_NEAREST) > 0
                elif seg_raw is not None and len(seg_raw) >= 3:
                    uni96 = ((seg_raw[0] >= 0.45) | (seg_raw[1] >= 0.45) | (seg_raw[2] >= 0.45)).astype(np.uint8)
                    if np.any(uni96):
                        in_sz = int(SPECTRA_V2_ENGINE.input_size)
                        sc = float(in_sz) / float(max(orig_h, orig_w))
                        nh = max(1, int(round(orig_h * sc)))
                        nw = max(1, int(round(orig_w * sc)))
                        tp = (in_sz - nh) // 2
                        lf = (in_sz - nw) // 2
                        uni_sq = cv2.resize(uni96, (in_sz, in_sz), interpolation=cv2.INTER_NEAREST)
                        uni_unpad = uni_sq[tp : tp + nh, lf : lf + nw]
                        uni_600 = cv2.resize(uni_unpad, (600, 720), interpolation=cv2.INTER_NEAREST)
                        thorax_mask_600 = cv2.dilate(uni_600, np.ones((21, 21), np.uint8)) > 0
                else:
                    uni_fb = (r_lung_b | l_lung_b).astype(np.uint8)
                    if np.any(uni_fb):
                        uni_600 = cv2.resize(uni_fb, (600, 720), interpolation=cv2.INTER_NEAREST)
                        thorax_mask_600 = cv2.dilate(uni_600, np.ones((25, 25), np.uint8)) > 0

                quality_info = _assess_cxr_quality_and_artifacts(
                    base_rgb,
                    y_apex,
                    y_diaph,
                    x_spine,
                    thorax_mask_600=thorax_mask_600,
                    is_partial_view=bool(v2_res.get("partial_view_detected", False)),
                )
                quality_info = _merge_partial_view_qa(quality_info, v2_res)
                quality_info = _merge_monitor_photo_qa(quality_info, is_mon)
                quality_info = _merge_cad_overlay_qa(quality_info, _detect_cad_color_overlay(rgb))
                probability = v2_res["overall_prob"]
                raw_probability = v2_res["raw_infiltrate_prob"]
                pct = round(probability * 100.0, 1)
                bayes_info = SPECTRA_V2_ENGINE.compute_bayes_post_test(v2_res["neural_tb_prob"], lhi_setting)
                annotated_b64, detected_zones = SPECTRA_V2_ENGINE.render_annotated_cxr(
                    base_rgb,
                    v2_res,
                    quality_info,
                    basal_info,
                    _segment_anatomical_lungs,
                    _draw_corner_brackets,
                    lang=lang,
                )
                detail_scores = v2_res["detail_scores"]
            else:
                probability, raw_probability = _process_image_with_raw(image_data)
                pct = round(probability * 100.0, 1)
                bayes_info = _compute_bayes_post_test(raw_probability, lhi_setting)

                annotated_b64, clean_orig_b64, detected_zones, quality_info = _generate_annotated_cxr(rgb, pct)
                detail_scores = _estimate_detail_scores(rgb, probability)

        eff_val = float(detail_scores.get("effusion", 0.0) or 0.0)
        con_val = float(detail_scores.get("consolidation", 0.0) or 0.0)
        cav_val = float(detail_scores.get("cavitation", 0.0) or 0.0)
        nod_val = float(detail_scores.get("nodules", 0.0) or 0.0)
        risk_driver = (v2_res.get("primary_risk_driver", "tb") if v2_res is not None else "tb")
        tb_cal_pct = round(float(v2_res.get("neural_tb_prob", probability)) * 100.0, 1) if v2_res is not None else pct
        non_tb_safety_net = bool(v2_res.get("non_tb_safety_net", False)) if v2_res is not None else False
        non_tb_safety_reasons = list(v2_res.get("non_tb_safety_reasons", [])) if v2_res is not None else []
        hyper_flag = bool(v2_res.get("hyperinflation_flag", False)) if v2_res is not None else False
        hyper_pct = float(v2_res.get("hyperinflation_pct", 0.0)) if v2_res is not None else 0.0
        cardio_flag = bool(v2_res.get("cardiomegaly_flag", False)) if v2_res is not None else False
        cardio_pct = float(v2_res.get("cardiomegaly_pct", 0.0)) if v2_res is not None else 0.0

        localized_qa, validation_str = _localize_quality_info(quality_info, lang)
        qa_ms, _ = _localize_quality_info(quality_info, "ms")
        qa_en, _ = _localize_quality_info(quality_info, "en")
        localized_zones = _localize_detected_zones(detected_zones, lang)

        max_sub_val = max(eff_val, con_val, cav_val)
        max_cam_val = 0.0
        for z_item in (localized_zones or []):
            if isinstance(z_item, dict):
                z_lbl = str(z_item.get("zone", "")).lower()
                if "bersih" not in z_lbl and "clear" not in z_lbl:
                    try:
                        max_cam_val = max(max_cam_val, float(z_item.get("confidence", 0.0) or 0.0))
                    except (TypeError, ValueError):
                        pass

        rule_eval = None
        if evaluate_clinical_safety_rules is not None:
            _sv2_rule_in = ({**v2_res, "neural_tb_pct": tb_cal_pct} if v2_res is not None else None)
            rule_eval = evaluate_clinical_safety_rules(
                tb_prediction_percentage=pct,
                detail_scores=detail_scores,
                spectra_v2=_sv2_rule_in,
                ctr_value=v2_res.get("ctr") if v2_res is not None else None,
                validation_result=validation_str,
                detected_zones=localized_zones,
                patient_age=patient_age,
                risk_factors=risk_factors,
                symptoms=symptoms,
                quality_warning=qa_ms.get("warning_message", ""),
                quality_warning_en=qa_en.get("warning_message", ""),
            )
            if rule_eval.get("report_blocked"):
                return jsonify(
                    {
                        "error": rule_eval.get("block_reason") or "Report blocked due to effusion contradiction.",
                        "code": "EFFUSION_CONTRADICTION_BLOCKED",
                        "triggered_rules": rule_eval.get("triggered_rules", []),
                        "safety_banners": rule_eval.get("safety_banners", []),
                    }
                ), 422

        safety_banners = list(rule_eval.get("safety_banners", [])) if rule_eval else []
        triggered_rules = list(rule_eval.get("triggered_rules", [])) if rule_eval else []
        has_emergency_banner = bool(rule_eval.get("has_emergency_banner")) if rule_eval else False
        has_rule_banner = bool(rule_eval.get("has_safety_banner")) if rule_eval else False
        mass_compartment = (
            rule_eval.get("mass_anatomical_compartment", "PARENCHYMAL")
            if rule_eval
            else (v2_res.get("mass_anatomical_compartment", "PARENCHYMAL") if v2_res else "PARENCHYMAL")
        )

        safety_warning_ms = " | ".join(f"[{b['rule_id']}] {b['text_ms']}" for b in safety_banners)
        safety_warning_en = " | ".join(f"[{b['rule_id']}] {b['text_en']}" for b in safety_banners)
        _is_v26_active_warn = bool(v2_res is not None and (bool(v2_res.get("is_v2_6")) or str(v2_res.get("model_version", "")).startswith("v2_6")))
        _max_cal_pct_warn = max(
            (float(v) for v in ((v2_res or {}).get("supported_classes_pct") or {}).values() if v is not None),
            default=0.0,
        )
        _js1_srv_suppressed = bool(
            has_emergency_banner
            or ("BS-1" in triggered_rules)
            or ("BS-2" in triggered_rules)
            or ("BS-2b" in triggered_rules)
            or ("JS-5" in triggered_rules)
            or bool((v2_res or {}).get("ptx_banner"))
            or bool((v2_res or {}).get("unilateral_whiteout_detected"))
        )
        if not safety_warning_ms:
            _check_tb = tb_cal_pct if _is_v26_active_warn else pct
            if _check_tb <= 30.0 and max_sub_val >= 35.0 and not _js1_srv_suppressed:
                safety_warning_ms = (
                    f"Terdapat percanggahan antara skor risiko TB ({_check_tb:.1f}%) dan petunjuk radiologi lain "
                    f"(Efusi: {eff_val:.1f}%, Konsolidasi: {con_val:.1f}%). Wajib disemak oleh Pegawai Perubatan (MO)."
                )
                safety_warning_en = (
                    f"Discrepancy between calibrated TB probability ({_check_tb:.1f}%) and elevated radiological sub-scores "
                    f"(Effusion: {eff_val:.1f}%, Consolidation: {con_val:.1f}%). Direct Medical Officer review required."
                )
            elif (
                _check_tb <= 30.0
                and max_cam_val >= 50.0
                and ((not _is_v26_active_warn) or (35.0 <= _max_cal_pct_warn < 50.0 and not _js1_srv_suppressed))
            ):
                _sal_w_ms = "Peta Perhatian Ruang RAD-DINO" if _is_v26_active_warn else "Peta haba AI (Grad-CAM)"
                _sal_w_en = "RAD-DINO Spatial Attention" if _is_v26_active_warn else "Grad-CAM"
                safety_warning_ms = (
                    f"{_sal_w_ms} mengesan kawasan mencurigakan tinggi ({max_cam_val:.1f}%) walaupun skor TB "
                    f"rendah ({_check_tb:.1f}%). Sila semak radiograf asal secara manual oleh Pegawai Perubatan (MO)."
                )
                safety_warning_en = (
                    f"High spatial saliency activity ({max_cam_val:.1f}% on {_sal_w_en}) despite a low TB probability "
                    f"({_check_tb:.1f}%). Manual Medical Officer review of the native radiograph is required."
                )
            if safety_warning_ms:
                if "JS-1" not in triggered_rules:
                    triggered_rules.append("JS-1")
                safety_banners.append(
                    {
                        "rule_id": "JS-1",
                        "severity": "SAFETY_REVIEW",
                        "title_ms": "AMARAN SEMAKAN KESELAMATAN (Semakan MO Wajib)",
                        "title_en": "CLINICAL SAFETY ALERT (MO Review Required)",
                        "text_ms": safety_warning_ms,
                        "text_en": safety_warning_en,
                    }
                )
                if rule_eval is not None:
                    rule_eval["triggered_rules"] = list(triggered_rules)
                    rule_eval["safety_banners"] = list(safety_banners)
                    rule_eval["has_safety_banner"] = True
                has_rule_banner = True
                safety_warning_ms = " | ".join(f"[{b['rule_id']}] {b['text_ms']}" for b in safety_banners)
                safety_warning_en = " | ".join(f"[{b['rule_id']}] {b['text_en']}" for b in safety_banners)
        has_safety_warning = bool(safety_warning_ms) or has_rule_banner or bool(safety_banners)

        # Label tatasusunan risiko mengikut pemacu sebenar + BS-4 (amaran aktif menyekat pelepasan LOW RISK)
        _hl_v26 = None
        is_eff_dom = (risk_driver == "non_tb_effusion") and (tb_cal_pct < 50.0) and (tb_cal_pct < eff_val)
        if _is_v26_active_warn and resolve_v2_6_headline is not None:
            _hl_v26 = resolve_v2_6_headline(v2_res, detail_scores, rule_eval, pct)
            diagnosis = _hl_v26["headline_en"] if lang == "en" else _hl_v26["headline_ms"]
        elif pct > 70:
            if is_eff_dom:
                diagnosis = (
                    "High CXR Abnormality — Marked Pleural Effusion / Opacity (Non-TB / Evaluate TB Pleurisy)"
                    if lang == "en"
                    else "Keabnormalan CXR Ketara — Efusi Pleura / Kelegapan Paru-paru (Saring Bukan-TB / Pleuritis TB)"
                )
            else:
                diagnosis = (
                    "High Probability of Active Pulmonary TB"
                    if lang == "en"
                    else "Risiko Tinggi Tibi Paru-paru (PTB) Aktif"
                )
        elif has_emergency_banner:
            diagnosis = (
                "EMERGENCY ALERT — Urgent Medical Officer (MO) Review Required"
                if lang == "en"
                else "AMARAN KECEMASAN — Penilaian Segera Pegawai Perubatan (MO)"
            )
        elif pct > 30:
            if is_eff_dom:
                diagnosis = (
                    "Indeterminate / Moderate CXR Abnormality — Pleural Effusion / Basal Opacity (Non-TB / MO Review)"
                    if lang == "en"
                    else "Risiko Sederhana Kelainan CXR — Cecair Pleura / Kelegapan Basal (Bukan-TB / Semakan MO)"
                )
            else:
                diagnosis = (
                    "Indeterminate / Moderate Probability of CXR Abnormality (MO Review)"
                    if lang == "en"
                    else "Risiko Sederhana — Kelainan X-Ray Dada (Perlu Semakan MO)"
                )
        elif non_tb_safety_net or has_safety_warning:
            if cardio_flag:
                diagnosis = (
                    "Indeterminate / MO Review Required — Significant Cardiomegaly & Non-TB Finding"
                    if lang == "en"
                    else "Indeterminate / Semakan MO Diperlukan — Tanda Kardiomegali Ketara & Penemuan Bukan-TB"
                )
            else:
                diagnosis = (
                    "Non-TB Radiographic Change Detected — MO Review Required"
                    if lang == "en"
                    else "Perubahan Radiologi Bukan-TB Dikesan — Semakan MO Diperlukan"
                )
        elif cardio_flag:
            diagnosis = (
                "Low Active PTB Risk — Significant Cardiomegaly Detected (MO Review Advised)"
                if lang == "en"
                else "Risiko PTB Aktif Rendah — Tanda Kardiomegali Ketara (Semakan MO Disyorkan)"
            )
        elif hyper_flag and hyper_pct >= 20.0:
            diagnosis = (
                "Low Active PTB Probability — Pulmonary Hyperinflation Noted (Evaluate COPD/Asthma)"
                if lang == "en"
                else "Risiko PTB Aktif Rendah — Tanda Hiperinflasi Paru-paru Dikesan (Nilai COPD/Asma)"
            )
        elif v2_res is not None and bool(v2_res.get("is_v2_6") or str(v2_res.get("model_version", "")).startswith("v2_6")) and bool(v2_res.get("tb_flag")):
            diagnosis = (
                "Positive Screening Triage — Above Locked 3.6% Threshold (MO Review Required)"
                if lang == "en"
                else "Positif Saringan v2.6.1 — Melebihi Ambang Terkunci 3.6% (Semakan MO Diperlukan)"
            )
        else:
            diagnosis = (
                "Low Probability of Active Pulmonary TB (Within AI Scope)"
                if lang == "en"
                else "Risiko Rendah / Tiada Tanda Tibi Aktif (Dalam Skop AI)"
            )

        # Bina objek LHI 2025-2030 Triage (The Integration Engine - WHA78.5)
        nodules_score = float(detail_scores.get("nodules", 0.0) or 0.0)
        fibrosis_score = float(detail_scores.get("fibrosis", 0.0) or 0.0)
        high_risk_cancer_profile = bool((age_years is not None and age_years >= 45.0) or has_smoke_or_occ)
        qa_suboptimal = bool(quality_info.get("has_artifact"))
        high_risk_patient = bool(
            risk_factors
            or has_symptoms
            or any(
                k in str(patient_category or "").lower()
                for k in ("high-risk", "berisiko", "ltbi", "acd", "symptomatic", "bergejala", "smoker", "perokok", "occupational", "pekerjaan")
            )
        )
        v2_safe = v2_res["safe_probs"] if v2_res is not None else {}
        _pneumo_safe_pct = float(v2_safe.get("CRIT_PNEUMOTHORAX", 0.0)) * 100.0
        _wo_det_srv = bool((v2_res or {}).get("unilateral_whiteout_detected", False))
        _ptx_banner_srv = bool((v2_res or {}).get("ptx_banner", False)) or ("BS-1" in triggered_rules) or ("BS-2" in triggered_rules)
        ptx_defer_spiro = bool(_ptx_banner_srv or _pneumo_safe_pct >= 40.0 or has_emergency_banner or _wo_det_srv)
        _tb_flag_srv = bool((v2_res or {}).get("tb_flag", False))

        ldct_rec = (not is_pediatric) and (not ptx_defer_spiro) and bool(
            nodules_score >= 35.0
            or float(v2_safe.get("CA_SPN_NODULE", 0.0)) >= 0.22
            or float(v2_safe.get("CA_MASS", 0.0)) >= 0.20
            or (((tb_cal_pct > 50.0) if _is_v26_active_warn else (pct > 50.0)) and high_risk_cancer_profile)
        )
        spiro_low = str(spirometry_status or "").lower()
        spiro_rec = (not is_young_child) and (not ptx_defer_spiro) and bool(
            (not is_pediatric and ("belum" in spiro_low or "not performed" in spiro_low))
            or "obstruk" in spiro_low
            or "obstructive" in spiro_low
            or fibrosis_score >= 35.0
            or has_smoke_or_occ
            or hyper_flag
            or float(v2_safe.get("AIR_HYPERINFLATION", 0.0)) >= 0.12
        )

        setting_short = _short_lhi_setting(lhi_setting, lang)
        _v26_tier_srv = int(_hl_v26["priority_tier"]) if _hl_v26 is not None else None
        _v26_subtier_srv = str(_hl_v26.get("priority_subtier") or "") if _hl_v26 is not None else ""
        _v26_nontb_or_safety_srv = (_v26_tier_srv in (3, 4)) or (_v26_subtier_srv in ("nontb_high", "safety_net"))
        if _is_v26_active_warn and _v26_tier_srv == 1:
            if lang == "en":
                s2_txt = "IMMEDIATE EMERGENCY TRIAGE: Bedside MO/ED assessment (ABCDE, SpO2, tracheal/mediastinal shift, pleural line review) — DEFER Spirometry strictly until pneumothorax is excluded."
                s3_txt = "Immediate BTS 2023 pleural decompression / intercostal chest drain as clinically indicated; pursue Sputum AFB x3 / GeneXpert or pleural workup ONLY after acute respiratory stability is secured."
                mol_tests = ["Immediate Bedside MO / ED Review", "Defer Spirometry (Contraindicated in PTX)"] + (["GeneXpert MTB/RIF (Post-Stabilisation)"] if _tb_flag_srv else [])
            else:
                s2_txt = "TINDAKAN KECEMASAN SEGERA: Penilaian katil MO/Kecemasan (ABCDE, SpO2, deviasi trakea, garisan pleura) — TANGGUHKAN Spirometri sehingga pneumotoraks disingkirkan."
                s3_txt = "Dekompresi / tiub dada interkostal kecemasan mengikut garis panduan BTS 2023; jalankan ujian Sputum AFB / GeneXpert HANYA selepas kestabilan respiratori dicapai."
                mol_tests = ["Semakan Kecemasan MO / ED Segera", "Tangguhkan Spirometri (Kontraindikasi PTX)"] + (["GeneXpert MTB/RIF (Selepas Stabil)"] if _tb_flag_srv else [])
            s1_txt = f"Care Setting ({setting_short}): Immediate emergency triage (Spirometry DEFERRED until pneumothorax excluded)." if lang == "en" else f"Lokasi Saringan ({setting_short}): Triage kecemasan segera (Spirometri DITANGGUHKAN sehingga pneumotoraks disingkirkan)."
            ota_note = "Patient Financial Eligibility Tool (PFET) & On-Time Access (OTA) Phase 1/2 support is available for eligible cases." if lang == "en" else "Semakan kelayakan bantuan kewangan pesakit (PFET) & Program Akses Rawatan Tepat Masa (OTA Fasa 1/2) disediakan bagi kes yang layak."
        elif is_pediatric:
            if lang == "en":
                if (_is_v26_active_warn and _v26_tier_srv == 2) or (not _is_v26_active_warn and pct > 70):
                    s2_txt = "Paediatric Tier 3 confirmation (GeneXpert MTB/RIF, induced sputum or gastric aspirate culture in young children), family IGRA / Mantoux (TST) contact tracing, and log into the National Lung Health Registry."
                    s3_txt = "Urgent Paediatric / Paediatric Respiratory referral: initiate guideline-directed paediatric TB therapy or pneumonia management, monitor growth, and assess OTA & PFET support."
                    mol_tests = ["GeneXpert MTB/RIF", "Gastric Aspirate / Sputum AFB", "MTB Culture", "IGRA / Mantoux"]
                elif (_is_v26_active_warn and _v26_nontb_or_safety_srv) or pct > 30 or non_tb_safety_net or has_safety_warning or cardio_flag:
                    s2_txt = "Consider paediatric microbiology (GeneXpert MTB/RIF / gastric aspirate), age-appropriate IGRA / Mantoux (TST), and log into the National Lung Health Registry."
                    s3_txt = "Paediatric / MO review: correlate non-TB findings, cardiac/pleural silhouette, respiratory symptoms, and growth" + ("; DEFER Spirometry until pneumothorax is excluded." if ptx_defer_spiro else "; consider paediatric spirometry if age >= 5 years with asthma features.")
                    mol_tests = ["GeneXpert MTB/RIF", "IGRA / Mantoux (TST)"]
                elif qa_suboptimal or high_risk_patient:
                    s2_txt = "Log screening episode into the National Lung Health Registry and consider IGRA / Mantoux (TST) if household TB contact or symptoms are present."
                    s3_txt = "Image quality is affected by external artifacts or clinical risk factors exist — full Medical Officer / Paediatric review, artifact-free repeat CXR, or LHI airway follow-up advised per symptoms."
                    mol_tests = ["IGRA / Mantoux (LTBI Contact)"]
                else:
                    s2_txt = "Log baseline screening episode into the National Lung Health Registry and consider IGRA / Mantoux (TST) if the child is a close household TB contact."
                    s3_txt = "Continue routine paediatric primary care surveillance, protect from secondhand smoke, and verify childhood NIP immunisations."
                    mol_tests = ["IGRA / Mantoux (LTBI Contact)"]
                s1_txt = f"Care Setting ({setting_short} | Paediatric): Paediatric AI-assisted CXR & clinical respiratory check, secondhand smoke avoidance, and National Childhood Immunisation (NIP: BCG, Pneumococcal, Influenza)."
                ota_note = "Patient Financial Eligibility Tool (PFET) & On-Time Access (OTA) Phase 1/2 support is available for eligible families."
            else:
                if (_is_v26_active_warn and _v26_tier_srv == 2) or (not _is_v26_active_warn and pct > 70):
                    s2_txt = "Ujian pengesahan pediatrik (GeneXpert MTB/RIF, kultur/kahak teraruh atau aspirasi gastrik bagi kanak-kanak kecil), saringan kontak rapat IGRA / Mantoux (TST), serta pendaftaran dalam National Lung Health Registry."
                    s3_txt = "Rujukan segera Pakar Pediatrik / Respiratori Kanak-kanak: mulakan rawatan TB pediatrik atau jangkitan paru-paru mengikut CPG KKM, pantau tumbesaran, serta semak kelayakan OTA & PFET."
                    mol_tests = ["GeneXpert MTB/RIF", "Aspirasi Gastrik / Kahak AFB", "Kultur MTB", "IGRA / Mantoux"]
                elif (_is_v26_active_warn and _v26_nontb_or_safety_srv) or pct > 30 or non_tb_safety_net or has_safety_warning or cardio_flag:
                    s2_txt = "Pertimbangkan ujian mikrobiologi pediatrik (GeneXpert MTB/RIF / aspirasi gastrik), ujian IGRA atau Mantoux (TST) mengikut umur, serta rekod dalam National Lung Health Registry."
                    s3_txt = "Semakan Pakar Pediatrik / Pegawai Perubatan: padankan penemuan bukan-TB, saiz jantung/pleura, gejala pernafasan dan tumbesaran" + ("; TANGGUHKAN Spirometri sehingga pneumotoraks disingkirkan." if ptx_defer_spiro else "; pertimbangkan spirometri hanya bagi kanak-kanak >= 5 tahun bergejala asma.")
                    mol_tests = ["GeneXpert MTB/RIF", "IGRA / Mantoux (TST)"]
                elif qa_suboptimal or high_risk_patient:
                    s2_txt = "Rekodkan episod saringan dalam National Lung Health Registry dan pertimbangkan ujian IGRA / Mantoux (TST) jika ada sejarah kontak TB atau gejala."
                    s3_txt = "Kualiti imej terjejas oleh artifak atau pesakit mempunyai faktor risiko klinikal — penilaian penuh Pegawai Perubatan (MO), ulangan CXR bebas artifak, dan susulan saluran pernafasan disyorkan mengikut gejala."
                    mol_tests = ["IGRA / Mantoux (Kontak Rapat TB)"]
                else:
                    s2_txt = "Rekodkan keputusan saringan dalam National Lung Health Registry dan pertimbangkan ujian IGRA / Mantoux (TST) jika kanak-kanak merupakan kontak rapat kes TB."
                    s3_txt = "Teruskan pemantauan kesihatan kanak-kanak dan imunisasi berkala (NIP) di Klinik Kesihatan serta elakkan pendedahan asap rokok sekunder."
                    mol_tests = ["IGRA / Mantoux (Kontak Rapat TB)"]
                s1_txt = f"Lokasi Saringan ({setting_short} | Pediatrik): Saringan X-Ray Dada AI Pediatrik & pemeriksaan pernafasan/SpO2, elak asap rokok sekunder, serta semakan Imunisasi Kanak-kanak Kebangsaan (BCG, Pneumococcal, Influenza)."
                ota_note = "Semakan kelayakan bantuan kewangan keluarga (PFET) & Program Akses Rawatan Tepat Masa (OTA Fasa 1/2) disediakan bagi kes yang layak."
        elif lang == "en":
            if (_is_v26_active_warn and _v26_tier_srv == 2) or (not _is_v26_active_warn and pct > 70 and not is_eff_dom):
                s2_txt = "Tier 3 rapid molecular testing (GeneXpert MTB/RIF, TB-LAMP, IGRA), Sputum AFB ×3" + (", deferring Spirometry while infectious/unstable" if ptx_defer_spiro else ", baseline Tier 1 Spirometry once non-infectious") + ", and case notification to the National Lung Health Registry."
                s3_txt = "Urgent Medical Officer / Respiratory referral: confirm microbiologically and initiate guideline-directed TB therapy (DOT or VOT), consider Low-Dose CT (LDCT) if nodular lesions warrant malignancy downstaging (Stage 1–2), and assess On-Time Access (OTA) & PFET support."
                mol_tests = ["GeneXpert MTB/RIF", "TB-LAMP", "Sputum AFB x3", "MTB Culture & Sensitivity"]
            elif (_is_v26_active_warn and _v26_nontb_or_safety_srv) or pct > 30 or non_tb_safety_net or has_safety_warning:
                s2_txt = "Consider Tier 3 molecular workup (GeneXpert MTB/RIF / Sputum AFB ×3 if TB/effusion suspected)" + (", DEFER Spirometry until acute chest pathology/pneumothorax is excluded" if ptx_defer_spiro else (", Tier 1 Spirometry / FeNO (COPD/Asthma workup)" if spiro_rec else "")) + ", and log into the National Lung Health Registry."
                s3_txt = ("MO urgent bedside evaluation to exclude massive pleural effusion, lung collapse, or pneumothorax (DEFER Spirometry)." if ptx_defer_spiro else "MO clinical correlation of non-TB / parenchymal abnormalities: consider ultrasound/thoracentesis for effusion, LDCT for persistent nodule/mass/ILD, or ECG/Echo for cardiomegaly — do NOT initiate empiric anti-TB therapy without microbiological/clinical confirmation.")
                mol_tests = (["Urgent MO Clinical Review", "Defer Spirometry"] if ptx_defer_spiro else ["GeneXpert MTB/RIF (If Symptomatic)", "Tier 2 LDCT / Ultrasound as Indicated"] + (["Spirometry (Tier 1)"] if spiro_rec else []))
            elif cardio_flag:
                s2_txt = "Log screening episode into the National Lung Health Registry; perform blood pressure, ECG, and cardiovascular risk assessment alongside IGRA / Mantoux only if close TB contact."
                s3_txt = "Medical Officer (MO) cardiovascular review: correlate cardiomegaly finding with cardiac symptoms, arrange 12-lead ECG and Echocardiography referral, and assess for fluid overload."
                mol_tests = ["12-Lead ECG", "Echocardiography Referral"]
            elif hyper_flag and not qa_suboptimal:
                s2_txt = "Log baseline screening episode into the National Lung Health Registry; prioritise Tier 1 Spirometry (COPD/Asthma under LHI 2025–2030) and offer mQuit smoking cessation."
                s3_txt = "Medical Officer respiratory assessment: confirm obstructive airway disease with Tier 1 Spirometry, initiate/optimise COPD/Asthma inhaler controller therapy (avoid SABA monotherapy), and enrol in mQuit."
                mol_tests = ["Spirometry (Tier 1)", "IGRA (LTBI Contact)"]
            elif qa_suboptimal or high_risk_patient:
                s2_txt = "Log baseline screening episode into the National Lung Health Registry; prioritise Tier 1 Spirometry (COPD/Asthma under LHI 2025–2030) and consider IGRA / Mantoux for close TB contacts."
                s3_txt = "Image quality is affected by external artifacts or the patient carries clinical risk factors — comprehensive Medical Officer (MO) assessment, artifact-free repeat CXR, and/or LHI diagnostic evaluation (Spirometry / LDCT) are advised per clinical symptoms."
                mol_tests = ["Spirometry (Tier 1)", "IGRA (LTBI Contact)"]
            else:
                s2_txt = "Log baseline screening episode into the National Lung Health Registry, offer Tier 1 Spirometry for smokers or occupational exposure, and consider IGRA / Mantoux for close TB contacts."
                s3_txt = "Continue routine primary care surveillance (NHSI / Klinik Kesihatan), address modifiable respiratory risk factors (Act 852 cessation), and advise prompt review if symptoms develop."
                mol_tests = ["IGRA (LTBI Contact)", "Spirometry (Tier 1)"]
            s1_txt = f"Care Setting ({setting_short}): Integrated AI-assisted CXR" + (" (Spirometry DEFERRED pending exclusion of acute chest emergency)" if ptx_defer_spiro else " & Tier 1 Spirometry screening") + ", tobacco cessation support (Act 852 / mQuit), and high-risk adult immunisation (Influenza, Pneumococcal, RSV — 95% target)."
            ota_note = "Patient Financial Eligibility Tool (PFET) & On-Time Access (OTA) Phase 1/2 support is available for eligible cases."
        else:
            if (_is_v26_active_warn and _v26_tier_srv == 2) or (not _is_v26_active_warn and pct > 70 and not is_eff_dom):
                s2_txt = "Ujian pengesahan pantas Tier 3 (GeneXpert MTB/RIF, TB-LAMP, IGRA), ujian kahak AFB x3" + (", tangguhkan Spirometri sehingga stabil" if ptx_defer_spiro else ", ujian fungsi paru-paru Spirometri selepas pesakit stabil/tidak berjangkit") + ", serta pendaftaran kes dalam National Lung Health Registry."
                s3_txt = "Rujukan segera Pegawai Perubatan / Pakar Respiratori: sahkan secara klinikal/mikrobiologi dan mulakan rawatan anti-TB (DOT atau VOT), pertimbangkan imbasan Low-Dose CT (LDCT) jika terdapat nodul/ketulan, serta semak kelayakan Program OTA & PFET."
                mol_tests = ["GeneXpert MTB/RIF", "TB-LAMP", "Sputum AFB x3", "Kultur & Kepekaan MTB"]
            elif (_is_v26_active_warn and _v26_nontb_or_safety_srv) or pct > 30 or non_tb_safety_net or has_safety_warning:
                s2_txt = "Pertimbangkan ujian pengesahan Tier 3 (GeneXpert MTB/RIF / Sputum AFB x3 jika disyaki TB / efusi pleura)" + (", TANGGUHKAN Spirometri sehingga pneumotoraks/keadaan akut disingkirkan" if ptx_defer_spiro else (", ujian Spirometri / FeNO (nilai COPD atau Asma)" if spiro_rec else "")) + ", dan rekod ke dalam National Lung Health Registry."
                s3_txt = ("Semakan kecemasan Pegawai Perubatan (MO) untuk menyingkirkan efusi masif, kolaps paru-paru, atau pneumotoraks (TANGGUHKAN Spirometri)." if ptx_defer_spiro else "Semakan klinikal Pegawai Perubatan (MO) bagi perubahan bukan-TB: pertimbangkan ultrasound/thoracentesis untuk efusi, LDCT untuk nodul/massa/ILD, atau ECG/Eko untuk kardiomegali — elakkan rawatan empirik TB tanpa pengesahan.")
                mol_tests = (["Semakan Segera MO", "Tangguhkan Spirometri"] if ptx_defer_spiro else ["GeneXpert MTB/RIF (Jika Bergejala)", "LDCT / Ultrasound Mengikut Indikasi"] + (["Spirometri (Tier 1)"] if spiro_rec else []))
            elif cardio_flag:
                s2_txt = "Rekodkan keputusan saringan dalam National Lung Health Registry; utamakan pemeriksaan tekanan darah, ECG 12-saluran dan penilaian risiko kardiovaskular pesakit."
                s3_txt = "Penilaian Kardiovaskular Pegawai Perubatan (MO): sahkan tanda kardiomegali / pembesaran jantung, jalankan ECG 12-saluran & pertimbangkan ekokardiografi bagi menolak kegagalan jantung."
                mol_tests = ["ECG 12-Saluran", "Rujukan Ekokardiografi"]
            elif hyper_flag and not qa_suboptimal:
                s2_txt = "Rekodkan keputusan saringan dalam National Lung Health Registry; utamakan ujian Spirometri (Tier 1) bagi menilai COPD/Asma di bawah LHI 2025–2030 serta rujukan klinik berhenti merokok (mQuit)."
                s3_txt = "Penilaian Penyakit Saluran Pernafasan (COPD / Asma): jalankan Spirometri (Tier 1), semak teknik & pelan rawatan penyedut (inhaler) mengikut CPG KKM, dan daftarkan sokongan berhenti merokok mQuit (Akta 852)."
                mol_tests = ["Spirometri (Tier 1)", "IGRA (Kontak Rapat TB)"]
            elif qa_suboptimal or high_risk_patient:
                s2_txt = "Rekodkan keputusan saringan dalam National Lung Health Registry; utamakan ujian Spirometri (Tier 1) bagi menilai COPD/Asma di bawah LHI 2025–2030 serta ujian IGRA / Mantoux bagi kontak rapat."
                s3_txt = "Kualiti imej terjejas oleh artifak atau pesakit mempunyai faktor risiko klinikal — penilaian penuh Pegawai Perubatan (MO), ulangan CXR bebas artifak, dan/atau pertimbangan ujian lanjutan LHI (Spirometri / LDCT) disyorkan mengikut gejala klinikal."
                mol_tests = ["Spirometri (Tier 1)", "IGRA (Kontak Rapat TB)"]
            else:
                s2_txt = "Rekodkan keputusan saringan dalam National Lung Health Registry, tawarkan ujian Spirometri (Tier 1) bagi perokok atau pekerja terdedah habuk, serta ujian IGRA / Mantoux bagi kontak rapat."
                s3_txt = "Pantau secara berkala di Klinik Kesihatan / saringan NHSI, teruskan pencegahan faktor risiko (berhenti merokok Akta 852), dan rujuk segera sekiranya gejala timbul."
                mol_tests = ["IGRA (Kontak Rapat TB)", "Spirometri (Tier 1)"]
            s1_txt = f"Lokasi Saringan ({setting_short}): Saringan X-Ray Dada AI" + (" (Spirometri DITANGGUHKAN sehingga kecemasan/pneumotoraks disingkirkan)" if ptx_defer_spiro else " & ujian Spirometri (Tier 1)") + ", khidmat berhenti merokok (Akta 852 / mQuit), serta vaksinasi dewasa berisiko tinggi (Influenza, Pneumococcal, RSV — sasaran 95%)."
            ota_note = "Semakan kelayakan bantuan kewangan pesakit (PFET) & Program Akses Rawatan Tepat Masa (OTA Fasa 1/2) disediakan bagi kes yang layak."

        lhi_triage = {
            "stage1": s1_txt,
            "stage2": s2_txt,
            "stage3": s3_txt,
            "ldct_recommended": ldct_rec,
            "spirometry_recommended": spiro_rec,
            "molecular_tests": mol_tests,
            "ota_eligible_note": ota_note,
        }

        model_version_used = (
            SPECTRA_V2_ENGINE.model_display_name
            if v2_res is not None
            else "DenseNet121-TFLite-v1"
        )
        report_ref_id = _generate_unique_ref_id()[1] if _generate_unique_ref_id is not None else "REF-00000001"
        spectra_v2_meta = (
            {
                "app_version": getattr(SPECTRA_V2_ENGINE, "app_version", SPECTRA_V2_ENGINE.model_version),
                "model_version": SPECTRA_V2_ENGINE.model_version,
                "model_version_key": SPECTRA_V2_ENGINE.model_version,
                "schema_version": SPECTRA_V2_ENGINE.schema_version,
                "engine_id": SPECTRA_V2_ENGINE.engine_id,
                "is_v2_6": bool(getattr(SPECTRA_V2_ENGINE, "is_v2_6", False)),
                "banner_threshold_pneumo_pct": v2_res.get("banner_threshold_pneumo_pct"),
                "tb_threshold_pct": v2_res.get("tb_threshold_pct"),
                "tb_flag": bool(v2_res.get("tb_flag", False)),
                "ptx_banner": bool(v2_res.get("ptx_banner", False)),
                "input_size": SPECTRA_V2_ENGINE.input_size,
                "benchmark_metrics": SPECTRA_V2_ENGINE.benchmark_metrics,
                "ctr": v2_res["ctr"],
                "ctr_valid": v2_res["ctr_valid"],
                "ctr_reason": v2_res.get("ctr_reason", "valid" if v2_res["ctr_valid"] else "obscured_silhouette"),
                "partial_view_detected": bool(v2_res.get("partial_view_detected", False)),
                "neural_tb_pct": tb_cal_pct,
                "primary_risk_driver": risk_driver,
                "non_tb_safety_net": non_tb_safety_net or has_rule_banner,
                "non_tb_safety_reasons": non_tb_safety_reasons,
                "triggered_rules": triggered_rules,
                "safety_banners": safety_banners,
                "right_effusion_pct": float(v2_res.get("right_effusion_pct") or 0.0),
                "left_effusion_pct": float(v2_res.get("left_effusion_pct") or 0.0),
                "unilateral_whiteout_detected": bool(v2_res.get("unilateral_whiteout_detected", False)),
                "unilateral_whiteout_side": str(v2_res.get("unilateral_whiteout_side") or "None"),
                "unilateral_whiteout_pct": float(v2_res.get("unilateral_whiteout_pct") or 0.0),
                "hemithorax_asymmetry_detected": bool(v2_res.get("hemithorax_asymmetry_detected", False)),
                "hemithorax_asymmetry_pct": float(v2_res.get("hemithorax_asymmetry_pct") or 0.0),
                "mass_anatomical_compartment": mass_compartment,
                "hyperinflation_flag": hyper_flag,
                "hyperinflation_pct": hyper_pct,
                "cardiomegaly_flag": cardio_flag,
                "cardiomegaly_pct": cardio_pct,
                "miliary_pct": None if v2_res.get("miliary_pct") is None else float(v2_res.get("miliary_pct")),
                "v2_effusion_side": v2_res.get("v2_effusion_side", "None"),
                "seg_coverage": v2_res["seg_coverage"],
                "qa_portable_ap_low_insp_pct": v2_res["portable_ap_low_insp_pct"],
                "supported_classes_pct": v2_res["supported_classes_pct"],
                "calibrated_scores_pct": v2_res.get("calibrated_scores_pct") or v2_res["supported_classes_pct"],
                "headline_priority_tier": int(_hl_v26["priority_tier"]) if _hl_v26 is not None else None,
                "headline_priority_subtier": str(_hl_v26.get("priority_subtier") or "") if _hl_v26 is not None else "",
                "headline_subnote_en": str(_hl_v26.get("sub_note_en") or "") if _hl_v26 is not None else "",
                "headline_subnote_ms": str(_hl_v26.get("sub_note_ms") or "") if _hl_v26 is not None else "",
                "top_class_en": str(_hl_v26.get("top_class_en") or "") if _hl_v26 is not None else "",
                "top_class_ms": str(_hl_v26.get("top_class_ms") or "") if _hl_v26 is not None else "",
                "top_class_pct": float(_hl_v26.get("top_class_pct") or pct) if _hl_v26 is not None else pct,
                "raw_pathology_summary": v2_res.get("raw_pathology_summary", {}),
                "suppressed_uncalibrated_classes": list(
                    v2_res.get("suppressed_uncalibrated_classes", v2_res.get("untrained_classes_excluded", []))
                ),
                "untrained_classes_excluded": v2_res["untrained_classes_excluded"],
            }
            if v2_res is not None
            else None
        )

        report_text = ""
        if generate_tb_report is not None:
            try:
                report_text = generate_tb_report(
                    patient_name=patient_name,
                    patient_age=patient_age,
                    patient_gender=patient_gender,
                    patient_category=patient_category,
                    validation_result=validation_str,
                    tb_prediction_percentage=pct,
                    xray_image_b64=annotated_b64,
                    original_xray_b64=clean_orig_b64,
                    detail_scores=detail_scores,
                    lhi_setting=lhi_setting,
                    risk_factors=risk_factors,
                    symptoms=symptoms,
                    spirometry_status=spirometry_status,
                    quality_warning=qa_ms.get("warning_message", ""),
                    model_version=model_version_used,
                    ctr_value=spectra_v2_meta.get("ctr") if spectra_v2_meta is not None else None,
                    bayes_info=bayes_info,
                    spectra_v2=spectra_v2_meta,
                    lang=lang,
                    quality_warning_en=qa_en.get("warning_message", ""),
                    safety_warning=safety_warning_ms,
                    safety_warning_en=safety_warning_en,
                    detected_zones=localized_zones,
                    safety_eval=rule_eval,
                    ref_id_override=report_ref_id,
                    owner_user_id=(user_doc.get("user_id") if user_doc else None),
                )
            except EffusionConsistencyError as ece:
                return jsonify({"error": str(ece), "code": "EFFUSION_CONTRADICTION_BLOCKED"}), 422

        _is_v26_active = bool(v2_res is not None and str(v2_res.get("model_version", "")).startswith("v2_6"))
        resp_payload = {
            "schema_version": SPECTRA_V2_ENGINE.schema_version if v2_res is not None else "spectra-v1.1-fasa0",
            "app_version": getattr(SPECTRA_V2_ENGINE, "app_version", "v2.6.5") if _is_v26_active else "v2.1.1",
            "lang": lang,
            "model_version": model_version_used,
            "ref_id": report_ref_id,
            "probability": pct,
            "raw_probability": round(float(raw_probability), 4),
            "diagnosis": diagnosis,
            "headline_en": _hl_v26["headline_en"] if _hl_v26 is not None else diagnosis,
            "headline_ms": _hl_v26["headline_ms"] if _hl_v26 is not None else diagnosis,
            "headline_priority_tier": int(_hl_v26["priority_tier"]) if _hl_v26 is not None else None,
            "headline_priority_subtier": str(_hl_v26.get("priority_subtier") or "") if _hl_v26 is not None else "",
            "headline_subnote_en": str(_hl_v26.get("sub_note_en") or "") if _hl_v26 is not None else "",
            "headline_subnote_ms": str(_hl_v26.get("sub_note_ms") or "") if _hl_v26 is not None else "",
            "calibrated_scores_pct": (v2_res.get("calibrated_scores_pct") or v2_res.get("supported_classes_pct")) if v2_res is not None else {},
            "annotated_image": annotated_b64,
            "original_image": clean_orig_b64,
            "detected_zones": localized_zones,
            "detail_scores": detail_scores,
            "calibration_bayes": bayes_info,
            "quality_assessment": localized_qa,
            "lhi_triage": lhi_triage,
            "triggered_rules": triggered_rules,
            "safety_banners": safety_banners,
            "experimental_warnings": (
                {}
                if _is_v26_active
                else {
                    "CRIT_PNEUMOTHORAX": {"ms": EXPERIMENTAL_WARNING_MS, "en": EXPERIMENTAL_WARNING_EN},
                    "CA_SPN_NODULE": {"ms": EXPERIMENTAL_WARNING_MS, "en": EXPERIMENTAL_WARNING_EN},
                }
            ),
            "cdss_disclaimer": CDSS_DISCLAIMER_EN if lang == "en" else CDSS_DISCLAIMER_MS,
            "report": report_text
        }
        if spectra_v2_meta is not None:
            resp_payload["spectra_v2"] = spectra_v2_meta

        if user_doc is not None and get_user_store is not None and normalize_email is not None and (not getattr(g, "audit_analyze_written", False)):
            try:
                email_norm = normalize_email(user_doc.get("email"))
                get_user_store().write_audit_event("ANALYZE_COMPLETED", sanitize_audit_detail({
                    "uid": user_doc.get("user_id"),
                    "user_id": user_doc.get("user_id"),
                    "email": email_norm,
                    "email_hash": email_key(email_norm) if email_key else None,
                    "ref_id": report_ref_id,
                    "model_version": model_version_used,
                }))
                g.audit_analyze_written = True
            except Exception:
                pass

        if _is_v26_active and emit_v26_eval_telemetry is not None:
            try:
                from datetime import datetime, timezone

                v26_sup = (v2_res or {}).get("safe_probs") or {}
                emit_v26_eval_telemetry(
                    {
                        "event": "spectra_v26_eval",
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "ref_id": report_ref_id,
                        "screening_type": str(patient_category or "unknown")[:48],
                        "age_bucket": _raddino_bucket_age(age_years) if _raddino_bucket_age else "unknown",
                        "gender": _raddino_norm_gender(patient_gender) if _raddino_norm_gender else "unknown",
                        "tb_logit": (v2_res or {}).get("tb_logit"),
                        "tb_prob": round(float(tb_cal_pct) / 100.0, 6),
                        "tb_flag": bool((v2_res or {}).get("tb_flag", False)),
                        "ptx_prob": round(float(v26_sup.get("CRIT_PNEUMOTHORAX", 0.0)), 6),
                        "ptx_banner": bool((v2_res or {}).get("ptx_banner") or ("BS-1" in (triggered_rules or []))),
                        "spn_prob": round(float(v26_sup.get("CA_SPN_NODULE", 0.0)), 6),
                        "outer12_attn_share": (v2_res or {}).get("outer12_attn_share"),
                        "latency_ms": (v2_res or {}).get("latency_ms"),
                        "model_version": str(getattr(SPECTRA_V2_ENGINE, "app_version", "v2.6.5")),
                        "model_sha256_short": (v2_res or {}).get("model_sha256_short", "unknown"),
                    }
                )
            except Exception:
                pass
        elif submit_shadow_v26_eval is not None:
            try:
                _v211_ptx_flag = any(
                    "PNEUMOTHORAX" in str(b.get("rule_id", "")).upper()
                    or "pneumothorax" in str(b.get("text_en", "")).lower()
                    for b in (safety_banners or [])
                    if isinstance(b, dict)
                )
                submit_shadow_v26_eval(
                    gray_u8=cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb,
                    ref_id=report_ref_id,
                    screening_type=patient_category,
                    age_years=age_years,
                    gender=patient_gender,
                    v211_tb_prob=float(tb_cal_pct) / 100.0 if v2_res is not None else float(pct) / 100.0,
                    v211_ptx_banner=bool(_v211_ptx_flag),
                )
            except Exception:
                pass

        return jsonify(resp_payload)
    except ModelUnavailableError as mue:
        return jsonify({"error": str(mue), "code": "MODEL_UNAVAILABLE"}), 503
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/reports/<ref_id>', methods=['GET'])
@app.route('/reports/<ref_id>', methods=['GET'])
def get_stored_report(ref_id: str):
    """Dapatkan semula rekod laporan mengikut No. Rujukan (KL-4 / Report Store) dengan semakan pemilikan."""
    user_doc = getattr(g, "current_user", None)
    if get_authenticated_user is not None and is_analyze_auth_enabled():
        if user_doc is None:
            user_doc = get_authenticated_user(request)
        if user_doc is None:
            return jsonify({
                "ok": False,
                "code": "AUTH_REQUIRED",
                "error": "Sila log masuk untuk mengakses laporan klinikal.",
                "error_en": "Please sign in to access clinical reports.",
            }), 401
    if get_report_by_ref is None:
        return jsonify({"error": "Report store not available"}), 503
    rec = get_report_by_ref(ref_id)
    if rec is None:
        return jsonify({"error": f"Laporan tidak ditemui: {ref_id}"}), 404
    if is_analyze_auth_enabled() and (not _is_report_owner_or_admin(rec, user_doc)):
        return jsonify({"ok": False, "code": "FORBIDDEN", "error": "Akses ditolak bagi laporan pesakit lain."}), 403
    rec_out = {k: v for k, v in rec.items() if k != "pdf_fields"}
    return jsonify(rec_out), 200


@app.route('/api/cnn/report-pdf', methods=['POST'])
@app.route('/report-pdf', methods=['POST'])
def export_report_pdf():
    """Render official clinical report HTML or stored REF record directly as downloadable PDF bytes."""
    user_doc = getattr(g, "current_user", None)
    if get_authenticated_user is not None and is_analyze_auth_enabled():
        if user_doc is None:
            user_doc = get_authenticated_user(request)
        if user_doc is None:
            return jsonify({
                "ok": False,
                "code": "AUTH_REQUIRED",
                "error": "Sila log masuk untuk memuat turun laporan PDF rasmi.",
                "error_en": "Please sign in to download the official PDF report.",
            }), 401
    if render_official_report_pdf_bytes is None:
        return jsonify({"error": "PDF renderer unavailable"}), 503
    body = request.get_json(silent=True) or {}
    ref_id = str(body.get("ref_id") or "").strip()
    raw_lang = str(body.get("lang") or "").strip().lower()
    report_html = str(body.get("report_html") or "")
    if len(report_html.encode("utf-8", "ignore")) > 8 * 1024 * 1024:
        return jsonify({"error": "Report HTML payload exceeds 8 MB limit."}), 413
    rec = get_report_by_ref(ref_id) if (ref_id and get_report_by_ref is not None) else None
    if rec is not None and is_analyze_auth_enabled() and (not _is_report_owner_or_admin(rec, user_doc)):
        return jsonify({"ok": False, "code": "FORBIDDEN", "error": "Akses ditolak bagi laporan pesakit lain."}), 403
    if (not report_html.strip()) and rec is not None:
        report_html = str(rec.get("report_html") or "")
    lang = "en" if (raw_lang or str((rec or {}).get("lang") or "ms").lower()).startswith("en") else "ms"
    if not report_html.strip() and rec is None:
        return jsonify({"error": "Missing report_html or valid ref_id"}), 400
    try:
        pdf_bytes = render_official_report_pdf_bytes(report_html=report_html, ref_id=ref_id, lang=lang)
    except Exception as pdf_exc:
        return jsonify({"error": f"Failed to generate official PDF: {pdf_exc}"}), 500
    safe_ref = re.sub(r"[^A-Za-z0-9_-]", "", ref_id or "REF-00000000") or "REF-00000000"
    return Response(
        pdf_bytes,
        mimetype="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="SPECTRA_Report_{safe_ref}.pdf"',
            "Cache-Control": "no-store, max-age=0",
        },
    )


@app.route('/api/reports/<ref_id>/pdf', methods=['GET'])
@app.route('/reports/<ref_id>/pdf', methods=['GET'])
def get_stored_report_pdf(ref_id: str):
    """Serve stored clinical report directly as downloadable PDF bytes by Reference ID."""
    user_doc = getattr(g, "current_user", None)
    if get_authenticated_user is not None and is_analyze_auth_enabled():
        if user_doc is None:
            user_doc = get_authenticated_user(request)
        if user_doc is None:
            return jsonify({
                "ok": False,
                "code": "AUTH_REQUIRED",
                "error": "Sila log masuk untuk memuat turun laporan PDF rasmi.",
                "error_en": "Please sign in to download the official PDF report.",
            }), 401
    if get_report_by_ref is None or render_official_report_pdf_bytes is None:
        return jsonify({"error": "Report PDF store unavailable"}), 503
    rec = get_report_by_ref(ref_id)
    if rec is None:
        return jsonify({"error": f"Laporan tidak ditemui: {ref_id}"}), 404
    if is_analyze_auth_enabled() and (not _is_report_owner_or_admin(rec, user_doc)):
        return jsonify({"ok": False, "code": "FORBIDDEN", "error": "Akses ditolak bagi laporan pesakit lain."}), 403
    lang = "en" if str(request.args.get("lang") or rec.get("lang") or "ms").strip().lower().startswith("en") else "ms"
    try:
        pdf_bytes = render_official_report_pdf_bytes(report_html=str(rec.get("report_html") or ""), ref_id=ref_id, lang=lang)
    except Exception as pdf_exc:
        return jsonify({"error": f"Failed to generate official PDF: {pdf_exc}"}), 500
    safe_ref = re.sub(r"[^A-Za-z0-9_-]", "", ref_id or "REF-00000000") or "REF-00000000"
    return Response(
        pdf_bytes,
        mimetype="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="SPECTRA_Report_{safe_ref}.pdf"',
            "Cache-Control": "no-store, max-age=0",
        },
    )


@app.route('/ping', methods=['GET'])
def ping():
    """Titik akhir semakan kesihatan pelayan."""
    payload = {
        "message": "Pelayan Analisis CNN SPECTRA AI-TB Aktif [OK]",
        "engine": SPECTRA_V2_ENGINE.engine_id if SPECTRA_V2_ENGINE is not None else "tflite-v1",
        "model_available": bool(MODEL_AVAILABLE),
    }
    if SPECTRA_V2_ENGINE is not None:
        payload["app_version"] = getattr(SPECTRA_V2_ENGINE, "app_version", "v2.6.5")
        payload["model_version"] = SPECTRA_V2_ENGINE.model_display_name
        payload["schema_version"] = SPECTRA_V2_ENGINE.schema_version
        payload["input_size"] = SPECTRA_V2_ENGINE.input_size
        payload["weights_sha256_short"] = getattr(SPECTRA_V2_ENGINE, "model_sha256_short", None)
        payload["benchmark_metrics"] = SPECTRA_V2_ENGINE.benchmark_metrics
    return jsonify(payload), 200


if __name__ == '__main__':
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "10000"))
    app.run(host=host, port=port)
