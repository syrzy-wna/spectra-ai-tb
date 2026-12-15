from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import sys
import threading
import base64
from io import BytesIO

import numpy as np
import torch
import clip
from PIL import Image, ImageOps, UnidentifiedImageError

APP_MOVIL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if APP_MOVIL_DIR not in sys.path:
    sys.path.insert(0, APP_MOVIL_DIR)

from dicom_utils import (  # noqa: E402
    decode_dicom_to_gray_u8,
    decode_dicom_to_rgb_u8,
    extract_dicom_chest_metadata,
    is_chest_dicom_metadata,
    is_dicom_bytes,
    is_non_chest_dicom_metadata,
)

app = Flask(__name__)
CORS(app)

# Konfigurasi imej
MAX_IMAGE_BYTES = 50 * 1024 * 1024  # Had maksimum 50 MB (termasuk fail DICOM)
SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "GIF", "TIFF"}

# Pemilihan peranti (gunakan GPU jika tersedia, jika tidak gunakan CPU)
device = "cuda" if torch.cuda.is_available() else "cpu"
_CLIP_LOCK = threading.Lock()

# Muatkan model CLIP dan fungsi prapemprosesan
model, preprocess = clip.load("ViT-B/32", device=device)
model.eval()

# Prompt CLIP dioptimumkan untuk meliputi CXR efusi/white-out/pediatrik sambil menyingkirkan X-Ray tulang bukan dada & gambar bukan perubatan
_CHEST_LABELS = [
    "a medical chest X-ray radiograph showing lungs ribs and heart",
    "a clinical portable or pediatric chest X-ray with lung opacification or pleural effusion",
]
_NON_CHEST_LABELS = [
    "an X-ray of a hand foot knee spine skull pelvis or limb bone",
    "a dental X-ray or abdominal X-ray",
    "a cartoon drawing or illustration of lungs",
    "a medical CT scan or MRI slice",
    "a normal camera photo of a person landscape document or object",
]
labels = _CHEST_LABELS + _NON_CHEST_LABELS

# Tokenisasi dan dapatkan pembenaman teks ternormal
with torch.no_grad():
    text_tokens = clip.tokenize(labels).to(device)
    text_features = model.encode_text(text_tokens)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)


def _strip_data_url(b64_str: str) -> str:
    """
    Membuang awalan 'data:<mime>;base64,' daripada rentetan Base64 jika wujud.
    """
    if b64_str.startswith("data:"):
        try:
            return b64_str.split(",", 1)[1]
        except ValueError:
            return b64_str
    return b64_str


def _safe_b64decode(b64_str: str) -> bytes:
    """
    Menyahkod rentetan Base64 secara kukuh:
    - Membuang ruang kosong dan baris baharu
    - Menerima URL data (membuang pengepala)
    - Membetulkan padding yang hilang secara automatik
    """
    s = b64_str.strip().replace("\n", "").replace("\r", "")
    if s.startswith("data:"):
        s = s.split(",", 1)[1]
    missing = (-len(s)) % 4
    if missing:
        s += "=" * missing
    return base64.b64decode(s, validate=False)


def _is_dicom_bytes(buf: bytes) -> bool:
    """Mengesahkan secara heuristik sama ada penimbal bait ialah fail DICOM."""
    return is_dicom_bytes(buf)


def _dicom_bytes_to_png_b64(buf: bytes) -> str:
    """Menukar bait DICOM kepada Data URL PNG skala kelabu (Base64)."""
    arr8, _ = decode_dicom_to_gray_u8(buf)
    img = Image.fromarray(arr8, mode="L")
    out = BytesIO()
    img.save(out, format="PNG")
    b64 = base64.b64encode(out.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _raster_bytes_to_png_b64(buf: bytes) -> str:
    """
    Menukar bait imej raster kepada Data URL PNG (Base64).
    Menyokong imej PNG, JPEG, TIFF (termasuk 16-bit), BMP, WEBP, dan GIF.
    """
    img = Image.open(BytesIO(buf))
    if img.mode.startswith("I;16") or img.mode == "I":
        arr16 = np.array(img, dtype=np.uint16)
        maxv = int(arr16.max()) if arr16.size > 0 else 0
        if maxv > 0:
            arr8 = (arr16.astype(np.float32) / maxv * 255.0).clip(0, 255).astype(np.uint8)
        else:
            arr8 = np.zeros_like(arr16, dtype=np.uint8)
        img = Image.fromarray(arr8, mode="L")
    out = BytesIO()
    img.save(out, format="PNG")
    b64 = base64.b64encode(out.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _dicom_to_pil(buf: bytes) -> Image.Image:
    """Memuatkan fail DICOM daripada bait dan mengembalikan imej PIL RGB untuk model CLIP."""
    rgb = decode_dicom_to_rgb_u8(buf)
    return Image.fromarray(rgb, mode="RGB")


def decode_base64_image(img_b64: str) -> Image.Image:
    """
    Menyahkod imej base64 (DICOM, PNG, JPEG, TIFF, BMP, WEBP, GIF)
    dan mengembalikannya sebagai objek PIL RGB.
    """
    try:
        img_bytes = _safe_b64decode(img_b64)
    except Exception:
        raise ValueError("Pengekodan base64 tidak sah.")

    if len(img_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Saiz imej melebihi had maksimum (50 MB).")

    # Fail DICOM
    if _is_dicom_bytes(img_bytes):
        try:
            return _dicom_to_pil(img_bytes)
        except Exception:
            raise ValueError("Fail DICOM tidak disokong atau rosak.")

    # Fail imej raster (PNG/JPEG/TIFF/dll.)
    try:
        img = Image.open(BytesIO(img_bytes))
    except UnidentifiedImageError:
        raise ValueError("Fail imej tidak disokong atau rosak.")

    fmt = (img.format or "").upper()
    if fmt not in SUPPORTED_FORMATS:
        raise ValueError(f"Format imej tidak disokong: {fmt or 'TIDAK DIKETAHUI'}")

    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass

    if img.mode != "RGB":
        if img.mode.startswith("I;16"):
            arr = np.array(img, dtype=np.uint16)
            arr = (
                (arr.astype(np.float32) / arr.max() * 255.0).clip(0, 255).astype(np.uint8)
                if arr.max() > 0
                else arr.astype(np.uint8)
            )
            img = Image.fromarray(arr, mode="L").convert("RGB")
        else:
            img = img.convert("RGB")

    return img


@app.route("/ping", methods=["GET"])
def ping():
    """
    Titik akhir semakan kesihatan pelayan pengesahan X-Ray.
    """
    return jsonify({"message": "Pelayan Pengesahan X-Ray SPECTRA Aktif [OK]"}), 200


def _score_clip_cxr(img_pil: Image.Image) -> tuple[float, np.ndarray]:
    img_tensor = preprocess(img_pil).unsqueeze(0).to(device)
    with _CLIP_LOCK, torch.no_grad():
        img_features = model.encode_image(img_tensor)
        img_features = img_features / img_features.norm(dim=-1, keepdim=True)
        logit_scale = model.logit_scale.exp()
        logits = (logit_scale * (img_features @ text_features.T)).squeeze(0)
        probs = logits.softmax(dim=0).cpu().numpy()
    chest_score = float(np.sum(probs[: len(_CHEST_LABELS)]))
    return chest_score, probs


@app.route("/validate-xray", methods=["POST"])
def validate_xray():
    """
    Mengesahkan sama ada imej base64 ialah radiograf dada (X-Ray dada) menggunakan metadata DICOM + model CLIP.
    Menyokong foto terbalik MONOCHROME1 & white-out tanpa menyekat kes kecemasan secara palsu.
    """
    try:
        data = request.get_json(silent=True) or {}
        img_b64 = data.get("image")

        if not img_b64:
            return jsonify({"error": "Tiada imej base64 dibekalkan."}), 400

        try:
            raw_bytes = _safe_b64decode(img_b64)
        except Exception:
            return jsonify({"error": "Pengekodan base64 tidak sah."}), 415

        if len(raw_bytes) > MAX_IMAGE_BYTES:
            return jsonify({"error": "Saiz imej melebihi had maksimum (50 MB)."}), 413

        dicom_meta = extract_dicom_chest_metadata(raw_bytes) if is_dicom_bytes(raw_bytes) else {}
        if is_non_chest_dicom_metadata(dicom_meta):
            reason_tok = dicom_meta.get("body_part") or dicom_meta.get("modality") or "non-chest"
            return jsonify({
                "is_xray": False,
                "score": 0.0,
                "top_label": f"non-chest dicom ({reason_tok})",
                "uncertain_qa": False,
                "all_probs": {"dicom_non_chest_metadata": 1.0},
            })
        if is_chest_dicom_metadata(dicom_meta):
            # Decode check so corrupted pixel arrays still return 415 instead of passing silently
            try:
                _ = _dicom_to_pil(raw_bytes)
            except Exception:
                return jsonify({"error": "Fail DICOM tidak disokong atau rosak."}), 415
            return jsonify({
                "is_xray": True,
                "score": 0.99,
                "top_label": "dicom chest radiograph",
                "uncertain_qa": False,
                "all_probs": {"dicom_chest_metadata": 0.99},
            })

        try:
            img = decode_base64_image(img_b64)
        except ValueError as ve:
            return jsonify({"error": str(ve)}), 415

        score_orig, probs_orig = _score_clip_cxr(img)
        score = score_orig
        probs = probs_orig
        # Never invert MONOCHROME2 DICOM pixels (polarity already normalized; avoids non-chest false positives)
        allow_invert = str(dicom_meta.get("photometric") or "").upper() != "MONOCHROME2"
        if allow_invert and score_orig < 0.72:
            try:
                inv_img = ImageOps.invert(img.convert("RGB"))
                score_inv, probs_inv = _score_clip_cxr(inv_img)
                if score_inv > score_orig:
                    score, probs = score_inv, probs_inv
            except Exception:
                pass

        result = {label: float(p) for label, p in zip(labels, probs)}
        top_label = labels[int(probs.argmax())]
        # Allow borderline severe white-out / pediatric CXRs (0.50-0.68) with soft QA warning rather than hard block
        is_xray = bool(score >= 0.50)
        uncertain_qa = bool(0.50 <= score < 0.68)

        return jsonify({
            "is_xray": is_xray,
            "score": float(score),
            "top_label": top_label,
            "uncertain_qa": uncertain_qa,
            "all_probs": result,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/preview-image", methods=["POST"])
def preview_image():
    """
    Menukar imej base64 (DICOM atau raster) kepada pratonton PNG (Data URL).
    """
    try:
        data = request.get_json(silent=True) or {}
        img_b64 = data.get("image")
        if not img_b64:
            return jsonify({"error": "Tiada imej base64 dibekalkan."}), 400

        buf = _safe_b64decode(img_b64)
        if len(buf) > MAX_IMAGE_BYTES:
            return jsonify({"error": "Saiz imej melebihi had maksimum (50 MB)."}), 413

        if _is_dicom_bytes(buf):
            data_url = _dicom_bytes_to_png_b64(buf)
        else:
            data_url = _raster_bytes_to_png_b64(buf)

        return jsonify({"data_url": data_url})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "5002"))
    app.run(host=host, port=port)
