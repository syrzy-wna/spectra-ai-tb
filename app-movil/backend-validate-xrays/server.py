from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import base64
from io import BytesIO

import numpy as np
import torch
import clip
from PIL import Image, ImageOps, UnidentifiedImageError

# Sokongan fail DICOM
import pydicom
from pydicom.pixel_data_handlers.util import apply_voi_lut

app = Flask(__name__)
CORS(app)

# Konfigurasi imej
MAX_IMAGE_BYTES = 50 * 1024 * 1024  # Had maksimum 50 MB (termasuk fail DICOM)
SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "GIF", "TIFF"}

# Pemilihan peranti (gunakan GPU jika tersedia, jika tidak gunakan CPU)
device = "cuda" if torch.cuda.is_available() else "cpu"

# Muatkan model CLIP dan fungsi prapemprosesan
model, preprocess = clip.load("ViT-B/32", device=device)

# Label pengelasan bagi model CLIP (kekalkan dalam Bahasa Inggeris kerana CLIP dilatih dalam Bahasa Inggeris)
labels = [
    "a chest X-ray image",
    "a cartoon of lungs",
    "a drawing of a chest X-ray",
    "a CT scan image",
    "a diagram of the respiratory system",
    "a landscape photo",
    "a selfie",
    "a dog photo"
]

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
    """
    Mengesahkan secara heuristik sama ada penimbal bait ialah fail DICOM.
    """
    if len(buf) > 132 and buf[128:132] == b"DICM":
        return True
    try:
        ds = pydicom.dcmread(BytesIO(buf), stop_before_pixels=True, force=True)
        return bool(ds.file_meta) or ("SOPClassUID" in ds)
    except Exception:
        return False


def _dicom_bytes_to_png_b64(buf: bytes) -> str:
    """
    Menukar bait DICOM kepada Data URL PNG skala kelabu (Base64).
    """
    ds = pydicom.dcmread(BytesIO(buf), force=True)
    arr = ds.pixel_array

    try:
        arr = apply_voi_lut(arr, ds)
    except Exception:
        pass

    if arr.ndim == 3:
        arr = arr[arr.shape[0] // 2]

    if getattr(ds, "PhotometricInterpretation", "").upper() == "MONOCHROME1":
        arr = np.max(arr) - arr

    # Normalisasi kepada 8-bit
    arr = arr.astype(np.float32)
    vmin, vmax = float(np.min(arr)), float(np.max(arr))
    if vmax > vmin:
        arr = (arr - vmin) / (vmax - vmin)
    else:
        arr = np.zeros_like(arr, dtype=np.float32)
    arr8 = (arr * 255.0).clip(0, 255).astype(np.uint8)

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
    """
    Memuatkan fail DICOM daripada bait dan mengembalikan imej PIL RGB untuk model CLIP.
    """
    ds = pydicom.dcmread(BytesIO(buf), force=True)
    arr = ds.pixel_array

    try:
        arr = apply_voi_lut(arr, ds)
    except Exception:
        pass

    photometric = getattr(ds, "PhotometricInterpretation", "").upper()
    if photometric == "MONOCHROME1":
        arr = np.max(arr) - arr

    if arr.ndim == 3:
        arr = arr[0]

    arr = arr.astype(np.float32)
    vmin, vmax = float(np.min(arr)), float(np.max(arr))
    if vmax > vmin:
        arr = (arr - vmin) / (vmax - vmin)
    else:
        arr = np.zeros_like(arr, dtype=np.float32)
    arr = (arr * 255.0).clip(0, 255).astype(np.uint8)

    pil_img = Image.fromarray(arr, mode="L").convert("RGB")
    return pil_img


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


@app.route("/validate-xray", methods=["POST"])
def validate_xray():
    """
    Mengesahkan sama ada imej base64 ialah radiograf dada (X-Ray dada) menggunakan model CLIP.
    """
    try:
        data = request.get_json(silent=True) or {}
        img_b64 = data.get("image")

        if not img_b64:
            return jsonify({"error": "Tiada imej base64 dibekalkan."}), 400

        try:
            img = decode_base64_image(img_b64)
        except ValueError as ve:
            return jsonify({"error": str(ve)}), 415

        img_tensor = preprocess(img).unsqueeze(0).to(device)

        with torch.no_grad():
            model.eval()
            img_features = model.encode_image(img_tensor)
            img_features = img_features / img_features.norm(dim=-1, keepdim=True)
            text_feats = text_features

            logit_scale = model.logit_scale.exp()
            logits = (logit_scale * (img_features @ text_feats.T)).squeeze(0)
            probs = logits.softmax(dim=0).cpu().numpy()

        result = {label: float(p) for label, p in zip(labels, probs)}
        score = result["a chest X-ray image"]
        top_label = labels[int(probs.argmax())]

        return jsonify({
            "is_xray": bool(score >= 0.80),
            "score": float(score),
            "top_label": top_label,
            "all_probs": result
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
