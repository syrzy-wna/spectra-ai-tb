"""
test_pipeline.py

Menguji keseluruhan aliran kerja (pipeline) analisis X-Ray SPECTRA AI-TB:
  1. Semak status kesihatan semua pelayan backend (/ping)
  2. Sahkan imej ujian menggunakan model CLIP (port 5002)
  3. Analisis imej ujian menggunakan model CNN & jana laporan (port 10000)
  4. Dapatkan cadangan klinikal daripada Pembantu AI (port 5001)
  5. Simpan laporan HTML rasmi yang dijana

Penggunaan:
    python test_pipeline.py [laluan_ke_imej_xray]

Jika tiada imej diberikan, imej ujian sintetik (gambar kelabu 224x224) akan digunakan.
"""

import sys
import os
import base64
import json
import urllib.request
import urllib.error

# ── Konfigurasi Pelayan ────────────────────────────────────────
CHAT_URL     = os.getenv("CHAT_URL", "http://localhost:5001")
VALIDATE_URL = os.getenv("VALIDATE_URL", "http://localhost:5002")
CNN_URL      = os.getenv("CNN_URL", "http://localhost:10000")
TIMEOUT_S    = 30


# ── Fungsi Pembantu ────────────────────────────────────────────
def _post(url: str, payload: dict) -> dict:
    """Hantar permintaan POST JSON dan kembalikan kamus respons."""
    body = json.dumps(payload).encode("utf-8")
    req  = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get(url: str) -> dict:
    """Hantar permintaan GET dan kembalikan kamus respons."""
    with urllib.request.urlopen(url, timeout=TIMEOUT_S) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _to_b64(path: str) -> str:
    """Baca fail imej dan tukarkan kepada rentetan base64 (tanpa awalan data URL)."""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def _synthetic_xray_b64() -> str:
    """Jana imej PNG 224x224 kelabu sintetik untuk tujuan ujian aliran kerja."""
    from PIL import Image, ImageDraw
    import io
    img = Image.new("L", (224, 224), color=128)
    draw = ImageDraw.Draw(img)
    for y in range(40, 200, 25):
        draw.ellipse([(20, y), (204, y + 15)], outline=200, width=2)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _section(title: str):
    print("\n" + "=" * 58)
    print("  " + title)
    print("=" * 58)


# ── Aliran Kerja Utama ─────────────────────────────────────────
def main():
    image_path = sys.argv[1] if len(sys.argv) > 1 else None

    # 1) Muat naik imej ujian
    _section("1. Memuatkan Imej Ujian")
    if image_path:
        if not os.path.isfile(image_path):
            print("[RALAT] Fail tidak ditemui: " + image_path)
            sys.exit(1)
        b64_image = _to_b64(image_path)
        print("[OK] Imej dimuatkan: {} ({:,} bait)".format(image_path, os.path.getsize(image_path)))
    else:
        print("[MAKLUMAN] Tiada fail diberikan -- menggunakan imej sintetik 224x224")
        b64_image = _synthetic_xray_b64()
        print("[OK] Imej sintetik berjaya dijana")

    # 2) Semak status kesihatan semua backend
    _section("2. Semakan Status Kesihatan Pelayan Backend")
    for name, base_url in [
        ("Pengesahan X-Ray (CLIP)", VALIDATE_URL),
        ("Analisis CNN (TFLite)", CNN_URL),
        ("Pembantu Klinikal AI (RAG)", CHAT_URL),
    ]:
        try:
            r = _get(base_url + "/ping")
            print("[OK] {}: {}".format(name, r.get("message", "Aktif")))
        except Exception as e:
            print("[RALAT] {} ({}): {}".format(name, base_url, e))
            print("        Pastikan semua pelayan sedang berjalan menggunakan start_all.bat")
            sys.exit(1)

    # 3) Pengesahan imej X-Ray (CLIP)
    _section("3. Pengesahan Imej X-Ray Dada (Port 5002)")
    try:
        validate_resp = _post(VALIDATE_URL + "/validate-xray", {"image": b64_image})
        is_xray  = validate_resp.get("is_xray", False)
        score    = validate_resp.get("score", 0)
        top_lbl  = validate_resp.get("top_label", "?")
        print("   Adakah X-Ray : {}".format(is_xray))
        print("   Skor CLIP    : {:.4f}".format(score))
        print("   Label Utama  : {}".format(top_lbl))
        if not is_xray:
            print("[AMARAN] Imej ini tidak dikenali sebagai X-Ray dada. Ujian diteruskan untuk pengesahan sistem.")
        else:
            print("[OK] Imej disahkan sebagai X-Ray dada")
    except Exception as e:
        print("[RALAT] Ralat semasa pengesahan imej: {}".format(e))
        sys.exit(1)

    # 4) Analisis CNN + Penjanaan Laporan
    _section("4. Analisis CNN + Penjanaan Laporan Rasmi (Port 10000)")
    try:
        cnn_payload = {
            "image": b64_image,
            "xray_image_b64": "data:image/png;base64," + b64_image,
            "patient_name": "Pesakit Ujian",
            "patient_id": "900101-11-5231",
            "patient_age": "36",
            "patient_gender": "Lelaki",
            "patient_category": "Saringan Kontak",
        }
        cnn_resp = _post(CNN_URL + "/analyze-image", cnn_payload)

        prob      = cnn_resp.get("probability", 0)
        diagnosis = cnn_resp.get("diagnosis", "?")
        report    = cnn_resp.get("report", "")

        print("   Kebarangkalian TB : {}%".format(prob))
        print("   Keputusan         : {}".format(diagnosis))
        print("   Saiz Laporan HTML : {:,} aksara".format(len(report)))

        out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_report_output.html")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(report)
        print("\n[OK] Laporan HTML disimpan -> " + out_path)

    except Exception as e:
        print("[RALAT] Ralat semasa analisis CNN: {}".format(e))
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # 5) Cadangan Pembantu Klinikal AI
    _section("5. Cadangan Pembantu Klinikal AI (Port 5001)")
    try:
        chat_payload = {
            "question": "Berikan satu cadangan klinikal utama dalam satu baris sahaja untuk keputusan saringan ini.",
            "context": {
                "diagnosis": diagnosis,
                "probability": prob,
            },
        }
        chat_resp = _post(CHAT_URL + "/recommendation", chat_payload)
        print("   Cadangan AI : {}".format(chat_resp.get("answer", "-")))
    except Exception as e:
        print("[AMARAN] Tidak dapat mengambil cadangan AI: {}".format(e))

    _section("[BERJAYA] Ujian Aliran Kerja Selesai")
    print("  Kebarangkalian TB : {}%".format(prob))
    print("  Diagnosis         : {}".format(diagnosis))
    print("  Fail Laporan      : {}".format(out_path))
    print()


if __name__ == "__main__":
    main()
