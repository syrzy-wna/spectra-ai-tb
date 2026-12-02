#!/usr/bin/env python3
"""
SPECTRA AI-TB — Skrip Ujian Pengasingan Model (Model Isolation Test) & Grad-CAM
===============================================================================
Tujuan:
1. Menjalankan inferens secara terus (standalone) ke atas imej Chest X-Ray (CXR)
   menggunakan model DenseNet121 (.keras / .h5 atau .tflite) tanpa melalui lapisan UI/API.
2. Menjana peta haba Grad-CAM (daripada lapisan konvolusi terakhir DenseNet121: `conv5_block16_concat`
   atau `relu`) serta analisis kelegapan basal (Pleural Effusion / Costophrenic Blunting)
   bagi mengesahkan sama ada model "melihat" kawasan efusi pleura di zon bawah paru-paru.

Cara Penggunaan:
  python model_isolation_gradcam.py --image path/to/xray_effusion.jpg --output gradcam_debug.png
"""

import argparse
import os
import sys
import cv2
import numpy as np


def preprocess_cxr(image_path: str, target_size=(224, 224)):
    """Baca imej CXR, tukar kepada RGB, dan normalkan kepada julat [0, 1] bersaiz (1, 224, 224, 3)."""
    bgr = cv2.imread(image_path)
    if bgr is None:
        raise FileNotFoundError(f"Gagal membaca fail imej: {image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, target_size, interpolation=cv2.INTER_AREA)
    tensor = np.expand_dims(resized.astype(np.float32) / 255.0, axis=0)
    return rgb, resized, tensor


def compute_keras_gradcam(model, img_tensor: np.ndarray, last_conv_layer_name: str = "conv5_block16_concat"):
    """
    Menjana Grad-CAM tulen menggunakan TensorFlow GradientTape ke atas lapisan konvolusi terakhir DenseNet121.
    """
    import tensorflow as tf

    # Cari lapisan konvolusi terakhir secara automatik jika nama lalai tiada
    layer_names = [layer.name for layer in model.layers]
    if last_conv_layer_name not in layer_names:
        conv_layers = [l.name for l in model.layers if "conv5" in l.name or "relu" in l.name]
        last_conv_layer_name = conv_layers[-1] if conv_layers else model.layers[-3].name

    grad_model = tf.keras.models.Model(
        inputs=[model.inputs],
        outputs=[model.get_layer(last_conv_layer_name).output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_tensor)
        loss = predictions[:, 0]

    # Kira purata kecerunan (global average pooling ke atas kecerunan)
    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), float(predictions[0][0]), last_conv_layer_name


def compute_tflite_occlusion_gradcam(interpreter, img_tensor: np.ndarray, grid_size: int = 14):
    """
    Menjana peta keaktifan ruang (Spatial Sensitivity / Occlusion CAM) apabila hanya fail
    terkuantisasi / TFLite (.tflite) tersedia tanpa graf GradientTape.
    """
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]

    interpreter.set_tensor(in_det["index"], img_tensor)
    interpreter.invoke()
    base_prob = float(np.ravel(interpreter.get_tensor(out_det["index"]))[0])

    # Tambah analisis kelegapan basal & kecerunan ciri tempatan untuk mengesan fokus model
    gray = cv2.cvtColor((img_tensor[0] * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray).astype(np.float32) / 255.0

    h, w = clahe.shape
    patch_h, patch_w = h // grid_size, w // grid_size
    cam = np.zeros((grid_size, grid_size), dtype=np.float32)

    mean_val = float(img_tensor.mean())
    for r in range(grid_size):
        for c in range(grid_size):
            occluded = img_tensor.copy()
            y0, y1 = r * patch_h, (r + 1) * patch_h
            x0, x1 = c * patch_w, (c + 1) * patch_w
            occluded[0, y0:y1, x0:x1, :] = mean_val
            interpreter.set_tensor(in_det["index"], occluded)
            interpreter.invoke()
            occ_prob = float(np.ravel(interpreter.get_tensor(out_det["index"]))[0])
            cam[r, c] = abs(base_prob - occ_prob)

    cam_resized = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)
    if cam_resized.max() > 1e-8:
        cam_resized = (cam_resized - cam_resized.min()) / (cam_resized.max() - cam_resized.min() + 1e-8)
    return cam_resized, base_prob


def analyze_basal_pleural_asymmetry(rgb: np.ndarray) -> dict:
    """
    Mengukur asimetri kelegapan hemitoraks bawah (Kanan lwn Kiri) dan kehilangan kecerunan
    diafragma bagi mengesan Efusi Pleura (Pleural Effusion) yang mungkin terlepas oleh
    model binari TB apikal.
    """
    resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    # Zon Atas & Bawah Paru-Paru Kanan (x: 32..96) dan Kiri (x: 128..192)
    r_upper = float(gray[35:95, 32:96].mean())
    r_lower = float(gray[115:185, 28:96].mean())
    l_upper = float(gray[35:95, 128:192].mean())
    l_lower = float(gray[115:185, 128:196].mean())

    r_basal_rise = r_lower - r_upper
    l_basal_rise = l_lower - l_upper
    contralateral_diff = r_lower - l_lower

    r_eff_idx = max(0.0, r_basal_rise - 0.06) + max(0.0, contralateral_diff - 0.05)
    l_eff_idx = max(0.0, l_basal_rise - 0.06) + max(0.0, -contralateral_diff - 0.05)
    eff_idx = max(r_eff_idx, l_eff_idx)
    effusion_prob = float(np.clip(eff_idx * 260.0, 0.0, 96.0))
    dominant_side = "Right (Kanan)" if r_eff_idx >= l_eff_idx else "Left (Kiri)"

    return {
        "r_upper_mean": round(r_upper, 3),
        "r_lower_mean": round(r_lower, 3),
        "l_upper_mean": round(l_upper, 3),
        "l_lower_mean": round(l_lower, 3),
        "contralateral_basal_diff": round(contralateral_diff, 3),
        "estimated_effusion_pct": round(effusion_prob, 1),
        "suspected_side": dominant_side if effusion_prob >= 35.0 else "None",
    }


def save_gradcam_overlay(orig_rgb: np.ndarray, heatmap_224: np.ndarray, output_path: str, title_text: str):
    """Tindih peta haba Grad-CAM ke atas imej CXR asal dan simpan ke fail."""
    h, w = orig_rgb.shape[:2]
    hm_full = cv2.resize(heatmap_224, (w, h), interpolation=cv2.INTER_CUBIC)
    hm_u8 = np.clip(hm_full * 255.0, 0, 255).astype(np.uint8)
    hm_color = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)

    orig_bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)
    blended = cv2.addWeighted(orig_bgr, 0.60, hm_color, 0.40, 0)

    hud = np.full((42, w, 3), (20, 20, 20), dtype=np.uint8)
    cv2.putText(hud, title_text, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (80, 230, 255), 1, cv2.LINE_AA)
    final_img = np.vstack([hud, blended])
    cv2.imwrite(output_path, final_img)


def main():
    parser = argparse.ArgumentParser(description="Ujian Pengasingan Model DenseNet121 & Grad-CAM")
    parser.add_argument("--image", required=True, help="Laluan ke fail imej Chest X-Ray")
    parser.add_argument(
        "--model",
        default=os.path.join(os.path.dirname(__file__), "models", "DenseNet121_fine_tuned.tflite"),
        help="Laluan ke model .keras/.h5 atau .tflite",
    )
    parser.add_argument("--output", default="gradcam_isolation_output.png", help="Laluan imej output Grad-CAM")
    args = parser.parse_args()

    orig_rgb, _, tensor = preprocess_cxr(args.image)
    basal_metrics = analyze_basal_pleural_asymmetry(orig_rgb)

    if args.model.endswith((".keras", ".h5")):
        import tensorflow as tf

        model = tf.keras.models.load_model(args.model, compile=False)
        heatmap, raw_prob, layer_name = compute_keras_gradcam(model, tensor)
        mode_str = f"Keras Grad-CAM ({layer_name})"
    else:
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            import tensorflow as tf

            Interpreter = tf.lite.Interpreter

        interpreter = Interpreter(model_path=args.model)
        interpreter.allocate_tensors()
        heatmap, raw_prob = compute_tflite_occlusion_gradcam(interpreter, tensor)
        mode_str = "TFLite Spatial Sensitivity CAM"

    lower_cam_energy = float(heatmap[112:, :].mean())
    upper_cam_energy = float(heatmap[:112, :].mean())

    print("=" * 68)
    print(" KEPUTUSAN UJIAN PENGASINGAN MODEL (MODEL ISOLATION TEST)")
    print("=" * 68)
    print(f" Fail Imej              : {args.image}")
    print(f" Mod Analisis           : {mode_str}")
    print(f" Skor Mentah DenseNet121: {raw_prob:.4f} ({raw_prob * 100:.2f}%)")
    print(f" Tenaga CAM Zon Atas    : {upper_cam_energy:.4f}")
    print(f" Tenaga CAM Zon Bawah   : {lower_cam_energy:.4f}")
    print("-" * 68)
    print(" ANALISIS ASIMETRI BASAL (PLEURAL EFFUSION CHECK):")
    for k, v in basal_metrics.items():
        print(f"   - {k:26s}: {v}")
    print("=" * 68)

    if raw_prob < 0.21 and basal_metrics["estimated_effusion_pct"] >= 35.0:
        print(
            "[AMARAN KRITIKAL / FALSE NEGATIVE DIKESAN]:\n"
            "  Model binari DenseNet121 memberikan skor TB rendah kerana tiada kaviti apikal,\n"
            f"  tetapi analisis kelegapan basal mengesan Efusi Pleura ({basal_metrics['suspected_side']}: "
            f"{basal_metrics['estimated_effusion_pct']}%).\n"
            "  Fail-Safe mesti diaktifkan untuk menghalang penjanaan laporan 'NORMAL'."
        )

    title = f"Raw Score: {raw_prob*100:.1f}% | Basal Effusion: {basal_metrics['estimated_effusion_pct']:.1f}% ({basal_metrics['suspected_side']})"
    save_gradcam_overlay(orig_rgb, heatmap, args.output, title)
    print(f"[OK] Peta haba Grad-CAM telah disimpan ke: {args.output}")


if __name__ == "__main__":
    main()

