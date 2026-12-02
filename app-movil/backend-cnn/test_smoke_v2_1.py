"""Local verification & smoke test for SPECTRA-LHI v2.1 FT2 (512px TorchScript + Platt Calibrator)."""

from __future__ import annotations

import os
import sys
import time
import tracemalloc
import unittest
from typing import Dict, Tuple

import cv2
import numpy as np
import torch

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(BACKEND_DIR, "..", ".."))
V2_PKG_DIR = os.path.join(REPO_ROOT, "deep-learning", "spectra-lhi-v2")

for _p in (BACKEND_DIR, V2_PKG_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ontology_v2 import PATHOLOGY_LABELS, QA_LABELS  # noqa: E402
from spectra_lhi_v2_runtime import (  # noqa: E402
    DEFAULT_V2_1_ARTIFACT_DIR,
    SpectraV2Engine,
    _sigmoid_np,
    compute_validated_ctr,
)


def _get_process_memory_mb() -> Tuple[float, float]:
    """Return (current_rss_mb, peak_rss_mb) cleanly on Windows/POSIX."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = k32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return pmc.WorkingSetSize / (1024.0 ** 2), pmc.PeakWorkingSetSize / (1024.0 ** 2)
    try:
        import resource

        rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        mb = rss_kb / (1024.0 ** 2) if sys.platform == "darwin" else rss_kb / 1024.0
        return mb, mb
    except Exception:
        return 0.0, 0.0


def _load_rgb(path: str) -> np.ndarray:
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to load image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def run_smoke_suite(verbose: bool = True) -> Dict[str, object]:
    """Run dummy tensor + real CXR + latency + RAM + v2 rollback verification."""
    tracemalloc.start()
    ts_path = os.path.join(DEFAULT_V2_1_ARTIFACT_DIR, "spectra_lhi_v2_1.ts")
    cal_path = os.path.join(DEFAULT_V2_1_ARTIFACT_DIR, "calibrator_v2_1.npz")
    assert os.path.isfile(ts_path), f"Missing TorchScript artifact: {ts_path}"
    assert os.path.isfile(cal_path), f"Missing calibrator artifact: {cal_path}"

    # 1. Direct TorchScript + Platt calibrator dummy [1, 3, 512, 512] test
    t_load0 = time.perf_counter()
    model = torch.jit.load(ts_path, map_location="cpu").eval()
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    with np.load(cal_path) as cal:
        scales = np.asarray(cal["scales"], dtype=np.float32)
        biases = np.asarray(cal["biases"], dtype=np.float32)
        labels = [str(x) for x in cal["labels"].tolist()]
    assert labels == list(PATHOLOGY_LABELS), "Calibrator label order mismatch"

    dummy = torch.zeros((1, 3, 512, 512), dtype=torch.float32)
    with torch.inference_mode():
        t_d0 = time.perf_counter()
        raw_out = model(dummy)
        dummy_cold_ms = (time.perf_counter() - t_d0) * 1000.0
    assert isinstance(raw_out, tuple) and len(raw_out) == 4, f"Expected 4-tuple, got {type(raw_out)} len={len(raw_out)}"

    dummy_shapes = [tuple(int(d) for d in t.shape) for t in raw_out]
    dummy_logits = raw_out[0].squeeze(0).numpy().astype(np.float32)
    dummy_p_cal = _sigmoid_np(dummy_logits * scales + biases)
    assert np.all(np.isfinite(dummy_p_cal)), "NaN/Inf in dummy calibrated probabilities"
    assert np.all((dummy_p_cal >= 0.0) & (dummy_p_cal <= 1.0)), "Dummy calibrated probs out of [0, 1]"

    # 2. Full SpectraV2Engine(model_version="v2_1") on real CXRs + warm CPU latency
    engine = SpectraV2Engine(model_version="v2_1")
    assert engine.is_v2_1 and engine.input_size == 512, "Engine failed to resolve v2.1 512px"

    normal_path = os.path.join(REPO_ROOT, "dataset", "test", "normal", "Normal-1003.png")
    tb_path = os.path.join(REPO_ROOT, "dataset", "test", "tb", "TB %281023%29.png")
    assert os.path.isfile(normal_path), f"Missing sample Normal CXR: {normal_path}"
    assert os.path.isfile(tb_path), f"Missing sample TB CXR: {tb_path}"

    samples = [("Normal-1003", normal_path), ("TB-1023", tb_path)]
    sample_results = {}
    latencies_ms = []
    tb_rgb_last = None
    tb_res_last = None
    for name, img_path in samples:
        rgb = _load_rgb(img_path)
        t0 = time.perf_counter()
        res = engine.infer_probabilities(rgb)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append((name, dt_ms))
        if name == "TB-1023":
            tb_rgb_last = rgb
            tb_res_last = res

        safe = res["safe_probs"]
        vals = np.array(list(safe.values()), dtype=np.float32)
        assert np.all(np.isfinite(vals)), f"NaN/Inf in calibrated probs for {name}"
        assert np.all((vals >= 0.0) & (vals <= 1.0)), f"Prob out of [0, 1] for {name}"

        seg_probs = res["seg_probs"]
        cam_maps = res["cam_maps"]
        assert seg_probs.shape == (6, 128, 128), f"Unexpected seg_probs shape {seg_probs.shape}"
        assert cam_maps.shape == (17, 64, 64), f"Unexpected cam_maps shape {cam_maps.shape}"
        ctr_val, ctr_valid, ctr_reason, seg_cov = compute_validated_ctr(seg_probs, thr=0.50)
        assert ctr_valid and ctr_val is not None, f"Invalid CTR on {name}: {ctr_reason} cov={seg_cov}"
        sample_results[name] = {
            "overall_prob": res["overall_prob"],
            "neural_tb_prob": res["neural_tb_prob"],
            "safe_probs": safe,
            "qa_scores": res["qa_scores"],
            "ctr": ctr_val,
            "ctr_valid": ctr_valid,
            "ctr_reason": ctr_reason,
            "seg_coverage": seg_cov,
            "seg_shape": tuple(seg_probs.shape),
            "cam_shape": tuple(cam_maps.shape),
            "latency_ms": dt_ms,
        }

    # Verify render_annotated_cxr cleanly decodes 128x128 seg + 64x64 CAM overlay
    assert tb_rgb_last is not None and tb_res_last is not None
    ann_b64, zones = engine.render_annotated_cxr(
        cv2.resize(tb_rgb_last, (600, 720), interpolation=cv2.INTER_CUBIC),
        tb_res_last,
        quality_info={"has_artifact": False, "boxes": []},
        basal_info={"effusion_pct": 0.0, "side": "None"},
        fallback_seg_fn=lambda im: (
            np.zeros(im.shape[:2], dtype=bool),
            np.zeros(im.shape[:2], dtype=bool),
            0, 0, 0, 0, 0,
        ),
        draw_brackets_fn=lambda img, x0, y0, x1, y1, col, thickness=2, corner_len=16: cv2.rectangle(
            img, (x0, y0), (x1, y1), col, thickness
        ),
        lang="en",
    )
    assert ann_b64.startswith("data:image/png;base64,"), "render_annotated_cxr failed PNG encoding"

    # 3-run warm CPU latency benchmark on preprocessed 512px tensor inference
    rgb_tb = _load_rgb(tb_path)
    warm_ms = []
    for _ in range(3):
        t0 = time.perf_counter()
        _ = engine.infer_probabilities(rgb_tb)
        warm_ms.append((time.perf_counter() - t0) * 1000.0)

    assert sample_results["Normal-1003"]["overall_prob"] < 0.15, (
        f"Expected Normal < 0.15, got {sample_results['Normal-1003']['overall_prob']}"
    )
    assert sample_results["TB-1023"]["overall_prob"] > 0.70, (
        f"Expected TB > 0.70, got {sample_results['TB-1023']['overall_prob']}"
    )

    _, py_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_now_mb, rss_peak_mb = _get_process_memory_mb()

    # 3. Rollback check: SPECTRA_MODEL_VERSION=v2 still loads 384px cleanly
    engine_v2 = SpectraV2Engine(model_version="v2")
    assert (not engine_v2.is_v2_1) and engine_v2.input_size == 384
    v2_res = engine_v2.infer_probabilities(_load_rgb(normal_path))
    assert 0.0 <= v2_res["overall_prob"] <= 1.0

    if verbose:
        print("=== SPECTRA-LHI v2.1 FT2 LOCAL SMOKE TEST ===")
        print(f"Engine: {engine.model_display_name} | schema={engine.schema_version} | device={engine.device}")
        print(f"TorchScript load time: {load_ms:.1f} ms")
        print(f"Benchmark metadata: {engine.benchmark_metrics}")
        print("\n[1] Dummy [1, 3, 512, 512] 4-tuple output:")
        print(f"  Tuple shapes: pathology_logits={dummy_shapes[0]}, qa_logits={dummy_shapes[1]}, seg_logits={dummy_shapes[2]}, cam_maps={dummy_shapes[3]}")
        print(f"  Dummy cold CPU latency: {dummy_cold_ms:.1f} ms")
        print(f"  Dummy calibrated probs min={dummy_p_cal.min():.4f}, max={dummy_p_cal.max():.4f}, all_finite={bool(np.all(np.isfinite(dummy_p_cal)))}")

        print("\n[2] Real CXR Inference:")
        for name, sr in sample_results.items():
            print(f"  Sample: {name}")
            print(f"    seg_probs shape={sr['seg_shape']} | cam_maps shape={sr['cam_shape']} | latency={sr['latency_ms']:.1f} ms")
            print(f"    overall_prob={sr['overall_prob']:.4f} ({sr['overall_prob']*100:.1f}%) | CTR={sr['ctr']} (valid={sr['ctr_valid']}, reason={sr['ctr_reason']})")
            print(f"    seg_coverage (area fraction): {sr['seg_coverage']}")
            print(f"    qa_scores: {sr['qa_scores']}")
            print("    calibrated_probs (all 17):")
            for lbl in PATHOLOGY_LABELS:
                print(f"      - {lbl:26s}: {sr['safe_probs'][lbl]:.4f}")

        print("\n[3] CPU Latency & Memory Footprint:")
        print(f"  Annotated CXR render check: ok=True, b64_len={len(ann_b64)}, detected_zones={len(zones)}")
        print(f"  Warm single-image CPU inference (512px, 3 runs): mean={np.mean(warm_ms):.1f} ms (min={np.min(warm_ms):.1f} ms, max={np.max(warm_ms):.1f} ms)")
        print(f"  Process RSS current={rss_now_mb:.1f} MB | Process Peak Working Set={rss_peak_mb:.1f} MB | Python tracemalloc peak={py_peak_bytes / (1024**2):.1f} MB")

        print("\n[4] Rollback Switch Check (model_version='v2'):")
        print(f"  Fallback Engine: {engine_v2.model_display_name} | input_size={engine_v2.input_size} | Normal-1003 prob={v2_res['overall_prob']:.4f}")
        print("[PASS] All v2.1 FT2 local smoke checks passed.")

    return {
        "dummy_shapes": dummy_shapes,
        "sample_results": sample_results,
        "warm_mean_ms": float(np.mean(warm_ms)),
        "rss_peak_mb": rss_peak_mb,
    }


class TestSpectraV21Smoke(unittest.TestCase):
    def test_v2_1_smoke_end_to_end(self) -> None:
        out = run_smoke_suite(verbose=False)
        self.assertEqual(len(out["dummy_shapes"]), 4)


if __name__ == "__main__":
    run_smoke_suite(verbose=True)
