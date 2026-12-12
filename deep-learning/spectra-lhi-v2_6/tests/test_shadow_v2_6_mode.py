"""Verification suite for SPECTRA-LHI v2.6.1 calibration backport, Silent Shadow Mode & Blind-Audit CLI."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
DL_ROOT = REPO_ROOT / "deep-learning"
V2_6_DIR = DL_ROOT / "spectra-lhi-v2_6"
BACKEND_CNN = REPO_ROOT / "app-movil" / "backend-cnn"
LOCAL_BUNDLE_DIR = V2_6_DIR / "local_release_v2_6_1"

for _p in (str(V2_6_DIR), str(DL_ROOT), str(BACKEND_CNN)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _bootstrap_v2_6 as _v26_boot  # noqa: F401, E402
from spectra_lhi_v2.ontology_v2 import PATHOLOGY_LABELS  # noqa: E402
from spectra_lhi_v2_6.calibrate_v2_6 import fit_temperature_1d, select_tb_triage_threshold_v2_6  # noqa: E402
from spectra_lhi_v2_6.evaluate_local_blind_audit_v2_6 import run_blind_audit, run_site_calibration  # noqa: E402
from spectra_lhi_v2_6.preprocessing_v2_6 import preprocess_gray_to_raddino_tensor  # noqa: E402
import shadow_v2_6_engine as s26  # noqa: E402


class TestSpectraV261ShadowAndBackport(unittest.TestCase):
    def test_01_calibrate_enforces_min_temp_1_and_tb_096_sens_rule(self) -> None:
        # Deliberately underconfident logits (ideal unconstrained T would be < 1.0); must clamp at >= 1.0
        rng = np.random.default_rng(7)
        y = np.array([0] * 200 + [1] * 200, dtype=np.int64)
        logits = np.where(y == 1, rng.normal(0.4, 0.25, 400), rng.normal(-0.4, 0.25, 400))
        t_fit = fit_temperature_1d(logits, y)
        self.assertGreaterEqual(t_fit, 1.0)

        # Tier-1 sens >= 0.96 with spec >= 0.80 selector
        probs = np.concatenate([np.linspace(0.01, 0.15, 200), np.linspace(0.20, 0.99, 200)])
        res = select_tb_triage_threshold_v2_6(probs, y)
        self.assertEqual(res["rule"], "sens_ge_0.96")
        self.assertGreaterEqual(float(res["sensitivity"]), 0.96)
        self.assertGreaterEqual(float(res["specificity"]), 0.80)

        # Graceful fallback when spec >= 0.80 cannot be met cleanly
        overlap_probs = np.concatenate([np.linspace(0.05, 0.85, 200), np.linspace(0.10, 0.90, 200)])
        fb = select_tb_triage_threshold_v2_6(overlap_probs, y)
        self.assertIn("fallback", str(fb["rule"]))
        self.assertGreaterEqual(float(fb["sensitivity"]), 0.90)

    def test_02_shadow_disabled_by_default_zero_gcs_zero_load(self) -> None:
        gray = np.full((64, 64), 100, dtype=np.uint8)
        with patch.dict(os.environ, {"SHADOW_V26_ENABLED": "false"}, clear=False):
            self.assertFalse(s26.is_shadow_v26_enabled())
            with patch.object(s26, "_get_global_runner", side_effect=AssertionError("Runner must NOT initialize")):
                queued = s26.submit_shadow_v26_eval(
                    gray_u8=gray,
                    ref_id="REF-TEST-001",
                    screening_type="Contact Tracing",
                    age_years=32.0,
                    gender="Male",
                    v211_tb_prob=0.12,
                    v211_ptx_banner=False,
                )
                self.assertFalse(queued)

    def test_03_sha256_mismatch_safely_disables_without_raising(self) -> None:
        manifest_src = V2_6_DIR / "artifacts_v2_6_1" / "RELEASE_MANIFEST_v2.6.1.json"
        th_src = V2_6_DIR / "artifacts_v2_6_1" / "thresholds_v2.6.yaml"
        self.assertTrue(manifest_src.is_file() and th_src.is_file())

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            shutil.copy2(manifest_src, td / "RELEASE_MANIFEST_v2.6.1.json")
            shutil.copy2(th_src, td / "thresholds_v2.6.yaml")
            (td / "best_v2_6_merged.pt").write_bytes(b"corrupted-weights-bytes")
            (td / "calibrator_v2_6.npz").write_bytes(b"corrupted-cal-bytes")

            eng = s26.ShadowV26Engine(local_dir=td)
            ready = eng.ensure_loaded()
            self.assertFalse(ready)
            self.assertFalse(eng.is_ready)
            self.assertIsNotNone(eng.disabled_reason)
            self.assertTrue(str(eng.disabled_reason).startswith("sha256_mismatch:"))

    def test_04_queue_full_timeout_and_exception_never_block_caller(self) -> None:
        gray = np.full((64, 64), 120, dtype=np.uint8)
        emitted: list[dict] = []

        class _SlowMockEngine:
            def ensure_loaded(self) -> bool:
                return True

            def infer_shadow(self, img: np.ndarray) -> dict:
                time.sleep(0.35)
                return {"v261_tb_prob": 0.1}

        with patch.dict(os.environ, {"SHADOW_V26_ENABLED": "true"}, clear=False):
            runner = s26.ShadowV26Runner(
                engine=_SlowMockEngine(),  # type: ignore[arg-type]
                queue_maxsize=1,
                timeout_sec=0.05,
                emitter=emitted.append,
            )
            try:
                t0 = time.perf_counter()
                q1 = runner.submit(gray, "REF-1", "ACD", 45.0, "F", 0.25, False)
                q2 = runner.submit(gray, "REF-2", "ACD", 45.0, "F", 0.25, False)
                elapsed = time.perf_counter() - t0
                self.assertLess(elapsed, 0.1)
                self.assertTrue(q1)
                self.assertFalse(q2)
                self.assertGreaterEqual(runner.stats["dropped_full"], 1)
                time.sleep(0.45)
                self.assertGreaterEqual(runner.stats["timeouts"], 1)
                self.assertEqual(len(emitted), 0)
            finally:
                runner.shutdown(wait=True)

            # Exception inside infer_shadow must also stay isolated
            class _FailingMockEngine:
                def ensure_loaded(self) -> bool:
                    return True

                def infer_shadow(self, img: np.ndarray) -> dict:
                    raise RuntimeError("boom")

            runner2 = s26.ShadowV26Runner(
                engine=_FailingMockEngine(),  # type: ignore[arg-type]
                queue_maxsize=2,
                timeout_sec=1.0,
                emitter=emitted.append,
            )
            try:
                self.assertTrue(runner2.submit(gray, "REF-ERR", "OPD", 28.0, "M", 0.05, False))
                time.sleep(0.2)
                self.assertEqual(runner2.stats["errors"], 1)
            finally:
                runner2.shutdown(wait=True)

    def test_05_zero_pii_telemetry_allowlist_and_site_calibrate(self) -> None:
        raw_rec = {
            "event": "spectra_v26_shadow_eval",
            "timestamp_utc": "2026-12-12T12:00:00+00:00",
            "ref_id": "REF-8888",
            "screening_type": "Contact Tracing",
            "age_bucket": s26.bucket_age(52.0),
            "gender": s26.normalize_gender_token("Perempuan"),
            "v211_tb_prob": 0.14,
            "v211_ptx_banner": False,
            "v261_tb_logit": 1.2,
            "v261_tb_prob": 0.72,
            "v261_tb_flag": True,
            "v261_ptx_prob": 0.01,
            "v261_ptx_banner": False,
            "v261_spn_prob": 0.03,
            "v261_outer12_attn_share": 0.18,
            "v261_latency_ms": 420.5,
            "model_version": "v2.6.1",
            "model_sha256_short": "649ad18ca6f9",
            # Attempted PII injections
            "patient_name": "Ali bin Abu",
            "ic": "900101-11-5555",
            "mrn": "MRN1234",
            "filename": "/tmp/ali_cxr.png",
            "email": "ali@moh.gov.my",
            "image": "base64data",
        }
        self.assertFalse(s26.validate_zero_pii_telemetry(raw_rec))
        sanitized = s26.sanitize_shadow_telemetry(raw_rec)
        self.assertTrue(s26.validate_zero_pii_telemetry(sanitized))
        self.assertEqual(sanitized["age_bucket"], "40-59")
        self.assertEqual(sanitized["gender"], "F")

        # Site calibration smoke test on 120 matched JSONL + MO CSV scans
        rng = np.random.default_rng(99)
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            jsonl_p = td / "shadow.jsonl"
            csv_p = td / "mo_labels.csv"
            y = np.array([0] * 60 + [1] * 60, dtype=np.int64)
            logits = np.where(y == 1, rng.normal(0.5, 0.9, 120), rng.normal(-2.5, 0.9, 120))
            # Deliberately miscalibrated probabilities (severe prior shift)
            shifted_probs = 1.0 / (1.0 + np.exp(-(logits - 3.0)))

            with open(jsonl_p, "w", encoding="utf-8") as jf, open(csv_p, "w", encoding="utf-8", newline="") as cf:
                w = csv.writer(cf)
                w.writerow(["ref_id", "tb_label"])
                for i in range(120):
                    rid = f"REF-{i:04d}"
                    rec = {
                        "event": "spectra_v26_shadow_eval",
                        "ref_id": rid,
                        "v261_tb_logit": float(logits[i]),
                        "v261_tb_prob": float(shifted_probs[i]),
                    }
                    jf.write(json.dumps(rec) + "\n")
                    w.writerow([rid, int(y[i])])

            out_json = td / "site_cal.json"
            out_md = td / "site_cal.md"
            cal = run_site_calibration(jsonl_p, csv_p, out_json, out_md, min_samples=100)
            self.assertIsNone(cal["sample_warning"])
            self.assertGreaterEqual(float(cal["scalar_adjustment"]["T_local"]), 1.0)
            self.assertLess(float(cal["post_calibration_at_locked_threshold"]["ece10"]), float(cal["pre_calibration"]["ece10"]))
            self.assertTrue(out_md.is_file())

    def test_06_real_bundle_cpu_inference_sanity_and_blind_audit(self) -> None:
        if not (LOCAL_BUNDLE_DIR / "best_v2_6_merged.pt").is_file():
            self.skipTest("local_release_v2_6_1/best_v2_6_merged.pt not present")

        # 1. Verify exact preprocessing parity with preprocessing_v2_6.py
        synth = np.full((600, 560), 75, dtype=np.uint8)
        cv2.circle(synth, (280, 300), 120, 185, -1)
        t_shadow = s26.preprocess_gray_to_v26_tensor(synth).squeeze(0)
        t_v26 = preprocess_gray_to_raddino_tensor(synth)
        self.assertLess(float((t_shadow - t_v26).abs().max().item()), 1e-6)

        # 2. Load real merged checkpoint & run 1 CPU forward pass + 17-head + 37x37 attention checks
        eng = s26.ShadowV26Engine(local_dir=LOCAL_BUNDLE_DIR)
        self.assertTrue(eng.ensure_loaded(), msg=f"Shadow engine load failed: {eng.disabled_reason}")
        self.assertEqual(eng._model_sha256_short, "649ad18ca6f9")

        res = eng.infer_shadow(synth)
        probs = res["probs"]
        self.assertEqual(len(probs), len(PATHOLOGY_LABELS))
        self.assertTrue(all(np.isfinite(p) and 0.0 <= p <= 1.0 for p in probs))
        self.assertEqual(tuple(res["attn_map_shape"]), (37, 37))
        self.assertGreaterEqual(float(res["v261_outer12_attn_share"]), 0.0)
        self.assertLessEqual(float(res["v261_outer12_attn_share"]), 1.0)

        # Suppressed classes must remain strictly 0.0
        for c_idx, is_sup in enumerate(eng._suppressed):
            if bool(is_sup):
                self.assertEqual(float(probs[c_idx]), 0.0)

        print(
            f"[v2.6.1 CPU Sanity] sha={res['model_sha256_short']} latency_ms={res['v261_latency_ms']} "
            f"tb_prob={res['v261_tb_prob']} outer12={res['v261_outer12_attn_share']}"
        )

        # 3. Verify blind-audit runner on 2 synthetic images + v2.1.1 baseline comparison
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            img_dir = td / "cxrs"
            img_dir.mkdir()
            cv2.imwrite(str(img_dir / "n0.png"), np.full((256, 256), 90, dtype=np.uint8))
            cv2.imwrite(str(img_dir / "p1.png"), synth)
            gt_csv = td / "gt.csv"
            with open(gt_csv, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["filename", "label", "v211_tb_prob", "v211_ptx_banner"])
                w.writerow(["n0.png", 0, 0.20, False])
                w.writerow(["p1.png", 1, 0.70, False])
            out_j = td / "audit.json"
            out_m = td / "audit.md"
            rep = run_blind_audit(img_dir, gt_csv, LOCAL_BUNDLE_DIR, output_json=out_j, output_md=out_m)
            self.assertEqual(rep["v2_6_1"]["n"], 2)
            self.assertIsNotNone(rep["v2_1_1"])
            self.assertTrue(out_j.is_file() and out_m.is_file())


if __name__ == "__main__":
    unittest.main()
