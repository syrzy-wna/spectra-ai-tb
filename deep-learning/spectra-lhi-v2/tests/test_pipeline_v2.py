"""Comprehensive verification suite for SPECTRA-LHI v2 & Fasa 0 Clinical Safety fixes."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[3]
V2_DIR = Path(__file__).resolve().parents[1]


def _register_v2_package() -> None:
    if "spectra_lhi_v2" in sys.modules:
        return
    spec = importlib.util.spec_from_file_location(
        "spectra_lhi_v2",
        str(V2_DIR / "__init__.py"),
        submodule_search_locations=[str(V2_DIR)],
    )
    assert spec is not None and spec.loader is not None
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["spectra_lhi_v2"] = pkg
    spec.loader.exec_module(pkg)


def _load_module_from_path(mod_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_register_v2_package()

from spectra_lhi_v2.calibrate_bayes import (  # noqa: E402
    apply_bayes_prior_odds_shift,
    audit_subgroup_fairness,
    compare_calibration_methods,
    estimate_prospective_ipw_metrics,
    get_lhi_setting_post_test_probs,
)
from spectra_lhi_v2.dataset_curate import (  # noqa: E402
    build_leave_hospital_out_splits,
    deduplicate_image_paths,
    harmonize_source_record,
    patient_grouped_stratified_kfold,
    stratify_pediatric_controls,
)
from spectra_lhi_v2.dicom_windowing_and_cr_restore import (  # noqa: E402
    SafeCXRAugmentor,
    build_3ch_radiological_tensor,
    letterbox_1to1,
    restore_cr_monitor_capture,
)
from spectra_lhi_v2.export_verify import export_torchscript, verify_export_equivalence  # noqa: E402
from spectra_lhi_v2.losses_v2 import (  # noqa: E402
    CAMBoxAlignmentLoss,
    HomoscedasticMultiTaskLoss,
    MaskedAsymmetricLoss,
    SegDiceBCELoss,
)
from spectra_lhi_v2.model_v2 import SpectraLHIV2Net, compute_cardiothoracic_ratio  # noqa: E402
from spectra_lhi_v2.ontology_v2 import (  # noqa: E402
    ALL_LABELS,
    LABEL_UNANNOTATED,
    LABEL_UNCERTAIN,
    PATHOLOGY_LABELS,
    QA_LABELS,
    SCHEMA_VERSION,
    build_grounding_payload,
    compute_hierarchical_rollup,
    route_lhi_pathway,
    validate_llm_report_against_grounding,
)
from spectra_lhi_v2.train_v2 import run_smoke_test  # noqa: E402


class TestOntologyAndGuardrails(unittest.TestCase):
    def test_ontology_counts_and_states(self) -> None:
        self.assertEqual(len(PATHOLOGY_LABELS), 17)
        self.assertEqual(len(QA_LABELS), 4)
        self.assertEqual(len(ALL_LABELS), 21)
        self.assertEqual(len(set(ALL_LABELS)), 21)

    def test_rollup_routing_and_anti_hallucination_gate(self) -> None:
        scores = {lbl: 0.03 for lbl in PATHOLOGY_LABELS}
        scores["PLEURA_EFFUSION_RIGHT"] = 0.82
        scores["CA_SPN_NODULE"] = 0.42
        qa = {lbl: 0.05 for lbl in QA_LABELS}
        rollup = compute_hierarchical_rollup(scores, ctr_ratio=0.56)

        self.assertGreaterEqual(rollup["PLEURAL_EFFUSION_MAX_PROB"], 0.80)
        self.assertGreaterEqual(rollup["CARDIOMEGALY_PROB"], 0.55)

        routing = route_lhi_pathway(rollup, qa_scores=qa, ctr_ratio=0.56, age_years=52, smoking_history=True)
        self.assertIn("PATHWAY_4_CRITICAL_NON_TB", routing["active_pathways"])
        self.assertIn("PATHWAY_2_CA_LDCT", routing["active_pathways"])
        self.assertIn("PATHWAY_3_AIRWAY_SPIRO", routing["active_pathways"])

        payload = build_grounding_payload(scores, qa_scores=qa, ctr_ratio=0.56, setting="KK_ACD")
        self.assertEqual(payload["schema_version"], SCHEMA_VERSION)

        # Hallucinatory normal report must be BLOCKED
        bad = validate_llm_report_against_grounding(
            "Chest radiograph is within normal limits. Tiada pleural effusion.",
            payload,
        )
        self.assertEqual(bad.status, "BLOCKED_HALLUCINATION")
        self.assertGreaterEqual(len(bad.violations), 2)

        # Grounded accurate report must be APPROVED
        good = validate_llm_report_against_grounding(
            "Dikesan Efusi Pleura Kanan (82.0%), nodul parenkima (42.0%) serta kardiomegali (CTR 0.56). Rujuk MO untuk ultrasound pleura & LDCT.",
            payload,
        )
        self.assertEqual(good.status, "APPROVED")


class TestDatasetCuration(unittest.TestCase):
    def test_3stage_dedup_including_horizontal_flip_and_leakage_free_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(7)
            base_a = rng.integers(30, 220, size=(64, 64), dtype=np.uint8)
            # Add distinct asymmetric rectangle on left side
            base_a[10:40, 8:24] = 245

            base_b = np.full((64, 64), 40, dtype=np.uint8)
            cv2.circle(base_b, (44, 38), 14, 210, -1)

            base_c = np.full((64, 64), 20, dtype=np.uint8)
            base_c[20:50, 25:55] = 180

            p1 = root / "a_orig.png"
            p2 = root / "a_md5_copy.png"
            p3 = root / "a_flipped.png"
            p4 = root / "b.png"
            p5 = root / "c.png"
            cv2.imwrite(str(p1), base_a)
            p2.write_bytes(p1.read_bytes())
            cv2.imwrite(str(p3), cv2.flip(base_a, 1))
            cv2.imwrite(str(p4), base_b)
            cv2.imwrite(str(p5), base_c)

            res = deduplicate_image_paths([p1, p2, p3, p4, p5], hamming_threshold=10, check_horizontal_flip=True)
            self.assertEqual(len(res.exact_md5_duplicates), 1)
            # p1, p2, p3 must merge into a single perceptual cluster
            self.assertEqual(res.unique_cluster_ids[0], res.unique_cluster_ids[1])
            self.assertEqual(res.unique_cluster_ids[0], res.unique_cluster_ids[2])
            self.assertNotEqual(res.unique_cluster_ids[0], res.unique_cluster_ids[3])

            # Grouped Stratified KFold guarantees zero cluster or patient leakage across folds
            folds = patient_grouped_stratified_kfold(
                patient_ids=["P1", "P1_alias", "P1_mir", "P2", "P3", "P4", "P5", "P6"],
                cluster_ids=[
                    res.unique_cluster_ids[0],
                    res.unique_cluster_ids[0],
                    res.unique_cluster_ids[0],
                    10,
                    11,
                    12,
                    13,
                    14,
                ],
                stratify_targets=[1, 1, 1, 0, 1, 0, 1, 0],
                n_splits=3,
            )
            for tr, va in folds:
                self.assertEqual(set(tr.tolist()) & set(va.tolist()), set())
                # All 3 linked samples stay together on the same side of every fold
                linked = {0, 1, 2}
                self.assertTrue(linked.issubset(set(tr.tolist())) or linked.issubset(set(va.tolist())))

    def test_harmonizer_blocks_normal_others_and_preserves_minus9(self) -> None:
        with self.assertRaises(ValueError):
            harmonize_source_record({"others": 1}, "PadChest", reported_as_normal=True)

        rec = harmonize_source_record({"TB_ACT_CAVITATION": 1}, "ChestXray14", reported_as_normal=False)
        self.assertEqual(rec["TB_ACT_CAVITATION"], 1)
        self.assertEqual(rec["PLEURA_EFFUSION_RIGHT"], LABEL_UNANNOTATED)

    def test_lho_and_pediatric_stratification(self) -> None:
        recs = [
            {"hospital_site": "H1", "age_years": 40, "TB_ACT_INFILTRATE": 1},
            {"hospital_site": "H1", "age_years": 8, "TB_ACT_INFILTRATE": 1},
            {"hospital_site": "H2", "age_years": 9, "TB_ACT_INFILTRATE": 0},
        ]
        lho = build_leave_hospital_out_splits(recs)
        self.assertEqual(lho["held_out_sites"], ["H2"])
        self.assertEqual(len(lho["ood_vault"]), 1)
        ped_bal = stratify_pediatric_controls(recs, seed=1)
        self.assertEqual(len(ped_bal), 3)


class TestWindowingAndAugmentation(unittest.TestCase):
    def test_letterbox_3ch_tensor_fft_restore_and_no_hflip(self) -> None:
        # 160x320 synthetic thorax with texture + strict RIGHT-side bright lesion (cols 20..70)
        rng = np.random.default_rng(11)
        yy, xx = np.mgrid[0:160, 0:320].astype(np.float32)
        raw = 500.0 + 350.0 * np.sin(xx / 18.0) + rng.normal(0.0, 90.0, size=(160, 320)).astype(np.float32)
        raw[30:130, 20:70] = 3200.0
        raw = np.clip(raw, 0.0, 4095.0)
        lb = letterbox_1to1(raw, target_size=128)
        self.assertEqual(lb.shape, (128, 128))

        chw = build_3ch_radiological_tensor(raw, target_size=128)
        self.assertEqual(chw.shape, (3, 128, 128))
        self.assertGreaterEqual(float(chw.min()), 0.0)
        self.assertLessEqual(float(chw.max()), 1.0)
        # Window channels must genuinely differ (Lung vs Mediastinal vs Full)
        self.assertGreater(float(np.abs(chw[0] - chw[2]).mean()), 0.01)
        self.assertGreater(float(np.abs(chw[1] - chw[2]).mean()), 0.01)

        # CR moire periodic grid removal reduces high-freq moire energy across smooth chest wall
        yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
        base_gradient = 0.40 + 0.12 * np.sin(xx / 40.0)
        moire_photo = np.clip(base_gradient + 0.16 * np.sin(2.0 * np.pi * 0.25 * xx), 0.0, 1.0)
        restored = restore_cr_monitor_capture((moire_photo * 255).astype(np.uint8), target_size=128)
        # High-frequency local row difference (moire ripple) drops sharply after FFT notch filtering
        raw_hf = float(np.mean(np.abs(np.diff(moire_photo[24:104, 24:104], axis=1))))
        res_hf = float(np.mean(np.abs(np.diff(restored[24:104, 24:104], axis=1))))
        self.assertLess(res_hf, raw_hf * 0.5)

        # Lateral-preserving augmentor MUST keep right-side brightness > left-side brightness
        aug = SafeCXRAugmentor(max_rotate_deg=2.0, ecg_lead_prob=0.0, moire_prob=0.0, seed=3)
        self.assertFalse(aug.allow_horizontal_flip)
        aug_chw, _ = aug(chw)
        right_mean = float(aug_chw[2, :, :64].mean())
        left_mean = float(aug_chw[2, :, 64:].mean())
        self.assertGreater(right_mean, left_mean)


class TestModelLossesTrainingAndExport(unittest.TestCase):
    def test_masked_asl_ignores_unannotated_minus9(self) -> None:
        loss_fn = MaskedAsymmetricLoss(uncertain_policy="ignore")
        logits = torch.tensor([[2.0, -2.0, 1.5, -1.5]], requires_grad=True)
        targets = torch.tensor([[1, 0, LABEL_UNANNOTATED, LABEL_UNCERTAIN]], dtype=torch.int64)
        loss = loss_fn(logits, targets)
        loss.backward()
        assert logits.grad is not None
        self.assertEqual(float(logits.grad[0, 2].item()), 0.0)
        self.assertEqual(float(logits.grad[0, 3].item()), 0.0)
        self.assertNotEqual(float(logits.grad[0, 0].item()), 0.0)

    def test_ctr_geometry_and_model_forward_plus_smoke_and_export(self) -> None:
        # Exact synthetic CTR = 30 / 60 = 0.50
        seg_p = torch.zeros((1, 6, 32, 80))
        seg_p[0, 0, 5:28, 10:35] = 0.9  # right lung cols 10..34
        seg_p[0, 1, 5:28, 45:70] = 0.9  # left lung cols 45..69 (thorax span 10..69 -> width 60)
        seg_p[0, 2, 12:26, 25:55] = 0.9  # heart cols 25..54 -> width 30
        ctr = compute_cardiothoracic_ratio(seg_p)
        self.assertAlmostEqual(float(ctr[0].item()), 0.50, places=3)

        # Combined losses smoke
        cam_loss_fn = CAMBoxAlignmentLoss()
        seg_loss_fn = SegDiceBCELoss()
        mtl = HomoscedasticMultiTaskLoss(n_tasks=2)
        cam = torch.randn((2, 17, 16, 16), requires_grad=True)
        boxes = torch.zeros((2, 17, 16, 16))
        boxes[0, 0, 3:7, 3:7] = 1.0
        has_b = torch.zeros((2, 17), dtype=torch.bool)
        has_b[0, 0] = True
        total = mtl([cam_loss_fn(cam, boxes, has_b), seg_loss_fn(seg_p, seg_p)])
        self.assertTrue(torch.isfinite(total))

        # Full 2-phase CPU smoke training + checkpoint + TorchScript CI gate
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            summary = run_smoke_test(output_dir=out_dir)
            self.assertTrue(Path(summary.checkpoint_path).exists())
            self.assertGreater(len(summary.phase1_losses), 0)
            self.assertGreater(len(summary.phase2_losses), 0)

            net = SpectraLHIV2Net(backbone_name="convnext_tiny", pretrained=False)
            ckpt = torch.load(summary.checkpoint_path, map_location="cpu", weights_only=True)
            net.load_state_dict(ckpt["ema_state_dict"])

            sample = torch.rand(2, 3, 128, 128)
            ts_path = export_torchscript(net, sample[:1], out_dir / "spectra_lhi_v2.ts")
            eq = verify_export_equivalence(net, ts_path, sample)
            self.assertTrue(eq.passed)
            self.assertLess(eq.max_abs_prob_diff, 1e-3)
            self.assertGreaterEqual(eq.cam_min_spearman, 0.99)


class TestCalibrationBayesAndFairness(unittest.TestCase):
    def test_vector_platt_beats_uncalibrated_and_temp_on_skewed_logits(self) -> None:
        rng = np.random.default_rng(123)
        n = 400
        # Simulated systematic bias shift (+2.2) where 1-param Temp scaling cannot shift prior
        y = rng.integers(0, 2, size=(n, 3))
        logits = (y * 3.0 - 1.5) + 2.2 + rng.normal(0.0, 0.4, size=(n, 3))
        comp = compare_calibration_methods(logits, y)
        self.assertLess(comp["vector_platt_scaling"]["ece10"], comp["uncalibrated"]["ece10"])
        self.assertLess(comp["vector_platt_scaling"]["ece10"], comp["temperature_scaling"]["ece10"])

        # Monotonic Bayes post-test progression across KKM LHI tiers
        tiers = get_lhi_setting_post_test_probs(0.50, pi_val=0.50)
        self.assertLess(tiers["Workplace_NHSI"], tiers["Outreach_Community"])
        self.assertLess(tiers["Outreach_Community"], tiers["KK_ACD"])
        self.assertLess(tiers["KK_ACD"], tiers["Referral_Hospital"])
        self.assertAlmostEqual(
            apply_bayes_prior_odds_shift(0.50, pi_val=0.50, pi_deploy=0.04),
            0.04,
            places=3,
        )

        # IPW & Fairness audit sanity
        ipw = estimate_prospective_ipw_metrics(
            ai_scores=np.array([0.85, 0.72, 0.15, 0.10]),
            verified_mask=np.array([True, True, True, True]),
            confirmed_labels=np.array([1, 0, 0, 0]),
            propensity_scores=np.array([0.9, 0.9, 0.1, 0.1]),
        )
        self.assertEqual(ipw["ipw_sensitivity"], 1.0)
        fair = audit_subgroup_fairness(
            probs=np.array([0.85, 0.12, 0.80, 0.10]),
            targets=np.array([1, 0, 1, 0]),
            subgroup_labels=["Male", "Male", "Female", "Female"],
        )
        self.assertEqual(fair["max_sensitivity_gap"], 0.0)


class TestFasa0Regressions(unittest.TestCase):
    def test_report_generator_failsafe_and_effusion_anti_hallucination(self) -> None:
        rep_mod = _load_module_from_path("spectra_report_gen", ROOT_DIR / "app-movil" / "report_generator.py")
        html = rep_mod.generate_tb_report(
            tb_prediction_percentage=4.7,
            detail_scores={"effusion": 68.0, "consolidation": 55.0, "cavitation": 5.0, "nodules": 5.0, "fibrosis": 5.0},
        )
        # Fail-safe MUST override 4.7% -> >= 35%, block "LOW RISK / NORMAL", and remove normal limits hallucination
        self.assertNotIn("LOW RISK / NORMAL", html)
        self.assertNotIn("within normal limits", html.lower())
        self.assertIn("Efusi Pleura", html)

        clean_html = rep_mod.generate_tb_report(
            tb_prediction_percentage=3.0,
            detail_scores={"effusion": 3.0, "consolidation": 4.0, "cavitation": 2.0, "nodules": 2.0, "fibrosis": 2.0},
        )
        self.assertNotIn("within normal limits", clean_html.lower())
        self.assertIn("CTR", clean_html)

    def test_backend_chat_context_grounding_and_fallback(self) -> None:
        # Import helper logic without overwriting cwd permanently
        chat_mod = _load_module_from_path("spectra_chat_srv", ROOT_DIR / "app-movil" / "backend-chat" / "server.py")
        summary_txt, flags = chat_mod._summarize_structured_context(
            {
                "diagnosis": "Right Pleural Effusion",
                "detailScores": {"effusion": 68.0, "consolidation": 52.0, "cavitation": 6.0, "nodules": 8.0, "fibrosis": 4.0},
                "detectedZones": [{"zone": "Right Lower Zone", "confidence": 68.0}],
            },
            prob_pct=42.0,
        )
        self.assertTrue(flags["effusion_dominant"])
        self.assertIn("Effusion=68.0%", summary_txt)

        fb = chat_mod.get_local_clinical_fallback(
            "Berikan satu **ayat pendek dalam Bahasa Melayu rasmi",
            prob_pct=42.0,
            ctx_obj={"detailScores": {"effusion": 68.0, "cavitation": 6.0, "nodules": 8.0}},
        )
        self.assertIn("Efusi Pleura", fb)
        self.assertNotIn("Tiada ujian mikrobiologi", fb)


class TestColabGPUHelpers(unittest.TestCase):
    def test_runtime_hardware_and_amp_loss_fp32_safety(self) -> None:
        from spectra_lhi_v2 import train_real_v2

        hw = train_real_v2._resolve_runtime_hardware(device="cuda", use_amp=True, num_workers=2)
        if torch.cuda.is_available():
            self.assertEqual(hw["device"], "cuda")
            self.assertTrue(hw["amp_enabled"])
        else:
            self.assertEqual(hw["device"], "cpu")
            self.assertFalse(hw["amp_enabled"])
        self.assertIn(hw["amp_dtype"], (torch.float16, torch.bfloat16, torch.float32))

        # Verify losses_v2 cleanly casts half/bf16 tensors to finite FP32
        asl = MaskedAsymmetricLoss()
        seg_l = SegDiceBCELoss()
        cam_l = CAMBoxAlignmentLoss()
        mtl = HomoscedasticMultiTaskLoss(n_tasks=3)
        logits = torch.randn(2, len(PATHOLOGY_LABELS), dtype=torch.bfloat16, requires_grad=True)
        targets = torch.full((2, len(PATHOLOGY_LABELS)), LABEL_UNANNOTATED, dtype=torch.long)
        targets[0, 0] = 1
        targets[1, 0] = 0
        seg_logits = torch.randn(2, 6, 16, 16, dtype=torch.bfloat16, requires_grad=True)
        seg_tgt = torch.ones(2, 6, 16, 16, dtype=torch.float32)
        has_seg = torch.tensor([True, False])
        seg_ch = torch.ones(2, 6, dtype=torch.bool)
        cam_maps = torch.randn(2, len(PATHOLOGY_LABELS), 8, 8, dtype=torch.bfloat16, requires_grad=True)
        box_m = torch.zeros(2, len(PATHOLOGY_LABELS), 8, 8)
        box_m[0, 0, 2:5, 2:5] = 1.0
        has_box = torch.zeros(2, len(PATHOLOGY_LABELS), dtype=torch.bool)
        has_box[0, 0] = True

        l1 = asl(logits, targets)
        l2 = seg_l(seg_logits, seg_tgt, has_seg, seg_ch)
        l3 = cam_l(cam_maps, box_m, has_box)
        tot = mtl([l1, l2, l3])
        self.assertEqual(tot.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(tot).item()))
        tot.backward()

    def test_curated_dataset_worker_reseed_isolation(self) -> None:
        from spectra_lhi_v2 import train_real_v2

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "manifest.jsonl"
            p.write_text("", encoding="utf-8")
            ds = train_real_v2.CuratedLHIv2Dataset(p, ["train"], image_size=224, augment=True, seed=42)
            ds.reseed(0)
            a0 = float(ds.rng.random())
            ds.reseed(1)
            a1 = float(ds.rng.random())
            self.assertNotEqual(a0, a1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
