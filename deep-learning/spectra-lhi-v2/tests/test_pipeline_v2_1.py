"""Unit & integration tests for SPECTRA-LHI v2.1 curation, losses, 512px Masked-LSE model & gate."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np
import pandas as pd
import torch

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


_register_v2_package()

from spectra_lhi_v2.ontology_v2 import LABEL_NEGATIVE, LABEL_POSITIVE, LABEL_UNANNOTATED, LABEL_UNCERTAIN, PATHOLOGY_LABELS, QA_LABELS, SEG_ANATOMICAL_MASKS
from spectra_lhi_v2.v2_1 import PARENCHYMAL_CLASSES
from spectra_lhi_v2.v2_1.augment_v2_1 import DomainRobustCXRAugmentor
from spectra_lhi_v2.v2_1.evaluate_v2_1_gate import evaluate_v2_1_gate, verify_zero_leakage_against_manifest
from spectra_lhi_v2.v2_1.losses_v2_1 import (
    FocalCAMBoxAlignmentLoss,
    SafeHomoscedasticMultiTaskLoss,
    SideAgnosticEffusionLoss,
    StrictMaskedAsymmetricLoss,
    compute_class_pos_weights,
)
from spectra_lhi_v2.v2_1.model_v2_1 import (
    SpectraLHIV21Net,
    export_torchscript_v2_1,
    verify_export_equivalence_v2_1,
)
from spectra_lhi_v2.v2_1 import prepare_dataset_v2_1 as _prep_v2_1
from spectra_lhi_v2.v2_1.prepare_dataset_v2_1 import (
    _FastDHashIndex,
    _aggregate_padchest_gr_rows,
    _build_v2_1_seg_npz,
    assemble_curated_dataset_v2_1,
    collect_belarus_records,
    collect_montgomery_records_v2_1,
    collect_nih14_records_v2_1,
    collect_padchest_records,
    collect_shenzhen_records,
    collect_tbx11k_records,
    collect_vindr_cxr_records,
    resolve_kaggle_auth_env,
)
from spectra_lhi_v2.v2_1.train_v2_1 import fit_stratified_vector_platt, run_smoke_test_v2_1

V2_ROOT = Path(__file__).resolve().parents[1]


class TestV21LossesAndModel(unittest.TestCase):
    def test_strict_masked_asl_ignores_minus9_and_nan(self) -> None:
        torch.manual_seed(0)
        logits = torch.randn(4, len(PATHOLOGY_LABELS), requires_grad=True)
        # Integer -9 / -1 vs float NaN parity
        t_int = torch.full((4, len(PATHOLOGY_LABELS)), LABEL_UNANNOTATED, dtype=torch.int64)
        t_int[:, 0] = torch.tensor([1, 0, -1, -9])
        t_nan = t_int.float()
        t_nan[t_nan == float(LABEL_UNANNOTATED)] = float("nan")

        pw = compute_class_pos_weights(t_int.numpy(), min_w=1.0, max_w=6.0)
        loss_fn = StrictMaskedAsymmetricLoss(gamma_neg=2.0, clip=0.02, pos_weight=pw, class_balanced_mean=True)
        l1 = loss_fn(logits, t_int)
        l2 = loss_fn(logits, t_nan)
        self.assertAlmostEqual(float(l1.item()), float(l2.item()), places=5)
        l1.backward()
        self.assertIsNotNone(logits.grad)
        # Unannotated classes must receive zero gradient
        self.assertEqual(float(logits.grad[:, 1:].abs().max().item()), 0.0)

    def test_side_agnostic_effusion_and_focal_cam_and_safe_mtl(self) -> None:
        logits = torch.randn(3, len(PATHOLOGY_LABELS), requires_grad=True)
        eff_any = torch.tensor([1, 0, LABEL_UNANNOTATED], dtype=torch.int64)
        l_eff = SideAgnosticEffusionLoss()(logits, eff_any)
        self.assertGreater(float(l_eff.item()), 0.0)

        cam = torch.randn(2, len(PATHOLOGY_LABELS), 16, 16, requires_grad=True)
        box = torch.zeros_like(cam)
        box[0, 2, 2:6, 2:6] = 1.0
        has_box = torch.zeros(2, len(PATHOLOGY_LABELS), dtype=torch.bool)
        has_box[0, 2] = True
        seg_p = torch.zeros(2, len(SEG_ANATOMICAL_MASKS), 32, 32)
        seg_p[:, 2, 16:28, 12:24] = 0.9
        l_cam = FocalCAMBoxAlignmentLoss()(cam, box, has_box, seg_probs=seg_p)
        self.assertGreater(float(l_cam.item()), 0.0)

        mtl = SafeHomoscedasticMultiTaskLoss(n_tasks=5)
        total = mtl([torch.tensor(0.5), l_eff, torch.tensor(0.1), torch.tensor(0.2), l_cam])
        self.assertGreater(float(total.item()), 0.0)

    def test_augmentor_no_hflip_and_512px_torchscript_parity(self) -> None:
        aug = DomainRobustCXRAugmentor(ecg_lead_prob=1.0, moire_prob=0.5, seed=7)
        self.assertFalse(aug.allow_horizontal_flip)
        chw = np.zeros((3, 128, 128), dtype=np.float32) + 0.25
        # Strong asymmetric right-side phantom circle
        chw[:, 40:60, 20:40] = 0.9
        masks = np.zeros((2, 32, 32), dtype=np.float32)
        masks[0, 10:15, 5:10] = 1.0
        out_img, out_m, did_ecg = aug(chw, masks=masks)
        self.assertTrue(did_ecg)
        self.assertEqual(out_img.shape, chw.shape)
        self.assertGreater(float(out_img[:, 35:65, 15:45].mean()), float(out_img[:, 35:65, 80:110].mean()))

        net = SpectraLHIV21Net(backbone_name="convnext_tiny", pretrained=False, grad_checkpointing=True)
        net.train()
        x_tr = torch.randn(2, 3, 256, 256)
        out_tr = net(x_tr)
        self.assertEqual(out_tr["pathology_logits"].shape, (2, len(PATHOLOGY_LABELS)))

        net.eval()
        x512 = torch.randn(1, 3, 512, 512)
        out512 = net(x512)
        self.assertEqual(out512["cam_maps"].shape[-2:], (64, 64))

        with tempfile.TemporaryDirectory() as td:
            ts_p = export_torchscript_v2_1(net, x_tr[:1], Path(td) / "v21.ts")
            eq = verify_export_equivalence_v2_1(net, ts_p, x_tr, prob_tol=1e-4)
            self.assertTrue(eq.passed)
            self.assertLess(eq.max_abs_prob_diff, 1e-4)
            self.assertGreaterEqual(eq.cam_min_spearman, 0.99)


class TestV21CurationAndGate(unittest.TestCase):
    def test_real_vindr_csv_parser_and_expert_loaders(self) -> None:
        real_vindr_csv = V2_ROOT / "raw_datasets" / "vindr" / "train.csv"
        if real_vindr_csv.exists():
            df_head = pd.read_csv(real_vindr_csv, nrows=60)
        else:
            df_head = pd.DataFrame([
                {"image_id": "v_opac_01", "class_name": "Lung Opacity", "class_id": 7, "rad_id": "R1", "x_min": 50.0, "y_min": 60.0, "x_max": 200.0, "y_max": 220.0},
                {"image_id": "v_opac_01", "class_name": "Lung Opacity", "class_id": 7, "rad_id": "R2", "x_min": 55.0, "y_min": 65.0, "x_max": 195.0, "y_max": 215.0},
                {"image_id": "v_cons_01", "class_name": "Consolidation", "class_id": 4, "rad_id": "R1", "x_min": 80.0, "y_min": 80.0, "x_max": 180.0, "y_max": 180.0},
                {"image_id": "v_cons_01", "class_name": "Consolidation", "class_id": 4, "rad_id": "R2", "x_min": 82.0, "y_min": 82.0, "x_max": 178.0, "y_max": 178.0},
            ])
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vdir = root / "vindr"
            vimg = vdir / "images"
            vimg.mkdir(parents=True)
            df_head.to_csv(vdir / "train.csv", index=False)
            for iid in df_head["image_id"].unique():
                cv2.imwrite(str(vimg / f"{iid}.png"), np.full((512, 512), 80, dtype=np.uint8))
            vrecs = collect_vindr_cxr_records(vdir, min_rads=1)
            self.assertGreater(len(vrecs), 0)
            # Cavitation not in VinDr schema must remain -9
            self.assertTrue(all(r["targets"]["TB_ACT_CAVITATION"] == LABEL_UNANNOTATED for r in vrecs))

            # Shenzhen, Belarus, TBX11K, PadChest smoke fixtures
            sz_dir = root / "shenzhen"
            sz_dir.mkdir()
            cv2.imwrite(str(sz_dir / "CHNCXR_0001_1.png"), np.full((128, 128), 90, dtype=np.uint8))
            (sz_dir / "CHNCXR_0001_1.txt").write_text("upper lobe cavitation and miliary opacity", encoding="utf-8")
            sz_recs = collect_shenzhen_records(sz_dir)
            self.assertEqual(sz_recs[0]["targets"]["TB_ACT_CAVITATION"], LABEL_POSITIVE)
            self.assertEqual(sz_recs[0]["targets"]["TB_ACT_MILIARY"], LABEL_POSITIVE)

            blr_dir = root / "belarus"
            blr_dir.mkdir()
            cv2.imwrite(str(blr_dir / "blr_01.png"), np.full((128, 128), 95, dtype=np.uint8))
            pd.DataFrame([{"file": "blr_01.png", "desc": "cavitation left"}]).to_csv(blr_dir / "meta.csv", index=False)
            blr_recs = collect_belarus_records(blr_dir)
            self.assertEqual(blr_recs[0]["targets"]["TB_ACT_CAVITATION"], LABEL_POSITIVE)

            tbx_dir = root / "tbx"
            (tbx_dir / "tb").mkdir(parents=True)
            cv2.imwrite(str(tbx_dir / "tb" / "tb_001.png"), np.full((128, 128), 95, dtype=np.uint8))
            (tbx_dir / "all.json").write_text(
                json.dumps({
                    "images": [{"id": 1, "file_name": "tb_001.png", "width": 128, "height": 128}],
                    "categories": [{"id": 1, "name": "ActiveTuberculosis"}],
                    "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [20, 20, 30, 30]}],
                }),
                encoding="utf-8",
            )
            tbx_recs = collect_tbx11k_records(tbx_dir)
            self.assertEqual(len(tbx_recs), 1)
            self.assertEqual(tbx_recs[0]["targets"]["TB_ACT_INFILTRATE"], LABEL_POSITIVE)
            self.assertEqual(len(tbx_recs[0]["bboxes"]), 1)

            pc_dir = root / "padchest"
            pc_dir.mkdir()
            cv2.imwrite(str(pc_dir / "pc_01.png"), np.full((128, 128), 75, dtype=np.uint8))
            pd.DataFrame([{
                "ImageID": "pc_01.png",
                "Labels": "['copd signs', 'hilar enlargement']",
                "LabelsLocalizationsBySentence": "[]",
                "Projection": "PA",
                "PatientID": "p1",
            }]).to_csv(pc_dir / "padchest.csv", index=False)
            pc_recs = collect_padchest_records(pc_dir)
            self.assertEqual(pc_recs[0]["targets"]["AIR_HYPERINFLATION"], LABEL_POSITIVE)
            self.assertEqual(pc_recs[0]["targets"]["TB_ACT_HILAR_ADENOPATHY"], LABEL_POSITIVE)

    def test_zero_leakage_exclusion_vault_blocks_holdout_copies(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            holdout_dir = root / "golden_holdout"
            holdout_dir.mkdir()
            secret_img = np.random.default_rng(123).integers(20, 220, size=(128, 128), dtype=np.uint8)
            cv2.imwrite(str(holdout_dir / "golden_01.png"), secret_img)

            # Inject duplicate copy inside an expert dir; Exclusion Vault must block it from train/val!
            sz_dir = root / "shenzhen_dup"
            sz_dir.mkdir()
            cv2.imwrite(str(sz_dir / "dup_01.png"), secret_img)
            out_cur = root / "curated"
            with mock.patch.object(_prep_v2_1, "RAW_ROOT_V2", root / "empty_raw"):
                man_p = assemble_curated_dataset_v2_1(
                    output_root=out_cur,
                    img_size=128,
                    max_local_per_class=2,
                    max_ieee=0,
                    shenzhen_dir=sz_dir,
                    exclude_dirs=[holdout_dir],
                )
            ok, violations = verify_zero_leakage_against_manifest([holdout_dir / "golden_01.png"], man_p)
            self.assertTrue(ok, f"Holdout image leaked into train/val: {violations}")

    def test_dual_kaggle_auth_and_awsaf_vindr_tbx_csv_padchest_gr_and_silent_skip_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Dual Kaggle Auth: KAGGLE_API_TOKEN, access_token file, and legacy kaggle.json
            old_tok = os.environ.pop("KAGGLE_API_TOKEN", None)
            old_user = os.environ.pop("KAGGLE_USERNAME", None)
            old_key = os.environ.pop("KAGGLE_KEY", None)
            try:
                k_home = root / "khome"
                os.environ["KAGGLE_API_TOKEN"] = "KGAT_dummy_test_token"
                _, mode = resolve_kaggle_auth_env(kaggle_home=k_home)
                self.assertEqual(mode, "KAGGLE_API_TOKEN")

                os.environ.pop("KAGGLE_API_TOKEN", None)
                extra_tok_dir = root / "drive_tok"
                extra_tok_dir.mkdir()
                (extra_tok_dir / "access_token").write_text("KGAT_file_token", encoding="utf-8")
                env_tok, mode2 = resolve_kaggle_auth_env(extra_search_dirs=[extra_tok_dir], kaggle_home=k_home / "t2")
                self.assertEqual(mode2, "access_token_file")
                self.assertEqual(env_tok.get("KAGGLE_API_TOKEN"), "KGAT_file_token")

                extra_json_dir = root / "drive_json"
                extra_json_dir.mkdir()
                (extra_json_dir / "kaggle.json").write_text('{"username":"u","key":"k"}', encoding="utf-8")
                env_js, mode3 = resolve_kaggle_auth_env(extra_search_dirs=[extra_json_dir], kaggle_home=k_home / "t3")
                self.assertEqual(mode3, "kaggle_json")
                self.assertTrue((k_home / "t3" / "kaggle.json").exists())
            finally:
                if old_tok is not None:
                    os.environ["KAGGLE_API_TOKEN"] = old_tok
                if old_user is not None:
                    os.environ["KAGGLE_USERNAME"] = old_user
                if old_key is not None:
                    os.environ["KAGGLE_KEY"] = old_key

            # 2. awsaf49 VinDr 512x512 scaling from original width/height DICOM coords + No finding
            vdir = root / "awsaf_vindr"
            vimg = vdir / "vinbigdata" / "train"
            vimg.mkdir(parents=True)
            cv2.imwrite(str(vimg / "img_mass.png"), np.full((512, 512), 85, dtype=np.uint8))
            cv2.imwrite(str(vimg / "img_norm.png"), np.full((512, 512), 70, dtype=np.uint8))
            pd.DataFrame([
                {
                    "image_id": "img_mass", "class_name": "Nodule/Mass", "class_id": 8, "rad_id": "R1",
                    "x_min": 512.0, "y_min": 512.0, "x_max": 1024.0, "y_max": 1024.0, "width": 2048.0, "height": 2048.0,
                },
                {
                    "image_id": "img_mass", "class_name": "Nodule/Mass", "class_id": 8, "rad_id": "R2",
                    "x_min": 520.0, "y_min": 520.0, "x_max": 1020.0, "y_max": 1020.0, "width": 2048.0, "height": 2048.0,
                },
                {
                    "image_id": "img_norm", "class_name": "No finding", "class_id": 14, "rad_id": "R1",
                    "x_min": np.nan, "y_min": np.nan, "x_max": np.nan, "y_max": np.nan, "width": 2048.0, "height": 2048.0,
                },
            ]).to_csv(vdir / "vinbigdata" / "train.csv", index=False)
            vrecs = collect_vindr_cxr_records(vdir, min_rads=2)
            self.assertEqual(len(vrecs), 2)
            r_mass = next(r for r in vrecs if r["patient_id"] == "vindr_img_mass")
            r_norm = next(r for r in vrecs if r["patient_id"] == "vindr_img_norm")
            self.assertEqual(r_mass["targets"]["CA_MASS"], LABEL_POSITIVE)
            # Scaled 512/2048 * 512 = 128.0 exactly!
            self.assertAlmostEqual(r_mass["bboxes"][0]["xywh"][0], 128.0, places=2)
            self.assertEqual(r_mass["bboxes"][0]["frame_wh"], [512, 512])
            self.assertEqual(r_norm["targets"]["TB_INACT_FIBROSIS"], LABEL_NEGATIVE)

            # 3. vbookshelf/tbx11k-simplified data.csv parser (healthy, sick_but_no_tb, active_tb, latent_tb)
            tbx = root / "tbx_csv"
            (tbx / "images").mkdir(parents=True)
            for fn in ("h001.png", "s001.png", "tb001.png", "ltb001.png"):
                cv2.imwrite(str(tbx / "images" / fn), np.full((512, 512), 90, dtype=np.uint8))
            pd.DataFrame([
                {"fname": "h001.png", "image_height": 512, "image_width": 512, "source": "train", "bbox": "none", "target": "no_tb", "tb_type": "none", "image_type": "healthy"},
                {"fname": "s001.png", "image_height": 512, "image_width": 512, "source": "train", "bbox": "none", "target": "no_tb", "tb_type": "none", "image_type": "sick_but_no_tb"},
                {"fname": "tb001.png", "image_height": 512, "image_width": 512, "source": "train", "bbox": "[100, 120, 80, 90]", "target": "tb", "tb_type": "active_tb", "image_type": "tb"},
                {"fname": "tb001.png", "image_height": 512, "image_width": 512, "source": "train", "bbox": "{'xmin': 200, 'ymin': 140, 'width': 60, 'height': 70}", "target": "tb", "tb_type": "active_tb", "image_type": "tb"},
                {"fname": "ltb001.png", "image_height": 512, "image_width": 512, "source": "train", "bbox": "[110, 130, 50, 50]", "target": "tb", "tb_type": "latent_tb", "image_type": "tb"},
            ]).to_csv(tbx / "data.csv", index=False)
            t_recs = collect_tbx11k_records(tbx)
            # healthy + tb001 + ltb001 (sick_but_no_tb is excluded to avoid false TB=0 contradictions)
            self.assertEqual(len(t_recs), 3)
            t_map = {r["patient_id"]: r for r in t_recs}
            self.assertEqual(t_map["tbx_h001"]["targets"]["TB_ACT_INFILTRATE"], LABEL_NEGATIVE)
            self.assertEqual(t_map["tbx_tb001"]["targets"]["TB_ACT_INFILTRATE"], LABEL_POSITIVE)
            self.assertEqual(len(t_map["tbx_tb001"]["bboxes"]), 2)
            self.assertEqual(t_map["tbx_ltb001"]["targets"]["TB_INACT_FIBROSIS"], LABEL_POSITIVE)

            # 4. PadChest-GR streamed metadata.jsonl parser
            pc_gr = root / "padchest_gr"
            pc_gr.mkdir()
            p_im = pc_gr / "pc01.jpg"
            cv2.imwrite(str(p_im), np.full((128, 128), 80, dtype=np.uint8))
            (pc_gr / "metadata.jsonl").write_text(
                json.dumps({
                    "image_id": "pc01", "local_path": str(p_im),
                    "labels": ["cavitation", "emphysema"], "locations": ["upper lobe"],
                    "sentences": ["Right upper lobe cavitation with emphysema signs."], "PatientAge": 58, "PatientID": "p99",
                }) + "\n",
                encoding="utf-8",
            )
            pc_recs = collect_padchest_records(pc_gr)
            self.assertEqual(len(pc_recs), 1)
            self.assertEqual(pc_recs[0]["targets"]["TB_ACT_CAVITATION"], LABEL_POSITIVE)
            self.assertEqual(pc_recs[0]["targets"]["AIR_HYPERINFLATION"], LABEL_POSITIVE)

            # 5. Anti Silent-Skip Guard raises RuntimeError when both VinDr and TBX11K are missing
            with mock.patch.object(_prep_v2_1, "RAW_ROOT_V2", root / "empty_raw"), self.assertRaises(RuntimeError):
                assemble_curated_dataset_v2_1(
                    output_root=root / "guarded",
                    img_size=128,
                    max_local_per_class=2,
                    max_ieee=0,
                    require_expert_data=True,
                )

    def test_smoke_train_stratified_platt_and_gate_flow(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            rep_path = run_smoke_test_v2_1(output_dir=work)
            self.assertTrue(rep_path.exists())
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            self.assertEqual(rep["schema_version"], "spectra-v2.1")
            self.assertTrue(rep["export_equivalence"]["passed"])

            # Verify stratified Platt caps scale <= 3.0 cleanly
            cal = fit_stratified_vector_platt(
                logits=np.random.default_rng(1).normal(size=(60, len(PATHOLOGY_LABELS))),
                targets=np.random.default_rng(2).integers(0, 2, size=(60, len(PATHOLOGY_LABELS))),
                sources=["Local_TB_Cohort"] * 40 + ["VinDr_CXR"] * 20,
            )
            self.assertLessEqual(float(cal["calibrator"].scales.max()), 3.01)

            # Test gate enforcement on smoke artifacts against v2 report
            passed, g_rep, md_tbl = evaluate_v2_1_gate(
                v2_dir=V2_ROOT / "artifacts_v2_384_convnext_tiny",
                v2_1_dir=work / "artifacts",
                manifest_path=work / "curated" / "manifest_v2_1.jsonl",
                golden_images=[],
                export_on_pass=False,
            )
            self.assertFalse(passed)  # Smoke toy model shouldn't pass real 0.990/0.820/0.960 release thresholds
            self.assertIn("Case ID", md_tbl)
            self.assertTrue(g_rep["checks"]["5_golden_ood_zero_leakage"]["passed"])

    def test_v21_curation_fixes_seg_dhash_negation_and_post_restart_gate(self) -> None:
        from PIL import Image

        # 1. Exact parity of _FastDHashIndex vs brute-force Hamming <= 10 (normal & mirrored)
        rng = np.random.default_rng(99)
        idx = _FastDHashIndex(hamming_thr=10, n_bands=16)
        raw_hashes: list[tuple[int, int, int]] = []
        base_img = rng.integers(30, 220, size=(64, 64), dtype=np.uint8)
        base_img[10:40, 8:28] = 240
        from spectra_lhi_v2.dataset_curate import compute_dhash256

        dh0 = compute_dhash256(base_img, False)
        df0 = compute_dhash256(base_img, True)
        idx.add(dh0, df0, 0)
        raw_hashes.append((dh0, df0, 0))
        # Slightly perturbed mirror (should differ by <= 4 bits from df0)
        mir = cv2.flip(base_img, 1)
        mir[0, 0] = 255
        dh_mir = compute_dhash256(mir, False)
        self.assertEqual(idx.find_match(dh_mir), 0)
        # Random distinct image hash -> no match
        other_img = np.zeros((64, 64), dtype=np.uint8)
        cv2.circle(other_img, (44, 44), 15, 220, -1)
        dh_other = compute_dhash256(other_img, False)
        bf_match = next((c for pdh, pfh, c in raw_hashes if (dh_other ^ pdh).bit_count() <= 10 or (dh_other ^ pfh).bit_count() <= 10), None)
        self.assertEqual(idx.find_match(dh_other), bf_match)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 2. Shenzhen CSV + negation stripping
            sz_dir = root / "shenzhen_csv"
            (sz_dir / "images").mkdir(parents=True)
            for fn in ("CHNCXR_0010_0.png", "CHNCXR_0011_1.png", "CHNCXR_0012_1.png"):
                cv2.imwrite(str(sz_dir / "images" / fn), np.full((64, 64), 90, dtype=np.uint8))
            pd.DataFrame([
                {"study_id": "CHNCXR_0010_0", "sex": "M", "age": "30yr", "findings": "normal"},
                {"study_id": "CHNCXR_0011_1", "sex": "F", "age": "45", "findings": "right upper lobe infiltrate; no cavitation; no pleural effusion"},
                {"study_id": "CHNCXR_0012_1", "sex": "M", "age": "52", "findings": "bilateral pulmonary tuberculosis with apical cavitation and effusion"},
            ]).to_csv(sz_dir / "shenzhen_metadata.csv", index=False)
            sz_recs = collect_shenzhen_records(sz_dir)
            sz_map = {r["patient_id"]: r for r in sz_recs}
            self.assertEqual(sz_map["sz_CHNCXR_0010_0"]["targets"]["TB_ACT_CAVITATION"], LABEL_NEGATIVE)
            self.assertEqual(sz_map["sz_CHNCXR_0011_1"]["targets"]["TB_ACT_INFILTRATE"], LABEL_POSITIVE)
            self.assertEqual(sz_map["sz_CHNCXR_0011_1"]["targets"]["TB_ACT_CAVITATION"], LABEL_NEGATIVE)
            self.assertEqual(sz_map["sz_CHNCXR_0011_1"]["effusion_any"], LABEL_NEGATIVE)
            self.assertEqual(sz_map["sz_CHNCXR_0012_1"]["targets"]["TB_ACT_CAVITATION"], LABEL_POSITIVE)
            self.assertEqual(sz_map["sz_CHNCXR_0012_1"]["effusion_any"], LABEL_POSITIVE)

            # 3. Kaggle Montgomery combined lung mask splitting
            mk_dir = root / "montgomery_kaggle"
            (mk_dir / "Lung Segmentation" / "CXR_png").mkdir(parents=True)
            (mk_dir / "Lung Segmentation" / "masks").mkdir(parents=True)
            cv2.imwrite(str(mk_dir / "Lung Segmentation" / "CXR_png" / "MCUCXR_0001_0.png"), np.full((64, 64), 80, dtype=np.uint8))
            comb_m = np.zeros((64, 64), dtype=np.uint8)
            comb_m[12:50, 8:24] = 255   # patient right lung (left of image)
            comb_m[12:50, 40:56] = 255  # patient left lung (right of image)
            cv2.imwrite(str(mk_dir / "Lung Segmentation" / "masks" / "MCUCXR_0001_0.png"), comb_m)
            mk_recs = collect_montgomery_records_v2_1(montgomery_dir=mk_dir)
            self.assertEqual(len(mk_recs), 1)
            self.assertIsNotNone(mk_recs[0]["seg_info"])
            seg_npz_p = root / "mk_seg.npz"
            self.assertTrue(_build_v2_1_seg_npz(mk_recs[0]["seg_info"], seg_npz_p, mask_size=32))
            with np.load(seg_npz_p) as z:
                self.assertTrue(bool(z["channel_valid"][0]) and bool(z["channel_valid"][1]))

            # 4. VinDr Lung Opacity + Consolidation + Preprocessed CheXmask geometry un-letterboxing
            vd_dir = root / "vindr_seg"
            (vd_dir / "images").mkdir(parents=True)
            cv2.imwrite(str(vd_dir / "images" / "v_01.png"), np.full((64, 64), 80, dtype=np.uint8))
            pd.DataFrame([
                {"image_id": "v_01", "class_name": "Consolidation", "class_id": 4, "rad_id": "R1", "x_min": 100.0, "y_min": 100.0, "x_max": 300.0, "y_max": 300.0, "width": 800.0, "height": 1000.0},
                {"image_id": "v_01", "class_name": "Consolidation", "class_id": 4, "rad_id": "R2", "x_min": 110.0, "y_min": 110.0, "x_max": 290.0, "y_max": 290.0, "width": 800.0, "height": 1000.0},
            ]).to_csv(vd_dir / "train.csv", index=False)
            # Build simple RLE block inside 64x64 preprocessed CheXmask square
            m_src = np.zeros((64, 64), dtype=np.uint8)
            m_src[16:48, 12:26] = 1
            flat = m_src.flatten()
            starts = np.where((flat[1:] == 1) & (flat[:-1] == 0))[0] + 2
            ends = np.where((flat[:-1] == 1) & (flat[1:] == 0))[0] + 2
            rle_str = " ".join(f"{s} {e - s}" for s, e in zip(starts, ends))
            vrecs = collect_vindr_cxr_records(
                vd_dir,
                min_rads=2,
                chexmask_vindr_index={"v_01": {"image_id": "v_01", "h": 64, "w": 64, "rl": rle_str, "ll": rle_str, "heart": rle_str}},
            )
            self.assertEqual(vrecs[0]["targets"]["TB_ACT_CONSOLIDATION"], LABEL_POSITIVE)
            self.assertEqual(vrecs[0]["targets"]["TB_ACT_INFILTRATE"], LABEL_POSITIVE)
            self.assertIsNotNone(vrecs[0]["seg_info"])
            self.assertTrue(_build_v2_1_seg_npz(vrecs[0]["seg_info"], root / "v_seg.npz", mask_size=32))

            # 5. NIH14 Pneumonia sets TB_ACT_INFILTRATE=1
            nih_dir = root / "nih_sub"
            nih_dir.mkdir()
            n_img = nih_dir / "0001_000.png"
            cv2.imwrite(str(n_img), np.full((64, 64), 75, dtype=np.uint8))
            n_meta = nih_dir / "metadata.jsonl"
            n_meta.write_text(
                json.dumps({"image_id": "0001_000.png", "local_path": str(n_img), "label_names": ["Pneumonia"], "bboxes": [], "view_position": "AP"}) + "\n",
                encoding="utf-8",
            )
            nrecs = collect_nih14_records_v2_1(n_meta, chexmask_index={"0001_000": {"h": 64, "w": 64, "rl": "", "ll": "", "heart": ""}})
            self.assertEqual(nrecs[0]["targets"]["TB_ACT_CONSOLIDATION"], LABEL_POSITIVE)
            self.assertEqual(nrecs[0]["targets"]["TB_ACT_INFILTRATE"], LABEL_POSITIVE)
            self.assertIsNotNone(nrecs[0]["seg_info"])

            # 6. TBX11K skips sick_but_no_tb
            tbx_dir = root / "tbx_sick"
            (tbx_dir / "images").mkdir(parents=True)
            for fn in ("h1.png", "s1.png", "t1.png"):
                cv2.imwrite(str(tbx_dir / "images" / fn), np.full((64, 64), 85, dtype=np.uint8))
            pd.DataFrame([
                {"fname": "h1.png", "image_height": 64, "image_width": 64, "bbox": "none", "target": "no_tb", "tb_type": "none", "image_type": "healthy"},
                {"fname": "s1.png", "image_height": 64, "image_width": 64, "bbox": "none", "target": "no_tb", "tb_type": "none", "image_type": "sick_but_no_tb"},
                {"fname": "t1.png", "image_height": 64, "image_width": 64, "bbox": "[10, 10, 20, 20]", "target": "tb", "tb_type": "active_tb", "image_type": "tb"},
            ]).to_csv(tbx_dir / "data.csv", index=False)
            t_recs = collect_tbx11k_records(tbx_dir)
            self.assertEqual({r["patient_id"] for r in t_recs}, {"tbx_h1", "tbx_t1"})

            # 7. PadChest-GR multi-row aggregation + strict -9 + vascular hilar excluded
            pc_out = root / "pc_agg"
            pc_out.mkdir()
            pil_a = Image.fromarray(np.full((64, 64), 100, dtype=np.uint8))
            rows_mock = [
                ("train", 0, {"PatientID": "P10", "label": "vascular hilar enlargement", "locations": "[]", "sentence_en": "No cavitation.", "image": pil_a, "PatientAge": 61}),
                ("train", 1, {"PatientID": "P10", "label": "emphysema", "locations": "['bilateral']", "sentence_en": "COPD hyperinflation.", "image": pil_a, "PatientAge": 61}),
                ("train", 2, {"PatientID": "P11", "label": "Normal", "locations": "[]", "sentence_en": None, "image": Image.fromarray(np.full((64, 64), 45, dtype=np.uint8)), "PatientAge": 30}),
            ]
            agg = _aggregate_padchest_gr_rows(rows_mock, pc_out, target_studies=10, normal_cap=5, img_size=64)
            self.assertEqual(len(agg), 2)
            self.assertEqual(len(agg[0]["labels"]), 2)
            (pc_out / "metadata.jsonl").write_text("\n".join(json.dumps(x) for x in agg) + "\n", encoding="utf-8")
            pc_recs = collect_padchest_records(pc_out)
            self.assertEqual(pc_recs[0]["targets"]["AIR_HYPERINFLATION"], LABEL_POSITIVE)
            self.assertEqual(pc_recs[0]["targets"]["TB_ACT_HILAR_ADENOPATHY"], LABEL_UNANNOTATED)
            self.assertEqual(pc_recs[0]["targets"]["TB_ACT_CAVITATION"], LABEL_UNANNOTATED)
            self.assertEqual(pc_recs[1]["targets"]["AIR_HYPERINFLATION"], LABEL_NEGATIVE)

            # 8. Anti-Zero-Seg Guard fails when < min_seg_masks
            with mock.patch.object(_prep_v2_1, "RAW_ROOT_V2", root / "empty_raw"), self.assertRaises(RuntimeError):
                assemble_curated_dataset_v2_1(
                    output_root=root / "no_seg_guard",
                    img_size=64,
                    max_local_per_class=2,
                    max_ieee=0,
                    require_seg_masks=True,
                    min_seg_masks=5,
                )

            # 9. Post-restart Drive-only gate evaluation works without /content/ images on disk
            smoke_dir = root / "smoke_gate"
            rep_p = run_smoke_test_v2_1(output_dir=smoke_dir)
            rep_obj = json.loads(rep_p.read_text(encoding="utf-8"))
            rep_obj["vindr_val_metrics"] = {"macro_auroc": 0.85, "evaluated_classes": 1, "per_class": {}}
            rep_p.write_text(json.dumps(rep_obj), encoding="utf-8")
            # Backup manifest ONLY & delete curated images folder to simulate Colab restart
            man_bak = root / "manifest_drive_bak.jsonl"
            man_bak.write_text((smoke_dir / "curated" / "manifest_v2_1.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
            import shutil
            shutil.rmtree(smoke_dir / "curated" / "images")
            passed_post, g_post, _ = evaluate_v2_1_gate(
                v2_dir=V2_ROOT / "artifacts_v2_384_convnext_tiny",
                v2_1_dir=smoke_dir / "artifacts",
                manifest_path=man_bak,
                golden_images=[],
                export_on_pass=False,
            )
            self.assertFalse(passed_post)
            self.assertTrue(g_post["checks"]["5_golden_ood_zero_leakage"]["passed"])
            self.assertIn("evaluated_classes", g_post["checks"]["3_lhi_focus_and_calibration"]["vindr_val_metrics"])
