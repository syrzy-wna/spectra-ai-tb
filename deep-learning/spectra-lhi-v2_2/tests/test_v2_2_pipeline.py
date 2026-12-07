"""SPECTRA-LHI v2.2 Automated Verification Tests (Anti-Leakage, Splitting, Sharding, Model, Calibration, Anti-Saturation)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
V2_2_DIR = REPO_ROOT / "deep-learning" / "spectra-lhi-v2_2"
BACKEND_CNN = REPO_ROOT / "app-movil" / "backend-cnn"
APP_MOVIL = REPO_ROOT / "app-movil"

for p in (str(V2_2_DIR), str(BACKEND_CNN), str(APP_MOVIL)):
    if p not in sys.path:
        sys.path.insert(0, p)

import _bootstrap  # noqa: F401, E402

from spectra_lhi_v2.ontology_v2 import (
    LABEL_NEGATIVE,
    LABEL_POSITIVE,
    LABEL_UNANNOTATED,
    LABEL_UNCERTAIN,
    PATHOLOGY_LABELS,
    SEG_ANATOMICAL_MASKS,
)
from spectra_lhi_v2_2 import ANATOMY_COMPARTMENTS
from spectra_lhi_v2_2.anti_leakage_dedup_v2_2 import (
    Tier1AndHoldoutExclusionVault,
    audit_nih_chest_tube_shortcut,
    compute_dhash64,
    compute_dhash256,
    compute_phash64,
    compute_sha256,
)
from spectra_lhi_v2_2.audit_manifest_shortcuts_v2_5 import audit_manifest_shortcuts
from spectra_lhi_v2_2.augment_v2_2 import RadiologyAugmentorV22
from spectra_lhi_v2_2.calibrate_and_export_v2_2 import (
    PARAMETRIC_ONLY_TRIAGE_HEADS,
    fit_per_class_platt_vs_isotonic,
    run_calibration_threshold_and_export,
    select_locked_thresholds_v2_2,
)
from spectra_lhi_v2_2.colab_shard_packer_v2_2 import pack_manifest_into_sharded_tars, unpack_shards_to_ssd
from spectra_lhi_v2_2.dataset_builder_v2_2 import (
    V24_REQUIRED_ACTIVE_CLASSES,
    build_dataset_v2_2,
    collect_india_dadb_records_v2_5,
    collect_nih14_relabeled_v2_2,
    collect_rahman_tb_records_v2_3,
    collect_siim_acr_pneumothorax_v2_2,
    collect_tbx11k_records_v2_2,
    collect_vindr_cxr_records_v2_2,
    split_patients_70_15_15,
    validate_manifest_sanity_v2_3,
    validate_manifest_sanity_v2_4,
    validate_manifest_sanity_v2_5,
)
from spectra_lhi_v2_2.evaluate_tier1_v2_2 import compute_stratified_bootstrap_ci
from spectra_lhi_v2_2.losses_v2_2 import PerClassWeightedBCEAndFocalLoss, compute_v2_2_pos_weights
from spectra_lhi_v2_2.model_v2_2 import (
    SpectraLHIV22Net,
    compute_deterministic_effusion_max,
    export_v2_2_torchscript,
)
from spectra_lhi_v2_2.train_v2_2 import (
    ModelEMA,
    compute_composite_checkpoint_score,
    compute_per_source_tb_auroc,
    compute_tb_source_loss_weights,
    train_v2_2,
)


def _make_synth_cxr(seed: int, size: int = 128, bright_side: Optional[str] = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.integers(30, 90, size=(size, size), dtype=np.uint8)
    cv2.circle(img, (size // 2, size // 2), size // 5, int(rng.integers(120, 210)), -1)
    cv2.rectangle(img, (size // 6, size // 5), (5 * size // 6, 4 * size // 5), int(rng.integers(100, 180)), 2)
    if bright_side == "right":
        # Patient right is image left in standard PA CXR
        img[size // 2 :, : size // 2] = 220
    elif bright_side == "left":
        img[size // 2 :, size // 2 :] = 220
    return img


class TestSpectraV22Pipeline(unittest.TestCase):
    def test_1_anti_leakage_sha256_phash_dhash_blocks_shenzhen_montgomery_and_clones(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tier1_dir = root / "tier1_shenzhen_montgomery"
            holdout_dir = root / "external_holdout"
            cand_dir = root / "tbx11k_pool"
            tier1_dir.mkdir()
            holdout_dir.mkdir()
            cand_dir.mkdir()

            sz_img = _make_synth_cxr(seed=101, size=256)
            mc_img = _make_synth_cxr(seed=202, size=256)
            rm_img = _make_synth_cxr(seed=303, size=256)
            clean_img = _make_synth_cxr(seed=404, size=256)

            sz_path = tier1_dir / "CHNCXR_0001_1.png"
            mc_path = tier1_dir / "MCUCXR_0001_0.png"
            rm_path = holdout_dir / "rm_case16.png"
            cv2.imwrite(str(sz_path), sz_img)
            cv2.imwrite(str(mc_path), mc_img)
            cv2.imwrite(str(rm_path), rm_img)

            # Attack 1: Exact copy renamed inside TBX11K
            leaked_exact = cand_dir / "tbx_001.png"
            leaked_exact.write_bytes(sz_path.read_bytes())

            # Attack 2: Resized + JPEG-recompressed + flipped clone of Montgomery inside TBX11K
            leaked_recomp = cand_dir / "tbx_002.jpg"
            mc_flip_small = cv2.resize(cv2.flip(mc_img, 1), (192, 192), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(leaked_recomp), mc_flip_small, [cv2.IMWRITE_JPEG_QUALITY, 82])

            # Attack 3: Holdout clone
            leaked_rm = cand_dir / "tbx_003.png"
            leaked_rm.write_bytes(rm_path.read_bytes())

            # Genuine clean image + an internal duplicate of clean image
            clean_p1 = cand_dir / "genuine_001.png"
            clean_p2 = cand_dir / "genuine_001_dup.png"
            cv2.imwrite(str(clean_p1), clean_img)
            clean_p2.write_bytes(clean_p1.read_bytes())

            vault = Tier1AndHoldoutExclusionVault()
            vault.add_directory(tier1_dir, tier="tier1_shenzhen_montgomery")
            vault.add_directory(holdout_dir, tier="external_holdout")

            raw_records = [
                {"raw_path": leaked_exact, "source": "TBX11K", "patient_id": "p1", "targets": {"TB_ACT_INFILTRATE": 1}},
                {"raw_path": leaked_recomp, "source": "TBX11K", "patient_id": "p2", "targets": {"TB_ACT_INFILTRATE": 0}},
                {"raw_path": leaked_rm, "source": "TBX11K", "patient_id": "p3", "targets": {"CRIT_PNEUMOTHORAX": 1}},
                {"raw_path": clean_p1, "source": "TBX11K", "patient_id": "p4", "targets": {"TB_ACT_INFILTRATE": 1}},
                {"raw_path": clean_p2, "source": "TBX11K", "patient_id": "p5", "targets": {"TB_ACT_INFILTRATE": 1}},
            ]
            out = build_dataset_v2_2(raw_records, output_dir=root / "out", vault=vault, seed=42)
            rep = out["dedup_report"]
            self.assertTrue(rep["passed"])
            self.assertEqual(rep["leaked_into_manifest"], 0)
            self.assertEqual(rep["clean_retained"], 1)
            self.assertGreaterEqual(rep["blocked_by_sha256"], 2)
            self.assertEqual(rep["internal_duplicates_removed"], 1)

    def test_2_patient_level_split_zero_overlap_manifest_csv_and_double_read_package(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "imgs"
            img_dir.mkdir()
            raw = []
            # 12 distinct patients, some with 2 scans each, across VinDr & SIIM
            for pidx in range(12):
                for scan in range(2):
                    im = _make_synth_cxr(seed=1000 + pidx * 10 + scan, size=96)
                    p = img_dir / f"p{pidx}_s{scan}.png"
                    cv2.imwrite(str(p), im)
                    t = {lbl: 0 for lbl in PATHOLOGY_LABELS}
                    if pidx < 4:
                        t["CRIT_PNEUMOTHORAX"] = 1
                    elif pidx < 8:
                        t["CA_SPN_NODULE"] = 1
                    else:
                        t["TB_ACT_INFILTRATE"] = 1
                    raw.append(
                        {
                            "raw_path": p,
                            "source": "SIIM_ACR_Pneumothorax" if pidx < 4 else "VinDr_CXR",
                            "patient_id": f"PT_{pidx}",
                            "targets": t,
                        }
                    )

            vault = Tier1AndHoldoutExclusionVault()
            res = build_dataset_v2_2(raw, output_dir=root / "curated", vault=vault, seed=42, target_min_train_pos=50)
            with open(res["manifest_csv"], encoding="utf-8") as mf:
                rows = list(csv.DictReader(mf))
            self.assertEqual(len(rows), 24)
            self.assertEqual(
                list(rows[0].keys()),
                ["image_id", "patient_id", "source", "labels", "label_source", "split", "sha256", "phash"],
            )
            self.assertTrue(all(r["label_source"] == "single" for r in rows))

            by_split = {"train": set(), "val": set(), "internal_test": set()}
            for r in rows:
                by_split[r["split"]].add((r["source"], r["patient_id"]))
            self.assertTrue(by_split["train"] and by_split["val"] and by_split["internal_test"])
            self.assertEqual(len(by_split["train"] & by_split["val"]), 0)
            self.assertEqual(len(by_split["train"] & by_split["internal_test"]), 0)
            self.assertEqual(len(by_split["val"] & by_split["internal_test"]), 0)

            with open(res["double_read_csv"], encoding="utf-8") as drf:
                dr_rows = list(csv.DictReader(drf))
            self.assertEqual(len(dr_rows), sum(1 for r in rows if r["split"] in ("val", "internal_test")))

    def test_3_colab_shard_packer_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "imgs"
            img_dir.mkdir()
            raw = []
            for i in range(5):
                p = img_dir / f"im_{i}.png"
                cv2.imwrite(str(p), _make_synth_cxr(seed=50 + i, size=96))
                raw.append({"raw_path": p, "source": "VinDr_CXR", "patient_id": f"P_{i}", "targets": {"TB_ACT_INFILTRATE": 1}})
            res = build_dataset_v2_2(raw, output_dir=root / "curated", vault=Tier1AndHoldoutExclusionVault())
            idx = pack_manifest_into_sharded_tars(
                Path(res["manifest_jsonl"]),
                output_dir=root / "shards",
                image_size=512,
                shard_size=2,
            )
            self.assertEqual(idx["num_shards"], 3)
            ssd_manifest = unpack_shards_to_ssd(Path(root / "shards" / "shards_index_512_v2.2.json"), ssd_root=root / "ssd")
            ssd_rows = [json.loads(ln) for ln in ssd_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(ssd_rows), 5)
            for r in ssd_rows:
                im = cv2.imread(r["image_path"], cv2.IMREAD_GRAYSCALE)
                self.assertEqual(im.shape, (512, 512))

    def test_4_augmentor_hflip_swaps_left_right_effusion_and_forbids_crop_gt_15pct(self) -> None:
        with self.assertRaises(ValueError):
            RadiologyAugmentorV22(max_crop_frac=0.20)

        aug = RadiologyAugmentorV22(hflip_prob=1.0, max_rotate_deg=0.0, max_crop_frac=0.0, clahe_prob=0.0, seed=7)
        chw = np.zeros((3, 64, 64), dtype=np.float32)
        chw[:, :, :32] = 1.0  # Left half bright

        targets = np.full(len(PATHOLOGY_LABELS), LABEL_NEGATIVE, dtype=np.int64)
        idx_r = PATHOLOGY_LABELS.index("PLEURA_EFFUSION_RIGHT")
        idx_l = PATHOLOGY_LABELS.index("PLEURA_EFFUSION_LEFT")
        targets[idx_r] = LABEL_POSITIVE
        targets[idx_l] = LABEL_NEGATIVE

        seg = np.zeros((len(SEG_ANATOMICAL_MASKS), 64, 64), dtype=np.float32)
        seg[SEG_ANATOMICAL_MASKS.index("right_lung"), :, :20] = 1.0
        seg[SEG_ANATOMICAL_MASKS.index("left_lung"), :, 44:] = 1.0

        _, out_y, out_seg, _, did_flip = aug(chw, targets, seg_masks=seg)
        self.assertTrue(did_flip)
        self.assertEqual(int(out_y[idx_r]), LABEL_NEGATIVE)
        self.assertEqual(int(out_y[idx_l]), LABEL_POSITIVE)
        self.assertGreater(float(out_seg[SEG_ANATOMICAL_MASKS.index("left_lung"), :, 44:].sum()), 0.0)
        self.assertEqual(float(out_seg[SEG_ANATOMICAL_MASKS.index("left_lung"), :, :20].sum()), 0.0)

    def test_5_v2_2_model_separate_heads_anatomy_head_focal_loss_and_autoresume(self) -> None:
        model = SpectraLHIV22Net(backbone_name="convnext_tiny", pretrained=False, use_fpn_multiscale=True)
        model.freeze_for_stage1_warmup()
        self.assertFalse(next(model.backbone_features[0].parameters()).requires_grad)
        self.assertTrue(next(model.backbone_features[7].parameters()).requires_grad)
        self.assertEqual(len(model.class_heads), len(PATHOLOGY_LABELS))
        self.assertEqual(compute_deterministic_effusion_max(0.12, 0.77), 0.77)

        x = torch.randn(2, 3, 128, 128)
        out = model(x)
        self.assertEqual(tuple(out["pathology_logits"].shape), (2, len(PATHOLOGY_LABELS)))
        self.assertEqual(tuple(out["anatomy_logits"].shape), (2, len(ANATOMY_COMPARTMENTS)))

        crit = PerClassWeightedBCEAndFocalLoss()
        py = torch.zeros(2, len(PATHOLOGY_LABELS), dtype=torch.int64)
        py[0, PATHOLOGY_LABELS.index("CRIT_PNEUMOTHORAX")] = 1
        ay = torch.ones(2, len(ANATOMY_COMPARTMENTS), dtype=torch.int64)
        losses = crit(out["pathology_logits"], py, out["anatomy_logits"], ay, torch.tensor([False, True]))
        self.assertTrue(torch.isfinite(losses["total_loss"]))

        # Dry-run 1-epoch train + 1-epoch resume on SSD shards
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "imgs"
            img_dir.mkdir()
            raw = []
            for pidx in range(10):
                p = img_dir / f"t_{pidx}.png"
                cv2.imwrite(str(p), _make_synth_cxr(seed=700 + pidx, size=128))
                t = {lbl: 0 for lbl in PATHOLOGY_LABELS}
                t["TB_ACT_INFILTRATE"] = 1 if pidx % 2 == 0 else 0
                t["CRIT_PNEUMOTHORAX"] = 1 if pidx % 3 == 0 else 0
                t["CA_SPN_NODULE"] = 1 if pidx % 4 == 0 else 0
                raw.append({"raw_path": p, "source": "VinDr_CXR", "patient_id": f"TP_{pidx}", "targets": t})

            cur = build_dataset_v2_2(raw, output_dir=root / "curated", vault=Tier1AndHoldoutExclusionVault(), target_min_train_pos=5)
            run1 = train_v2_2(
                manifest_jsonl=Path(cur["manifest_jsonl"]),
                output_dir=root / "ckpts",
                backbone_name="convnext_tiny",
                image_size=128,
                pretrained=False,
                epochs=1,
                warmup_epochs=1,
                batch_size=4,
                resume=False,
                num_workers=0,
            )
            self.assertTrue(Path(run1["last_ckpt"]).exists())
            self.assertTrue(Path(run1["best_ckpt"]).exists())
            self.assertTrue(Path(run1["experiment_log"]).exists())

            run2 = train_v2_2(
                manifest_jsonl=Path(cur["manifest_jsonl"]),
                output_dir=root / "ckpts",
                backbone_name="convnext_tiny",
                image_size=128,
                pretrained=False,
                epochs=2,
                warmup_epochs=1,
                batch_size=4,
                resume=True,
                num_workers=0,
            )
            self.assertEqual(len(run2["history"]), 2)

    def test_6_platt_vs_isotonic_calibration_threshold_locking_and_torchscript_export(self) -> None:
        rng = np.random.default_rng(99)
        n = 240
        n_cls = len(PATHOLOGY_LABELS)
        val_targets = rng.integers(0, 2, size=(n, n_cls), dtype=np.int64)
        val_logits = rng.normal(0.0, 0.6, size=(n, n_cls)) + (val_targets * 2.2 - 1.1)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = SpectraLHIV22Net(backbone_name="convnext_tiny", pretrained=False)
            ckpt_p = root / "best.pt"
            val_npz_p = root / "val.npz"
            torch.save({"config": {"backbone_name": "convnext_tiny", "image_size": 128, "use_fpn_multiscale": True}, "model_state_dict": model.state_dict()}, ckpt_p)
            np.savez_compressed(val_npz_p, val_logits=val_logits, val_targets=val_targets)

            out = run_calibration_threshold_and_export(
                ckpt_path=ckpt_p,
                val_outputs_npz=val_npz_p,
                artifact_dir=root / "art",
                thresholds_yaml_path=root / "thresholds_v2.2.yaml",
                image_size=128,
            )
            self.assertTrue(Path(out["calibrator_npz"]).exists())
            self.assertTrue(Path(out["calibration_report_csv"]).exists())
            self.assertTrue(Path(out["torchscript_ts"]).exists())
            self.assertTrue(out["export_equivalence"]["passed"])

            cfg = yaml.safe_load(Path(out["thresholds_yaml"]).read_text(encoding="utf-8"))
            self.assertEqual(cfg["status"], "LOCKED_VALIDATION_V2_2")
            self.assertGreaterEqual(cfg["classes"]["TB_ACT_INFILTRATE"]["sensitivity"], 0.90)
            self.assertGreaterEqual(cfg["classes"]["CRIT_PNEUMOTHORAX"]["sensitivity"], 0.90)
            self.assertGreaterEqual(cfg["safety_banners"]["val_sensitivity"], 0.95)

            # Verify 4-tuple runtime contract
            ts = torch.jit.load(out["torchscript_ts"], map_location="cpu").eval()
            tup = ts(torch.randn(1, 3, 128, 128))
            self.assertIsInstance(tup, tuple)
            self.assertEqual(len(tup), 4)

    def test_7_anti_saturation_100_varied_inputs_no_more_than_5_identical_scores(self) -> None:
        """Task 3 mandatory check: 100 varied images must NOT saturate onto >5 identical 1-d.p. scores."""
        from collections import Counter

        torch.manual_seed(1234)
        rng = np.random.default_rng(1234)
        model = SpectraLHIV22Net(backbone_name="convnext_tiny", pretrained=False).eval()
        # Verify un-clamped runtime probabilities + 1-d.p. score spread over 100 diverse inputs
        batch = torch.from_numpy(rng.normal(0.0, 1.0, size=(100, 3, 96, 96)).astype(np.float32))
        with torch.no_grad():
            out = model(batch)
            probs_pct = (torch.sigmoid(out["pathology_logits"]).numpy() * 100.0)
        tb_scores = [round(float(v), 1) for v in probs_pct[:, PATHOLOGY_LABELS.index("TB_ACT_INFILTRATE")]]
        top_count = Counter(tb_scores).most_common(1)[0][1]
        self.assertLessEqual(top_count, 5, f"Score saturation detected across 100 inputs: {Counter(tb_scores).most_common(3)}")

    def test_8_nih_chest_tube_shortcut_audit(self) -> None:
        rows = [
            {"pred_pneumo_prob": 0.95, "gt_pneumo": 1, "finding_text": "pneumothorax with right chest tube"},
            {"pred_pneumo_prob": 0.90, "gt_pneumo": 1, "finding_text": "thoracostomy tube present"},
            {"pred_pneumo_prob": 0.15, "gt_pneumo": 0, "finding_text": "normal with chest drain"},
            {"pred_pneumo_prob": 0.25, "gt_pneumo": 1, "finding_text": "apical pneumothorax, no tube"},
            {"pred_pneumo_prob": 0.60, "gt_pneumo": 0, "finding_text": "clear lungs"},
        ]
        rep = audit_nih_chest_tube_shortcut(rows, threshold=0.5)
        self.assertEqual(rep["chest_tube_present"]["n"], 3)
        self.assertEqual(rep["no_chest_tube"]["n"], 2)
        self.assertTrue(rep["shortcut_risk_detected"])

    def test_9_v2_2_exported_artifact_loads_in_runtime_and_safety_engine(self) -> None:
        """Dry-run check confirming exported v2.2 TorchScript + calibrator + YAML load into SpectraV2Engine + safety rules."""
        from report_generator import evaluate_clinical_safety_rules
        from spectra_lhi_v2_runtime import SpectraV2Engine

        rng = np.random.default_rng(2026)
        n = 120
        n_cls = len(PATHOLOGY_LABELS)
        val_targets = rng.integers(0, 2, size=(n, n_cls), dtype=np.int64)
        val_logits = rng.normal(0.0, 0.7, size=(n, n_cls)) + (val_targets * 2.0 - 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art_dir = root / "artifacts_v2_2"
            art_dir.mkdir(parents=True, exist_ok=True)
            model = SpectraLHIV22Net(backbone_name="convnext_tiny", pretrained=False)
            ckpt_p = root / "best.pt"
            val_npz_p = root / "val.npz"
            th_yaml_p = root / "thresholds_v2.2.yaml"
            torch.save(
                {"config": {"backbone_name": "convnext_tiny", "image_size": 128, "use_fpn_multiscale": True}, "model_state_dict": model.state_dict()},
                ckpt_p,
            )
            np.savez_compressed(val_npz_p, val_logits=val_logits, val_targets=val_targets)

            run_calibration_threshold_and_export(
                ckpt_path=ckpt_p,
                val_outputs_npz=val_npz_p,
                artifact_dir=art_dir,
                thresholds_yaml_path=th_yaml_p,
                image_size=128,
            )
            # Write minimal training_report_v2_2.json expected by SpectraV2Engine
            per_cls = {lbl: {"n_pos": 1500} for lbl in PATHOLOGY_LABELS}
            (art_dir / "training_report_v2_2.json").write_text(
                json.dumps(
                    {
                        "hardware": {"image_size": 128, "backbone": "convnext_tiny"},
                        "id_val_metrics": {"per_class": per_cls, "macro_auroc": 0.0},
                        "local_test_metrics": {"per_class": {"TB_ACT_INFILTRATE": {"auroc": 0.0}}},
                    }
                ),
                encoding="utf-8",
            )

            engine = SpectraV2Engine(artifact_dir=str(art_dir), model_version="v2_2")
            self.assertEqual(engine.engine_id, "spectra-lhi-v2.2")
            self.assertEqual(engine.schema_version, "spectra-v2.2")
            rgb = np.stack([_make_synth_cxr(seed=777, size=128)] * 3, axis=-1)
            res = engine.infer_probabilities(rgb)
            ds = res["detail_scores"]
            self.assertEqual(ds["effusion"], max(ds["right_effusion"], ds["left_effusion"]))
            safety = evaluate_clinical_safety_rules(
                tb_prediction_percentage=float(res["overall_prob"] * 100.0),
                detail_scores=ds,
                ctr_value=res["ctr"],
                spectra_v2=res,
            )
            self.assertIsInstance(safety["safety_banners"], list)
            self.assertIsInstance(safety["triggered_rules"], list)

    def test_10_vbookshelf_siim_pneumothorax_parser_and_public_notebook_audit(self) -> None:
        """Verify vbookshelf CSV/PNG parser maps pos & neg cases cleanly, excludes png_masks/, and notebook uses public mirrors."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_root = root / "siim_acr" / "siim-acr-pneumothorax"
            png_dir = ds_root / "png_images"
            mask_dir = ds_root / "png_masks"
            png_dir.mkdir(parents=True)
            mask_dir.mkdir(parents=True)

            # 3 train + 2 test images with identical filenames in png_masks/
            files_spec = [
                ("0_train_0_.png", "1.2.276.0.7230010.3.1.4.1000", 0, "train"),
                ("1_train_1_.png", "1.2.276.0.7230010.3.1.4.1001", 1, "train"),
                ("2_train_0_.png", "1.2.276.0.7230010.3.1.4.1002", 0, "train"),
                ("0_test_1_.png", "1.2.276.0.7230010.3.1.4.2000", 1, "test"),
                ("1_test_0_.png", "1.2.276.0.7230010.3.1.4.2001", 0, "test"),
            ]
            for idx, (fname, _, _, _) in enumerate(files_spec):
                img = _make_synth_cxr(seed=900 + idx, size=96)
                cv2.imwrite(str(png_dir / fname), img)
                cv2.imwrite(str(mask_dir / fname), np.zeros((96, 96), dtype=np.uint8))

            train_csv = ds_root / "stage_1_train_images.csv"
            test_csv = ds_root / "stage_1_test_images.csv"
            with open(train_csv, "w", newline="", encoding="utf-8") as tf:
                w = csv.writer(tf)
                w.writerow(["new_filename", "ImageId", "has_pneumo"])
                for fname, uid, lbl, sp in files_spec:
                    if sp == "train":
                        w.writerow([fname, uid, lbl])
            with open(test_csv, "w", newline="", encoding="utf-8") as tf:
                w = csv.writer(tf)
                w.writerow(["new_filename", "ImageId", "has_pneumo"])
                for fname, uid, lbl, sp in files_spec:
                    if sp == "test":
                        w.writerow([fname, uid, lbl])

            # 1) Auto-discovery mode: loads both stage_1_train/test CSVs and ignores png_masks/
            recs = collect_siim_acr_pneumothorax_v2_2(root / "siim_acr")
            self.assertEqual(len(recs), 5)
            self.assertTrue(all("png_masks" not in str(r["raw_path"]) for r in recs))
            pos_names = {r["raw_filename"] for r in recs if r["targets"]["CRIT_PNEUMOTHORAX"] == LABEL_POSITIVE}
            neg_names = {r["raw_filename"] for r in recs if r["targets"]["CRIT_PNEUMOTHORAX"] == LABEL_NEGATIVE}
            self.assertEqual(pos_names, {"1_train_1_.png", "0_test_1_.png"})
            self.assertEqual(neg_names, {"0_train_0_.png", "2_train_0_.png", "1_test_0_.png"})
            for r in recs:
                for lbl in PATHOLOGY_LABELS:
                    if lbl != "CRIT_PNEUMOTHORAX":
                        self.assertEqual(r["targets"][lbl], LABEL_UNANNOTATED)
            by_name = {r["raw_filename"]: r for r in recs}
            self.assertEqual(by_name["1_train_1_.png"]["patient_id"], "siim_1.2.276.0.7230010.3.1.4.1001")

            # 2) Explicit single-CSV mode does not mislabel stage_1_test PNGs
            recs_train_only = collect_siim_acr_pneumothorax_v2_2(root / "siim_acr", meta_csv=train_csv)
            self.assertEqual(len(recs_train_only), 3)
            self.assertEqual(
                {r["raw_filename"] for r in recs_train_only if r["targets"]["CRIT_PNEUMOTHORAX"] == LABEL_POSITIVE},
                {"1_train_1_.png"},
            )

            # 3) Legacy RLE CSV with leading space in column name (' EncodedPixels')
            rle_dir = root / "legacy_rle"
            (rle_dir / "imgs").mkdir(parents=True)
            cv2.imwrite(str(rle_dir / "imgs" / "1.2.3.4.png"), _make_synth_cxr(seed=950, size=64))
            cv2.imwrite(str(rle_dir / "imgs" / "1.2.3.5.png"), _make_synth_cxr(seed=951, size=64))
            rle_csv = rle_dir / "train-rle.csv"
            rle_csv.write_text("ImageId, EncodedPixels\n1.2.3.4,10 5 20 3\n1.2.3.5,-1\n", encoding="utf-8")
            recs_rle = collect_siim_acr_pneumothorax_v2_2(rle_dir)
            rle_by_name = {r["raw_filename"]: r for r in recs_rle}
            self.assertEqual(rle_by_name["1.2.3.4.png"]["targets"]["CRIT_PNEUMOTHORAX"], LABEL_POSITIVE)
            self.assertEqual(rle_by_name["1.2.3.5.png"]["targets"]["CRIT_PNEUMOTHORAX"], LABEL_NEGATIVE)

            # 4) End-to-end build_dataset_v2_2 preserves pos/neg pneumothorax targets and pleura anatomy targets
            built = build_dataset_v2_2(recs, output_dir=root / "curated", vault=Tier1AndHoldoutExclusionVault(), seed=42)
            rows = [json.loads(ln) for ln in Path(built["manifest_jsonl"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(rows), 5)
            self.assertEqual(sum(1 for row in rows if row["targets"]["CRIT_PNEUMOTHORAX"] == 1), 2)
            self.assertEqual(sum(1 for row in rows if row["targets"]["CRIT_PNEUMOTHORAX"] == 0), 3)
            self.assertEqual(sum(1 for row in rows if row["anatomy_targets"]["pleura"] == 1), 2)
            self.assertEqual(sum(1 for row in rows if row["anatomy_targets"]["pleura"] == 0), 3)

        # 5) Notebook audit: zero closed-competition CLI pulls; public Dataset mirrors & Zenodo present
        nb_path = V2_2_DIR / "SPECTRA_v2_2_Train_Colab_Pro.ipynb"
        nb_obj = json.loads(nb_path.read_text(encoding="utf-8"))
        nb_text = "\n".join("".join(cell.get("source", [])) for cell in nb_obj.get("cells", []))
        self.assertNotIn("kaggle competitions download", nb_text)
        self.assertIn("vbookshelf/pneumothorax-chest-xray-images-and-masks", nb_text)
        self.assertIn("xhlulu/vinbigdata-chest-xray-resized-png-1024x1024", nb_text)
        self.assertIn("zenodo.org/records/5548363", nb_text)

    def test_16_v2_4_tbx11k_sick_variants_latent_tb_and_vindr_masking(self) -> None:
        """Verify TBX11K s* variants become hard negatives, latent_tb maps to -9/fibrosis=1, and VinDr masks TB_ACT_INFILTRATE=-9."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tbx_dir = root / "tbx11k"
            tbx_dir.mkdir(parents=True)
            names = [
                "h0001.png",
                "s0001.png",
                "s0002.png",
                "s0003.png",
                "s0004.png",
                "s_test.png",
                "tb0001.png",
                "tb_lat01.png",
            ]
            for idx, nm in enumerate(names):
                cv2.imwrite(str(tbx_dir / nm), _make_synth_cxr(seed=1600 + idx, size=64))

            with open(tbx_dir / "data.csv", "w", newline="", encoding="utf-8") as cf:
                w = csv.writer(cf)
                w.writerow(["fname", "target", "image_type", "tb_type", "source"])
                w.writerow(["h0001.png", "no_tb", "healthy", "", "train"])
                w.writerow(["s0001.png", "no_tb", "sick_but_no_tb", "", "train"])
                w.writerow(["s0002.png", "no_tb", "sick_no_tb", "", "train"])
                w.writerow(["s0003.png", "no_tb", "other", "", "train"])
                w.writerow(["s0004.png", "no_tb", "non-tb", "", "train"])
                w.writerow(["s_test.png", "no_tb", "sick_but_no_tb", "", "test"])
                w.writerow(["tb0001.png", "tb", "tb", "active_tb", "train"])
                w.writerow(["tb_lat01.png", "tb", "tb", "latent_tb", "train"])

            recs = collect_tbx11k_records_v2_2(tbx_dir)
            by_name = {Path(r["raw_path"]).name: r for r in recs}
            self.assertNotIn("s_test.png", by_name)
            for sn in ("s0001.png", "s0002.png", "s0003.png", "s0004.png"):
                self.assertIn(sn, by_name)
                self.assertEqual(by_name[sn]["targets"]["TB_ACT_INFILTRATE"], LABEL_NEGATIVE)
                self.assertTrue(by_name[sn]["is_ptb_hard_negative"])

            lat = by_name["tb_lat01.png"]
            self.assertEqual(lat["targets"]["TB_ACT_INFILTRATE"], LABEL_UNANNOTATED)
            self.assertEqual(lat["targets"]["TB_INACT_FIBROSIS"], LABEL_POSITIVE)
            self.assertFalse(lat["is_ptb_hard_negative"])

            # VinDr collector: must mask TB_ACT_INFILTRATE=-9 on ALL rows & reject train_meta.csv
            vindr_dir = root / "vindr"
            (vindr_dir / "train").mkdir(parents=True)
            for idx in range(3):
                cv2.imwrite(str(vindr_dir / "train" / f"v_{idx}.png"), _make_synth_cxr(seed=1700 + idx, size=64))
            vindr_csv = vindr_dir / "train.csv"
            with open(vindr_csv, "w", newline="", encoding="utf-8") as vf:
                vw = csv.writer(vf)
                vw.writerow(["image_id", "class_name", "x_min", "y_min", "x_max", "y_max"])
                vw.writerow(["v_0", "No finding", "", "", "", ""])
                vw.writerow(["v_1", "Infiltration", "10", "10", "40", "40"])
                vw.writerow(["v_1", "Consolidation", "12", "12", "45", "45"])
                vw.writerow(["v_2", "Pulmonary fibrosis", "5", "5", "30", "30"])
                vw.writerow(["v_2", "Nodule/Mass", "20", "20", "35", "35"])
                vw.writerow(["v_2", "Pleural effusion", "5", "40", "25", "60"])
                vw.writerow(["v_2", "ILD", "10", "10", "50", "50"])

            v_recs = collect_vindr_cxr_records_v2_2(vindr_csv, vindr_dir / "train")
            self.assertEqual(len(v_recs), 3)
            for vr in v_recs:
                self.assertEqual(vr["targets"]["TB_ACT_INFILTRATE"], LABEL_UNANNOTATED)
            v_map = {r["patient_id"]: r for r in v_recs}
            self.assertEqual(v_map["vindr_v_1"]["targets"]["TB_ACT_CONSOLIDATION"], LABEL_POSITIVE)
            self.assertEqual(v_map["vindr_v_2"]["targets"]["TB_INACT_FIBROSIS"], LABEL_POSITIVE)
            self.assertEqual(v_map["vindr_v_2"]["targets"]["CA_SPN_NODULE"], LABEL_POSITIVE)
            self.assertEqual(v_map["vindr_v_2"]["targets"]["PLEURA_EFFUSION_RIGHT"], LABEL_POSITIVE)
            self.assertEqual(v_map["vindr_v_2"]["targets"]["ILD_RETICULAR"], LABEL_POSITIVE)

            meta_csv = vindr_dir / "train_meta.csv"
            meta_csv.write_text("image_id,dim0,dim1\nv_0,1024,1024\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                collect_vindr_cxr_records_v2_2(meta_csv, vindr_dir / "train")

    def test_17_v2_4_sanity_gate_regularization_dropout_and_scanner_aug(self) -> None:
        """Verify validate_manifest_sanity_v2_4 gates, TB label smoothing, dropout checkpoint compat, and aug bounds."""
        def _mk_rec(src: str, pid: str, split: str, pos_classes: Sequence[str] = (), neg_tb: bool = False):
            t = {lbl: LABEL_UNANNOTATED for lbl in PATHOLOGY_LABELS}
            if src == "TBX11K":
                t["TB_ACT_INFILTRATE"] = LABEL_NEGATIVE if neg_tb else LABEL_UNANNOTATED
            for c in pos_classes:
                t[c] = LABEL_POSITIVE
            return {"source": src, "patient_id": pid, "raw_path": f"{pid}.png", "split": split, "targets": t}

        good_records = []
        # 2 TB+ and 12 s* and 4 h* in train/val => 2/18 = 11.1% inside [0.04, 0.20]
        good_records.append(_mk_rec("TBX11K", "tbx_tb001", "train", ("TB_ACT_INFILTRATE",)))
        good_records.append(_mk_rec("TBX11K", "tbx_tb002", "val", ("TB_ACT_INFILTRATE",)))
        for i in range(10):
            good_records.append(_mk_rec("TBX11K", f"tbx_s{i:03d}", "train" if i < 7 else "val", neg_tb=True))
        for i in range(6):
            good_records.append(_mk_rec("TBX11K", f"tbx_h{i:03d}", "train" if i < 4 else "val", neg_tb=True))

        non_tb_active = [c for c in V24_REQUIRED_ACTIVE_CLASSES if c != "TB_ACT_INFILTRATE"]
        for i in range(4):
            good_records.append(_mk_rec("VinDr_CXR", f"vd_{i}", "train" if i < 3 else "val", non_tb_active))
        good_records.append(_mk_rec("NIH_ChestXray14_Relabeled", "nih_0", "train", ("AIR_HYPERINFLATION",)))
        good_records.append(_mk_rec("SIIM_ACR_Pneumothorax", "siim_0", "val", ("CRIT_PNEUMOTHORAX",)))

        rep = validate_manifest_sanity_v2_4(
            good_records,
            dedup_report={"passed": True, "leaked_into_manifest": 0},
            min_tbx_sick_non_tb=10,
            min_train_pos_per_active_class=1,
            min_val_pos_per_active_class=1,
        )
        self.assertTrue(rep["passed"])
        self.assertEqual(rep["tbx_sick_non_tb"], 10)
        self.assertEqual(rep["rahman_tb_count"], 0)
        self.assertEqual(rep["non_tb_source_infiltrate_violations"], 0)

        # Default min_tbx_sick_non_tb=2000 must fail when s* == 10 (or s* == 0)
        with self.assertRaises(ValueError):
            validate_manifest_sanity_v2_4(
                good_records,
                dedup_report={"passed": True, "leaked_into_manifest": 0},
                min_train_pos_per_active_class=1,
                min_val_pos_per_active_class=1,
            )

        # Fail on VinDr or NIH14 injecting TB_ACT_INFILTRATE=0
        bad_vindr = list(good_records) + [
            {"source": "VinDr_CXR", "patient_id": "bad_v", "raw_path": "bad_v.png", "split": "train", "targets": {"TB_ACT_INFILTRATE": 0}}
        ]
        with self.assertRaises(ValueError):
            validate_manifest_sanity_v2_4(bad_vindr, min_tbx_sick_non_tb=10, min_train_pos_per_active_class=1, min_val_pos_per_active_class=1)

        bad_nih = list(good_records) + [
            {"source": "NIH_ChestXray14_Relabeled", "patient_id": "bad_n", "raw_path": "bad_n.png", "split": "val", "targets": {"TB_ACT_INFILTRATE": 0}}
        ]
        with self.assertRaises(ValueError):
            validate_manifest_sanity_v2_4(bad_nih, min_tbx_sick_non_tb=10, min_train_pos_per_active_class=1, min_val_pos_per_active_class=1)

        # Fail on Rahman present
        bad_rah = list(good_records) + [_mk_rec("Rahman_TB_MultiHospital", "r_0", "train", ("TB_ACT_INFILTRATE",))]
        with self.assertRaises(ValueError):
            validate_manifest_sanity_v2_4(bad_rah, min_tbx_sick_non_tb=10, min_train_pos_per_active_class=1, min_val_pos_per_active_class=1)

        # Loss smoothing + max_w <= 8.0 check
        y_mat = np.full((20, len(PATHOLOGY_LABELS)), LABEL_UNANNOTATED, dtype=np.int64)
        y_mat[:, 0] = 0
        y_mat[0, 0] = 1
        pw = compute_v2_2_pos_weights(y_mat, max_w=8.0)
        self.assertLessEqual(float(pw.max()), 8.0)
        crit = PerClassWeightedBCEAndFocalLoss(pos_weight=pw, tb_label_smoothing=0.05)
        logits = torch.zeros((2, len(PATHOLOGY_LABELS)), dtype=torch.float32)
        t_batch = torch.full((2, len(PATHOLOGY_LABELS)), LABEL_UNANNOTATED, dtype=torch.int64)
        t_batch[0, 0] = 1
        t_batch[1, 0] = 0
        loss_out = crit(logits, t_batch)
        self.assertTrue(torch.isfinite(loss_out["total_loss"]))

        # Dropout=0.2 state_dict exact compatibility with dropout=0.0
        m0 = SpectraLHIV22Net(backbone_name="convnext_tiny", pretrained=False, dropout=0.0).eval()
        m2 = SpectraLHIV22Net(backbone_name="convnext_tiny", pretrained=False, dropout=0.2).eval()
        m2.load_state_dict(m0.state_dict(), strict=True)
        x_in = torch.randn(1, 3, 128, 128)
        with torch.no_grad():
            self.assertLess(float((m0(x_in)["pathology_logits"] - m2(x_in)["pathology_logits"]).abs().max()), 1e-6)

        # Scanner-domain augmentor stays strictly within [0, 1]
        aug = RadiologyAugmentorV22(gamma_prob=1.0, noise_prob=1.0, clahe_prob=1.0, max_crop_frac=0.10, seed=11)
        chw = np.clip(np.random.default_rng(5).uniform(0.05, 0.95, size=(3, 64, 64)).astype(np.float32), 0.0, 1.0)
        y_vec = np.zeros(len(PATHOLOGY_LABELS), dtype=np.int64)
        out_chw, _, _, _, _ = aug(chw, y_vec)
        self.assertGreaterEqual(float(out_chw.min()), 0.0)
        self.assertLessEqual(float(out_chw.max()), 1.0)

    def test_18_v2_4_colab_notebook_audit(self) -> None:
        """Verify SPECTRA_v2_4_Train_Colab_Pro.ipynb excludes Rahman, validates class_name, and enforces v2.4 gates."""
        nb_path = V2_2_DIR / "SPECTRA_v2_4_Train_Colab_Pro.ipynb"
        self.assertTrue(nb_path.is_file())
        nb_obj = json.loads(nb_path.read_text(encoding="utf-8"))
        nb_text = "\n".join("".join(cell.get("source", [])) for cell in nb_obj.get("cells", []))
        self.assertNotIn("tawsifurrahman/tuberculosis-tb-chest-xray-dataset", nb_text)
        self.assertNotIn("--rahman-tb-dir", nb_text)
        self.assertNotIn("kaggle competitions download", nb_text)
        self.assertIn("MyDrive/SPECTRA_v2_4", nb_text)
        self.assertIn("artifacts_v2_4", nb_text)
        self.assertIn("v2.4-training", nb_text)
        self.assertIn("KAGGLE_API_TOKEN", nb_text)
        self.assertIn("class_name", nb_text)
        self.assertIn("--sanity-mode", nb_text)
        self.assertIn("validate_manifest_sanity_v2_4", nb_text)
        self.assertIn("dropout=0.2", nb_text)
        self.assertIn("tb_label_smoothing=0.05", nb_text)
        self.assertIn("PARAMETRIC_ONLY_TRIAGE_HEADS", nb_text)

    def test_11_v2_2_suppresses_all_6_uncalibrated_heads_in_runtime_safety_and_pdf(self) -> None:
        """Verify the 6 uncalibrated v2.2 heads are strictly suppressed in policy, runtime, safety rules, and PDF HTML."""
        import report_generator as rg
        from spectra_lhi_v2_runtime import SpectraV2Engine, load_v2_2_calibration_policy

        expected_suppressed = {
            "TB_ACT_CAVITATION",
            "TB_ACT_MILIARY",
            "TB_ACT_HILAR_ADENOPATHY",
            "TB_INACT_CALCIFICATION",
            "CA_MEDIASTINAL_WIDENING",
            "AIR_BRONCHIECTASIS",
        }
        art_dir = V2_2_DIR / "artifacts_v2_2"
        if not (art_dir / "calibration_report_v2.2.csv").is_file():
            self.skipTest("v2.2 calibration_report_v2.2.csv not present")

        pol = load_v2_2_calibration_policy(str(art_dir))
        self.assertEqual(set(pol["suppressed_classes"]), expected_suppressed)
        self.assertEqual(len(pol["calibrated_classes"]), 11)
        self.assertEqual(set(rg.get_v2_2_uncalibrated_classes()), expected_suppressed)

        if (art_dir / "spectra_lhi_v2_2.ts").is_file():
            eng = SpectraV2Engine(artifact_dir=str(art_dir), model_version="v2_2")
            self.assertEqual(set(eng.suppressed_classes), expected_suppressed)
            rgb = np.stack([_make_synth_cxr(seed=888, size=256)] * 3, axis=-1)
            out = eng.infer_probabilities(rgb)
            self.assertEqual(set(out["suppressed_uncalibrated_classes"]), expected_suppressed)
            self.assertIsNone(out["detail_scores"]["cavitation"])
            self.assertIsNone(out["detail_scores"]["miliary"])
            for sup_lbl in expected_suppressed:
                self.assertNotIn(sup_lbl, out["supported_classes_pct"])
                self.assertEqual(out["safe_probs"][sup_lbl], 0.0)

        # Inject artificial high scores (85%) on all 6 uncalibrated heads under v2.2 and assert complete suppression
        injected_sv2 = {
            "model_version": "v2_2",
            "schema_version": "spectra-v2.2",
            "ctr_valid": True,
            "right_effusion_pct": 1.0,
            "left_effusion_pct": 0.5,
            "miliary_pct": 85.0,
            "supported_classes_pct": {
                "TB_ACT_INFILTRATE": 8.0,
                "TB_ACT_CONSOLIDATION": 4.0,
                "TB_INACT_FIBROSIS": 5.0,
                "CA_SPN_NODULE": 3.0,
                "CA_MASS": 2.0,
                "CARDIO_CARDIOMEGALY": 5.0,
                "CRIT_PNEUMOTHORAX": 1.0,
                "AIR_HYPERINFLATION": 3.0,
                "ILD_RETICULAR": 2.0,
                "PLEURA_EFFUSION_RIGHT": 1.0,
                "PLEURA_EFFUSION_LEFT": 0.5,
                "TB_ACT_CAVITATION": 85.0,
                "TB_ACT_MILIARY": 85.0,
                "TB_ACT_HILAR_ADENOPATHY": 85.0,
                "TB_INACT_CALCIFICATION": 85.0,
                "CA_MEDIASTINAL_WIDENING": 85.0,
                "AIR_BRONCHIECTASIS": 85.0,
            },
        }
        injected_ds = {
            "consolidation": 4.0,
            "effusion": 1.0,
            "right_effusion": 1.0,
            "left_effusion": 0.5,
            "cavitation": 85.0,
            "fibrosis": 5.0,
            "nodules": 3.0,
            "miliary": 85.0,
        }
        safety = rg.evaluate_clinical_safety_rules(
            tb_prediction_percentage=8.0,
            detail_scores=injected_ds,
            spectra_v2=injected_sv2,
            ctr_value=0.44,
        )
        self.assertEqual(set(safety["suppressed_uncalibrated_classes"]), expected_suppressed)
        self.assertNotIn("JS-2", safety["triggered_rules"])
        self.assertNotIn("JS-3", safety["triggered_rules"])
        self.assertNotIn("BS-1", safety["triggered_rules"])
        self.assertEqual(safety["mass_anatomical_compartment"], rg.ANATOMICAL_COMPARTMENT_PARENCHYMAL)

        html = rg.generate_tb_report(
            patient_name="SUPPRESSION-CHECK",
            tb_prediction_percentage=8.0,
            ctr_value=0.44,
            detail_scores=injected_ds,
            spectra_v2=injected_sv2,
            model_version="SPECTRA-LHI v2.2 (ConvNeXt-Tiny 512px)",
            safety_eval=safety,
        )
        self.assertNotIn("Mediastinal Widening Signal", html)
        self.assertNotIn("Hilar Enlargement / Adenopathy Signal", html)
        self.assertNotIn("Rongga Paru-paru / Kavitas", html)
        self.assertNotIn("Cavitation 85.0%", html)
        self.assertNotIn("Kavitas 85.0%", html)
        self.assertIn("<p>—</p>", html)
        for sup_lbl in expected_suppressed:
            self.assertIn(sup_lbl, html)

    def test_12_tbx11k_strict_parser_no_parent_dir_leak_and_rahman_collector(self) -> None:
        """Regression test: parent directory 'tbx11k' must NEVER flip h*/s* to TB_ACT_INFILTRATE=1."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tbx_dir = root / "tbx11k"
            tbx_dir.mkdir(parents=True)
            for idx, name in enumerate(("h0001.png", "s0001.png", "tb0001.png", "unknown_1000.png")):
                cv2.imwrite(str(tbx_dir / name), _make_synth_cxr(seed=1100 + idx, size=64))

            # 1) Stem-only mode (no data.csv) inside .../tbx11k/
            recs_stem = collect_tbx11k_records_v2_2(tbx_dir)
            by_stem = {Path(r["raw_path"]).name: r for r in recs_stem}
            self.assertEqual(set(by_stem.keys()), {"h0001.png", "s0001.png", "tb0001.png"})
            self.assertEqual(by_stem["h0001.png"]["targets"]["TB_ACT_INFILTRATE"], LABEL_NEGATIVE)
            self.assertFalse(by_stem["h0001.png"]["is_ptb_hard_negative"])
            self.assertEqual(by_stem["s0001.png"]["targets"]["TB_ACT_INFILTRATE"], LABEL_NEGATIVE)
            self.assertTrue(by_stem["s0001.png"]["is_ptb_hard_negative"])
            self.assertEqual(by_stem["tb0001.png"]["targets"]["TB_ACT_INFILTRATE"], LABEL_POSITIVE)

            # 2) Strict data.csv mode + unlabeled test/unknown exclusion
            cv2.imwrite(str(tbx_dir / "tb_test.png"), _make_synth_cxr(seed=1199, size=64))
            csv_path = tbx_dir / "data.csv"
            with open(csv_path, "w", newline="", encoding="utf-8") as cf:
                w = csv.writer(cf)
                w.writerow(["fname", "target", "image_type", "tb_type", "source"])
                w.writerow(["h0001.png", "no_tb", "healthy", "", "train"])
                w.writerow(["s0001.png", "no_tb", "sick", "", "train"])
                w.writerow(["tb0001.png", "tb", "tb", "active_tb", "train"])
                w.writerow(["tb_test.png", "tb", "tb", "active_tb", "test"])
                w.writerow(["unknown_1000.png", "", "", "", "test"])

            recs_csv = collect_tbx11k_records_v2_2(tbx_dir)
            by_csv = {Path(r["raw_path"]).name: r for r in recs_csv}
            self.assertEqual(set(by_csv.keys()), {"h0001.png", "s0001.png", "tb0001.png"})
            self.assertEqual(by_csv["h0001.png"]["targets"]["TB_ACT_INFILTRATE"], LABEL_NEGATIVE)
            self.assertEqual(by_csv["s0001.png"]["targets"]["TB_ACT_INFILTRATE"], LABEL_NEGATIVE)
            self.assertTrue(by_csv["s0001.png"]["is_ptb_hard_negative"])
            self.assertEqual(by_csv["tb0001.png"]["targets"]["TB_ACT_INFILTRATE"], LABEL_POSITIVE)

            # 3) Rahman multi-hospital TB collector (immediate parent dir only)
            rahman_root = root / "tuberculosis-tb-chest-xray-dataset" / "TB_Chest_Radiography_Database"
            (rahman_root / "Tuberculosis").mkdir(parents=True)
            (rahman_root / "Normal").mkdir(parents=True)
            cv2.imwrite(str(rahman_root / "Tuberculosis" / "Tuberculosis-1.png"), _make_synth_cxr(seed=1201, size=64))
            cv2.imwrite(str(rahman_root / "Normal" / "Normal-1.png"), _make_synth_cxr(seed=1202, size=64))
            recs_rah = collect_rahman_tb_records_v2_3(root / "tuberculosis-tb-chest-xray-dataset")
            by_rah = {r["raw_filename"]: r for r in recs_rah}
            self.assertEqual(set(by_rah.keys()), {"Tuberculosis-1.png", "Normal-1.png"})
            self.assertEqual(by_rah["Tuberculosis-1.png"]["targets"]["TB_ACT_INFILTRATE"], LABEL_POSITIVE)
            self.assertEqual(by_rah["Normal-1.png"]["targets"]["TB_ACT_INFILTRATE"], LABEL_NEGATIVE)
            self.assertEqual(by_rah["Tuberculosis-1.png"]["source"], "Rahman_TB_MultiHospital")

    def test_13_nih14_infiltration_decoupled_from_active_tb(self) -> None:
        """Verify ALL NIH14 rows set TB_ACT_INFILTRATE = LABEL_UNANNOTATED (-9) while keeping non-TB heads intact."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx in range(3):
                cv2.imwrite(str(root / f"nih_{idx}.png"), _make_synth_cxr(seed=1300 + idx, size=64))
            meta_p = root / "nih_meta.jsonl"
            rows = [
                {"local_path": str(root / "nih_0.png"), "patient_id": "10", "label_names": ["Infiltration"]},
                {"local_path": str(root / "nih_1.png"), "patient_id": "11", "label_names": ["No Finding"]},
                {
                    "local_path": str(root / "nih_2.png"),
                    "patient_id": "12",
                    "label_names": ["Fibrosis", "Consolidation", "Mass", "Effusion"],
                },
            ]
            meta_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            recs = collect_nih14_relabeled_v2_2(meta_p)
            self.assertEqual(len(recs), 3)
            self.assertEqual(recs[0]["targets"]["TB_ACT_INFILTRATE"], LABEL_UNANNOTATED)
            self.assertEqual(recs[1]["targets"]["TB_ACT_INFILTRATE"], LABEL_UNANNOTATED)
            self.assertEqual(recs[2]["targets"]["TB_ACT_INFILTRATE"], LABEL_UNANNOTATED)
            self.assertEqual(recs[2]["targets"]["TB_INACT_FIBROSIS"], LABEL_POSITIVE)
            self.assertEqual(recs[2]["targets"]["TB_ACT_CONSOLIDATION"], LABEL_POSITIVE)
            self.assertEqual(recs[2]["targets"]["CA_MASS"], LABEL_POSITIVE)
            self.assertEqual(recs[2]["targets"]["PLEURA_EFFUSION_RIGHT"], LABEL_UNCERTAIN)
            self.assertFalse(recs[2]["is_ptb_hard_negative"])

    def test_14_primary_triage_heads_force_platt_sanity_gate_and_tight_dedup(self) -> None:
        """Verify Platt-only calibration on triage heads, fail-fast sanity gate, and pHash<=2 / corroborated dHash."""
        # 1) Platt-only enforcement even with nonlinear calibration distortion
        rng = np.random.default_rng(2027)
        n = 400
        n_cls = len(PATHOLOGY_LABELS)
        val_logits = np.zeros((n, n_cls), dtype=np.float64)
        val_targets = np.zeros((n, n_cls), dtype=np.int64)
        for c in range(n_cls):
            z = rng.normal(0.0, 1.5, size=n)
            # Non-sigmoidal S-shaped step response where Isotonic could improve OOF ECE over linear Platt
            p_true = np.where(z > 0.3, 0.9, np.where(z < -0.3, 0.05, 0.5))
            val_logits[:, c] = z
            val_targets[:, c] = rng.binomial(1, p_true)

        cal = fit_per_class_platt_vs_isotonic(val_logits, val_targets, n_cv_folds=5, seed=42)
        row_by_cls = {r["class"]: r for r in cal["report_rows"]}
        for head in PARAMETRIC_ONLY_TRIAGE_HEADS:
            idx = PATHOLOGY_LABELS.index(head)
            self.assertEqual(cal["method_per_class"][idx], "platt")
            self.assertEqual(row_by_cls[head]["selected_method"], "platt")
            self.assertTrue(row_by_cls[head]["parametric_only_enforced"])

        # 2) Fail-fast TBX11K sanity gate
        with self.assertRaises(ValueError):
            validate_manifest_sanity_v2_3(
                [{"source": "TBX11K", "patient_id": "tbx_h0001", "raw_path": "h0001.png", "targets": {"TB_ACT_INFILTRATE": 1}}]
            )
        with self.assertRaises(ValueError):
            validate_manifest_sanity_v2_3(
                [{"source": "TBX11K", "patient_id": "tbx_s0001", "raw_path": "s0001.png", "targets": {"TB_ACT_INFILTRATE": 1}}]
            )
        too_high = [
            {"source": "TBX11K", "patient_id": f"tbx_tb{i:04d}", "raw_path": f"tb{i:04d}.png", "targets": {"TB_ACT_INFILTRATE": 1}}
            for i in range(10)
        ] + [
            {"source": "TBX11K", "patient_id": f"tbx_h{i:04d}", "raw_path": f"h{i:04d}.png", "targets": {"TB_ACT_INFILTRATE": 0}}
            for i in range(15)
        ]
        with self.assertRaises(ValueError):
            validate_manifest_sanity_v2_3(too_high)
        too_low = [
            {"source": "TBX11K", "patient_id": f"tbx_h{i:04d}", "raw_path": f"h{i:04d}.png", "targets": {"TB_ACT_INFILTRATE": 0}}
            for i in range(25)
        ]
        with self.assertRaises(ValueError):
            validate_manifest_sanity_v2_3(too_low)
        healthy_mix = [
            {"source": "TBX11K", "patient_id": f"tbx_tb{i:04d}", "raw_path": f"tb{i:04d}.png", "targets": {"TB_ACT_INFILTRATE": 1}}
            for i in range(3)
        ] + [
            {"source": "TBX11K", "patient_id": f"tbx_h{i:04d}", "raw_path": f"h{i:04d}.png", "targets": {"TB_ACT_INFILTRATE": 0}}
            for i in range(22)
        ]
        sane = validate_manifest_sanity_v2_3(healthy_mix)
        self.assertTrue(sane["passed"])
        self.assertAlmostEqual(sane["tbx11k_pos_rate"], 0.12, places=4)

        # 3) Tightened perceptual dedup thresholds
        vault = Tier1AndHoldoutExclusionVault()
        self.assertEqual(vault.phash_hamming_thr, 2)
        self.assertEqual(vault.phash_corroborated_thr, 4)
        self.assertEqual(vault.dhash_hamming_thr, 12)
        with tempfile.TemporaryDirectory() as tmp:
            t_dir = Path(tmp)
            t_img = t_dir / "ref.png"
            cand_img = t_dir / "cand.png"
            img_arr = _make_synth_cxr(seed=1450, size=128)
            cv2.imwrite(str(t_img), img_arr)
            cv2.imwrite(str(cand_img), _make_synth_cxr(seed=1451, size=128))
            vault.add_image(t_img, tier="tier1_shenzhen_montgomery")
            ref_ph = vault.entries[0]["phash"]
            ref_dh = vault.entries[0]["dhash"]

            def _flip_bits(val: int, count: int) -> int:
                return val ^ ((1 << count) - 1)

            ok_p2, info_p2 = vault.check_candidate(cand_img, sha256="0" * 64, phash=_flip_bits(ref_ph, 2), dhash=_flip_bits(ref_dh, 40))
            self.assertFalse(ok_p2)
            self.assertEqual(info_p2["reason"], "perceptual_phash64")

            ok_cor, info_cor = vault.check_candidate(cand_img, sha256="0" * 64, phash=_flip_bits(ref_ph, 4), dhash=_flip_bits(ref_dh, 10))
            self.assertFalse(ok_cor)
            self.assertEqual(info_cor["reason"], "perceptual_phash64_dhash256")

            ok_p4_far, _ = vault.check_candidate(cand_img, sha256="0" * 64, phash=_flip_bits(ref_ph, 4), dhash=_flip_bits(ref_dh, 40))
            self.assertTrue(ok_p4_far)

            ok_p6_far, _ = vault.check_candidate(cand_img, sha256="0" * 64, phash=_flip_bits(ref_ph, 6), dhash=_flip_bits(ref_dh, 40))
            self.assertTrue(ok_p6_far)

    def test_15_v2_3_colab_notebook_audit(self) -> None:
        """Verify SPECTRA_v2_3_Train_Colab_Pro.ipynb is valid JSON, targets MyDrive/SPECTRA_v2_3, and uses public slugs."""
        nb_path = V2_2_DIR / "SPECTRA_v2_3_Train_Colab_Pro.ipynb"
        self.assertTrue(nb_path.is_file())
        nb_obj = json.loads(nb_path.read_text(encoding="utf-8"))
        nb_text = "\n".join("".join(cell.get("source", [])) for cell in nb_obj.get("cells", []))
        self.assertNotIn("kaggle competitions download", nb_text)
        self.assertIn("MyDrive/SPECTRA_v2_3", nb_text)
        self.assertIn("tawsifurrahman/tuberculosis-tb-chest-xray-dataset", nb_text)
        self.assertIn("--rahman-tb-dir", nb_text)
        self.assertIn("vbookshelf/pneumothorax-chest-xray-images-and-masks", nb_text)
        self.assertIn("vbookshelf/tbx11k-simplified", nb_text)
        self.assertIn("xhlulu/vinbigdata-chest-xray-resized-png-1024x1024", nb_text)
        self.assertIn("zenodo.org/records/5548363", nb_text)

    def test_16_v2_4_tbx11k_sick_variants_latent_tb_and_vindr_masking(self) -> None:
        """Verify TBX11K s* variants become hard negatives, latent_tb maps to -9/fibrosis=1, and VinDr masks TB_ACT_INFILTRATE=-9."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tbx_dir = root / "tbx11k"
            tbx_dir.mkdir(parents=True)
            names = [
                "h0001.png",
                "s0001.png",
                "s0002.png",
                "s0003.png",
                "s0004.png",
                "s_test.png",
                "tb0001.png",
                "tb_lat01.png",
            ]
            for idx, nm in enumerate(names):
                cv2.imwrite(str(tbx_dir / nm), _make_synth_cxr(seed=1600 + idx, size=64))

            with open(tbx_dir / "data.csv", "w", newline="", encoding="utf-8") as cf:
                w = csv.writer(cf)
                w.writerow(["fname", "target", "image_type", "tb_type", "source"])
                w.writerow(["h0001.png", "no_tb", "healthy", "", "train"])
                w.writerow(["s0001.png", "no_tb", "sick_but_no_tb", "", "train"])
                w.writerow(["s0002.png", "no_tb", "sick_no_tb", "", "train"])
                w.writerow(["s0003.png", "no_tb", "other", "", "train"])
                w.writerow(["s0004.png", "no_tb", "non-tb", "", "train"])
                w.writerow(["s_test.png", "no_tb", "sick_but_no_tb", "", "test"])
                w.writerow(["tb0001.png", "tb", "tb", "active_tb", "train"])
                w.writerow(["tb_lat01.png", "tb", "tb", "latent_tb", "train"])

            recs = collect_tbx11k_records_v2_2(tbx_dir)
            by_name = {Path(r["raw_path"]).name: r for r in recs}
            self.assertNotIn("s_test.png", by_name)
            for sn in ("s0001.png", "s0002.png", "s0003.png", "s0004.png"):
                self.assertIn(sn, by_name)
                self.assertEqual(by_name[sn]["targets"]["TB_ACT_INFILTRATE"], LABEL_NEGATIVE)
                self.assertTrue(by_name[sn]["is_ptb_hard_negative"])

            lat = by_name["tb_lat01.png"]
            self.assertEqual(lat["targets"]["TB_ACT_INFILTRATE"], LABEL_UNANNOTATED)
            self.assertEqual(lat["targets"]["TB_INACT_FIBROSIS"], LABEL_POSITIVE)
            self.assertFalse(lat["is_ptb_hard_negative"])

            # VinDr collector: must mask TB_ACT_INFILTRATE=-9 on ALL rows & reject train_meta.csv
            vindr_dir = root / "vindr"
            (vindr_dir / "train").mkdir(parents=True)
            for idx in range(3):
                cv2.imwrite(str(vindr_dir / "train" / f"v_{idx}.png"), _make_synth_cxr(seed=1700 + idx, size=64))
            vindr_csv = vindr_dir / "train.csv"
            with open(vindr_csv, "w", newline="", encoding="utf-8") as vf:
                vw = csv.writer(vf)
                vw.writerow(["image_id", "class_name", "x_min", "y_min", "x_max", "y_max"])
                vw.writerow(["v_0", "No finding", "", "", "", ""])
                vw.writerow(["v_1", "Infiltration", "10", "10", "40", "40"])
                vw.writerow(["v_1", "Consolidation", "12", "12", "45", "45"])
                vw.writerow(["v_2", "Pulmonary fibrosis", "5", "5", "30", "30"])
                vw.writerow(["v_2", "Nodule/Mass", "20", "20", "35", "35"])
                vw.writerow(["v_2", "Pleural effusion", "5", "40", "25", "60"])
                vw.writerow(["v_2", "ILD", "10", "10", "50", "50"])

            v_recs = collect_vindr_cxr_records_v2_2(vindr_csv, vindr_dir / "train")
            self.assertEqual(len(v_recs), 3)
            for vr in v_recs:
                self.assertEqual(vr["targets"]["TB_ACT_INFILTRATE"], LABEL_UNANNOTATED)
            v_map = {r["patient_id"]: r for r in v_recs}
            self.assertEqual(v_map["vindr_v_1"]["targets"]["TB_ACT_CONSOLIDATION"], LABEL_POSITIVE)
            self.assertEqual(v_map["vindr_v_2"]["targets"]["TB_INACT_FIBROSIS"], LABEL_POSITIVE)
            self.assertEqual(v_map["vindr_v_2"]["targets"]["CA_SPN_NODULE"], LABEL_POSITIVE)
            self.assertEqual(v_map["vindr_v_2"]["targets"]["PLEURA_EFFUSION_RIGHT"], LABEL_POSITIVE)
            self.assertEqual(v_map["vindr_v_2"]["targets"]["ILD_RETICULAR"], LABEL_POSITIVE)

            meta_csv = vindr_dir / "train_meta.csv"
            meta_csv.write_text("image_id,dim0,dim1\nv_0,1024,1024\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                collect_vindr_cxr_records_v2_2(meta_csv, vindr_dir / "train")

    def test_17_v2_4_sanity_gate_regularization_dropout_and_scanner_aug(self) -> None:
        """Verify validate_manifest_sanity_v2_4 gates, TB label smoothing, dropout checkpoint compat, and aug bounds."""
        def _mk_rec(src: str, pid: str, split: str, pos_classes: Sequence[str] = (), neg_tb: bool = False):
            t = {lbl: LABEL_UNANNOTATED for lbl in PATHOLOGY_LABELS}
            if src == "TBX11K":
                t["TB_ACT_INFILTRATE"] = LABEL_NEGATIVE if neg_tb else LABEL_UNANNOTATED
            for c in pos_classes:
                t[c] = LABEL_POSITIVE
            return {"source": src, "patient_id": pid, "raw_path": f"{pid}.png", "split": split, "targets": t}

        good_records = []
        # 2 TB+ and 12 s* and 4 h* in train/val => 2/18 = 11.1% inside [0.04, 0.20]
        good_records.append(_mk_rec("TBX11K", "tbx_tb001", "train", ("TB_ACT_INFILTRATE",)))
        good_records.append(_mk_rec("TBX11K", "tbx_tb002", "val", ("TB_ACT_INFILTRATE",)))
        for i in range(10):
            good_records.append(_mk_rec("TBX11K", f"tbx_s{i:03d}", "train" if i < 7 else "val", neg_tb=True))
        for i in range(6):
            good_records.append(_mk_rec("TBX11K", f"tbx_h{i:03d}", "train" if i < 4 else "val", neg_tb=True))

        non_tb_active = [c for c in V24_REQUIRED_ACTIVE_CLASSES if c != "TB_ACT_INFILTRATE"]
        for i in range(4):
            good_records.append(_mk_rec("VinDr_CXR", f"vd_{i}", "train" if i < 3 else "val", non_tb_active))
        good_records.append(_mk_rec("NIH_ChestXray14_Relabeled", "nih_0", "train", ("AIR_HYPERINFLATION",)))
        good_records.append(_mk_rec("SIIM_ACR_Pneumothorax", "siim_0", "val", ("CRIT_PNEUMOTHORAX",)))

        rep = validate_manifest_sanity_v2_4(
            good_records,
            dedup_report={"passed": True, "leaked_into_manifest": 0},
            min_tbx_sick_non_tb=10,
            min_train_pos_per_active_class=1,
            min_val_pos_per_active_class=1,
        )
        self.assertTrue(rep["passed"])
        self.assertEqual(rep["tbx_sick_non_tb"], 10)
        self.assertEqual(rep["rahman_tb_count"], 0)
        self.assertEqual(rep["non_tb_source_infiltrate_violations"], 0)

        # Default min_tbx_sick_non_tb=2000 must fail when s* == 10 (or s* == 0)
        with self.assertRaises(ValueError):
            validate_manifest_sanity_v2_4(
                good_records,
                dedup_report={"passed": True, "leaked_into_manifest": 0},
                min_train_pos_per_active_class=1,
                min_val_pos_per_active_class=1,
            )

        # Fail on VinDr or NIH14 injecting TB_ACT_INFILTRATE=0
        bad_vindr = list(good_records) + [
            {"source": "VinDr_CXR", "patient_id": "bad_v", "raw_path": "bad_v.png", "split": "train", "targets": {"TB_ACT_INFILTRATE": 0}}
        ]
        with self.assertRaises(ValueError):
            validate_manifest_sanity_v2_4(bad_vindr, min_tbx_sick_non_tb=10, min_train_pos_per_active_class=1, min_val_pos_per_active_class=1)

        bad_nih = list(good_records) + [
            {"source": "NIH_ChestXray14_Relabeled", "patient_id": "bad_n", "raw_path": "bad_n.png", "split": "val", "targets": {"TB_ACT_INFILTRATE": 0}}
        ]
        with self.assertRaises(ValueError):
            validate_manifest_sanity_v2_4(bad_nih, min_tbx_sick_non_tb=10, min_train_pos_per_active_class=1, min_val_pos_per_active_class=1)

        # Fail on Rahman present
        bad_rah = list(good_records) + [_mk_rec("Rahman_TB_MultiHospital", "r_0", "train", ("TB_ACT_INFILTRATE",))]
        with self.assertRaises(ValueError):
            validate_manifest_sanity_v2_4(bad_rah, min_tbx_sick_non_tb=10, min_train_pos_per_active_class=1, min_val_pos_per_active_class=1)

        # Loss smoothing + max_w <= 8.0 check
        y_mat = np.full((20, len(PATHOLOGY_LABELS)), LABEL_UNANNOTATED, dtype=np.int64)
        y_mat[:, 0] = 0
        y_mat[0, 0] = 1
        pw = compute_v2_2_pos_weights(y_mat, max_w=8.0)
        self.assertLessEqual(float(pw.max()), 8.0)
        crit = PerClassWeightedBCEAndFocalLoss(pos_weight=pw, tb_label_smoothing=0.05)
        logits = torch.zeros((2, len(PATHOLOGY_LABELS)), dtype=torch.float32)
        t_batch = torch.full((2, len(PATHOLOGY_LABELS)), LABEL_UNANNOTATED, dtype=torch.int64)
        t_batch[0, 0] = 1
        t_batch[1, 0] = 0
        loss_out = crit(logits, t_batch)
        self.assertTrue(torch.isfinite(loss_out["total_loss"]))

        # Dropout=0.2 state_dict exact compatibility with dropout=0.0
        m0 = SpectraLHIV22Net(backbone_name="convnext_tiny", pretrained=False, dropout=0.0).eval()
        m2 = SpectraLHIV22Net(backbone_name="convnext_tiny", pretrained=False, dropout=0.2).eval()
        m2.load_state_dict(m0.state_dict(), strict=True)
        x_in = torch.randn(1, 3, 128, 128)
        with torch.no_grad():
            self.assertLess(float((m0(x_in)["pathology_logits"] - m2(x_in)["pathology_logits"]).abs().max()), 1e-6)

        # Scanner-domain augmentor stays strictly within [0, 1]
        aug = RadiologyAugmentorV22(gamma_prob=1.0, noise_prob=1.0, clahe_prob=1.0, max_crop_frac=0.10, seed=11)
        chw = np.clip(np.random.default_rng(5).uniform(0.05, 0.95, size=(3, 64, 64)).astype(np.float32), 0.0, 1.0)
        y_vec = np.zeros(len(PATHOLOGY_LABELS), dtype=np.int64)
        out_chw, _, _, _, _ = aug(chw, y_vec)
        self.assertGreaterEqual(float(out_chw.min()), 0.0)
        self.assertLessEqual(float(out_chw.max()), 1.0)

    def test_18_v2_4_colab_notebook_audit(self) -> None:
        """Verify SPECTRA_v2_4_Train_Colab_Pro.ipynb excludes Rahman, validates class_name, and enforces v2.4 gates."""
        nb_path = V2_2_DIR / "SPECTRA_v2_4_Train_Colab_Pro.ipynb"
        self.assertTrue(nb_path.is_file())
        nb_obj = json.loads(nb_path.read_text(encoding="utf-8"))
        nb_text = "\n".join("".join(cell.get("source", [])) for cell in nb_obj.get("cells", []))
        self.assertNotIn("tawsifurrahman/tuberculosis-tb-chest-xray-dataset", nb_text)
        self.assertNotIn("--rahman-tb-dir", nb_text)
        self.assertNotIn("kaggle competitions download", nb_text)
        self.assertIn("MyDrive/SPECTRA_v2_4", nb_text)
        self.assertIn("artifacts_v2_4", nb_text)
        self.assertIn("v2.4-training", nb_text)
        self.assertIn("KAGGLE_API_TOKEN", nb_text)
        self.assertIn("class_name", nb_text)
        self.assertIn("--sanity-mode", nb_text)
        self.assertIn("validate_manifest_sanity_v2_4", nb_text)
        self.assertIn("dropout=0.2", nb_text)
        self.assertIn("tb_label_smoothing=0.05", nb_text)
        self.assertIn("PARAMETRIC_ONLY_TRIAGE_HEADS", nb_text)

    def test_19_v2_5_vindr_consensus_tb_mapping_india_dadb_and_sanity_gate(self) -> None:
        """Verify VinDr consensus (>=2/3->1, 0/3->0 hard-neg vs normal, 1/3->-9), NIH/SIIM -9, India DA/DB, & v2.5 gate."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vd_dir = root / "vindr"
            (vd_dir / "train").mkdir(parents=True)
            for idx in range(5):
                cv2.imwrite(str(vd_dir / "train" / f"vd_{idx}.png"), _make_synth_cxr(seed=1900 + idx, size=64))

            # Minimal box train.csv + 3-radiologist global image_labels_train.csv
            box_csv = vd_dir / "train.csv"
            with open(box_csv, "w", newline="", encoding="utf-8") as bf:
                bw = csv.writer(bf)
                bw.writerow(["image_id", "class_name", "x_min", "y_min", "x_max", "y_max"])
                for idx in range(5):
                    bw.writerow([f"vd_{idx}", "No finding" if idx == 4 else "Consolidation", "5", "5", "30", "30"])

            glob_csv = vd_dir / "image_labels_train.csv"
            with open(glob_csv, "w", newline="", encoding="utf-8") as gf:
                gw = csv.writer(gf)
                gw.writerow(["image_id", "rad_id", "Pneumonia", "Tuberculosis", "No finding"])
                # vd_0: 3/3 TB+
                for r in ("R1", "R2", "R3"):
                    gw.writerow(["vd_0", r, 0, 1, 0])
                # vd_1: 2/3 TB+ (consensus positive)
                gw.writerow(["vd_1", "R1", 0, 1, 0])
                gw.writerow(["vd_1", "R2", 0, 1, 0])
                gw.writerow(["vd_1", "R3", 0, 0, 1])
                # vd_2: 1/3 ambiguous disagreement -> MUST mask as -9
                gw.writerow(["vd_2", "R1", 0, 1, 0])
                gw.writerow(["vd_2", "R2", 0, 0, 1])
                gw.writerow(["vd_2", "R3", 0, 0, 1])
                # vd_3: 0/3 TB, Pneumonia=1 -> 0 with is_ptb_hard_negative=True
                for r in ("R1", "R2", "R3"):
                    gw.writerow(["vd_3", r, 1, 0, 0])
                # vd_4: 0/3 TB, No finding=1 -> 0 with is_ptb_hard_negative=False
                for r in ("R1", "R2", "R3"):
                    gw.writerow(["vd_4", r, 0, 0, 1])

            v_recs = collect_vindr_cxr_records_v2_2(box_csv, vd_dir / "train", global_labels_csv=glob_csv)
            by_vid = {r["patient_id"]: r for r in v_recs}
            self.assertEqual(by_vid["vindr_vd_0"]["targets"]["TB_ACT_INFILTRATE"], LABEL_POSITIVE)
            self.assertEqual(by_vid["vindr_vd_1"]["targets"]["TB_ACT_INFILTRATE"], LABEL_POSITIVE)
            self.assertEqual(by_vid["vindr_vd_2"]["targets"]["TB_ACT_INFILTRATE"], LABEL_UNANNOTATED)
            self.assertEqual(by_vid["vindr_vd_3"]["targets"]["TB_ACT_INFILTRATE"], LABEL_NEGATIVE)
            self.assertTrue(by_vid["vindr_vd_3"]["is_ptb_hard_negative"])
            self.assertEqual(by_vid["vindr_vd_4"]["targets"]["TB_ACT_INFILTRATE"], LABEL_NEGATIVE)
            self.assertFalse(by_vid["vindr_vd_4"]["is_ptb_hard_negative"])

            # India NITRD DA collector + v2.5 pHash<=6 / dHash64<=6 vault check
            in_dir = root / "india"
            in_dir.mkdir()
            cv2.imwrite(str(in_dir / "da_test_px1.jpg"), _make_synth_cxr(seed=1910, size=64))
            cv2.imwrite(str(in_dir / "da_test_nx1.jpg"), _make_synth_cxr(seed=1911, size=64))
            in_recs = collect_india_dadb_records_v2_5(in_dir)
            in_map = {r["raw_filename"]: r for r in in_recs}
            self.assertEqual(in_map["da_test_px1.jpg"]["targets"]["TB_ACT_INFILTRATE"], LABEL_POSITIVE)
            self.assertEqual(in_map["da_test_nx1.jpg"]["targets"]["TB_ACT_INFILTRATE"], LABEL_NEGATIVE)
            self.assertEqual(in_map["da_test_px1.jpg"]["targets"]["CRIT_PNEUMOTHORAX"], LABEL_UNANNOTATED)

            vault25 = Tier1AndHoldoutExclusionVault.for_v2_5()
            self.assertEqual(vault25.phash_hamming_thr, 6)
            self.assertEqual(vault25.dhash64_hamming_thr, 6)
            self.assertEqual(vault25.dhash64_corroborated_phash_thr, 8)
            self.assertEqual(compute_dhash64(_make_synth_cxr(seed=1910, size=64)) >= 0, True)

            # Verify corroborated dHash64<=6 rule: blocks pHash<=8 & dHash64<=6, does NOT false-prune when pHash>8
            ref_v25 = root / "ref_v25.png"
            cand_v25 = root / "cand_v25.png"
            cv2.imwrite(str(ref_v25), _make_synth_cxr(seed=1920, size=128))
            cv2.imwrite(str(cand_v25), _make_synth_cxr(seed=1921, size=128))
            vault25.add_image(ref_v25, tier="tier1_shenzhen_montgomery")
            r_ph = vault25.entries[0]["phash"]
            r_dh64 = vault25.entries[0]["dhash64"]
            r_dh256 = vault25.entries[0]["dhash"]
            ok_corr_block, info_corr = vault25.check_candidate(
                cand_v25,
                sha256="f" * 64,
                phash=r_ph ^ ((1 << 7) - 1),
                dhash=r_dh256 ^ ((1 << 40) - 1),
                dhash64=r_dh64 ^ ((1 << 4) - 1),
            )
            self.assertFalse(ok_corr_block)
            self.assertEqual(info_corr["reason"], "perceptual_dhash64")
            ok_no_false_prune, _ = vault25.check_candidate(
                cand_v25,
                sha256="f" * 64,
                phash=r_ph ^ ((1 << 14) - 1),
                dhash=r_dh256 ^ ((1 << 40) - 1),
                dhash64=r_dh64 ^ ((1 << 4) - 1),
            )
            self.assertTrue(ok_no_false_prune)

            # Verify VinDr fallback: annotations_train.csv in vindr_global/, train_meta.csv in vindr_cxr/, & NaN x_min
            vg_dir = root / "vindr_global"
            vc_dir = root / "vindr_cxr"
            (vc_dir / "train").mkdir(parents=True)
            vg_dir.mkdir(parents=True)
            cv2.imwrite(str(vc_dir / "train" / "vg_0.png"), _make_synth_cxr(seed=1930, size=64))
            (vc_dir / "train_meta.csv").write_text("image_id,dim0,dim1\nvg_0,512,512\n", encoding="utf-8")
            ann_csv = vg_dir / "annotations_train.csv"
            ann_csv.write_text(
                "image_id,rad_id,class_name,x_min,y_min,x_max,y_max\n"
                "vg_0,R1,Pleural effusion,10,10,50,50\n"
                "vg_0,R2,No finding,,,,\n",
                encoding="utf-8",
            )
            gl_csv = vg_dir / "image_labels_train.csv"
            gl_csv.write_text(
                "image_id,rad_id,Tuberculosis,No finding\n"
                "vg_0,R1,1,0\nvg_0,R2,1,0\nvg_0,R3,0,1\n",
                encoding="utf-8",
            )
            vg_recs = collect_vindr_cxr_records_v2_2(ann_csv, vc_dir / "train", global_labels_csv=gl_csv)
            self.assertEqual(len(vg_recs), 1)
            self.assertEqual(vg_recs[0]["targets"]["TB_ACT_INFILTRATE"], LABEL_POSITIVE)
            self.assertEqual(vg_recs[0]["targets"]["PLEURA_EFFUSION_RIGHT"], LABEL_POSITIVE)
            # Non-existent or empty vindr dir returns [] cleanly
            self.assertEqual(collect_vindr_cxr_records_v2_2(ann_csv, root / "missing_test_dir"), [])

            # validate_manifest_sanity_v2_5 passes multi-hospital TB and rejects positive-only domain shortcut
            non_tb_active = [c for c in V24_REQUIRED_ACTIVE_CLASSES if c != "TB_ACT_INFILTRATE"]
            def _mk(src: str, pid: str, sp: str, tb: int, extra: Sequence[str] = ()):
                t = {lbl: LABEL_UNANNOTATED for lbl in PATHOLOGY_LABELS}
                t["TB_ACT_INFILTRATE"] = tb
                for c in extra:
                    t[c] = LABEL_POSITIVE
                return {"source": src, "patient_id": pid, "raw_path": f"{pid}.png", "split": sp, "targets": t}

            recs_v25 = []
            for i in range(6):
                recs_v25.append(_mk("TBX11K", f"tbx_tb{i}", "val" if i == 0 else "train", 1, non_tb_active if i == 0 else ()))
                recs_v25.append(_mk("TBX11K", f"tbx_s{i}", "val" if i == 0 else "train", 0))
                recs_v25.append(_mk("VinDr_CXR", f"vd_tb{i}", "val" if i == 0 else "train", 1, non_tb_active))
                recs_v25.append(_mk("VinDr_CXR", f"vd_neg{i}", "val" if i == 0 else "train", 0))
            recs_v25.append(_mk("NIH_ChestXray14_Relabeled", "nih_0", "train", -9, ("AIR_HYPERINFLATION",)))
            recs_v25.append(_mk("SIIM_ACR_Pneumothorax", "siim_0", "val", -9, ("CRIT_PNEUMOTHORAX",)))

            s25 = validate_manifest_sanity_v2_5(
                recs_v25,
                dedup_report={"passed": True, "leaked_into_manifest": 0},
                min_tbx_sick_non_tb=6,
                min_train_pos_per_active_class=1,
                min_val_pos_per_active_class=1,
            )
            self.assertTrue(s25["passed"])
            self.assertEqual(set(s25["supervised_tb_hospitals"]), {"TBX11K", "VinDr_CXR"})

            # Positive-only Belarus-like source MUST fail
            with self.assertRaises(ValueError):
                validate_manifest_sanity_v2_5(
                    recs_v25 + [_mk("Belarus_TB", "bel_1", "train", 1)],
                    min_tbx_sick_non_tb=6,
                    min_train_pos_per_active_class=1,
                    min_val_pos_per_active_class=1,
                )

            # Stratified split guarantees val TB+ for BOTH TBX11K and VinDr_CXR
            pre_split = [dict(r, split="train") for r in recs_v25]
            split_out = split_patients_70_15_15(pre_split, seed=42)
            tbx_val_pos = sum(1 for r in split_out if r["source"] == "TBX11K" and r["split"] == "val" and r["targets"]["TB_ACT_INFILTRATE"] == 1)
            vd_val_pos = sum(1 for r in split_out if r["source"] == "VinDr_CXR" and r["split"] == "val" and r["targets"]["TB_ACT_INFILTRATE"] == 1)
            self.assertGreaterEqual(tbx_val_pos, 1)
            self.assertGreaterEqual(vd_val_pos, 1)

    def test_20_v2_5_anti_shortcut_border_trim_and_radiometric_augmentor(self) -> None:
        """Verify deterministic safe border trim and v2.5 radiometric + JPEG/margin cutout augmentor."""
        from spectra_lhi_v2.dicom_windowing_and_cr_restore import (
            build_3ch_radiological_tensor,
            trim_dark_borders_safe,
        )

        # Synthetic 100x100 CXR with 10px black borders on all 4 sides
        img = np.zeros((100, 100), dtype=np.uint8)
        img[10:90, 10:90] = 140
        trimmed = trim_dark_borders_safe(img, dark_thresh=0.03, max_trim_frac=0.12, safety_margin_px=2)
        trimmed2 = trim_dark_borders_safe(img, dark_thresh=0.03, max_trim_frac=0.12, safety_margin_px=2)
        self.assertTrue(np.array_equal(trimmed, trimmed2))
        self.assertLessEqual(trimmed.shape[0], 86)
        self.assertGreaterEqual(trimmed.shape[0], 76)
        self.assertLessEqual(trimmed.shape[1], 86)
        self.assertGreaterEqual(trimmed.shape[1], 76)

        ten = build_3ch_radiological_tensor(img.astype(np.float32), target_size=64, trim_dark_borders=True)
        self.assertEqual(ten.shape, (3, 64, 64))
        self.assertGreaterEqual(float(ten.min()), 0.0)
        self.assertLessEqual(float(ten.max()), 1.0)

        aug = RadiologyAugmentorV22.for_v2_5(seed=77)
        self.assertEqual(aug.hflip_prob, 0.0)
        self.assertGreater(aug.compression_prob, 0.0)
        self.assertGreater(aug.cutout_prob, 0.0)
        y_vec = np.zeros(len(PATHOLOGY_LABELS), dtype=np.int64)
        chw = np.clip(np.random.default_rng(12).uniform(0.1, 0.9, size=(3, 64, 64)).astype(np.float32), 0.0, 1.0)
        out_chw, _, _, _, flipped = aug(chw, y_vec)
        self.assertFalse(flipped)
        self.assertEqual(out_chw.shape, (3, 64, 64))
        self.assertEqual(out_chw.dtype, np.float32)
        self.assertGreaterEqual(float(out_chw.min()), 0.0)
        self.assertLessEqual(float(out_chw.max()), 1.0)

    def test_21_v2_5_composite_selection_ema_ms_dropout_llrd_and_logit_penalty(self) -> None:
        """Verify worst-hospital composite selection, ModelEMA, 5x MS-Dropout + LLRD, IN22K fallback, and logit penalty."""
        overfit_one_hosp = compute_composite_checkpoint_score(0.95, {"TBX11K": 0.99, "VinDr_CXR": 0.62}, mode="composite_v2_5")
        balanced_hospitals = compute_composite_checkpoint_score(0.91, {"TBX11K": 0.91, "VinDr_CXR": 0.89}, mode="composite_v2_5")
        self.assertGreater(balanced_hospitals, overfit_one_hosp)

        m = SpectraLHIV22Net(backbone_name="convnext_tiny_in22k", pretrained=False, dropout=0.2, num_ms_dropout=5)
        self.assertIn(m.backbone_backend, ("timm", "torchvision_fallback"))
        groups = m.build_optimizer_param_groups(lr_head=1e-4, lr_backbone=1e-5, llrd=0.75)
        lrs = sorted({round(float(g["lr"]), 8) for g in groups})
        self.assertGreaterEqual(len(lrs), 4)  # head lr + multi-stage LLRD backbone lrs

        m.train()
        x = torch.randn(2, 3, 96, 96)
        out = m(x)
        self.assertEqual(out["pathology_logits"].shape, (2, len(PATHOLOGY_LABELS)))

        ema = ModelEMA(m, decay=0.999)
        ema.update(m)
        self.assertEqual(ema.updates, 1)

        crit = PerClassWeightedBCEAndFocalLoss(
            tb_label_smoothing=0.04,
            triage_label_smoothing=0.03,
            logit_penalty_weight=1e-3,
            logit_penalty_margin=2.5,
        )
        big_logits = torch.full((2, len(PATHOLOGY_LABELS)), 5.0)
        t_batch = torch.full((2, len(PATHOLOGY_LABELS)), LABEL_UNANNOTATED, dtype=torch.int64)
        t_batch[0, PATHOLOGY_LABELS.index("TB_ACT_INFILTRATE")] = 1
        t_batch[1, PATHOLOGY_LABELS.index("TB_ACT_INFILTRATE")] = 0
        sw = compute_tb_source_loss_weights([
            {"source": "TBX11K", "targets": {"TB_ACT_INFILTRATE": 1}},
            {"source": "TBX11K", "targets": {"TB_ACT_INFILTRATE": 1}},
            {"source": "TBX11K", "targets": {"TB_ACT_INFILTRATE": 1}},
            {"source": "TBX11K", "targets": {"TB_ACT_INFILTRATE": 1}},
            {"source": "VinDr_CXR", "targets": {"TB_ACT_INFILTRATE": 1}},
        ])
        self.assertGreater(sw["VinDr_CXR"], sw["TBX11K"])
        l_out = crit(
            big_logits,
            t_batch,
            tb_source_weight=torch.tensor([sw["TBX11K"], sw["VinDr_CXR"]], dtype=torch.float32),
        )
        self.assertGreater(float(l_out["logit_penalty_loss"]), 0.0)

    def test_22_v2_5_pneumo_normal_fp_guardrail_and_cross_hospital_calibration(self) -> None:
        """Verify v2.5 banner_threshold_pneumo enforces normal_only_fp <= 0.5% and writes cross-hospital diagnostics."""
        rng = np.random.default_rng(2028)
        n = 400
        n_cls = len(PATHOLOGY_LABELS)
        val_logits = rng.normal(-2.5, 0.7, size=(n, n_cls))
        val_targets = np.zeros((n, n_cls), dtype=np.int64)
        tb_idx = PATHOLOGY_LABELS.index("TB_ACT_INFILTRATE")
        ptx_idx = PATHOLOGY_LABELS.index("CRIT_PNEUMOTHORAX")

        # Assign TBX11K vs VinDr_CXR sources and PTX positives + normal PTX noise tail at ~3%
        val_sources = np.array(["TBX11K" if i < 200 else "VinDr_CXR" for i in range(n)])
        val_targets[:40, tb_idx] = 1
        val_targets[200:240, tb_idx] = 1
        val_logits[val_targets[:, tb_idx] == 1, tb_idx] = rng.normal(1.6, 0.6, size=80)

        # Make normals (indices 60..180 and 260..380) have 2 PTX outliers around 0.06, rest < 0.03, and PTX+ around 0.25..0.90
        ptx_pos_mask = np.zeros(n, dtype=bool)
        ptx_pos_mask[40:60] = True
        ptx_pos_mask[240:260] = True
        val_targets[ptx_pos_mask, ptx_idx] = 1
        val_logits[ptx_pos_mask, ptx_idx] = rng.normal(1.2, 0.7, size=40)
        val_logits[~ptx_pos_mask, ptx_idx] = -3.8
        # Inject 6 normal cases (~2.5%) at logit -2.7 (sigmoid ~0.063) that would trip a naive 4.3% threshold
        val_logits[60:66, ptx_idx] = -2.7

        with tempfile.TemporaryDirectory() as tmp:
            art = Path(tmp) / "art"
            cal = fit_per_class_platt_vs_isotonic(
                val_logits,
                val_targets,
                output_dir=art,
                val_sources=val_sources,
                version="v2.5",
            )
            self.assertTrue((art / "calibration_report_v2.5.csv").is_file())
            self.assertTrue((art / "cross_hospital_tb_diagnostics_v2.5.json").is_file())
            th_yaml = art / "thresholds_v2.5.yaml"
            th = select_locked_thresholds_v2_2(
                cal["calibrated_probs"],
                val_targets,
                th_yaml,
                version="v2.5",
                val_logits=val_logits,
                val_sources=val_sources,
            )
            sb = th["safety_banners"]
            self.assertTrue(sb["normal_fp_guard_enforced"])
            self.assertGreaterEqual(float(sb["banner_threshold_pneumo"]), 0.08)
            self.assertLessEqual(float(sb["val_normal_only_fp_rate"]), 0.005)
            self.assertIn("TBX11K", th["cross_hospital_tb_transfer"])
            self.assertIn("VinDr_CXR", th["cross_hospital_tb_transfer"])

    def test_23_v2_5_bootstrap_95ci_and_colab_notebook_audit(self) -> None:
        """Verify stratified bootstrap 95% CIs and SPECTRA_v2_5_Train_Colab_Pro.ipynb AST/cache/fix invariants."""
        import ast

        y = np.array([1] * 60 + [0] * 60, dtype=np.int64)
        p = np.concatenate([np.linspace(0.45, 0.98, 60), np.linspace(0.02, 0.55, 60)])
        ci = compute_stratified_bootstrap_ci(y, p, thr=0.50, n_boot=200, seed=42)
        self.assertEqual(ci["n_boot"], 200)
        for k in ("auroc", "sensitivity", "specificity", "ppv", "npv", "ece10"):
            lo, hi = ci[k]
            self.assertGreaterEqual(lo, 0.0)
            self.assertLessEqual(hi, 1.0)
            self.assertLessEqual(lo, hi)

        nb_path = V2_2_DIR / "SPECTRA_v2_5_Train_Colab_Pro.ipynb"
        self.assertTrue(nb_path.is_file())
        nb_obj = json.loads(nb_path.read_text(encoding="utf-8"))
        for idx, cell in enumerate(nb_obj.get("cells", [])):
            if cell.get("cell_type") == "code":
                ast.parse("".join(cell.get("source", [])), filename=f"SPECTRA_v2_5_cell_{idx}.py")
        nb_text = "\n".join("".join(cell.get("source", [])) for cell in nb_obj.get("cells", []))
        self.assertNotIn("tawsifurrahman/tuberculosis-tb-chest-xray-dataset", nb_text)
        self.assertNotIn("frapa/tbcnn", nb_text)
        self.assertIn("SPECTRA_CACHE_5TB/raw_zips", nb_text)
        self.assertIn("MyDrive/SPECTRA_v2_5", nb_text)
        self.assertIn("_SHARDS_COMPLETE.json", nb_text)
        self.assertIn("_run_streamed", nb_text)
        self.assertIn("pylibjpeg", nb_text)
        self.assertIn("imagehash", nb_text)
        self.assertIn("albumentations", nb_text)
        self.assertIn("v2.5-training", nb_text)
        self.assertIn("tuktuai/vindr-physionet-annotations", nb_text)
        self.assertIn("annotations_train.csv", nb_text)
        self.assertIn("vbookshelf/da-and-db-tb-chest-x-ray-datasets", nb_text)
        self.assertIn("convnext_tiny_in22k", nb_text)
        self.assertIn("use_ema=True", nb_text)
        self.assertIn("composite_v2_5", nb_text)
        self.assertIn("validate_manifest_sanity_v2_5", nb_text)


if __name__ == "__main__":
    unittest.main()
