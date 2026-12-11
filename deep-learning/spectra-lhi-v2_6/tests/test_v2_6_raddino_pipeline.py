"""Offline CI unit tests for SPECTRA-LHI v2.6 (RAD-DINO + All-Linear LoRA + Calibration + Preprocessing)."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

import cv2
import numpy as np
import torch
from transformers import Dinov2Config, Dinov2Model

REPO_ROOT = Path(__file__).resolve().parents[3]
DL_ROOT = REPO_ROOT / "deep-learning"
V2_6_DIR = DL_ROOT / "spectra-lhi-v2_6"
V2_2_DIR = DL_ROOT / "spectra-lhi-v2_2"
BACKEND_CNN = REPO_ROOT / "app-movil" / "backend-cnn"
APP_MOVIL = REPO_ROOT / "app-movil"

for _p in (str(V2_6_DIR), str(DL_ROOT), str(V2_2_DIR), str(BACKEND_CNN), str(APP_MOVIL)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _bootstrap_v2_6 as _v26_boot  # noqa: F401, E402
from spectra_lhi_v2.ontology_v2 import LABEL_NEGATIVE, LABEL_POSITIVE, LABEL_UNANNOTATED, PATHOLOGY_LABELS  # noqa: E402
from spectra_lhi_v2_6.calibrate_v2_6 import build_arg_parser as cal_arg_parser, run_calibration_and_lock_v2_6  # noqa: E402
from spectra_lhi_v2_6.evaluate_tier1_v2_6 import (  # noqa: E402
    _readonly_scalar_temperature_diagnostic,
    build_arg_parser as eval_arg_parser,
)
from spectra_lhi_v2_6.model_raddino_v2_6 import (  # noqa: E402
    RAD_DINO_LORA_TARGET_MODULES,
    SpectraRadDinoV26Net,
    build_arg_parser as model_arg_parser,
    load_merged_inference_checkpoint,
)
from spectra_lhi_v2_6.preprocessing_v2_6 import (  # noqa: E402
    RadDinoTrainAugmentorV26,
    V26PreprocessConfig,
    detect_and_fix_inverted_polarity,
    lung_roi_crop_safe_v26,
    prepare_raddino_uint8_518,
    preprocess_gray_to_raddino_tensor,
)
from spectra_lhi_v2_6.train_raddino_v2_6 import (  # noqa: E402
    MaskedBalancedBCELossV26,
    build_arg_parser as train_arg_parser,
    train_raddino_v2_6,
)


def _make_tiny_dinov2(image_size: int = 56, patch_size: int = 14) -> Dinov2Model:
    cfg = Dinov2Config(
        hidden_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        image_size=image_size,
        patch_size=patch_size,
    )
    return Dinov2Model(cfg)


class TestSpectraV26RadDinoPipeline(unittest.TestCase):
    def test_01_all_linear_lora_shapes_backward_and_merge_parity(self) -> None:
        tiny_backbone = _make_tiny_dinov2(image_size=56, patch_size=14)
        net = SpectraRadDinoV26Net(
            backbone_override=tiny_backbone,
            lora_r=4,
            lora_alpha=8,
            grad_checkpointing=True,
        )
        # Verify all 6 LoRA targets injected and NO base backbone weight is trainable
        injected = {n.split(".")[-1] for n, m in net.backbone.named_modules() if hasattr(m, "lora_A")}
        self.assertEqual(injected, set(RAD_DINO_LORA_TARGET_MODULES))
        for name, p in net.backbone.named_parameters():
            if "lora_" in name:
                self.assertTrue(p.requires_grad, f"LoRA param frozen unexpectedly: {name}")
            else:
                self.assertFalse(p.requires_grad, f"Base backbone param NOT frozen: {name}")

        x = torch.randn(2, 3, 56, 56)
        net.train()
        out = net(x)
        self.assertEqual(tuple(out["pathology_logits"].shape), (2, len(PATHOLOGY_LABELS)))
        self.assertEqual(tuple(out["cls_token"].shape), (2, 48))
        self.assertEqual(tuple(out["patch_pool"].shape), (2, 48))
        self.assertEqual(tuple(out["patch_attention_map"].shape), (2, 4, 4))
        attn_sums = out["patch_attention_map"].sum(dim=(1, 2))
        self.assertTrue(torch.allclose(attn_sums, torch.ones_like(attn_sums), atol=1e-5))

        loss = out["pathology_logits"].pow(2).mean()
        loss.backward()
        lora_grads = [p.grad.abs().sum().item() for n, p in net.backbone.named_parameters() if "lora_" in n and p.grad is not None]
        self.assertTrue(len(lora_grads) > 0 and max(lora_grads) > 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            merged_p = Path(tmp) / "merged.pt"
            net.merge_and_export_inference_checkpoint(merged_p)
            merged = load_merged_inference_checkpoint(merged_p, map_location="cpu")
            self.assertFalse(any(hasattr(m, "lora_A") for _, m in merged.named_modules()))

            net.eval()
            with torch.no_grad():
                o1 = net(x)
                o2 = merged(x)
            diff_logits = float((o1["pathology_logits"] - o2["pathology_logits"]).abs().max().item())
            diff_attn = float((o1["patch_attention_map"] - o2["patch_attention_map"]).abs().max().item())
            self.assertLess(diff_logits, 1e-4)
            self.assertLess(diff_attn, 1e-4)

    def test_02_preprocessing_border_strip_raddino_stats_and_no_hflip(self) -> None:
        # Synthetic CXR with wide dark borders + left bright cardiac region (should NEVER flip horizontally)
        img = np.zeros((240, 240), dtype=np.uint8)
        img[24:216, 30:210] = 85
        cv2.circle(img, (120, 120), 45, 165, -1)
        # Put intense marker cleanly on image-left (patient right) only
        img[60:110, 45:75] = 240

        cropped = lung_roi_crop_safe_v26(img, margin_frac=0.03, min_keep_frac=0.65)
        self.assertLess(cropped.shape[0], 240)
        self.assertLess(cropped.shape[1], 240)

        ten = preprocess_gray_to_raddino_tensor(img, cfg=V26PreprocessConfig())
        self.assertEqual(tuple(ten.shape), (3, 518, 518))
        # Exact 3-channel replication of official RAD-DINO mean/std normalization
        self.assertTrue(torch.allclose(ten[0], ten[1]))
        self.assertTrue(torch.allclose(ten[0], ten[2]))
        expected_pad = (0.0 - 0.5307) / 0.2583
        self.assertAlmostEqual(float(ten[0, 0, 0].item()), expected_pad, places=3)

        # Verify inverted polarity detector helper works opt-in while default remains False
        self.assertFalse(V26PreprocessConfig().auto_fix_inverted_polarity)
        inv = np.full((128, 128), 235, dtype=np.uint8)
        inv[25:105, 25:105] = 60
        fixed, was_inv = detect_and_fix_inverted_polarity(inv)
        self.assertTrue(was_inv)
        self.assertLess(float(fixed[0, 0]), 40.0)

        # Augmentor MUST NOT flip left-right
        aug = RadDinoTrainAugmentorV26(max_rotate_deg=0.0, max_shift_frac=0.0, scale_range=(1.0, 1.0), seed=7)
        self.assertFalse(aug.allow_horizontal_flip)
        asym = np.zeros((518, 518), dtype=np.uint8)
        asym[100:400, 60:180] = 220
        asym_aug = aug(asym)
        self.assertGreater(float(np.mean(asym_aug[:, :259])), float(np.mean(asym_aug[:, 259:])) + 30.0)

        # Train-only Random Corner Cutout masks stamped corners during training while leaving eval untouched
        stamped = np.full((518, 518), 110, dtype=np.uint8)
        stamped[:40, :40] = 250
        stamped[:40, -40:] = 250
        stamped[-40:, :40] = 250
        stamped[-40:, -40:] = 250
        eval_u8 = prepare_raddino_uint8_518(stamped, cfg=V26PreprocessConfig(apply_lung_roi_crop=False, apply_pct_clip_1_99=False))
        for corner in (eval_u8[:25, :25], eval_u8[:25, -25:], eval_u8[-25:, :25], eval_u8[-25:, -25:]):
            self.assertEqual(int(np.min(corner)), 250)

        cutout_aug = RadDinoTrainAugmentorV26(
            max_rotate_deg=0.0,
            max_shift_frac=0.0,
            scale_range=(1.0, 1.0),
            gamma_range=(1.0, 1.0),
            brightness_range=(0.0, 0.0),
            contrast_range=(1.0, 1.0),
            blur_or_sharpen_prob=0.0,
            downscale_sim_prob=0.0,
            corner_cutout_prob=1.0,
            corner_cutout_frac_range=(0.10, 0.14),
            corner_cutout_max_corners=2,
            seed=11,
        )
        aug_u8 = cutout_aug(stamped)
        masked_corners = sum(
            1
            for corner in (aug_u8[:40, :40], aug_u8[:40, -40:], aug_u8[-40:, :40], aug_u8[-40:, -40:])
            if int(np.min(corner)) < 200
        )
        self.assertIn(masked_corners, (1, 2))

    def test_03_temperature_calibration_restores_ptx_spn_and_guards_normal_fp(self) -> None:
        rng = np.random.default_rng(123)
        n = 400
        targets = np.full((n, len(PATHOLOGY_LABELS)), LABEL_UNANNOTATED, dtype=np.int64)
        logits = rng.normal(0.0, 0.3, size=(n, len(PATHOLOGY_LABELS))).astype(np.float64)

        for cls_name in ("TB_ACT_INFILTRATE", "CRIT_PNEUMOTHORAX", "CA_SPN_NODULE", "TB_ACT_CONSOLIDATION"):
            idx = PATHOLOGY_LABELS.index(cls_name)
            y = np.zeros(n, dtype=np.int64)
            y[:60] = 1
            rng.shuffle(y)
            targets[:, idx] = y
            # Deliberately overconfident logits (high temp ~2.5) so uncal ECE is terrible, temperature restores < 0.05
            logits[:, idx] = np.where(y == 1, rng.normal(4.5, 1.2, n), rng.normal(-4.5, 1.2, n))

        # Leave TB_ACT_CAVITATION poorly calibrated / single-class so it stays suppressed
        cav_idx = PATHOLOGY_LABELS.index("TB_ACT_CAVITATION")
        targets[:, cav_idx] = LABEL_NEGATIVE

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            npz_p = td / "val_outputs.npz"
            sources = np.array(["TBX11K" if i % 2 == 0 else "VinDr_CXR" for i in range(n)])
            np.savez_compressed(npz_p, logits=logits, targets=targets, sources=sources)

            out = run_calibration_and_lock_v2_6(
                val_outputs_npz=npz_p,
                artifact_dir=td / "art",
                thresholds_yaml_path=td / "thresholds_v2.6.yaml",
                ece_target=0.05,
                max_pneumo_normal_fp=0.005,
            )
            self.assertIn("CRIT_PNEUMOTHORAX", out["calibrated_classes"])
            self.assertIn("CA_SPN_NODULE", out["calibrated_classes"])
            self.assertIn("TB_ACT_INFILTRATE", out["calibrated_classes"])
            self.assertIn("TB_ACT_CAVITATION", out["suppressed_classes"])
            self.assertLessEqual(float(out["safety_banners"]["val_normal_only_fp_rate"]), 0.005)
            self.assertGreaterEqual(float(out["safety_banners"]["banner_threshold_pneumo"]), 0.08)

            diag = _readonly_scalar_temperature_diagnostic(
                logits[:, PATHOLOGY_LABELS.index("TB_ACT_INFILTRATE")],
                (targets[:, PATHOLOGY_LABELS.index("TB_ACT_INFILTRATE")] == 1).astype(np.int64),
                scale=1.0,
                bias=0.0,
                thr=float(out["tb_threshold"]["threshold"]),
            )
            self.assertIn("posthoc_scalar_T", diag)

    def test_04_loss_and_one_epoch_train_resume_and_dedup_gate(self) -> None:
        for loss_type in ("bce", "asl"):
            crit = MaskedBalancedBCELossV26(loss_type=loss_type, label_smoothing=0.02)
            lg = torch.randn(4, len(PATHOLOGY_LABELS), requires_grad=True)
            yt = torch.full((4, len(PATHOLOGY_LABELS)), LABEL_UNANNOTATED, dtype=torch.long)
            yt[:, 0] = torch.tensor([1, 0, 1, 0])
            loss = crit(lg, yt)["total_loss"]
            loss.backward()
            self.assertTrue(torch.isfinite(loss))

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # Build tiny synthetic dataset and manifest
            img_dir = td / "imgs"
            img_dir.mkdir(parents=True)
            manifest_p = td / "manifest.jsonl"
            rows = []
            for i in range(12):
                arr = np.full((64, 64), 90 + (i % 4) * 15, dtype=np.uint8)
                if i % 2 == 0:
                    cv2.circle(arr, (32, 32), 10, 210, -1)
                ip = img_dir / f"cxr_{i:02d}.png"
                cv2.imwrite(str(ip), arr)
                t = {k: LABEL_UNANNOTATED for k in PATHOLOGY_LABELS}
                t["TB_ACT_INFILTRATE"] = 1 if i % 2 == 0 else 0
                t["CRIT_PNEUMOTHORAX"] = 1 if i % 3 == 0 else 0
                t["CA_SPN_NODULE"] = 1 if i % 4 == 0 else 0
                rows.append({
                    "image_id": f"cxr_{i:02d}",
                    "split": "train" if i < 8 else "val",
                    "source": "TBX11K" if i % 2 == 0 else "VinDr_CXR",
                    "image_path": str(ip),
                    "is_ptb_hard_negative": bool(i % 2 == 1),
                    "targets": t,
                })
            manifest_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            bad_dedup = td / "bad_dedup.json"
            bad_dedup.write_text(json.dumps({"passed": True, "leaked_into_manifest": 1}), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                train_raddino_v2_6(
                    manifest_jsonl=manifest_p,
                    output_dir=td / "out_bad",
                    dedup_report_json=bad_dedup,
                    backbone_override=_make_tiny_dinov2(image_size=518, patch_size=14),
                )

            good_dedup = td / "good_dedup.json"
            good_dedup.write_text(json.dumps({"passed": True, "leaked_into_manifest": 0}), encoding="utf-8")
            out1 = train_raddino_v2_6(
                manifest_jsonl=manifest_p,
                output_dir=td / "out",
                dedup_report_json=good_dedup,
                epochs=1,
                batch_size=4,
                grad_accum_steps=1,
                num_workers=0,
                lora_r=4,
                lora_alpha=8,
                backbone_override=_make_tiny_dinov2(image_size=518, patch_size=14),
            )
            self.assertTrue(Path(out1["best_merged_ckpt"]).is_file())
            self.assertTrue(Path(out1["last_ckpt"]).is_file())

            # Resume for epoch 2 cleanly
            out2 = train_raddino_v2_6(
                manifest_jsonl=manifest_p,
                output_dir=td / "out",
                dedup_report_json=good_dedup,
                epochs=2,
                batch_size=4,
                grad_accum_steps=1,
                num_workers=0,
                lora_r=4,
                lora_alpha=8,
                resume_if_exists=True,
                backbone_override=_make_tiny_dinov2(image_size=518, patch_size=14),
            )
            self.assertEqual(len(out2["history"]), 2)

    def test_05_colab_notebook_and_shell_runner_flags_match_argparse(self) -> None:
        nb_path = V2_6_DIR / "SPECTRA_LHI_v2_6_Colab_L4.ipynb"
        sh_path = V2_6_DIR / "colab_l4_run_v2_6.sh"
        self.assertTrue(nb_path.is_file())
        self.assertTrue(sh_path.is_file())

        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertEqual((nb.get("metadata") or {}).get("accelerator"), "GPU")
        self.assertEqual(((nb.get("metadata") or {}).get("colab") or {}).get("gpuType"), "L4")

        all_cells = nb.get("cells") or []
        self.assertGreaterEqual(len(all_cells), 7)
        md0 = "".join(all_cells[0].get("source") or [])
        expected_url = "https://colab.research.google.com/github/syrzy-wna/spectra-ai-tb/blob/v2.6-raddino/deep-learning/spectra-lhi-v2_6/SPECTRA_LHI_v2_6_Colab_L4.ipynb"
        self.assertIn(expected_url, md0)

        code_sources = ["".join(c.get("source") or []) for c in all_cells if c.get("cell_type") == "code"]
        self.assertEqual(len(code_sources), 6)
        for idx, src in enumerate(code_sources):
            compile(src, f"SPECTRA_LHI_v2_6_Colab_L4_cell_{idx + 1}.py", "exec")

        sh_src = sh_path.read_text(encoding="utf-8")
        nb_full = "\n".join(code_sources)

        for corpus_name, text in (("notebook", nb_full), ("shell_runner", sh_src)):
            for req_tok in (
                "HF_HUB_DISABLE_XET",
                "PYTORCH_CUDA_ALLOC_CONF",
                "expandable_segments:True",
                "STAGE1_TRAIN_DONE",
                "STAGE2_CALIBRATE_DONE",
                "STAGE3_TIER1_DONE",
                "SPECTRA_LHI_v2_6_artifacts",
                "SPECTRA_v2_5",
            ):
                self.assertIn(req_tok, text, f"{req_tok} missing in {corpus_name}")

        # Verify every CLI flag passed to our 4 scripts matches live argparse options
        parsers = {
            "train_raddino_v2_6.py": set(train_arg_parser()._option_string_actions.keys()),
            "calibrate_v2_6.py": set(cal_arg_parser()._option_string_actions.keys()),
            "evaluate_tier1_v2_6.py": set(eval_arg_parser()._option_string_actions.keys()),
            "model_raddino_v2_6.py": set(model_arg_parser()._option_string_actions.keys()),
        }

        # Extract notebook command blocks & check flags against parsers
        expected_train_flags = {
            "--manifest-jsonl", "--output-dir", "--dedup-report-json", "--epochs",
            "--batch-size", "--grad-accum-steps", "--lr-lora", "--lr-head",
            "--loss-type", "--label-smoothing", "--resume-if-exists", "--no-export-merged-on-best",
        }
        expected_cal_flags = {"--val-outputs-npz", "--artifact-dir", "--thresholds-yaml"}
        expected_eval_flags = {
            "--ckpt-path", "--calibrator-npz", "--thresholds-yaml", "--exp-log-json",
            "--dedup-report-json", "--output-json", "--output-md", "--batch-size",
            "--n-boot", "--local-cache-dir",
        }
        expected_merge_flags = {"--ckpt-path", "--output-path"}

        self.assertTrue(expected_train_flags.issubset(parsers["train_raddino_v2_6.py"]))
        self.assertTrue(expected_cal_flags.issubset(parsers["calibrate_v2_6.py"]))
        self.assertTrue(expected_eval_flags.issubset(parsers["evaluate_tier1_v2_6.py"]))
        self.assertTrue(expected_merge_flags.issubset(parsers["model_raddino_v2_6.py"]))

        for flg in expected_train_flags | expected_cal_flags | expected_eval_flags | expected_merge_flags:
            self.assertIn(flg, nb_full, f"Notebook missing CLI flag {flg}")
            self.assertIn(flg, sh_src, f"Shell script missing CLI flag {flg}")

        # Also validate every `--flag` token inside shell script command blocks for our 4 scripts
        for script_name, valid_opts in parsers.items():
            # Grab up to 15 lines after each invocation of script_name in sh_src
            for m in re.finditer(re.escape(script_name) + r"([\s\S]{0,600}?)(?:\n\s*\n|\n\s*fi|\n\s*date)", sh_src):
                block = m.group(1)
                found_flags = set(re.findall(r"(--[a-z0-9-]+)", block))
                unknown = found_flags - valid_opts
                self.assertEqual(unknown, set(), f"Unknown flags {unknown} for {script_name} in sh_src")


if __name__ == "__main__":
    unittest.main()
