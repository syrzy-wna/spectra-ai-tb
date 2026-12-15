# Changelog — SPECTRA AI-TB (SPECTRA-LHI)

All notable software, safety rule-engine, UI, and clinical report changes are documented in this file.

## [v2.6.5] — 2026-12-14 (Hospital-Grade WeasyPrint PDF, Anatomical Lung/Heart CTR Contours & Live Production Rollout)

> **Live Cloud Run Cutover (`spectrapkdkn`, `asia-southeast1`):** Deployed `100%` live traffic to revision `spectrapkdkn-00044-jiy` (instant rollback target `spectrapkdkn-00041-tuv`, `4 vCPU / 4 GiB RAM`, Gunicorn `1w/8t`, commit `799a5ba`); verified with `81/81` Python tests across `11` suites and `npm run build:prod` passing.

### Added / Changed (`v2.6.5`)
- **Hospital-Grade `WeasyPrint 70.0` 2-Page A4 PDF (`report_generator.py`):** Replaced PyMuPDF Story rendering with `WeasyPrint 70.0` full-CSS rendering for an exact 2-page A4 KKM/PKDKN clinical PDF (`app-movil/report_generator.py` and `app-movil/backend-cnn/report_generator.py` byte-for-byte SHA256-synced) with aligned Page 2 MO sign-off checkboxes (`MO Clinical Amendment`, `Order GeneXpert / Sputum AFB x3`, `Order Tier 1 Spirometry / LDCT`).
- **Additive Anatomical Lung/Heart Contours & 3-Case CTR Gate (`anatomy_seg_v2_6_5.py`):** Added `AnatomySeg v2.6.5` (`spectra_anatomy_seg_v2_6_5.ts`, `384px`, `ConvNeXt-Tiny + FPN`, `sha256: db11a59a6bd4`) restoring genuine per-image Right Lung, Left Lung, and Heart contours plus automatic 3-case Cardiothoracic Ratio (CTR) gating (`valid` bilateral frontal CXR / `partial_view` `< 35%` symmetry withholding contours & CTR / `obscured_silhouette`), while keeping `RAD-DINO v2.6.1` pathology weights (`best_v2_6_merged.pt`, `sha256: 649ad18ca6f9`) strictly frozen with zero numerical regression.
- **Safety Banner & Hardware QA Hardening (`server.py`):** Deduplicated overlapping `[JS-2]`/`[JS-3]` safety banners, tightened the external ECG hardware detector inside the thoracic field, and aligned clean Low-Risk AI CAD captions when zero active heatmap zones fire.
- **Multi-Vendor DICOM & JKN Terengganu 45-Case Local Readiness Hardening (`2026-12-15`):**
  - Blocked explicit non-chest DICOM `Modality`/`BodyPartExamined` (`COCCYX`, `PELVIS`, `ABDOMEN`, `KNEE`, `CT`, `MR`) and disabled `ImageOps.invert` on `MONOCHROME2` DICOMs (`backend-validate-xrays/server.py`, `dicom_utils.py`), eliminating `UserWarning` float VOI-LUT warnings (`0/105` warnings across 12 vendors).
  - Trimmed dark PACS letterbox borders inside `AnatomySegV265.segment_and_measure` with full `(in_h, in_w)` mask remapping (`anatomy_seg_v2_6_5.py`), recovering bilateral CTR on valid PACS PNGs (`CASE_039 -> 0.459`, `CASE_040 -> 0.677`) while rejecting spine/abdomen views.
  - Added third-party CAD color heatmap overlay QA detection (`_detect_cad_color_overlay` / `_merge_cad_overlay_qa` in `backend-cnn/server.py`, `0/45` DX false positives vs `43/43` Lunit OT capture), aligned `[JS-4]` CTR threshold comparison to `round(ctr_num, 2) > ctr_limit` (`report_generator.py`), and added top-left PDPA burned-in corner PHI redaction before GCS archival (`_redact_burned_in_corner_phi_png` in `gcs_archive.py`).

---

## [v2.6.4] — 2026-12-14 (5-Level Clinical Triage Priority, Score Parity & PDF Integrity)

- **Unified 5-Tier Headline & Canonical Score Parity (`report_generator.py`):** Added deterministic 5-level clinical headline waterfall (`resolve_v2_6_headline`) surfacing dominant malignancy/pneumonia findings alongside Borderline TB sub-notes, unified Fibrosis/ILD and 8-class calibrated score parity across Web UI/API/PDF, eliminated the leaked `REF-00000000` footer block, standardized `CALIBRATED TB (TEMP)` calibration headers, and consolidated `[JS-1]` saliency gating (`35%–49.9%` class range, suppressed under low-risk/emergency).

---

## [v2.6.3] — 2026-12-14 (Whole-App Reliability, DICOM/CLIP Hardening & Clinical AI CPG Alignment)

- **3-Engine MOH CPG Assistant & DICOM/Auth Hardening (`clinical_assistant_v2.py`, `backend-chat/server.py`, `backend-validate-xrays/server.py`):** Integrated the 3-Engine MOH CPG Clinical AI Assistant (`ClinicalAssistantV2`, 14 indexed CPGs, graceful HTTP 402 fallback) and `Verified CPG Q&A (99)` browser into primary `v2.6` cutover, added multi-frame/RGB/VOI-LUT 16-bit DICOM decoding, PACS drag-to-pan zoom, IDOR-protected report endpoints, and auth session revocation hardening.

---

## [v2.6.2] — 2026-12-13 (Clinical Safety Alignment, JS-5 White-Out Net & Direct PDF Delivery)

- **Pilot Scope & Safety Rules (`report_generator.py`, `raddino_v2_6_engine.py`):** Aligned pilot clinical scope (PTB Triage + Emergency Pneumothorax, 100% MO review), added `JS-5` Unilateral Hemithorax White-Out safety net, strict `89.9%` `BS-1` Pneumothorax banner alignment, consistent `JS-3` escalation for non-TB findings `>= 40%`, and popup-blocker-proof direct `Blob` PDF download.

---

## [v2.6.1-shadow-rc1] — 2026-12-12 (RAD-DINO Merged Bundle, Tier-1 `0.9500` AUROC & Silent Shadow Engine)

> **Colab Pro L4 Training (`MyDrive/SPECTRA_LHI_v2_6_artifacts/RELEASE_V2_6_1_SHADOW_BUNDLE/`):** `microsoft/rad-dino` (`ViT-B/14` + All-Linear LoRA `r=16`, `alpha=32`, merged into zero-PEFT `best_v2_6_merged.pt` `348.104 MB`), Epoch 4 best (`val_macro_auroc = 0.9398`, `val_tb = 0.9848`, `val_tb_tbx11k = 0.98607`, `val_tb_vindr = 0.98314`, `val_tb_india = 0.87543`, `val_pneumo = 0.9778`, `val_spn = 0.8646`).  
> **Governance Verdict:** **`CONDITIONAL_GO_PILOT_WITH_MO_REVIEW`** (`11/13` strict checks passed) — Deployed ONLY behind feature-flagged **Silent Shadow Mode** (`SHADOW_V26_ENABLED=false` by default). Live `v2.1.1-prod` on Cloud Run remains untouched.

### Added / Changed (`v2.6.1`)
- **Verified `RELEASE_V2_6_1_SHADOW_BUNDLE` & Backported `calibrate_v2_6.py`:** Downloaded and SHA256-verified all 10 release files against `RELEASE_MANIFEST_v2.6.1.json`, stored lightweight metadata/reports in `artifacts_v2_6_1/`, synced `config/thresholds_v2.6.yaml` (`TB_ACT_INFILTRATE = 3.6%`, `banner_threshold_pneumo = 89.9%` with val normal FP `0.479%`), enforced `min_temp = 1.0` in `fit_temperature_1d`, and backported `select_tb_triage_threshold_v2_6` (`val_sens >= 0.96` with `val_spec >= 0.80` -> `0.95 -> 0.93 -> 0.90` fallback). Restored **11 active calibrated heads** (`ECE10 < 0.05`), notably `CRIT_PNEUMOTHORAX` (`0.01741`) and `CA_SPN_NODULE` (`0.03889`).
- **Locked Zero-Refit Tier-1 External Validation (`n=800`, 1,000 Bootstrap CIs):**
  - **Combined (`n=800`):** PTB AUROC **`0.9500`** (`0.9323–0.9659`), AUPRC `0.9653`, Sens **`0.8909`** (`0.8604–0.9188`), Spec **`0.9163`** (`0.8891–0.9433`), PPV **`0.9117`**, NPV **`0.8964`**, Anti-Saturation **`4.75%` (`244` bins, `PASS <= 5%`)**, Normal PTX Banner FP **`0.00%` (`0/406`)**, `0/50,724` leakage (`39,878` clean).
  - **Montgomery (`n=138`):** PTB AUROC **`0.9226`** (`0.8677–0.9679`), Sens `0.7931`, Spec `0.8875`, PPV `0.8364`, NPV `0.8554`, ECE10 `0.15817`.
  - **Shenzhen (`n=662`):** PTB AUROC **`0.9548`** (`0.9370–0.9723`), Sens `0.9077`, Spec `0.9233`, PPV `0.9242`, NPV `0.9066`, ECE10 `0.15100`.
  - **2 Remaining Strict-Gate Flags:** (1) `ECE10 = 0.15224` (`>= 0.08`) caused by val-to-Tier-1 prevalence shift (`~5.6%` -> `49.25%`; drops to `0.02773` under scalar prior shift); (2) `4/800` (`0.50%`) natural `88.0%/99.0%` rounding occurrences with zero clamps.
- **Production-Safe Silent Shadow Mode (`shadow_v2_6_engine.py`, `server.py`) & Site-Calibration Toolkit (`evaluate_local_blind_audit_v2_6.py`, `deploy_shadow_v2_6_1.md`):** Added feature-flagged (`SHADOW_V26_ENABLED=false`), SHA256-verified, non-blocking bounded-queue (`max_workers=1`, `maxsize=4`, `timeout=15s`) Zero-PII shadow evaluation behind `/analyze-image` alongside offline blind-audit and `>= 100`-scan site-calibration scripts.

---

## [v2.5.0-rc1] — 2026-12-11 (Round 3: Colab Pro `v2.5` Multi-Hospital Validation & Locked Tier-1 Gate)

> **Colab Pro Training (`MyDrive/SPECTRA_v2_5/`):** Epoch 8 best (`composite_score = 0.89582`, `val_macro_auroc = 0.8816`, `val_tb = 0.9726`, `val_tb_tbx11k = 0.96329`, `val_tb_vindr = 0.97354`, `val_tb_india = 0.91003`, `val_pneumo = 0.9369`, `val_spn = 0.7922`; early-stopped at Epoch 16).  
> **Governance Verdict:** **`NO_GO`** (`Core Tier-1 Threshold Gate Not Met` — passed 7/13 automated checks) — live `v2.1.1-prod` on Cloud Run (`main`), `feat/clinical-ai-cpg`, `v2.2-training`, `v2.3-training`, and `v2.4-training` remain untouched.

### Added / Changed (Round 3 `v2.5`)
- **Synced Locked `v2.5` Artifacts & Calibration (`artifacts_v2_5/`, `config/thresholds_v2.5.yaml`):** Verified zero Tier-1 leakage across `50,724` candidates (`39,878` clean retained; `3,788` blocked by `pHash64`, `4,891` by corroborated `dHash64`, `2,167` internal dupes removed; `0` Rahman; `0` Tier-1 leaked), keeping `spectra_lhi_v2_2.ts` (`143.7 MB`) and `calibrator_v2_2.npz` gitignored. Locked `TB_ACT_INFILTRATE = 4.5%` (`0.045`, val sens `0.9018`, spec `0.9233`; transfer: TBX11K `0.9000`/`0.9011`, VinDr `0.8816`/`0.9342`, India NITRD `1.0000`/`0.6471`) and `banner_threshold_pneumo = 65.5%` (`0.655`, val normal-only FP `0.479% <= 0.5%`). All 6 primary triage heads used `platt`, with `TB_ACT_INFILTRATE` ECE10 = `0.01592`, `TB_ACT_CONSOLIDATION` `0.03947`, `TB_INACT_FIBROSIS` `0.03308`, and `CA_MASS` `0.04830` (`9` active heads calibrated `< 0.05`); `CRIT_PNEUMOTHORAX` (`platt_ece10 = 0.06878`) and `CA_SPN_NODULE` (`platt_ece10 = 0.09197`) exceeded the `< 0.05` ECE gate and were therefore strictly suppressed (`0.0` / `None`) at runtime alongside the 6 unannotated heads (`8` total suppressed).
- **Zero-Disk HTTP 206 Range Streaming (`evaluate_tier1_v2_2.py`):** Added `_inspect_remote_zip`, `_fetch_remote_zip_entry`, and `_prepare_remote_zip_stream` with CRC32 verification and full fallback to `_download_with_fallback`, preventing local `[Errno 28]` disk-exhaustion stalls on `3.5+ GB` remote archives.
- **Locked Tier-1 External Validation (`evaluate_tier1_v2_2.py`, `tier1_validation_report_v2.5.md`, `tier1_validation_metrics_v2.5.json`):** Zero-refit evaluation on `800` Tier-1 CXRs with 1,000-iteration stratified bootstrap 95% CIs (`7/13` checks passed; **first version to pass anti-saturation `<= 5.0%`**):
  - **Shenzhen (`n=662`):** PTB AUROC `0.8415` (`0.8090`–`0.8732`), AUPRC `0.8880`, Sens `0.7440` (`0.6964`–`0.7917`), Spec `0.7975` (`0.7515`–`0.8405`), PPV `0.7911`, NPV `0.7514`, ECE10 `0.22327`, max 1-d.p. `4.53%` (`1.2%`); read-only `50%/30%/20%` Sens `0.5238`/`0.5804`/`0.6131` (Spec `0.9939`/`0.9877`/`0.9663`).
  - **Montgomery (`n=138`):** PTB AUROC `0.8345` (`0.7567`–`0.9011`), AUPRC `0.8441`, Sens `0.8793` (`0.7931`–`0.9655`), Spec `0.3875` (`0.2750`–`0.4875`), PPV `0.5100`, NPV `0.8158`, ECE10 `0.14224`, max 1-d.p. `2.90%` (`2.8%`); read-only `50%/30%/20%` Sens `0.5345`/`0.5690`/`0.6207` (Spec `0.9750`/`0.9375`/`0.9250`).
  - **Combined (`n=800`):** PTB AUROC `0.8322` (`0.8020`–`0.8609`), AUPRC `0.8758`, Sens `0.7640` (`0.7208`–`0.8071`), Spec `0.7167` (`0.6724`–`0.7586`), PPV `0.7236` (`0.6921`–`0.7562`), NPV `0.7578` (`0.7234`–`0.7930`), ECE10 `0.20784` (`0.18556`–`0.22771`), `285` unique 1-d.p. bins with max identical rate **`3.75%`** (`PASS <= 5.0%`), `3/800` at `88.0%`/`99.0%`, and PTX Normal-only banner FP `0.00%` (`0/406`, `CRIT_PNEUMOTHORAX` suppressed at runtime due to val `platt_ece10=0.06878`).

---

## [v2.5.0-prep] — 2026-12-07 (Branch `v2.5-training`: Multi-Hospital Anti-Shortcut Architecture & Colab Pro Pipeline)

> **Baseline Preservation:** Live `v2.1.1-prod` (`main`), `feat/clinical-ai-cpg`, `v2.2-training` (`734fac5`), `v2.3-training` (`c4f7207`), and `v2.4-training` (`43bcee2`) remain completely untouched.  
> **Colab Target:** Isolated Google Drive folder `MyDrive/SPECTRA_v2_5/` via [`SPECTRA_v2_5_Train_Colab_Pro.ipynb`](deep-learning/spectra-lhi-v2_2/SPECTRA_v2_5_Train_Colab_Pro.ipynb).

### Added / Changed (Pre-Training `v2.5`)
- **Multi-Hospital Active TB Supervision (`dataset_builder_v2_2.py`, `audit_manifest_shortcuts_v2_5.py`):** Added PhysioNet `VinDr-CXR` 3-radiologist consensus parsing (`>=2/3 -> 1`, unanimous `0/3 -> 0` sick hard-neg & healthy, ambiguous `1/3 -> -9`) plus optional `image_labels_test.csv` 5-rad consensus panel and balanced `India_NITRD_DADB` (`125` TB+ / `153` TB- across DA JPG & DB DICOM scanners); kept `NIH14` & `SIIM` strictly `-9` on `TB_ACT_INFILTRATE`, excluded `Rahman_TB` and positive-only `Belarus_TB`, enforced `>= 15%` per-hospital TB+ & hard-neg representation in `val`, and enforced `SHA-256 + pHash64 <= 6 + dHash64 <= 6 + dHash256 <= 12` Tier-1 dedup (`validate_manifest_sanity_v2_5`).
- **Scanner-Shortcut Neutralization (`dicom_windowing_and_cr_restore.py`, `colab_shard_packer_v2_2.py`, `augment_v2_2.py`, `spectra_lhi_v2_runtime.py`):** Added deterministic `trim_dark_borders_safe` (capped at `<= 12%`/edge before 1:1 letterboxing), disabled `hflip` for cardiac-situs integrity (`hflip_prob=0.0`), and added JPEG/downscale-upscale compression simulation + margin-biased CoarseDropout/Cutout (`RadiologyAugmentorV22.for_v2_5`).
- **IN22K ConvNeXt + EMA + 5× Multi-Sample Dropout + LLRD + Worst-Hospital Selection (`model_v2_2.py`, `losses_v2_2.py`, `train_v2_2.py`):** Added `convnext_tiny_in22k` (`timm` `convnext_tiny.fb_in22k_ft_in1k_384` with `torchvision` fallback), `ModelEMA (0.999)`, 5× Multi-Sample Dropout, `LLRD=0.75`, `tb_label_smoothing=0.04` / `triage_label_smoothing=0.03`, logit penalty (`1e-3`, margin `2.5`), per-source TB loss/sampler balancing, and composite checkpoint selection `0.5 * val_macro + 0.5 * min(val_tb_tbx11k, val_tb_vindr)` saving `val_sources` in `val_outputs_best.npz`.
- **Cross-Hospital Platt Calibration, Normal-FP Guard & 1,000-Iter Bootstrap CIs (`calibrate_and_export_v2_2.py`, `evaluate_tier1_v2_2.py`):** Enforced L2-regularized Platt scaling (`triage_l2_reg=0.05, max_slope=2.0`), logged `calibration_report_v2.5.csv` & `cross_hospital_tb_diagnostics_v2.5.json`, enforced `banner_threshold_pneumo` `normal_only_fp <= 0.5%` (`>= 8%` safety floor), added 1,000-iter stratified bootstrap 95% CIs, read-only 2-view TTA diagnostic (`--eval-tta`), and 5-way benchmark table (`v2.1.1`–`v2.5`). Verified `23/23` `test_v2_2_pipeline.py`, `8/8` `test_v2_1_1_safety_and_ci.py`, `3/3` `test_auth_and_report_gate.py`, and CPU 512×512 TorchScript median latency `0.617s` (`max_abs_logit_diff=0.0`, `cam_min_spearman=1.0`).

---

## [v2.4.0-rc1] — 2026-12-07 (Round 3: Colab Pro `v2.4` Artifacts, CPU Platt Calibration & Locked Tier-1 Gate)

> **Colab Pro Training (`MyDrive/SPECTRA_v2_4/`):** Epoch 15 best (`Val Macro AUROC 0.9185`, `val_tb 0.9989`, `val_pneumo 0.9432`, `val_spn 0.8109`, plateaued after Epoch 15 across 19 epochs; `overall ECE10 0.00289`; `max_abs_logit_diff = 0.0`, `cam_min_spearman = 1.0`).  
> **Governance Verdict:** **`NO_GO`** (`Core Tier-1 Threshold Gate Not Met` — passed 7/13 automated checks) — live `v2.1.1-prod` on Cloud Run (`main`), `feat/clinical-ai-cpg`, `v2.2-training`, and `v2.3-training` remain untouched.

### Added / Changed (Round 3 `v2.4`)
- **CPU Platt Calibration, Threshold Locking & TorchScript Export (`artifacts_v2_4/`, `config/thresholds_v2.4.yaml`):** Verified all 6 `PARAMETRIC_ONLY_TRIAGE_HEADS` use `selected_method = platt` with `ECE10 < 0.015` (`TB_ACT_INFILTRATE=0.00482`, `TB_ACT_CONSOLIDATION=0.00864`, `TB_INACT_FIBROSIS=0.01414`, `CA_SPN_NODULE=0.00513`, `CA_MASS=0.00737`, `CRIT_PNEUMOTHORAX=0.01191`), `overall ECE10 = 0.00289`, locked `TB_ACT_INFILTRATE = 89.6%`, `banner_threshold_pneumo = 4.3%`, and `100%` TorchScript equivalence (`max_abs_logit_diff = 0.0`, `cam_min_spearman = 1.0`). Audited `47,446` candidates (`44,590` clean retained, `8,094` TBX11K incl. `3,620` sick non-TB `s*` hard negatives, `0` Rahman, `0` Tier-1 leaked).
- **Locked Tier-1 External Validation (`evaluate_tier1_v2_2.py`, `tier1_validation_report_v2.4.md`, `tier1_validation_metrics_v2.4.json`):** Zero-refit evaluation on `800` Tier-1 CXRs (`7/13` gate checks passed):
  - **Montgomery (`n=138`):** PTB AUROC `0.8112` (vs `v2.3` `0.7709`), AUPRC `0.8291`, Sens `0.5000`, Spec `0.9750`, PPV `0.9355`, ECE10 `0.17140`; read-only `50%/30%/20%` Sens `0.6379`/`0.6724`/`0.6724` (Spec `0.9000`/`0.8500`/`0.8375`).
  - **Shenzhen (`n=662`):** PTB AUROC `0.7742`, AUPRC `0.7528`, Sens `0.6429`, Spec `0.8712`, PPV `0.8372`, ECE10 `0.21774`; read-only `50%/30%/20%` Sens `0.7470`/`0.7649`/`0.7798` (Spec `0.7025`/`0.6012`/`0.5644`).
  - **Combined (`n=800`):** PTB AUROC `0.7837`, AUPRC `0.7584`, Sens `0.6218` (`4.8x` `v2.3`'s `0.1294`), Spec `0.8916`, PPV `0.8478`, NPV `0.7084`, ECE10 `0.20533` (`46%` lower than `v2.3` `0.38385`), `305` unique 1-d.p. values (`9.75%` at `0.2%`, `3/800` at `88/99%`), PTX Normal-only banner FP (`>=4.3%`) `3.69%` (`15/406`).
- **Diagnostic Summary (`val_tb_auroc = 0.9989` & Montgomery Raw Logits):** Non-TB sources (`VinDr=2,182`, `SIIM=1,795`, `NIH14=1,388`) are properly masked (`-9`); `val_tb_auroc = 0.9989` arises solely within single-domain `TBX11K` validation (`94` `tb*` `+3.634` median logit vs `557` `h*` `-3.678` & `539` `s*` `-3.683`), pushing the locked val threshold to `89.6%`. Read-only Montgomery raw-logit check confirms `TB_ACT_INFILTRATE` median logit flipped positive (`TB+` `-3.070/+2.299/+3.592` vs `TB-` `-3.639/-2.030/+0.353`, AUROC `0.8112`), while multi-source `TB_ACT_CONSOLIDATION` (`AUROC 0.8666`) and `TB_INACT_FIBROSIS` (`AUROC 0.9084`; `TB+` `+1.476` vs `TB-` `-2.232`) show strong cross-hospital TB generalization.

---

## [v2.4.0-prep] — 2026-12-06 (Branch `v2.4-training`: Forensic Anti-Shortcut Remediation & Colab Pro Pipeline)

> **Baseline Preservation:** Live `v2.1.1-prod` (`main`, rev `spectrapkdkn-00024-g6q`), `v2.2-training` (`734fac5`), and `v2.3-training` (`c4f7207`) remain completely untouched.  
> **Colab Target:** Isolated Google Drive folder `MyDrive/SPECTRA_v2_4/` via [`SPECTRA_v2_4_Train_Colab_Pro.ipynb`](deep-learning/spectra-lhi-v2_2/SPECTRA_v2_4_Train_Colab_Pro.ipynb).

### Fixed / Added (Pre-Training Pipeline)
- **Restored TBX11K Sick Non-TB (`s*`) Hard Negatives & Fixed Latent TB Contradiction (`dataset_builder_v2_2.py`):** Normalized `image_type` matching (`sick`, `sick_but_no_tb`, `sick_no_tb`, `non_tb`, `other`) without gating `is_stem_sick` behind an empty CSV string, recovering ~3,800 same-hospital sick non-TB hard negatives (`TB_ACT_INFILTRATE=0, is_ptb_hard_negative=True`). Remapped `latent_tb` / `inactive` TB rows to `TB_ACT_INFILTRATE=LABEL_UNANNOTATED (-9)` + `TB_INACT_FIBROSIS=1`.
- **Eliminated Cross-Hospital & Intra-Dataset Shortcut Supervision (`dataset_builder_v2_2.py`):** Excluded `Rahman_TB_MultiHospital` (`0.9999` intra-dataset shortcutting) from default `v2.4` builds, rejected `train_meta.csv` by requiring `class_name` + `image_id` on VinDr CSVs, and masked `TB_ACT_INFILTRATE = -9` across ALL `VinDr_CXR` and `NIH_ChestXray14_Relabeled` rows while keeping all other pathology heads active.
- **Regularization, Optional Dropout & Scanner-Domain Augmentation (`losses_v2_2.py`, `model_v2_2.py`, `augment_v2_2.py`, `train_v2_2.py`):** Added `TB_ACT_INFILTRATE` label smoothing (`0.05`), lowered default `pos_weight` cap (`<= 8.0`), added backward-compatible `dropout=0.2` (`SpectraLHIV22Net`), and strengthened scanner randomization (gamma jitter `0.75–1.35`, CLAHE `0.45`, crop `0.90–1.00`, mild Gaussian noise).
- **Fail-Fast `validate_manifest_sanity_v2_4` Gate & Regression Tests (`test_v2_2_pipeline.py`):** Enforces `tbx_sick_non_tb >= 2000`, `tbx_hs_positive_violations == 0`, `tbx11k_pos_rate` in `[0.04, 0.20]`, `0` non-TB source `TB_ACT_INFILTRATE` supervision, `0` Rahman records, all 11 active heads populated in train/val, and `0` Tier-1 vault leakage (`test_16`–`test_18`).

---

## [v2.3.0-rc1] — 2026-12-06 (Round 3: Colab Pro L4 `v2.3` Artifacts, Platt Verification & Locked Tier-1 Gate)

> **Colab Pro L4 Training:** Epoch 20 best (`Val Macro AUROC 0.9264`, `PTB 0.9982`, `PTX 0.9598`, `SPN 0.8196`, early-stopped at epoch 27; `overall ECE10 0.00228`; `max_abs_logit_diff = 0.0`, `cam_min_spearman = 1.0`).  
> **Governance Verdict:** **`NO_GO`** (`Core Tier-1 Threshold Gate Not Met`) — live `v2.1.1-prod` on Cloud Run remains untouched (`spectrapkdkn-00024-g6q`).

### Added / Changed (Round 3 `v2.3`)
- **Downloaded & Wired Locked `v2.3` Artifacts (`artifacts_v2_3/`, `config/thresholds_v2.3.yaml`):** Synced `calibrator_v2_2.npz`, `calibration_report_v2.2.csv`, `thresholds_v2.3.yaml` (copied to `config/thresholds_v2.3.yaml` with `banner_threshold_pneumo: 0.053` / `5.3%` and locked `TB_ACT_INFILTRATE: 0.634` / `63.4%`, preserving `config/thresholds_v2.2.yaml`), `experiment_log.json`, and `dedup_verification_report_v2.2.json` (`0` Tier-1 leakage across `35,846` candidates, `29` blocked by `pHash64`, `909` internal duplicates removed, `34,908` clean retained), keeping `spectra_lhi_v2_2.ts` (`143.7 MB`) gitignored.
- **Platt Calibration & 6-Head Suppression Verification:** Verified all 6 `PARAMETRIC_ONLY_TRIAGE_HEADS` (`TB_ACT_INFILTRATE`, `TB_ACT_CONSOLIDATION`, `TB_INACT_FIBROSIS`, `CA_SPN_NODULE`, `CA_MASS`, `CRIT_PNEUMOTHORAX`) use `selected_method=platt` (`parametric_only_enforced=True`), 11 calibrated classes achieve `ECE10 < 0.05`, and all 6 uncalibrated heads remain strictly suppressed (`suppressed_uncalibrated_max_prob == 0.0`). Updated `spectra_lhi_v2_runtime.py` and `evaluate_tier1_v2_2.py` to accept `LOCKED_VALIDATION_V2_*` status tags.
- **Locked Tier-1 External Validation (`evaluate_tier1_v2_2.py`, `tier1_validation_report_v2.3.md`, `tier1_validation_metrics_v2.3.json`):** Evaluated `800` untouched Tier-1 CXRs (`4,477` clean TBX11K manifest rows audited, `tbx_hs_positive_violations = 0`) at locked `63.4%` with zero refitting:
  - **Montgomery (`n=138`):** PTB AUROC `0.7709`, AUPRC `0.6984`, Sens `0.1552`, Spec `0.9750`, PPV `0.8182`, ECE10 `0.30083`; read-only `50%/30%/20%` Sens `0.1897`/`0.2586`/`0.3621` (Spec `0.9500`/`0.9125`/`0.9125`).
  - **Shenzhen (`n=662`):** PTB AUROC `0.8530`, AUPRC `0.8716`, Sens `0.1250`, Spec `1.0000`, PPV `1.0000`, ECE10 `0.40341`; read-only `50%/30%/20%` Sens `0.1667`/`0.2560`/`0.3006` (Spec `1.0000`/`0.9969`/`0.9908`).
  - **Combined (`n=800`):** PTB AUROC `0.8340`, AUPRC `0.8340`, Sens `0.1294` (`TP=51, FP=2, TN=404, FN=343`), Spec `0.9951`, PPV `0.9623`, NPV `0.5408`, ECE10 `0.38385`, `0/800` at `88/99%`, `223` unique 1-d.p. values (`23.12%` at `0.0%`); read-only `50%/30%/20%` Sens `0.1701`/`0.2563`/`0.3096` (Spec `0.9901`/`0.9803`/`0.9754`); PTX Normal-only banner FP (`>=5.3%`) **`0.25%` (`1/406`)**, clinical (`>=12.7%`) `0.00%`. Passed 9/13 gate checks; failed Combined AUROC `>=0.88`, Combined Sens `>=0.85`, ECE10 `<0.08`, and `<=5%` identical 1-d.p. concentration due to Colab-val-to-Tier-1 OOD logit/prior shift.

---

## [v2.3.0-prep] — 2026-12-04 (Branch `v2.3-training`: Clean Multi-Hospital Pipeline & Colab Pro Notebook)

> **Baseline Preservation:** Live `v2.1.1-prod` on Cloud Run (`main`, rev `spectrapkdkn-00024-g6q`) and `v2.2-training` (head `734fac5`) remain completely untouched.  
> **Colab Target:** Isolated Google Drive folder `MyDrive/SPECTRA_v2_3/` via [`SPECTRA_v2_3_Train_Colab_Pro.ipynb`](deep-learning/spectra-lhi-v2_2/SPECTRA_v2_3_Train_Colab_Pro.ipynb).

### Fixed / Added (Pre-Training Pipeline)
- **Strict TBX11K CSV + Stem Parser (`dataset_builder_v2_2.py`):** Fixed `collect_tbx11k_records_v2_2` to inspect CSV columns (`fname`, `target`, `image_type`, `source`, `tb_type`) and `p.stem.lower()` prefixes (`tb*`, `h*`, `s*`) ONLY — never matching `"tb"` in parent folder paths (`.../tbx11k/`). Maps healthy `h*` -> `0`, sick non-TB `s*` -> `0` (`is_ptb_hard_negative=True`), active `tb*`/`target=="tb"` -> `1`, and skips unlabeled `test`/`unknown` splits.
- **Multi-Hospital TB Support (`collect_rahman_tb_records_v2_3`, `--rahman-tb-dir`):** Added collector for `tawsifurrahman/tuberculosis-tb-chest-xray-dataset` (`Tuberculosis/` -> `1`, `Normal/` -> `0`), using `Tier1AndHoldoutExclusionVault` to strip Shenzhen/Montgomery overlaps while preserving Belarus/NIAID/RSNA positives.
- **Decoupled NIH14 `"Infiltration"` (`collect_nih14_relabeled_v2_2`):** Sets `TB_ACT_INFILTRATE = LABEL_UNANNOTATED (-9)` on NIH14 `"Infiltration"` rows while keeping NIH14 `"No Finding"` and non-infiltrate pathologies (`Fibrosis`, `Consolidation`, `Nodule`, `Mass`, `Cardiomegaly`, `Emphysema`, `Effusion`) intact.
- **Tightened Anti-Leakage Perceptual Dedup (`anti_leakage_dedup_v2_2.py`):** Tightened `Tier1AndHoldoutExclusionVault` from standalone `pHash64 <= 6` to exact `SHA-256` + `CHNCXR_`/`MCUCXR_` filename rules + `pHash64 <= 2` OR (`pHash64 <= 4` corroborated by `dHash256 <= 12`), preventing mass false pruning of normal PA CXRs while keeping `leaked_into_manifest == 0`.
- **Banned Piecewise-Constant Isotonic on Primary Triage Heads (`calibrate_and_export_v2_2.py`):** Enforced smooth parametric Platt calibration (`PARAMETRIC_ONLY_TRIAGE_HEADS`) on `TB_ACT_INFILTRATE`, `CRIT_PNEUMOTHORAX`, `CA_SPN_NODULE`, `CA_MASS`, `TB_ACT_CONSOLIDATION`, and `TB_INACT_FIBROSIS`.
- **Fail-Fast Manifest Sanity Gate & Regression Tests (`validate_manifest_sanity_v2_3`, `test_v2_2_pipeline.py`):** Raises `ValueError` if any `tbx_h*`/`tbx_s*` record has `TB_ACT_INFILTRATE == 1` or TBX11K positive rate falls outside `[0.02, 0.25]`, backed by regression tests `test_12`–`test_15`.

---

## [v2.2.0-rc1] — 2026-12-03 (Round 3: Colab Pro Artifacts, 6-Head Suppression & Locked Tier-1 Gate)

> **Colab Pro Training:** Epoch 23 best (`Val Macro AUROC 0.9088`, `PTB 0.9360`, `PTX 0.9513`, `SPN 0.7871`; `overall ECE10 0.00228`; `max_abs_logit_diff = 0.0`, `cam_min_spearman = 1.0`).  
> **Governance Verdict:** **`NO_GO`** (`Core Tier-1 Threshold Gate Not Met`) — live `v2.1.1-prod` on Cloud Run remains untouched (`spectrapkdkn-00024-g6q`).

### Added / Changed (Round 3)
- **Downloaded & Wired Locked `v2.2` Artifacts:** Synced `calibrator_v2_2.npz`, `calibration_report_v2.2.csv`, `thresholds_v2.2.yaml` (copied to `config/thresholds_v2.2.yaml`, `banner_threshold_pneumo_pct: 6.4`), `experiment_log.json`, and `dedup_verification_report_v2.2.json` (`0` Tier-1 leakage across `54,435` candidates, `5,619` pHash clones blocked), keeping `spectra_lhi_v2_2.ts` (143.7 MB) gitignored.
- **Strict Masking of 6 Uncalibrated Heads (`spectra_lhi_v2_runtime.py`, `report_generator.py`):** Enforced zeroing/suppression (`0.0` / `None`, never `0.5`) across runtime inference, clinical safety rules, CAM overlays, and PDF output for `TB_ACT_CAVITATION`, `TB_ACT_MILIARY`, `TB_ACT_HILAR_ADENOPATHY`, `TB_INACT_CALCIFICATION`, `CA_MEDIASTINAL_WIDENING`, and `AIR_BRONCHIECTASIS`, backed by `test_11_v2_2_suppresses_all_6_uncalibrated_heads_in_runtime_safety_and_pdf`.
- **Locked Tier-1 External Validation (`evaluate_tier1_v2_2.py`, `tier1_validation_report_v2.2.md`, `tier1_validation_metrics_v2.2.json`):** Evaluated 800 untouched Tier-1 CXRs with zero refitting:
  - **Montgomery (`n=138`):** PTB AUROC `0.9296`, Sens `0.4655`, Spec `1.0000`, PPV `1.0000`, ECE10 `0.27264`; Normal PTX banner FP `0.00%` (`0/80`).
  - **Shenzhen (`n=662`):** PTB AUROC `0.7537`, Sens `0.3869`, Spec `0.9202`, PPV `0.8333`, ECE10 `0.35984`; Normal PTX banner FP `0.00%` (`0/326`).
  - **Combined (`n=800`):** PTB AUROC `0.7711`, Sens `0.3985`, Spec `0.9360`, PPV `0.8579`, ECE10 `0.34413`, `0/800` at `88/99%`, `36.62%` collapsed onto `0.0%` via Isotonic step plateau (failing the `<= 5%` anti-saturation and `>= 0.85` sensitivity gates).

---

## [v2.2.0-prep] — 2026-12-02 (Round 2: Clean Dataset Pipeline, Colab Pro Training & Calibration Prep)

> **Training & Metrics Status:** `PENDING_GPU_RUN` (awaiting execution of `SPECTRA_v2_2_Train_Colab_Pro.ipynb` on Google Colab Pro L4/A100).  
> **Governance Status:** Remains `NO-GO / PILOT ONLY` until Colab Pro training, post-training calibration/threshold locking, and Round 3 Frozen Tier-1 + Holdout validation pass.

### Added / Changed (Pre-Training Pipeline)
- **Leak-Free Multi-Source Dataset Builder (`deep-learning/spectra-lhi-v2_2/`):**
  - Enforced strict **SHA-256 + 64-bit DCT pHash + 256-bit dHash** exclusion vault blocking all Frozen Tier-1 Validation images (Shenzhen 662 + Montgomery 138 = 800) and External Holdouts (Radiopaedia 30 + Radiology Masterclass 29), including hidden copies inside TBX11K, outputting `dedup_verification_report_v2.2.json`.
  - Built patient-level 70% train / 15% val / 15% internal_test stratified splitter (`dataset_builder_v2_2.py`) with oversampling of Pneumothorax & SPN strictly inside `train` (`>= 1,500` target), explicit PTB hard-negative tagging (non-TB consolidation, fibrosis, mass), explicit documented CheXpert uncertainty policy (`multi_domain`), SIIM-ACR primary Pneumothorax labeling (avoiding NIH NLP chest-tube shortcut + `audit_nih_chest_tube_shortcut`), `dataset_manifest_v2.2.csv` (`label_source=single`), human double-read review package, and Colab Pro sharded `.tar` SSD packer (`colab_shard_packer_v2_2.py`).
- **`v2.2` Architecture, Losses, Augmentation & Colab Notebook (`model_v2_2.py`, `losses_v2_2.py`, `augment_v2_2.py`, `train_v2_2.py`, `SPECTRA_v2_2_Train_Colab_Pro.ipynb`):**
  - Added Colab Pro (L4/A100) notebook with Kaggle credential & direct Colab-SSD dataset downloader cell (keeping raw Kaggle datasets off local PC), sharded SSD extraction, zero-leakage gate, auto-resume, and validation-driven `768px` / `convnext_small` SPN fallback toggles.
  - Separate per-class convolutional spatial heads over shared ConvNeXt-Tiny/Small + FPN multi-scale backbone + auxiliary 4-compartment anatomy head (`parenchyma`, `mediastinum`, `pleura`, `cardiac`), unfreezing last 2 backbone stages first.
  - Removed model-level aggregate effusion head: trains per-side `PLEURA_EFFUSION_RIGHT` and `PLEURA_EFFUSION_LEFT` ONLY (`5-Sign Effusion = max(Right, Left)` deterministically in runtime).
  - Weighted `BCEWithLogitsLoss` + Focal Loss (`gamma=2.0`) on `CRIT_PNEUMOTHORAX` & `CA_SPN_NODULE` + PTB hard-negative weighting.
  - Safe horizontal flip (`p=0.5`) atomically swapping Left/Right effusion labels and lung/costophrenic segmentation masks, ±7° rotation, random CLAHE, and hard crop guard (`<= 15%`).
  - Added Colab-resilient per-epoch atomic Drive/GCS persistence (`last.pt`, `best.pt`, `experiment_log.json` with seed & git hash) and `--resume`.
- **Calibration, Threshold Locking, Anti-Saturation & Runtime Verification (`calibrate_and_export_v2_2.py`, `config/thresholds_v2.2.yaml`, Runtime):**
  - Added per-class out-of-fold Platt vs Isotonic calibration comparator selecting lowest ECE (`target < 0.05`) and exporting `calibration_report_v2.2.csv` + `calibrator_v2_2.npz`.
  - Added locked YAML threshold selector (`PTB`/`Pneumothorax` at val `sensitivity >= 0.90`; `banner_threshold_pneumo` at val `sensitivity >= 0.95`; other classes maximizing Youden's J at `specificity >= 0.80`).
  - Removed hardcoded `88.0` / `99.0` display/inference score saturation clamps across runtime (`spectra_lhi_v2_runtime.py`), legacy server path, and `report_generator.py`, and verified end-to-end `v2.2` TorchScript loading inside `SpectraV2Engine`.

---

## [v2.1.1] — 2026-11-28 (Round 1: Safety Rule Engine, Display Consistency & QA — NO Model Retraining)

> **Regulatory / Pilot Status:** `NO-GO / PILOT ONLY (with 100% mandatory MO review)` pending Rounds 2 and 3.  
> **Scope Notice:** `v2.1.1` makes **zero changes** to ConvNeXt-Tiny / U-Net model weights (`.ts`), Vector Platt calibrator parameters (`.npz`), raw logits, or training pipelines.

### Fixed (Mapped to Blind Audit Ground-Truth Facts)
- **Effusion Single Source of Truth (`KL-1` / `ZK-3` — Audit Fact 1, `RM-16`):**
  - Eliminated heuristic/contour effusion score injection into 5-Sign `detail_scores["effusion"]` and `overall_prob`. `detail_scores["effusion"]` is now deterministically equal to `max(PLEURA_EFFUSION_RIGHT, PLEURA_EFFUSION_LEFT)` directly from calibrated model outputs (`app-movil/backend-cnn/spectra_lhi_v2_runtime.py`).
  - Added `validate_effusion_consistency()` (`EffusionConsistencyError`) to strictly block report generation and return HTTP `422 EFFUSION_CONTRADICTION_BLOCKED` whenever `abs(five_sign_effusion - max(right, left)) > 2.0`.
  - Enforced narrative consistency (`KL-2`) in `app-movil/report_generator.py`: effusion narrative is generated directly from structured fields and `"tiada efusi signifikan"` / `"no significant effusion"` is forbidden whenever `effusion >= 20%` or any effusion banner is active.
- **Deterministic Clinical Safety Rule Engine (`BS-1`, `BS-2`, `BS-2a`, `BS-2b`, `JS-1`–`JS-4`, `BS-4` — Audit Facts 1 & 2, `RM-16`, `RM-26`):**
  - Implemented `evaluate_clinical_safety_rules()` in `app-movil/report_generator.py` recording machine-auditable `rule_id` tags on every banner:
    - `BS-1` (interim threshold `20.0%`, tagged `# INTERIM v2.1.1 — replace with locked validation banner_threshold_pneumo in v2.2`): Emergency pneumothorax alert.
    - `BS-2`: Effusion `>= 50%` + Pneumothorax `>= 5%` + structural tension indicator → Emergency alert (`"Sahkan pneumothorax dahulu sebelum rawatan efusi."` / `"Assess for pneumothorax first before treating effusion."`).
    - `BS-2a`: Contradiction fallback when Effusion `>= 50%` pairs with all 8 class scores `< 5%`.
    - `BS-2b` (Anti-silent-release guard for `RM-16` pattern): Repurposed U-Net hemithorax asymmetry/collapse detector without inflating Effusion scores, triggering a mandatory `EMERGENCY` banner when marked hemithorax structural asymmetry is detected despite low calibrated class scores.
    - `JS-1`–`JS-4`: Heatmap saliency `>= 65%` with all class scores `< 50%`, borderline PTB (`20%–49%`) with `>= 40%` secondary signal, non-TB class `>= 40%` contradicting Low Risk, and unmeasurable/abnormal CTR on QC-passing images.
    - `BS-4`: Active safety banners cannot be suppressed by low Platt scores or screening category.
- **Screen = PDF Banner Parity (`BS-3` — Audit Fact 2, `RM-26`):**
  - Driven both `app-movil/backend-cnn/server.py` (`safety_banners`, `triggered_rules`) and `app-movil/frontend/src/app/home/home.page.html` / `report_generator.py` from `evaluate_clinical_safety_rules()` so UI and PDF show identical `rule_id`, severity, and banner text.
- **Anatomical Compartment Labeling (`KL-3` — Audit Fact 3, `REF-1337`):**
  - Added `_infer_mass_compartment()` and zone centroid compartment attribution so mediastinal/hilar masses are labeled `"Massa Mediastinum / Hilar — Semakan MO"` / `"Mediastinal / Hilar Mass — MO Review"` instead of `"Pulmonary Mass"`.
- **Honest Experimental Warnings, Non-Diagnostic Terminology & Page 1 CDSS Disclaimer (`DM-1`, `DM-2`, `DM-3` — Audit Fact 4):**
  - Added permanent experimental warning badges and notices for `CRIT_PNEUMOTHORAX` (`0/3`) and `CA_SPN_NODULE` (`0/2`), plus explicit listing of withheld classes (`TB_ACT_MILIARY`, `TB_INACT_CALCIFICATION`, `AIR_BRONCHIECTASIS`), in both Web UI and PDF Page 1 while keeping strict 2-page PDF pagination.
  - Added permanent CDSS disclaimer on Web UI and PDF Page 1, and scrubbed forbidden terms (`"diagnosis"`, `"disahkan"`, `"confirmed"`, `"ruled out"`) across generated clinical outputs.
- **Version Traceability (`v2.1.1` — Audit Fact 6) & Collision-Free REF / Report Store (`KL-4`):**
  - Updated version identifiers to `v2.1.1` / `spectra-v2.1.1` / `spectra-lhi-v2.1.1` across runtime, `/ping`, `/api/ping`, `/api/cnn/ping`, frontend UI, and PDF headers/footers.
  - Upgraded `REF-` ID generation to 8-digit uniqueness-guarded IDs (`_generate_unique_ref_id`) and added `ReportStoreAdapter` (`InMemoryFileReportStore`) + `/api/reports/<ref_id>` retrieval.
