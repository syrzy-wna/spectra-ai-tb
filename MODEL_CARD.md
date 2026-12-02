# Model Card — SPECTRA-LHI v2.2

> **Release Target:** `v2.2` (`schema_version: spectra-v2.2`)  
> **Training & Benchmark Status:** `PENDING_GPU_RUN`  
> **Clinical Governance Status:** `NO-GO / PILOT ONLY (with 100% mandatory MO review)` until Colab Pro training, validation calibration/threshold locking, and Round 3 Frozen Tier-1 Validation complete.

---

## 1. Model Overview

- **Architecture:** `SpectraLHIV22Net` ([model_v2_2.py](deep-learning/spectra-lhi-v2_2/model_v2_2.py))
  - **Backbone:** `convnext_tiny` (ImageNet pretrained baseline; fallback toggles implemented for `768px` input resolution, `convnext_small`, and multi-scale FPN fusion). Stage 1 warm-up freezes early stages and unfreezes the last 2 stages + all heads first.
  - **Pathology Heads:** Dedicated separate per-class convolutional spatial heads (`PerClassSpatialHead`) over shared FPN features pooled via anatomically masked Log-Sum-Exp (`MaskedLogSumExpPool2d`), preserving spatial CAMs `[B, 17, H_c, W_c]`.
  - **Effusion Aggregation Policy:** Only `PLEURA_EFFUSION_RIGHT` and `PLEURA_EFFUSION_LEFT` are trained; no separate global aggregate effusion head exists. Global 5-Sign Effusion equals `max(Right, Left)` deterministically in runtime.
  - **Auxiliary Anatomy Head:** 4-compartment classification head (`parenchyma`, `mediastinum`, `pleura`, `cardiac`) binding spatial compartment predictions.
  - **Segmentation & QA:** Shared 6-mask anatomical segmentation decoder (`right_lung`, `left_lung`, `heart`, `mediastinum`, `right_costophrenic`, `left_costophrenic`) for CTR computation + 4-class technical QA head.
  - **Export Contract:** TorchScript 4-tuple of raw logits `(pathology_logits, qa_logits, seg_logits, cam_maps)` matching the `v2.1.1` runtime engine interface.

## 2. Dataset Sources & Anti-Leakage Protocol

- **Target Scale:** `35,000–45,000` frontal CXRs with `>= 1,500` effective training examples per key/focus class.
- **Data Sources & Label Hygiene:**
  - **Active PTB & Hard Negatives:** `TBX11K` (strictly filtered of Shenzhen/Montgomery) with sub-labels (`miliary`, `cavitation`, `infiltrate`) plus explicit PTB hard negatives (non-TB consolidation, fibrosis, masses).
  - **Pneumothorax (SIIM-ACR Primary):** `SIIM-ACR Pneumothorax` (radiologist pixel masks) + `VinDr-CXR` + `PadChest` subset. **NIH ChestX-ray14 NLP pneumothorax labels are excluded by default** to avoid chest-tube shortcuts (`audit_nih_chest_tube_shortcut` included).
  - **SPN / Nodule & Mass:** `VinDr-CXR` radiologist bounding boxes + relabeled NIH subset + optional `NODE21`.
  - **Consolidation, Fibrosis, Per-Side Effusion, Cardiomegaly, COPD/Hyperinflation:** Relabeled NIH ChestX-ray14 subset, CheXpert (`multi_domain` uncertainty policy: `-1` mapped to `LABEL_UNCERTAIN (-1)` and masked out of loss), and filtered PadChest subset.
- **Anti-Leakage Exclusion Vault (`Tier1AndHoldoutExclusionVault`):**
  - Strictly excludes **Frozen Tier-1 Validation (Shenzhen 662 + Montgomery 138 = 800 images)** and **External Holdouts (Radiopaedia 30 + Radiology Masterclass 29)** via filename rules, exact **SHA-256**, **64-bit DCT pHash** (`<= 6`), and **256-bit dHash** (`<= 12`) across both upright and horizontally flipped orientations.
- **Splitting & Human Review:**
  - Patient-level stratified split (`70% train / 15% val / 15% internal_test`) with zero patient overlap; `label_source=single` everywhere until human dual-radiologist adjudication via `double_read_review_package_v2.2.csv`.

## 3. Loss & Radiology-Safe Augmentation

- **Loss (`PerClassWeightedBCEAndFocalLoss`):** Masked `BCEWithLogitsLoss` with bounded per-class `pos_weight` + **Focal Loss (`gamma=2.0`)** on `CRIT_PNEUMOTHORAX` and `CA_SPN_NODULE` + upweighted PTB hard-negative loss + auxiliary anatomy loss.
- **Augmentation (`RadiologyAugmentorV22`):** Horizontal flip (`p=0.5`) atomically swapping `PLEURA_EFFUSION_RIGHT` <-> `PLEURA_EFFUSION_LEFT` labels/boxes and L/R lung & costophrenic masks; rotation `±7°`; random CLAHE; brightness/contrast jitter; crops `> 15%` strictly prohibited.

## 4. Calibration & Threshold Locking (`config/thresholds_v2.2.yaml`)

- **Calibration:** Out-of-fold validation comparison of Platt Scaling vs Isotonic Regression per class selecting lowest 10-bin ECE (target `ECE < 0.05`); results written to `calibration_report_v2.2.csv` and `calibrator_v2_2.npz`.
- **Threshold Policy:**
  - `TB_ACT_INFILTRATE` & `CRIT_PNEUMOTHORAX` clinical threshold: validation sensitivity `>= 0.90`.
  - `banner_threshold_pneumo`: validation sensitivity `>= 0.95` (replaces `v2.1.1` interim `20%` constant once locked).
  - All other classes: maximize Youden's $J$ subject to validation specificity `>= 0.80`.

## 5. Post-Training Metrics (Populated Only After Real Colab Pro GPU Run)

| Metric | Status | Notes |
| :--- | :--- | :--- |
| Validation Macro-AUROC | `PENDING_GPU_RUN` | Recorded in `experiment_log.json` |
| Active PTB AUROC / PPV / Spec | `PENDING_GPU_RUN` | Frozen Tier-1 evaluation reserved for Round 3 |
| Pneumothorax AUROC & No-Chest-Tube Sens | `PENDING_GPU_RUN` | Measured on SIIM-ACR + VinDr + Tier-1 |
| SPN (`CA_SPN_NODULE`) Validation AUROC | `PENDING_GPU_RUN` | Triggers `768px` / `convnext_small` fallback if `< 0.60` |
| Per-Class Calibration ECE (`< 0.05`) | `PENDING_GPU_RUN` | Recorded in `calibration_report_v2.2.csv` |
| Locked `banner_threshold_pneumo` | `PENDING_GPU_RUN` | Populated in `config/thresholds_v2.2.yaml` |
