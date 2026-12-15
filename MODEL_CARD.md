# Model Card — SPECTRA-LHI v2.6.5 (Live Primary RAD-DINO v2.6.1 Engine + Anatomical CTR Segmentation)

> **Target Branch & Live Production:** `main` (tag `v2.6.5`, synced from `v2.6-raddino`) — Live at `100%` Cloud Run traffic (`spectrapkdkn`, `asia-southeast1`, revision `spectrapkdkn-00046-zuk`, instant rollback target `spectrapkdkn-00044-jiy`).  
> **Frozen Pathology Backbone (`v2.6.1`) & Additive Anatomy (`v2.6.5`):** `microsoft/rad-dino` (`ViT-B/14` + All-Linear LoRA `r=16, alpha=32` merged into zero-PEFT `best_v2_6_merged.pt`, `348.104 MB`, `sha256: 649ad18ca6f9`) + `calibrator_v2_6.npz` (`sha256: aec783e74482`), `518x518` deterministic lung-ROI crop (`3%`) + `[1%, 99%]` percentile clip, `No HFlip`, Epoch 4 best (`val_macro_auroc = 0.9398`, `val_tb = 0.9848`, `val_tb_tbx11k = 0.9861`, `val_tb_vindr = 0.9831`, `val_tb_india = 0.8754`, `val_pneumo = 0.9778`, `val_spn = 0.8646`; `11` heads `< 0.05` ECE10 incl. `CRIT_PNEUMOTHORAX` `0.0174` & `CA_SPN_NODULE` `0.0389`). Augmented in `v2.6.5` with additive `AnatomySeg` (`spectra_anatomy_seg_v2_6_5.ts`, `384px`, `ConvNeXt-Tiny + FPN`, `sha256: db11a59a6bd4`) for genuine per-image lung/heart contours and 3-case CTR gating with zero alteration to pathology logits (`atol=1e-6` verified).  
> **Strict 13-Point Tier-1 Gate Verdict (`2026-12-12`, Frozen Weights):** **`CONDITIONAL_GO_PILOT_WITH_MO_REVIEW`** — **`11/13` checks passed** (Combined Tier-1 PTB **AUROC `0.9500` [`0.9323–0.9659`]**, Sens **`0.8909` (`89.1%`)**, Spec **`0.9163` (`91.6%`)**, PPV **`0.9117` (`91.2%`)**, NPV **`0.8964` (`89.6%`)**, Anti-Saturation **`4.75%` / `244` unique bins**, Normal PTX Banner FP **`0.00%` (`0/406`)**, **`0/50,724` leakage**). Deployed as the live primary CXR engine with mandatory Medical Officer (MO) clinical review.

### `v2.1.1` -> `v2.5` -> `v2.6.1 / v2.6.5` Cross-Hospital Generalization Progression (Locked Zero-Refit Tier-1 `n=800`)

| Version | Backbone / Key Change | Combined AUROC | Montgomery AUROC / Sens / Spec | Shenzhen AUROC / Sens / Spec | Combined Sens / Spec / PPV / NPV | ECE10 | Anti-Sat Max Bin (Unique) | Normal PTX Banner FP | PTX & SPN Heads (`Val ECE10`) | Leak-Free Audit |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v2.1.1-prod`** (Prior Baseline) | ConvNeXt-Tiny 512px | N/A (Blind Audit PPV `0.20`) | N/A | N/A | PPV `0.20` (Blind Audit) | N/A | Saturated (`88/99`) | N/A | PTX `0/3`, SPN `0/2` (Blind Audit) | Val contaminated (`SZ/MC` leak) |
| **`v2.5-rc1`** (`v2.5-training`) | `convnext_tiny_in22k` + EMA + 3-Hospital Consensus | `0.8322` | `0.8345` / `0.8793` / `0.3875` | `0.8415` / `0.7440` / `0.7975` | `0.7640` / `0.7167` / `0.7236` / `0.7578` | `0.20784` | `3.75%` (`285`) | `0.00%` (suppressed) | Suppressed (`0.0688` / `0.0920`) | `0 / 50,724` |
| **`v2.6.1 / v2.6.5`** (`v2.6-raddino`) | `microsoft/rad-dino` LoRA `518px` + `min_temp=1.0` + `0.96` Val Sens + `AnatomySeg` (`384px`) | **`0.9500`** (`0.9323–0.9659`) | **`0.9226`** / `0.7931` / `0.8875` | **`0.9548`** / `0.9077` / `0.9233` | **`0.8909` / `0.9163` / `0.9117` / `0.8964`** | `0.15224` (`0.02773` prior-adj) | **`4.75%` (`244`)** | **`0.00%` (`0/406`)** | **Restored (`0.0174` / `0.0389`)** | **`0 / 50,724`** |

**MO & FAST TB Governance Notes (`v2.6.1 / v2.6.5`):**
1. **External Prevalence-Shift `ECE10` (`0.15224`):** Internal validation TB prevalence is `~5.6%` (`163/2,913`) whereas the frozen Tier-1 vault is `49.25%` (`394/800`). Under read-only scalar prior/temperature shift (`T=0.7975, delta=2.8773`), Tier-1 `ECE10` drops from `0.15224` to **`0.02773`**, confirming rank discrimination is intact (`AUROC 0.9500`) and external probability shift is benign Bayes prior shift. Pilot operation requires Medical Officer (MO) clinical review and local site-calibration (`>= 100` clinic CXRs) before threshold promotion.
2. **Natural `88/99` Rounding Hits (`4/800 = 0.50%`):** `2/138` Montgomery and `2/662` Shenzhen scans naturally round to `88.0%` or `99.0%` after smooth parametric Platt scaling with **zero artificial ceiling clamps**.
3. **Multi-Vendor DICOM & Local JKN Terengganu Field Hardening (`v2.6.5`):** Verified across `105` multi-vendor DICOMs (`105/105` zero-warning decoding, `104/104` chest pass, `COCCYX` rejected) and `45` de-identified local JKN PACS cases (`43/43` true CXR pass, `2/2` non-chest rejected, `28/28` Lunit clean normals `< 3.6%` TB, letterbox-trimmed CTR `42/45` valid, `43/43` OT color CAD overlay warnings with `0/45` DX FP, `round(ctr, 2)` JS-4 consistency, and `45/45` GCS corner-PHI redaction).

---

# Historical Model Card — SPECTRA-LHI v2.5 (Multi-Hospital Anti-Shortcut Release Candidate)

> **Target Branch:** `v2.5-training` (`MyDrive/SPECTRA_v2_5/`)  
> **Colab Pro Training & Calibration Status:** `COMPLETE` (Epoch 8 best, `convnext_tiny_in22k` + FPN 512px, `ModelEMA 0.999`, `5x` Multi-Sample Dropout, `LLRD 0.75`; `val_macro_auroc = 0.8816`, `val_tb = 0.9726` across `TBX11K 0.9633` / `VinDr 0.9735` / `India NITRD 0.9100`, `val_pneumo = 0.9369`, `val_spn = 0.7922`; `9` heads calibrated `< 0.05` ECE10, `8` suppressed incl. `CRIT_PNEUMOTHORAX` `0.06878` and `CA_SPN_NODULE` `0.09197`)  
> **Round 3 Tier-1 Gate Verdict (`2026-12-11`):** `NO_GO (Core Tier-1 Threshold Gate Not Met)` — `7/13` automated checks passed (`zero_tier1_leakage=PASS`, **first anti-saturation `PASS` at `3.75%`**; balanced cross-hospital `Shenzhen AUROC 0.8415` / `Montgomery AUROC 0.8345` / `Combined AUPRC 0.8758` / `Sens 0.7640`); live `v2.1.1-prod` on Cloud Run remains untouched (`spectrapkdkn-00024-g6q`).

---

# Historical Model Card — SPECTRA-LHI v2.3 / v2.4 (Round 3 External Validation)

> **Release Target:** `v2.3` (`schema_version: spectra-v2.2`, `thresholds_v2.3.yaml`)  
> **Colab Pro L4 Training & Calibration Status:** `COMPLETE (Epoch 20 best, ConvNeXt-Tiny + FPN 512px, Platt-enforced 6 triage heads)`  
> **Round 3 Tier-1 Gate Verdict:** `NO_GO (Core Tier-1 Threshold Gate Not Met)` — `v2.1.1-prod` remains live on Cloud Run (`spectrapkdkn-00024-g6q`); `v2.2-training` remains untouched; `v2.3` stays on branch `v2.3-training` for OOD calibration/threshold-alignment remediation.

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

## 5. Post-Training Metrics (Colab Pro Validation + Locked Round 3 Tier-1)

| Metric | Measured Result | Notes |
| :--- | :--- | :--- |
| Colab Validation Macro-AUROC | **`0.9088`** (Epoch 23 best) | `ConvNeXt-Tiny + FPN 512px`, `experiment_log.json` |
| Colab Val PTB / PTX / SPN AUROC | **`0.9360` / `0.9513` / `0.7871`** | SPN `0.7871 >= 0.60` (768px fallback not triggered) |
| Calibrated vs Suppressed Heads | **`11` calibrated / `6` suppressed** | Suppressed (`0.0`/`None` runtime & PDF): `TB_ACT_CAVITATION`, `TB_ACT_MILIARY`, `TB_ACT_HILAR_ADENOPATHY`, `TB_INACT_CALCIFICATION`, `CA_MEDIASTINAL_WIDENING`, `AIR_BRONCHIECTASIS` |
| Calibrated Val ECE10 (11 active classes) | **`0.00437–0.01057`** (overall `0.00228`) | Every active class `< 0.05` (`calibration_report_v2.2.csv`) |
| Locked `banner_threshold_pneumo` | **`6.4%` (`0.064`)** | Val sens `0.9503`, val spec `0.8170` (`config/thresholds_v2.2.yaml`) |
| Locked `CRIT_PNEUMOTHORAX` Clinical Thr | **`12.4%` (`0.124`)** | Val sens `0.9005`, val spec `0.8766` |
| Locked `TB_ACT_INFILTRATE` Clinical Thr | **`21.1%` (`0.211`)** | Val sens `0.9142`, val spec `0.7133` |
| Tier-1 Exclusion Vault Audit (`v2.2`) | **`0` leaked (`5,619` clones blocked)** | `800` Tier-1 images protected (`artifacts_v2_2/dedup_verification_report_v2.2.json`) |
| Tier-1 Montgomery (`v2.2`, `n=138`) | **PTB AUROC `0.9296`**, AUPRC `0.9108` | Sens `0.4655`, Spec `1.0000`, PPV `1.0000`, ECE10 `0.27264` |
| Tier-1 Shenzhen (`v2.2`, `n=662`) | **PTB AUROC `0.7537`**, AUPRC `0.7065` | Sens `0.3869`, Spec `0.9202`, PPV `0.8333`, ECE10 `0.35984` |
| Tier-1 Combined (`v2.2`, `n=800`) | **PTB AUROC `0.7711`**, AUPRC `0.7223` | Sens `0.3985`, Spec `0.9360`, PPV `0.8579`, ECE10 `0.34413` |
| Tier-1 Saturation Check (`v2.2`, `<= 5%`) | **`36.62%` at `0.0%` (`FAIL`), `0` at `88/99`** | Isotonic staircase collapsed low OOD scores onto `0.0%` (`6.0%` in MC) |
| Tier-1 Normal PTX Banner FP (`v2.2`, `>= 6.4%`) | **`0.00%` (`0 / 406`)** | TB+ subset PTX banner FP: `15.99%` (`63 / 394`); clinical `>=12.4%`: `8.38%` |
| **`v2.3` Val Macro AUROC (Epoch 20, L4)** | **`0.9264`** (`PTB 0.9982`, `PTX 0.9598`, `SPN 0.8196`) | Platt-only on all 6 triage heads; overall `ECE10 0.00228`; 6 uncalibrated heads suppressed (`0.0`) |
| **`v2.3` Exclusion Vault Audit (`35,846` scanned)** | **`0` leaked (`29` pHash + `909` internal dupes blocked)** | `34,908` clean retained; `tbx_hs_positive_violations = 0` (`4,477` TBX11K rows) |
| **`v2.3` Tier-1 Montgomery (`n=138`, Zero Refit)** | **PTB AUROC `0.7709`**, AUPRC `0.6984` | Locked `63.4%`: Sens `0.1552`, Spec `0.9750`, PPV `0.8182`, ECE10 `0.30083` (`20%`: Sens `0.3621` / Spec `0.9125`) |
| **`v2.3` Tier-1 Shenzhen (`n=662`, Zero Refit)** | **PTB AUROC `0.8530`**, AUPRC `0.8716` | Locked `63.4%`: Sens `0.1250`, Spec `1.0000`, PPV `1.0000`, ECE10 `0.40341` (`20%`: Sens `0.3006` / Spec `0.9908`) |
| **`v2.3` Tier-1 Combined (`n=800`, Zero Refit)** | **PTB AUROC `0.8340`**, AUPRC `0.8340` | Locked `63.4%`: Sens `0.1294`, Spec `0.9951`, PPV `0.9623`, NPV `0.5408`, ECE10 `0.38385` (`20%`: Sens `0.3096` / Spec `0.9754`) |
| **`v2.3` Tier-1 Anti-Saturation (`<= 5%` 1-d.p.)** | **`23.12%` at `0.0%` (`FAIL`), `0` at `88/99`** | `223` unique 1-d.p. bins (vs `29` in `v2.2`), smooth Platt ranking without `88/99` clamps |
| **`v2.3` Normal PTX Banner FP (`>= 5.3%`)** | **`0.25%` (`1 / 406`)**, clinical `>=12.7%`: `0.00%` | TB+ subset PTX banner FP: `12.18%` (`48 / 394`); clinical `>=12.7%`: `4.57%` (`18 / 394`) |
| **`v2.4` Val Macro AUROC (Epoch 15)** | **`0.9185`** (`PTB 0.9989`, `PTX 0.9432`, `SPN 0.8109`) | Platt-only on all 6 triage heads; overall `ECE10 0.00289`; 6 uncalibrated heads suppressed (`0.0`); `88/99` TS `max_abs_logit_diff=0.0` |
| **`v2.4` Exclusion Vault Audit (`47,446` scanned)** | **`0` leaked (`31` pHash + `2,825` dupes blocked)** | `44,590` clean retained (`8,094` TBX11K incl. `3,620` `tbx_s` sick non-TB; `0` Rahman; `tbx_hs_positive_violations=0`) |
| **`v2.4` Tier-1 Montgomery (`n=138`, Zero Refit)** | **PTB AUROC `0.8112`**, AUPRC `0.8291` | Locked `89.6%`: Sens `0.5000`, Spec `0.9750`, PPV `0.9355`, ECE10 `0.17140` (`20%`: Sens `0.6724` / Spec `0.8375`) |
| **`v2.4` Tier-1 Shenzhen (`n=662`, Zero Refit)** | **PTB AUROC `0.7742`**, AUPRC `0.7528` | Locked `89.6%`: Sens `0.6429`, Spec `0.8712`, PPV `0.8372`, ECE10 `0.21774` (`20%`: Sens `0.7798` / Spec `0.5644`) |
| **`v2.4` Tier-1 Combined (`n=800`, Zero Refit)** | **PTB AUROC `0.7837`**, AUPRC `0.7584` (`NO_GO`, `7/13`) | Locked `89.6%`: Sens `0.6218`, Spec `0.8916`, PPV `0.8478`, NPV `0.7084`, ECE10 `0.20533` (`20%`: Sens `0.7640` / Spec `0.6182`) |
| **`v2.4` Tier-1 Anti-Saturation (`<= 5%` 1-d.p.)** | **`9.75%` at `0.2%` (`FAIL`), `3` at `88/99`** | `305` unique 1-d.p. bins (vs `223` in `v2.3`); `3/800` at `88.0%`/`99.0%` |
| **`v2.4` Normal PTX Banner FP (`>= 4.3%`)** | **`3.69%` (`15 / 406`)**, clinical `>=10.9%`: `0.49%` | TB+ subset PTX banner FP: `14.97%` (`59 / 394`); clinical `>=10.9%`: `5.58%` (`22 / 394`) |
| **`v2.5` Val Macro / Cross-Hospital TB (Epoch 8)** | **`0.8816`** (`PTB 0.9726`, `PTX 0.9369`, `SPN 0.7922`) | `TBX11K 0.9633` / `VinDr 0.9735` / `India NITRD 0.9100`; `9` heads `<0.05` ECE10, `8` suppressed (`PTX 0.06878`, `SPN 0.09197` > `0.05`) |
| **`v2.5` Exclusion Vault Audit (`50,724` scanned)** | **`0` leaked (`3,788` pHash64 + `4,891` dHash64 + `2,167` dupes)** | `39,878` clean retained (`TBX11K` `3,106` `s*`, `VinDr` `>=2/3` TB+, `India NITRD`, `0` Rahman, `0` Tier-1 leaked) |
| **`v2.5` Tier-1 Montgomery (`n=138`, Zero Refit)** | **PTB AUROC `0.8345`** (`0.7567`–`0.9011`), AUPRC `0.8441` | Locked `4.5%`: Sens `0.8793` (`0.7931`–`0.9655`), Spec `0.3875` (`0.2750`–`0.4875`), PPV `0.5100`, ECE10 `0.14224` (`20%`: `0.6207` / `0.9250`) |
| **`v2.5` Tier-1 Shenzhen (`n=662`, Zero Refit)** | **PTB AUROC `0.8415`** (`0.8090`–`0.8732`), AUPRC `0.8880` | Locked `4.5%`: Sens `0.7440` (`0.6964`–`0.7917`), Spec `0.7975` (`0.7515`–`0.8405`), PPV `0.7911`, ECE10 `0.22327` (`20%`: `0.6131` / `0.9663`) |
| **`v2.5` Tier-1 Combined (`n=800`, Zero Refit)** | **PTB AUROC `0.8322`** (`0.8020`–`0.8609`), AUPRC `0.8758` (`NO_GO`, `7/13`) | Locked `4.5%`: Sens `0.7640` (`0.7208`–`0.8071`), Spec `0.7167` (`0.6724`–`0.7586`), PPV `0.7236`, NPV `0.7578`, ECE10 `0.20784` (`20%`: `0.6142` / `0.9581`) |
| **`v2.5` Tier-1 Anti-Saturation (`<= 5%` 1-d.p.)** | **`3.75%` at `1.2%` (`PASS`)**, `3` at `88/99` | `285` unique 1-d.p. bins across 800 images (`3/800` at `88.0%`/`99.0%`) |
| **`v2.5` Normal PTX Banner FP (`>= 65.5%`)** | **`0.00%` (`0 / 406`)**, clinical `>=25.2%`: `0.00%` | `CRIT_PNEUMOTHORAX` suppressed (`0.0`) at runtime because val `platt_ece10 = 0.06878 >= 0.05` |
| External Holdouts (`Radiopaedia 30` / `RM 29`) | **`NOT_CACHED_LOCALLY`** | Offline holdout images not yet present locally |
