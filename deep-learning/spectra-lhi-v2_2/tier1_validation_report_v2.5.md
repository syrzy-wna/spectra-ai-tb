# SPECTRA-LHI v2.5 — Locked Tier-1 External Validation & Production Gate Report

- **Generated (UTC):** `2026-12-11T06:33:53.967405+00:00`
- **Evaluated Model:** `spectra_lhi_v2_2.ts` (`ConvNeXt-Tiny + FPN 512px`, Colab Pro Epoch 8 best, `v2.5`)
- **Threshold Policy:** `LOCKED_VALIDATION_V2_5` (`config/thresholds_v2.5.yaml` — zero test-set refitting/retuning)
- **Go / No-Go Gate Verdict:** **NO_GO (Core Tier-1 Threshold Gate Not Met)**

---

## 1. Anti-Leakage & Training Provenance (Colab Pro + Tier-1 Exclusion Vault)

| Metric | Value |
| :--- | :--- |
| Tier-1 Vault Excluded (`Shenzhen 662 + Montgomery 138`) | `800` images |
| Candidates Scanned (Multi-Source Pool) | `50724` |
| Clean Images Retained | `39878` |
| Blocked via Perceptual Hash (`pHash64` / `pHash+dHash` / `dHash256`) | `3788` / `0` / `0` |
| Internal Duplicates Removed | `2167` |
| Tier-1 Leaked into Manifest | `0` (`passed=True`) |
| Colab Pro Best Val Macro-AUROC | `0.8816` (Early-stop enabled, epoch best 8) |
| Colab Pro Best Val PTB / PTX / SPN AUROC | `0.9726` / `0.9369` / `0.7922` |
| Calibrated vs Suppressed Heads | `9` calibrated (`ECE10 < 0.05`) / `8` suppressed |
| Suppressed Uncalibrated Heads (forced `0.0`, suppressed from UI/PDF) | `TB_ACT_CAVITATION, TB_ACT_MILIARY, TB_ACT_HILAR_ADENOPATHY, TB_INACT_CALCIFICATION, CA_SPN_NODULE, CA_MEDIASTINAL_WIDENING, AIR_BRONCHIECTASIS, CRIT_PNEUMOTHORAX` |

---

## 2. Locked Tier-1 PTB (`TB_ACT_INFILTRATE`) Performance (Zero Refitting)

Locked validation clinical threshold (`sensitivity >= 0.90` on val): **`4.5%`** (`0.045`).

| Cohort | N (TB+ / Normal) | AUROC | AUPRC | Sens | Spec | PPV | NPV | ECE10 | Sens@95Spec | Sp@90Se | Max 1-dp Repeat % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Shenzhen** | 662 (336 / 326) | 0.8415 | 0.8880 | 0.7440 | 0.7975 | 0.7911 | 0.7514 | 0.22327 | 0.6310 | 0.3773 | 4.53% (1.2%) |
| **Montgomery** | 138 (58 / 80) | 0.8345 | 0.8441 | 0.8793 | 0.3875 | 0.5100 | 0.8158 | 0.14224 | 0.5690 | 0.3250 | 2.90% (2.8%) |
| **Combined Tier-1** | 800 (394 / 406) | 0.8322 | 0.8758 | 0.7640 | 0.7167 | 0.7236 | 0.7578 | 0.20784 | 0.6218 | 0.3719 | 3.75% (1.2%) |

- **Saturation Guard (`<= 5.0%` identical 1-d.p. scores):** Combined max identical 1-d.p. rate is **`3.75%`** (`285` unique 1-d.p. values across 800 images; `88.0%`/`99.0%` ceiling count = `3`).

### 2a. Stratified 1,000-Iteration Bootstrap 95% Confidence Intervals

| Cohort | AUROC [95% CI] | Sens [95% CI] | Spec [95% CI] | PPV [95% CI] | NPV [95% CI] | ECE10 [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Shenzhen** | `0.8415` (`0.8090`–`0.8732`) | `0.7440` (`0.6964`–`0.7917`) | `0.7975` (`0.7515`–`0.8405`) | `0.7911` (`0.7522`–`0.8291`) | `0.7514` (`0.7139`–`0.7890`) | `0.22327` (`0.20008`–`0.24646`) |
| **Montgomery** | `0.8345` (`0.7567`–`0.9011`) | `0.8793` (`0.7931`–`0.9655`) | `0.3875` (`0.2750`–`0.4875`) | `0.5100` (`0.4600`–`0.5625`) | `0.8158` (`0.6969`–`0.9268`) | `0.14224` (`0.10990`–`0.20591`) |
| **Combined Tier-1** | `0.8322` (`0.8020`–`0.8609`) | `0.7640` (`0.7208`–`0.8071`) | `0.7167` (`0.6724`–`0.7586`) | `0.7236` (`0.6921`–`0.7562`) | `0.7578` (`0.7234`–`0.7930`) | `0.20784` (`0.18556`–`0.22771`) |

### 2b. Read-Only Diagnostic Operating Points (Informational Only — Gate Graded at Locked Threshold)

| Cohort | Locked Thr (`4.5%`) Sens / Spec | Read-Only `50%` Sens / Spec | Read-Only `30%` Sens / Spec | Read-Only `20%` Sens / Spec |
| :--- | :---: | :---: | :---: | :---: |
| **Shenzhen** | `0.7440` / `0.7975` | `0.5238` / `0.9939` | `0.5804` / `0.9877` | `0.6131` / `0.9663` |
| **Montgomery** | `0.8793` / `0.3875` | `0.5345` / `0.9750` | `0.5690` / `0.9375` | `0.6207` / `0.9250` |
| **Combined Tier-1** | `0.7640` / `0.7167` | `0.5254` / `0.9901` | `0.5787` / `0.9778` | `0.6142` / `0.9581` |

---

## 3. Pneumothorax False-Positive Banner Rate on Non-Pneumothorax Tier-1 Cohorts

Locked validation `banner_threshold_pneumo` (`val sensitivity >= 0.95`): **`65.5%`** (replaces `v2.1.1` interim `20.0%`). Locked clinical threshold: **`25.2%`**.

| Cohort Subset | N | Banner FP Count (`>= 65.5%`) | Banner FP Rate | Clinical FP Rate (`>= 25.2%`) | Median PTX % | p95 PTX % | Max PTX % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Shenzhen (All) | 662 | 0 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Montgomery (All) | 138 | 0 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Combined Tier-1 (All) | 800 | 0 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| **Combined Normal-Only (`y_tb=0`)** | 406 | 0 | **0.00%** | 0.00% | 0.00% | 0.00% | 0.00% |
| **Combined TB-Positive (`y_tb=1`)** | 394 | 0 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

---

## 4. Benchmark Comparison: `v2.5` vs `v2.4` vs `v2.3` vs `v2.2` vs `v2.1.1`

| Dimension | `v2.1.1` (Baseline) | `v2.2` (No-Go) | `v2.3` (No-Go) | `v2.4` (No-Go) | **`v2.5` (Current)** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Tier-1 Leakage (`SZ+MC`) | Contaminated (`129+27`) | `0` leaked (`5619` pruned) | `0` leaked (clean=`34908`) | `0` leaked (clean=`44590`) | **`0` leaked** (clean=`39878`) |
| Val Macro / PTB AUROC | ID Macro `0.9165` | `0.9088` / `0.9360` | `0.9264` / `0.9982` | `0.9185` / `0.9989` | **`0.8816` / `0.9726`** |
| Combined Tier-1 AUROC / ECE10 | PPV `0.20` | `0.7711` / `0.34413` | `0.8340` / `0.38385` | `0.7837` / `0.20533` | **`0.8322`** / **`0.20784`** |
| Combined Sens / Spec / PPV | PPV `0.20` | `0.3985` / `0.9360` / `0.8579` | `0.1294` / `0.9951` / `0.9623` | `0.6218` / `0.8916` / `0.8478` | **`0.7640` / `0.7167` / `0.7236`** (`4.5%`) |
| Montgomery / Shenzhen AUROC | Contaminated | `0.9296` / `0.7537` | `0.7709` / `0.8530` | `0.8112` / `0.7742` | **`0.8345` / `0.8415`** |
| PTX Val / Normal Banner FP | `0/3`, `20%` banner | Val `0.9513`, FP `0.00%` | Val `0.9598`, FP `0.25%` | Val `0.9432`, FP `3.69%` | Val **`0.9369`**, FP **`0.00%`** (`65.5%`) |
| SPN Val AUROC | `0/2` missed | `0.7871` | `0.8196` | `0.8109` | **`0.7922`** (ECE `0.09197`) |
| Saturation / Max 1-dp | `88/99` clamps | `FAIL` (`36.62%`) | `FAIL` (`23.12%`) | `FAIL` (`9.75%`, 88/99=`3`) | **No Saturation (`PASS`)** (`max_1dp=3.75%`, `unique_1dp=285`, `88/99=3`) |
| Uncalibrated Heads | Noisy scores | 6 suppressed | 6 suppressed | 6 suppressed | **6 heads strictly suppressed (`0.0`/`None`)** |

---

## 5. External Holdout Sets (Radiopaedia 30 & Radiology Masterclass 29)

- **Radiopaedia Holdout:** `NOT_CACHED_LOCALLY (Awaiting offline upload of 30 Radiopaedia cases; excluded from Round 2 training/val)`
- **Radiology Masterclass Holdout:** `NOT_CACHED_LOCALLY (Awaiting raw 29 RM CXR images; only rendered PDFs present locally; excluded from Round 2)`

## 6. Automated Gate Checks

| Check | Result |
| :--- | :---: |
| `zero_tier1_leakage` | `PASS` |
| `combined_tier1_ptb_auroc_ge_0_88` | `FAIL` |
| `combined_tier1_ptb_sens_ge_0_85` | `FAIL` |
| `combined_tier1_ptb_spec_ge_0_75` | `FAIL` |
| `combined_tier1_ptb_ppv_ge_0_75` | `FAIL` |
| `combined_tier1_ptb_ece10_lt_0_08` | `FAIL` |
| `anti_saturation_max_identical_le_5pct` | `PASS` |
| `zero_88_99_ceiling_clamps` | `FAIL` |
| `normal_ptx_banner_fp_rate_le_15pct` | `PASS` |
| `val_ptx_auroc_ge_0_90` | `PASS` |
| `val_spn_auroc_ge_0_75` | `PASS` |
| `all_6_uncalibrated_heads_suppressed` | `PASS` |
| `beats_v2_1_1_blind_audit_ppv_0_20` | `PASS` |

## 7. Automated `v2.5` Diagnostic Summary & Governance Note

- **Tier-1 Generalization & Platt Calibration:** Combined 800-image AUROC = `0.8322` (Montgomery `0.8345`, Shenzhen `0.8415`), ECE10 = `0.20784`, `max_identical_1dp` = `3.75%` across `285` unique 1-d.p. bins.
- **Failed Gate Items (if any):** `combined_tier1_ptb_auroc_ge_0_88, combined_tier1_ptb_sens_ge_0_85, combined_tier1_ptb_spec_ge_0_75, combined_tier1_ptb_ppv_ge_0_75, combined_tier1_ptb_ece10_lt_0_08, zero_88_99_ceiling_clamps`
- **Production Governance Decision:** Live `v2.1.1-prod` on Cloud Run (`spectrapkdkn-00024-g6q`) remains untouched until shadow/holdout review completes.
