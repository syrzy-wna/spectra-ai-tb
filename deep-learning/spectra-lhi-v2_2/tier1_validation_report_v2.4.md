# SPECTRA-LHI v2.4 — Locked Tier-1 External Validation & Production Gate Report

- **Generated (UTC):** `2026-12-07T08:03:16.707525+00:00`
- **Evaluated Model:** `spectra_lhi_v2_2.ts` (`ConvNeXt-Tiny + FPN 512px`, Colab Pro Epoch 15 best, `v2.4`)
- **Threshold Policy:** `LOCKED_VALIDATION_V2_4` (`config/thresholds_v2.4.yaml` — zero test-set refitting/retuning)
- **Go / No-Go Gate Verdict:** **NO_GO (Core Tier-1 Threshold Gate Not Met)**

---

## 1. Anti-Leakage & Training Provenance (Colab Pro + Tier-1 Exclusion Vault)

| Metric | Value |
| :--- | :--- |
| Tier-1 Vault Excluded (`Shenzhen 662 + Montgomery 138`) | `800` images |
| Candidates Scanned (Multi-Source Pool) | `47446` |
| Clean Images Retained | `44590` |
| Blocked via Perceptual Hash (`pHash64` / `pHash+dHash` / `dHash256`) | `31` / `0` / `0` |
| Internal Duplicates Removed | `2825` |
| Tier-1 Leaked into Manifest | `0` (`passed=True`) |
| Colab Pro Best Val Macro-AUROC | `0.9185` (Early-stop enabled, epoch best 15) |
| Colab Pro Best Val PTB / PTX / SPN AUROC | `0.9989` / `0.9432` / `0.8109` |
| Calibrated vs Suppressed Heads | `11` calibrated (`ECE10 < 0.05`) / `6` suppressed |
| Suppressed Uncalibrated Heads (forced `0.0`, suppressed from UI/PDF) | `TB_ACT_CAVITATION, TB_ACT_MILIARY, TB_ACT_HILAR_ADENOPATHY, TB_INACT_CALCIFICATION, CA_MEDIASTINAL_WIDENING, AIR_BRONCHIECTASIS` |

---

## 2. Locked Tier-1 PTB (`TB_ACT_INFILTRATE`) Performance (Zero Refitting)

Locked validation clinical threshold (`sensitivity >= 0.90` on val): **`89.6%`** (`0.896`).

| Cohort | N (TB+ / Normal) | AUROC | AUPRC | Sens | Spec | PPV | NPV | ECE10 | Sens@95Spec | Sp@90Se | Max 1-dp Repeat % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Shenzhen** | 662 (336 / 326) | 0.7742 | 0.7528 | 0.6429 | 0.8712 | 0.8372 | 0.7030 | 0.21774 | 0.1815 | 0.3190 | 8.01% (0.2%) |
| **Montgomery** | 138 (58 / 80) | 0.8112 | 0.8291 | 0.5000 | 0.9750 | 0.9355 | 0.7290 | 0.17140 | 0.6207 | 0.3875 | 18.12% (0.2%) |
| **Combined Tier-1** | 800 (394 / 406) | 0.7837 | 0.7584 | 0.6218 | 0.8916 | 0.8478 | 0.7084 | 0.20533 | 0.2944 | 0.3350 | 9.75% (0.2%) |

- **Saturation Guard (`<= 5.0%` identical 1-d.p. scores):** Combined max identical 1-d.p. rate is **`9.75%`** (`305` unique 1-d.p. values across 800 images; `88.0%`/`99.0%` ceiling count = `3`).

### 2b. Read-Only Diagnostic Operating Points (Informational Only — Gate Graded at Locked Threshold)

| Cohort | Locked Thr (`89.6%`) Sens / Spec | Read-Only `50%` Sens / Spec | Read-Only `30%` Sens / Spec | Read-Only `20%` Sens / Spec |
| :--- | :---: | :---: | :---: | :---: |
| **Shenzhen** | `0.6429` / `0.8712` | `0.7470` / `0.7025` | `0.7649` / `0.6012` | `0.7798` / `0.5644` |
| **Montgomery** | `0.5000` / `0.9750` | `0.6379` / `0.9000` | `0.6724` / `0.8500` | `0.6724` / `0.8375` |
| **Combined Tier-1** | `0.6218` / `0.8916` | `0.7310` / `0.7414` | `0.7513` / `0.6502` | `0.7640` / `0.6182` |

---

## 3. Pneumothorax False-Positive Banner Rate on Non-Pneumothorax Tier-1 Cohorts

Locked validation `banner_threshold_pneumo` (`val sensitivity >= 0.95`): **`4.3%`** (replaces `v2.1.1` interim `20.0%`). Locked clinical threshold: **`10.9%`**.

| Cohort Subset | N | Banner FP Count (`>= 4.3%`) | Banner FP Rate | Clinical FP Rate (`>= 10.9%`) | Median PTX % | p95 PTX % | Max PTX % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Shenzhen (All) | 662 | 35 | 5.29% | 2.11% | 0.11% | 4.65% | 41.65% |
| Montgomery (All) | 138 | 39 | 28.26% | 7.25% | 2.60% | 21.37% | 51.34% |
| Combined Tier-1 (All) | 800 | 74 | 9.25% | 3.00% | 0.19% | 7.14% | 51.34% |
| **Combined Normal-Only (`y_tb=0`)** | 406 | 15 | **3.69%** | 0.49% | 0.07% | 3.63% | 51.34% |
| **Combined TB-Positive (`y_tb=1`)** | 394 | 59 | 14.97% | 5.58% | 0.36% | 11.40% | 41.65% |

---

## 4. Benchmark Comparison: `v2.4` vs `v2.3` vs `v2.2` vs `v2.1.1`

| Dimension | `SPECTRA-LHI v2.1.1` (Baseline) | `SPECTRA-LHI v2.2` (No-Go) | `SPECTRA-LHI v2.3` (No-Go) | **`SPECTRA-LHI v2.4` (Current)** |
| :--- | :--- | :--- | :--- | :--- |
| Tier-1 Leakage (`SZ 662 + MC 138`) | Contaminated (`129` SZ + `27` MC) | `0` leaked (`5619` pruned at `pHash<=6`) | `0` leaked (`29` pruned at `pHash<=2`; clean=`34908`) | **`0` leaked** (`31` pruned; clean=`44590`) |
| Colab Val Macro / PTB AUROC | ID Macro `0.9165` | `0.9088` / `0.9360` | `0.9264` / `0.9982` | **`0.9185` / `0.9989`** |
| Combined Tier-1 PTB AUROC / ECE10 | Blind Audit PPV `0.20` | `0.7711` / `0.34413` | `0.8340` / `0.38385` | **`0.7837`** / **`0.20533`** |
| Combined PTB Sens / Spec / PPV (Locked) | Blind Audit PPV `0.20` | `0.3985` / `0.9360` / `0.8579` (`21.1%`) | `0.1294` / `0.9951` / `0.9623` (`63.4%`) | **`0.6218` / `0.8916` / `0.8478`** (`89.6%`) |
| Montgomery / Shenzhen PTB AUROC | Contaminated | `0.9296` / `0.7537` | `0.7709` / `0.8530` | **`0.8112` / `0.7742`** |
| Pneumothorax (`CRIT_PNEUMOTHORAX`) | `0/3` missed; interim `20%` banner | Val `0.9513`, Normal FP `0.00%` | Val `0.9598`, Normal FP `0.25%` | Val **`0.9432`**, Normal FP **`3.69%`** (`4.3%`) |
| SPN / Nodule (`CA_SPN_NODULE`) | `0/2` missed | Val `0.7871` | Val `0.8196` | Val **`0.8109`** (ECE `0.00513`) |
| Score Saturation / Max 1-dp Repeat | Frequent `88/99` clamps | `FAIL` (`36.62%` at `0.0%`) | `FAIL` (`23.12%` at `0.0%`) | **Ceiling Clamps Eliminated (`88/99=3`), Low-End Collapse (`FAIL`)** (`max_1dp=9.75%` at `0.2%`, `unique_1dp=305`) |
| Uncalibrated Heads | Emitted noisy scores | 6 heads suppressed (`0.0`/`None`) | 6 heads suppressed (`0.0`/`None`) | **6 heads strictly suppressed (`0.0`/`None`)** |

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
| `combined_tier1_ptb_spec_ge_0_75` | `PASS` |
| `combined_tier1_ptb_ppv_ge_0_75` | `PASS` |
| `combined_tier1_ptb_ece10_lt_0_08` | `FAIL` |
| `anti_saturation_max_identical_le_5pct` | `FAIL` |
| `zero_88_99_ceiling_clamps` | `FAIL` |
| `normal_ptx_banner_fp_rate_le_15pct` | `PASS` |
| `val_ptx_auroc_ge_0_90` | `PASS` |
| `val_spn_auroc_ge_0_75` | `PASS` |
| `all_6_uncalibrated_heads_suppressed` | `PASS` |
| `beats_v2_1_1_blind_audit_ppv_0_20` | `PASS` |

## 7. Automated `v2.4` Diagnostic Summary & Governance Note

- **Tier-1 Generalization & Platt Calibration:** Combined 800-image AUROC = `0.7837` (Montgomery `0.8112`, Shenzhen `0.7742`), ECE10 = `0.20533`, `max_identical_1dp` = `9.75%` across `305` unique 1-d.p. bins.
- **Failed Gate Items (if any):** `combined_tier1_ptb_auroc_ge_0_88, combined_tier1_ptb_sens_ge_0_85, combined_tier1_ptb_ece10_lt_0_08, anti_saturation_max_identical_le_5pct, zero_88_99_ceiling_clamps`
- **Production Governance Decision:** Live `v2.1.1-prod` on Cloud Run (`spectrapkdkn-00024-g6q`) remains untouched until shadow/holdout review completes.
