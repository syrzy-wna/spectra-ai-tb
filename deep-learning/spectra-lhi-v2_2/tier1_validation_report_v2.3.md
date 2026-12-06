# SPECTRA-LHI v2.3 — Locked Tier-1 External Validation & Production Gate Report

- **Generated (UTC):** `2026-12-06T12:36:57.056669+00:00`
- **Evaluated Model:** `spectra_lhi_v2_2.ts` (`ConvNeXt-Tiny + FPN 512px`, Colab Pro Epoch 20 best, `v2.3`)
- **Threshold Policy:** `LOCKED_VALIDATION_V2_3` (`config/thresholds_v2.3.yaml` — zero test-set refitting/retuning)
- **Go / No-Go Gate Verdict:** **NO_GO (Core Tier-1 Threshold Gate Not Met)**

---

## 1. Anti-Leakage & Training Provenance (Colab Pro + Tier-1 Exclusion Vault)

| Metric | Value |
| :--- | :--- |
| Tier-1 Vault Excluded (`Shenzhen 662 + Montgomery 138`) | `800` images |
| Candidates Scanned (Multi-Source Pool) | `35846` |
| Clean Images Retained | `34908` |
| Blocked via Perceptual Hash (`pHash64` / `pHash+dHash` / `dHash256`) | `29` / `0` / `0` |
| Internal Duplicates Removed | `909` |
| Tier-1 Leaked into Manifest | `0` (`passed=True`) |
| Colab Pro Best Val Macro-AUROC | `0.9264` (Early-stop enabled, epoch best 20) |
| Colab Pro Best Val PTB / PTX / SPN AUROC | `0.9982` / `0.9598` / `0.8196` |
| Calibrated vs Suppressed Heads | `11` calibrated (`ECE10 < 0.05`) / `6` suppressed |
| Suppressed Uncalibrated Heads (forced `0.0`, suppressed from UI/PDF) | `TB_ACT_CAVITATION, TB_ACT_MILIARY, TB_ACT_HILAR_ADENOPATHY, TB_INACT_CALCIFICATION, CA_MEDIASTINAL_WIDENING, AIR_BRONCHIECTASIS` |

---

## 2. Locked Tier-1 PTB (`TB_ACT_INFILTRATE`) Performance (Zero Refitting)

Locked validation clinical threshold (`sensitivity >= 0.90` on val): **`63.4%`** (`0.634`).

| Cohort | N (TB+ / Normal) | AUROC | AUPRC | Sens | Spec | PPV | NPV | ECE10 | Sens@95Spec | Sp@90Se | Max 1-dp Repeat % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Shenzhen** | 662 (336 / 326) | 0.8530 | 0.8716 | 0.1250 | 1.0000 | 1.0000 | 0.5258 | 0.40341 | 0.5179 | 0.5798 | 25.08% (0.0%) |
| **Montgomery** | 138 (58 / 80) | 0.7709 | 0.6984 | 0.1552 | 0.9750 | 0.8182 | 0.6142 | 0.30083 | 0.2241 | 0.4625 | 21.74% (0.1%) |
| **Combined Tier-1** | 800 (394 / 406) | 0.8340 | 0.8340 | 0.1294 | 0.9951 | 0.9623 | 0.5408 | 0.38385 | 0.4467 | 0.5690 | 23.12% (0.0%) |

- **Saturation Guard (`<= 5.0%` identical 1-d.p. scores):** Combined max identical 1-d.p. rate is **`23.12%`** (`223` unique 1-d.p. values across 800 images; `88.0%`/`99.0%` ceiling count = `0`).

### 2b. Read-Only Diagnostic Operating Points (Informational Only — Gate Graded at Locked Threshold)

| Cohort | Locked Thr (`63.4%`) Sens / Spec | Read-Only `50%` Sens / Spec | Read-Only `30%` Sens / Spec | Read-Only `20%` Sens / Spec |
| :--- | :---: | :---: | :---: | :---: |
| **Shenzhen** | `0.1250` / `1.0000` | `0.1667` / `1.0000` | `0.2560` / `0.9969` | `0.3006` / `0.9908` |
| **Montgomery** | `0.1552` / `0.9750` | `0.1897` / `0.9500` | `0.2586` / `0.9125` | `0.3621` / `0.9125` |
| **Combined Tier-1** | `0.1294` / `0.9951` | `0.1701` / `0.9901` | `0.2563` / `0.9803` | `0.3096` / `0.9754` |

---

## 3. Pneumothorax False-Positive Banner Rate on Non-Pneumothorax Tier-1 Cohorts

Locked validation `banner_threshold_pneumo` (`val sensitivity >= 0.95`): **`5.3%`** (replaces `v2.1.1` interim `20.0%`). Locked clinical threshold: **`12.7%`**.

| Cohort Subset | N | Banner FP Count (`>= 5.3%`) | Banner FP Rate | Clinical FP Rate (`>= 12.7%`) | Median PTX % | p95 PTX % | Max PTX % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Shenzhen (All) | 662 | 33 | 4.98% | 2.27% | 0.17% | 4.91% | 66.57% |
| Montgomery (All) | 138 | 16 | 11.59% | 2.17% | 0.50% | 8.63% | 23.82% |
| Combined Tier-1 (All) | 800 | 49 | 6.12% | 2.25% | 0.21% | 7.10% | 66.57% |
| **Combined Normal-Only (`y_tb=0`)** | 406 | 1 | **0.25%** | 0.00% | 0.12% | 0.60% | 6.74% |
| **Combined TB-Positive (`y_tb=1`)** | 394 | 48 | 12.18% | 4.57% | 0.65% | 10.49% | 66.57% |

---

## 4. Benchmark Comparison: `v2.3` vs `v2.2` vs `v2.1.1`

| Dimension | `SPECTRA-LHI v2.1.1` (Baseline) | `SPECTRA-LHI v2.2` (No-Go) | **`SPECTRA-LHI v2.3` (Current)** |
| :--- | :--- | :--- | :--- |
| Tier-1 Leakage (`SZ 662 + MC 138`) | Contaminated (`129` SZ + `27` MC in val; IEEE OOD `0.7441`) | `0` leaked (`5619` pruned at `pHash<=6`) | **`0` leaked** (`29` pruned at `pHash<=2`; clean=`34908`) |
| Combined Tier-1 PTB AUROC / ECE10 | Blind Audit PPV `0.20` | `0.7711` / ECE10 `0.34413` | **`0.8340`** / ECE10 **`0.38385`** |
| Combined PTB Sens / Spec / PPV (Locked) | Blind Audit PPV `0.20` | `0.3985` / `0.9360` / `0.8579` (`21.1%`) | **`0.1294` / `0.9951` / `0.9623`** (`63.4%`) |
| Montgomery / Shenzhen PTB AUROC | Contaminated | `0.9296` / `0.7537` | **`0.7709` / `0.8530`** |
| Pneumothorax (`CRIT_PNEUMOTHORAX`) | `0/3` missed; interim `20%` banner | Val AUROC `0.9513`, Normal FP `0.00%` (`6.4%`) | Val AUROC **`0.9598`**, Normal FP **`0.25%`** (`5.3%`) |
| SPN / Nodule (`CA_SPN_NODULE`) | `0/2` missed | Val AUROC `0.7871` | Val AUROC **`0.8196`** (ECE `0.00872`) |
| Score Saturation / Max 1-dp Repeat | Frequent `88.0%` / `99.0%` clamps | `FAIL` (`36.62%` at `0.0%` Isotonic) | **Ceiling Clamps Eliminated (`88/99=0`), Low-End Collapse (`FAIL`)** (`max_1dp=23.12%` at `0.0%`, `unique_1dp=223`) |
| Uncalibrated Heads | Emitted uncalibrated noisy scores | 6 heads strictly suppressed (`0.0`/`None`) | **6 heads strictly suppressed (`0.0`/`None`)** |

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
| `zero_88_99_ceiling_clamps` | `PASS` |
| `normal_ptx_banner_fp_rate_le_15pct` | `PASS` |
| `val_ptx_auroc_ge_0_90` | `PASS` |
| `val_spn_auroc_ge_0_75` | `PASS` |
| `all_6_uncalibrated_heads_suppressed` | `PASS` |
| `beats_v2_1_1_blind_audit_ppv_0_20` | `PASS` |

## 7. Automated `v2.3` Diagnostic Summary & Governance Note

- **Tier-1 Generalization & Platt Calibration:** Combined 800-image AUROC = `0.8340` (Montgomery `0.7709`, Shenzhen `0.8530`), ECE10 = `0.38385`, `max_identical_1dp` = `23.12%` across `223` unique 1-d.p. bins.
- **Failed Gate Items (if any):** `combined_tier1_ptb_auroc_ge_0_88, combined_tier1_ptb_sens_ge_0_85, combined_tier1_ptb_ece10_lt_0_08, anti_saturation_max_identical_le_5pct`
- **Production Governance Decision:** Live `v2.1.1-prod` on Cloud Run (`spectrapkdkn-00024-g6q`) remains untouched until shadow/holdout review completes.
