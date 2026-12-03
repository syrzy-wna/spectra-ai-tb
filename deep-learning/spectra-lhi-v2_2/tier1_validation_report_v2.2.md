# SPECTRA-LHI v2.2 — Locked Tier-1 External Validation & Production Gate Report

- **Generated (UTC):** `2026-12-03T10:38:23.939648+00:00`
- **Evaluated Model:** `spectra_lhi_v2_2.ts` (`ConvNeXt-Tiny + FPN 512px`, Colab Pro Epoch 23 best)
- **Threshold Policy:** `LOCKED_VALIDATION_V2_2` (`config/thresholds_v2.2.yaml` — zero test-set refitting/retuning)
- **Go / No-Go Gate Verdict:** **NO_GO (Core Tier-1 Threshold Gate Not Met)**

---

## 1. Anti-Leakage & Training Provenance (Colab Pro + Tier-1 Exclusion Vault)

| Metric | Value |
| :--- | :--- |
| Tier-1 Vault Excluded (`Shenzhen 662 + Montgomery 138`) | `800` images |
| Candidates Scanned (Multi-Source Pool) | `54435` |
| Clean Images Retained | `42067` |
| Blocked via Perceptual Hash (`pHash64`, clones in TBX11K/pool) | `5619` |
| Internal Duplicates Removed | `6749` |
| Tier-1 Leaked into Manifest | `0` (`passed=True`) |
| Colab Pro Best Val Macro-AUROC | `0.9088` (Early-stop enabled, epoch best 23) |
| Colab Pro Best Val PTB / PTX / SPN AUROC | `0.936` / `0.9513` / `0.7871` |
| Calibrated vs Suppressed Heads | `11` calibrated (`ECE10 < 0.05`) / `6` suppressed |
| Suppressed Uncalibrated Heads (forced `0.0`, suppressed from UI/PDF) | `TB_ACT_CAVITATION, TB_ACT_MILIARY, TB_ACT_HILAR_ADENOPATHY, TB_INACT_CALCIFICATION, CA_MEDIASTINAL_WIDENING, AIR_BRONCHIECTASIS` |

---

## 2. Locked Tier-1 PTB (`TB_ACT_INFILTRATE`) Performance (Zero Refitting)

Locked validation clinical threshold (`sensitivity >= 0.90` on val): **`21.1%`** (`0.211`).

| Cohort | N (TB+ / Normal) | AUROC | AUPRC | Sens | Spec | PPV | NPV | ECE10 | Sens@95Spec | Max 1-dp Repeat % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Shenzhen** | 662 (336 / 326) | 0.7537 | 0.7065 | 0.3869 | 0.9202 | 0.8333 | 0.5929 | 0.35984 | 0.1042 | 40.48% (0.0%) |
| **Montgomery** | 138 (58 / 80) | 0.9296 | 0.9108 | 0.4655 | 1.0000 | 1.0000 | 0.7207 | 0.27264 | 0.7414 | 20.29% (6.0%) |
| **Combined Tier-1** | 800 (394 / 406) | 0.7711 | 0.7223 | 0.3985 | 0.9360 | 0.8579 | 0.6159 | 0.34413 | 0.2183 | 36.62% (0.0%) |

- **Saturation Guard (`<= 5.0%` identical 1-d.p. scores):** Combined max identical 1-d.p. rate is **`36.62%`** (`29` unique 1-d.p. values across 800 images; `88.0%`/`99.0%` ceiling count = `0`).

---

## 3. Pneumothorax False-Positive Banner Rate on Non-Pneumothorax Tier-1 Cohorts

Locked validation `banner_threshold_pneumo` (`val sensitivity >= 0.95`): **`6.4%`** (replaces `v2.1.1` interim `20.0%`). Locked clinical threshold: **`12.4%`**.

| Cohort Subset | N | Banner FP Count (`>= 6.4%`) | Banner FP Rate | Clinical FP Rate (`>= 12.4%`) | Median PTX % | p95 PTX % | Max PTX % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Shenzhen (All) | 662 | 49 | 7.40% | 4.08% | 0.22% | 10.00% | 77.41% |
| Montgomery (All) | 138 | 14 | 10.14% | 4.35% | 0.15% | 9.23% | 18.69% |
| Combined Tier-1 (All) | 800 | 63 | 7.88% | 4.12% | 0.22% | 10.02% | 77.41% |
| **Combined Normal-Only (`y_tb=0`)** | 406 | 0 | **0.00%** | 0.00% | 0.15% | 0.78% | 3.56% |
| **Combined TB-Positive (`y_tb=1`)** | 394 | 63 | 15.99% | 8.38% | 0.62% | 17.96% | 77.41% |

---

## 4. Benchmark Comparison: `v2.2` (Leak-Free Tier-1) vs `v2.1.1`

| Dimension | `SPECTRA-LHI v2.1.1` (Baseline) | `SPECTRA-LHI v2.2` (Locked Round 3) |
| :--- | :--- | :--- |
| Tier-1 Leakage (`Shenzhen + Montgomery`) | Contaminated (`129` SZ + `27` MC inside val; IEEE OOD AUROC `0.7441`) | **Zero Leakage** (`800` Tier-1 images blocked; `5,619` clones stripped) |
| Active PTB Clinical Discrimination | Blind Audit PPV `0.20` (severe false-positive inflation) | **Combined Tier-1 AUROC `0.7711`**, PPV **`0.8579`**, Spec **`0.9360`**, Sens **`0.3985`** |
| Pneumothorax Detection (`CRIT_PNEUMOTHORAX`) | `0/3` missed; interim `20%` banner threshold | Val AUROC **`0.9513`** (SIIM+VinDr), locked banner threshold **`6.4%`**, Normal FP rate **`0.00%`** |
| SPN / Nodule (`CA_SPN_NODULE`) | `0/2` missed | Val AUROC **`0.7871`** (ECE `0.0091`) |
| Output Score Saturation | Frequent `88.0%` / `99.0%` saturation clamps | **Ceiling Clamps Eliminated (`88/99=0`), Isotonic Step-Plateau Collapse (`FAIL`)** (`max_identical_1dp=36.62%` at `0.0%`, `unique_1dp=29`) |
| Uncalibrated Heads | Emitted noisy scores without strict runtime cutoff | **6 Uncalibrated Heads Strictly Masked/Suppressed to `0.0` / `None`** |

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

## 7. Root-Cause Diagnosis & `v2.3` Remediation Recommendations

- **Isotonic Piecewise-Constant Collapse (`ECE10=0.34413`):** On `TB_ACT_INFILTRATE`, step-function Isotonic calibration selected on validation collapsed `268/662` (`40.48%`) Shenzhen and `293/800` (`36.62%`) Combined Tier-1 scores identically onto `0.0%` (`29` unique 1-d.p. values total; `spec_at_90sens = 0.0000`). Switching primary triage heads to smooth parametric Platt/temperature scaling in `v2.3` preserves continuous score ranking under domain shift.
- **Shenzhen vs Montgomery Domain Shift (`0.7537` vs `0.9296` AUROC):** `dedup_verification_report_v2.2.json` blocked `5619` of `54435` candidates at `pHash64 <= 6` against Shenzhen/Montgomery PA scans, reducing training coverage near Shenzhen scanner contrast profiles; `v2.3` should tighten duplicate matching (`pHash64 <= 3` + `dHash256`) and inspect domain adaptation while preserving zero Tier-1 leakage.
- **Production Governance Decision:** Live `v2.1.1-prod` on Cloud Run (`spectrapkdkn-00024-g6q`) remains untouched; `v2.2` stays on branch `v2.2-training` (`NO_GO`) until `v2.3` clears all Tier-1 AUROC/Sensitivity/ECE gates and adds supervised training/validation data for the 6 currently suppressed heads.
