# SPECTRA-LHI v2.6 (RAD-DINO LoRA) — Locked Tier-1 External Validation Report

- **Evaluated (UTC):** `2026-12-12T11:03:52.254121+00:00`
- **Strict 13-Point Gate Verdict:** **CONDITIONAL_GO_PILOT_WITH_MO_REVIEW (Strong PTB AUROC/Anti-Saturation/Suppression; Check Calibration/Specificity Tradeoff)** (`11/13` passed)
- **Split-Gate Discrimination (`AUROC >= 0.88`):** `PASS` (`0.9500`)

## Locked Tier-1 Results (Zero Refitting)

| Cohort | AUROC [95% CI] | Sens [95% CI] | Spec [95% CI] | PPV | NPV | ECE10 | Max 1-dp % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Montgomery** | `0.9226` (`0.8677`–`0.9679`) | `0.7931` (`0.6897`–`0.8966`) | `0.8875` (`0.8125`–`0.9500`) | `0.8364` | `0.8554` | `0.15817` | `5.80%` |
| **Shenzhen** | `0.9548` (`0.9370`–`0.9723`) | `0.9077` (`0.8780`–`0.9375`) | `0.9233` (`0.8957`–`0.9509`) | `0.9242` | `0.9066` | `0.15100` | `4.68%` |
| **Combined_Tier1_800** | `0.9500` (`0.9323`–`0.9659`) | `0.8909` (`0.8604`–`0.9188`) | `0.9163` (`0.8891`–`0.9433`) | `0.9117` | `0.8964` | `0.15224` | `4.75%` |

## Split-Gate Read-Only Post-Hoc Scalar Temperature Diagnostic

- `T=0.7975`, `delta=2.8773`, `ECE10=0.02773`, `Sens=0.9873`, `Spec=0.1650`
