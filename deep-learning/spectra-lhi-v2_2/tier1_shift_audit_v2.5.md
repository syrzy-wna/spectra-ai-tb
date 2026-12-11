# SPECTRA-LHI v2.5 — Zero-Retrain Tier-1 Domain-Shift & Shortcut Audit

- **Generated (UTC):** `2026-12-11T11:46:53.813900+00:00` (single-pass runtime `3051.09s`)
- **Locked v2.5 `TB_ACT_INFILTRATE` Policy:** threshold `4.5%`, Platt `scale=1.177744`, `bias=-0.094674` (zero refitting)
- **Highest-AUROC Zero-Retrain Mode:** `pct_clip_1_99`

## 1. Zero-Retrain Preprocessing Sweep (`Montgomery 138` + `Shenzhen 662`)

| Mode | Cohort | AUROC | AUPRC | Sens (`4.5%`) | Spec (`4.5%`) | Spec@85Se | Spec@90Se | ECE10 | Normal Logit Med (IQR) | TB+ Logit Med (IQR) | Read-Only Shift J / Sens / Spec |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | Montgomery | `0.8345` | `0.8441` | `0.8793` | `0.3875` | `0.5625` | `0.3250` | `0.14224` | `-2.318` (0.777) | `+0.879` (5.025) | `Δ=-0.95`: 0.707/0.863 |
| `baseline` | Shenzhen | `0.8415` | `0.8880` | `0.7440` | `0.7975` | `0.5613` | `0.3773` | `0.22327` | `-3.170` (0.889) | `+0.374` (5.304) | `Δ=-0.55`: 0.684/0.914 |
| `baseline` | Combined_Tier1_800 | `0.8322` | `0.8758` | `0.7640` | `0.7167` | `0.5222` | `0.3719` | `0.20784` | `-3.037` (1.017) | `+0.652` (5.282) | `Δ=-0.55`: 0.698/0.882 |
| `pct_clip_1_99` | Montgomery | `0.8386` | `0.8465` | `0.8966` | `0.4000` | `0.5125` | `0.3500` | `0.14133` | `-2.299` (0.811) | `+0.994` (4.952) | `Δ=-1.05`: 0.690/0.875 |
| `pct_clip_1_99` | Shenzhen | `0.8559` | `0.8976` | `0.7500` | `0.8252` | `0.6196` | `0.4110` | `0.21834` | `-3.246` (0.760) | `+0.578` (5.314) | `Δ=-0.70`: 0.676/0.936 |
| `pct_clip_1_99` | Combined_Tier1_800 | `0.8445` | `0.8837` | `0.7716` | `0.7414` | `0.5567` | `0.4236` | `0.20321` | `-3.102` (0.997) | `+0.658` (5.180) | `Δ=-0.65`: 0.695/0.899 |
| `lung_roi_crop` | Montgomery | `0.8276` | `0.8430` | `0.8966` | `0.3500` | `0.4625` | `0.3250` | `0.13737` | `-2.278` (0.870) | `+0.853` (5.102) | `Δ=-1.45`: 0.672/0.925 |
| `lung_roi_crop` | Shenzhen | `0.8426` | `0.8893` | `0.7470` | `0.8006` | `0.5583` | `0.3742` | `0.22490` | `-3.166` (0.896) | `+0.277` (5.318) | `Δ=-0.75`: 0.664/0.936 |
| `lung_roi_crop` | Combined_Tier1_800 | `0.8327` | `0.8767` | `0.7690` | `0.7118` | `0.4975` | `0.3818` | `0.20842` | `-2.999` (1.062) | `+0.505` (5.162) | `Δ=-1.20`: 0.637/0.946 |
| `pct_clip_plus_roi` | Montgomery | `0.8356` | `0.8473` | `0.8966` | `0.3500` | `0.5125` | `0.3250` | `0.13775` | `-2.264` (0.900) | `+0.963` (5.048) | `Δ=-1.40`: 0.672/0.925 |
| `pct_clip_plus_roi` | Shenzhen | `0.8561` | `0.8979` | `0.7530` | `0.8313` | `0.6043` | `0.4264` | `0.21958` | `-3.241` (0.807) | `+0.548` (5.302) | `Δ=-0.35`: 0.708/0.899 |
| `pct_clip_plus_roi` | Combined_Tier1_800 | `0.8439` | `0.8834` | `0.7741` | `0.7365` | `0.5591` | `0.3892` | `0.20345` | `-3.102` (1.025) | `+0.612` (5.173) | `Δ=-0.70`: 0.688/0.901 |

## 2. Logit Shift vs. Discrimination & Polarity Outliers

- **Montgomery Polarity/Contrast:** `0/138` suspected inverted (`MONOCHROME1`), `7/138` extreme-contrast outliers; Lung-ROI kept area `[p05, p50, p95]` = `[0.7178, 0.8806, 1.0]`.
- **Shenzhen Polarity/Contrast:** `0/662` suspected inverted (`MONOCHROME1`), `12/662` extreme-contrast outliers; Lung-ROI kept area `[p05, p50, p95]` = `[0.9983, 1.0, 1.0]`.

## 3. Baseline `v2.5` Border-Attention (`outer 12%` Frame vs. `inner 76%` Thorax)

| Cohort / Failure Subset | Mean Outer-12% LSE Mass | Mean Border/Inner Density Ratio | Mean Outer-12% Above-Median CAM Share |
| :--- | :---: | :---: | :---: |
| Montgomery All (`138`) | `55.64%` | `50.79x` | `60.85%` |
| Shenzhen All (`662`) | `40.77%` | `614472.87x` | `56.63%` |
| Montgomery Top-15 False Positives | `61.63%` | `220.89x` | `63.06%` |
| Shenzhen Top-15 False Negatives | `53.15%` | `1.64x` | `54.99%` |

## 4. Visual Diagnostic Contact Sheets

- `artifacts_v2_5/diagnostics/montgomery_top15_fp_gradcam.png`
- `artifacts_v2_5/diagnostics/shenzhen_top15_fn_gradcam.png`
- `artifacts_v2_5/diagnostics/lung_roi_sanity_grid_16.png`
