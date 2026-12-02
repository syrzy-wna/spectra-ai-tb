# Changelog — SPECTRA AI-TB (SPECTRA-LHI)

All notable software, safety rule-engine, UI, and clinical report changes are documented in this file.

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
