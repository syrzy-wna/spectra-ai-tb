export const CURRENT_APP_VERSION = 'v2.6.5';
export const VERSION_SEEN_STORAGE_KEY = 'spectra_seen_changelog_version';

export interface VersionReleaseEntry {
  version: string;
  date: string;
  isLatest?: boolean;
  badge: string;
  title: string;
  highlights: string[];
}

export const VERSION_HISTORY_ENTRIES: VersionReleaseEntry[] = [
  {
    version: 'v2.6.5',
    date: '2026-12-14',
    isLatest: true,
    badge: 'LATEST',
    title: 'Hospital-Grade WeasyPrint PDF, Anatomical Lung/Heart CTR Contours & QA Hardening',
    highlights: [
      'Upgraded official PDF generation from PyMuPDF Story to WeasyPrint full-CSS rendering, restoring a crisp 2-page A4 KKM/PKDKN clinical layout with clean SVG icons and aligned Page 2 MO verification checkboxes.',
      'Restored genuine per-image Right Lung, Left Lung, and Heart anatomical contours with automatic Cardiothoracic Ratio (CTR) measurement for bilateral frontal CXRs.',
      'Added a dedicated Partial / Non-Standard CXR View quality gate that withholds CTR and contours on shoulder or single-hemithorax radiographs while eliminating false external ECG lead alerts.',
      'Deduplicated overlapping [JS-2]/[JS-3] safety banners and aligned Low-Risk AI CAD captions cleanly when zero suspicious heatmap zones are active.',
    ],
  },
  {
    version: 'v2.6.4',
    date: '2026-12-14',
    badge: 'Clinical Priority & Parity',
    title: '5-Level Clinical Triage Priority, Score Parity & PDF Integrity Hardening',
    highlights: [
      'Replaced blunt 3.6% headline anchoring with a deterministic 5-level clinical priority waterfall, highlighting dominant malignancy/pneumonia findings alongside an explicit Borderline TB Signal sub-note.',
      'Unified Fibrosis/ILD and all 8 calibrated pathology scores to a single canonical source across Web UI, PDF summary tiles, 8-class table, and Page 2 Radiological Findings.',
      'Eliminated the leaked REF-00000000 fallback block from Page 1 bottom and upgraded Page 2 MO sign-off checkboxes and RAD-DINO CTR labels.',
      'Standardized temperature calibration labels to CALIBRATED TB (TEMP) and consolidated high-saliency alerts strictly under [JS-1] with clean low-risk/emergency suppression.',
    ],
  },
  {
    version: 'v2.6.3',
    date: '2026-12-14',
    badge: 'Whole-App Hardening',
    title: 'Whole-App Reliability, DICOM/CLIP Hardening & Clinical AI CPG Alignment',
    highlights: [
      'Unified strict 5-tier RAD-DINO clinical parity across Web UI, PACS viewer, SBAR handover, Clinical AI CPG Assistant, and crisp 2-page PyMuPDF PDF reports.',
      'Integrated 3-Engine MOH CPG Clinical AI Assistant & Verified CPG Q&A (99) drawer directly into the primary v2.6 production cutover with Cloud Run concurrency/IAM hardening.',
      'Added multi-frame/RGB/VOI-LUT DICOM decoding, 16-bit percentile normalization, extensionless DICM detection, PACS drag-to-pan zoom, and IDOR-protected report endpoints.',
      'Replaced legacy Platt/temp label mismatches with accurate CALIBRATED TB (PLATT), consolidated Fibrosis/ILD scoring, and hardened auth session revocation.',
    ],
  },
  {
    version: 'v2.6.2',
    date: '2026-12-13',
    badge: 'Clinical Safety Gate',
    title: 'Clinical Safety Alignment, Deterministic Headline & PDF Delivery Upgrade',
    highlights: [
      'Official Pilot Scope: PTB Triage + Emergency Pneumothorax (100% MO Review Required; secondary classes advisory).',
      'Added JS-5 Unilateral Hemithorax White-Out safety net, strict 89.9% BS-1 Pneumothorax alignment, and 100% consistent JS-3 escalation for non-TB findings >= 40%.',
      'Deterministic 5-tier headline priority across Screen and PDF, deduplicated RAD-DINO attention zones, consolidated Fibrosis/ILD display, and popup-blocker-proof direct PDF download.',
      'Synchronized Not Computed (RAD-DINO Mode — Visual MO Check) CTR display across Web UI, Tab 3 Telemetry, and 2-page PDF reports.',
    ],
  },
  {
    version: 'v2.6.1',
    date: '2026-12-12',
    badge: 'RAD-DINO Engine',
    title: 'Single-Engine RAD-DINO ViT-B/14 (Cross-Hospital Generalization)',
    highlights: [
      'New microsoft/rad-dino (ViT-B/14, 518px) + Patch Attention Pooling and Lung-ROI preprocessing replacing ConvNeXt-Tiny v2.1.1 as the sole primary CXR engine.',
      'Zero-leakage Tier-1 external validation (N=800): AUROC 0.9500, Sensitivity 89.1%, Specificity 91.6%, and PPV 91.2%.',
      'Restored calibrated Pneumothorax (PTX, ECE 0.0174, normal FP <= 0.5%, alert threshold 89.9%) and Solitary Pulmonary Nodule (SPN, ECE 0.0389).',
      'Anti-Saturation Guard: Max 1-d.p. score bin clustering reduced to 4.75% (<= 5% target), with inverse-projected 37x37 lung-parenchyma attention and Verified CPG Q&A (99) drawer.',
    ],
  },
  {
    version: 'v2.5',
    date: '2026-12-11',
    badge: 'Multi-Hospital Validation',
    title: '3-Hospital Anti-Shortcut Architecture & Bootstrap Tier-1 Audit',
    highlights: [
      'Combined >=2/3 radiologist consensus VinDr-CXR, TBX11K non-TB sick hard negatives, and India NITRD cohorts with 0/50,724 data leakage.',
      'Achieved first anti-saturation pass (3.75%) and Tier-1 AUROC 0.8322 using ConvNeXt-Tiny IN22K + ModelEMA.',
      'Introduced <= 0.5% normal-only PTX false-positive guardrail and cross-hospital transfer diagnostics.',
    ],
  },
  {
    version: 'v2.4',
    date: '2026-12-07',
    badge: 'Data Remediation',
    title: 'TBX11K Sick Non-TB Recovery & Scanner-Domain Regularization',
    highlights: [
      'Recovered 3,620 TBX11K sick non-TB hard negatives and excluded Rahman_TB to remove source shortcuts.',
      'Improved Tier-1 sensitivity 4.8x over v2.3 via TB label smoothing and scanner-domain augmentation.',
    ],
  },
  {
    version: 'v2.3',
    date: '2026-12-06',
    badge: 'Platt Calibration',
    title: 'Parametric Platt Enforcement & NIH14 Infiltration Decoupling',
    highlights: [
      'Enforced smooth parametric Platt scaling on all 6 primary triage heads and decoupled noisy NIH14 Infiltration labels.',
      'Achieved Tier-1 AUROC 0.8340 with 0.25% (1/406) normal-only PTX alert false-positive rate.',
    ],
  },
  {
    version: 'v2.2',
    date: '2026-12-03',
    badge: 'Leak-Free Foundation',
    title: 'SHA-256/pHash/dHash Anti-Leakage Vault & 6-Head Suppression',
    highlights: [
      'Protected all 800 Tier-1 external CXRs (Shenzhen + Montgomery) via SHA-256 and perceptual hash deduplication.',
      'Removed 88%/99% score saturation clamps and suppressed 6 uncalibrated heads strictly to 0.0.',
      'Standardized per-side effusion calculation max(Right, Left) directly from calibrated model heads.',
    ],
  },
  {
    version: 'v2.1.1',
    date: '2026-11-28',
    badge: 'Clinical Safety Gate',
    title: 'Deterministic Safety Rules, PDF Parity & Google Sign-In Gate',
    highlights: [
      'Added deterministic safety rules (BS-1–BS-4, JS-1–JS-4) and KL-1/ZK-3 effusion consistency enforcement.',
      'Ensured Screen = PDF alert parity across strict 2-page bilingual A4 reports with unique 8-digit REF IDs.',
      'Added Google Sign-In analyze/report gate, Zero-PII audit trail, and verified CPG Q&A assistant.',
    ],
  },
  {
    version: 'v2.1',
    date: '2026-11',
    badge: 'ConvNeXt 512px FT2',
    title: 'ConvNeXt-Tiny 512px, 6-Mask Segmentation & Biometric CTR',
    highlights: [
      'Upgraded backbone to ConvNeXt-Tiny 512x512 TorchScript with MaskedLogSumExpPool2d and 2D FFT CR monitor restoration.',
      'Added automated Cardiothoracic Ratio (CTR) measurement and Vector Platt + Bayes LHI prior-shift calibration.',
    ],
  },
  {
    version: 'v2.0',
    date: '2026',
    badge: 'Integrated LHI Platform',
    title: 'LHI 2025–2030 Ontology, CLIP Modality Gate & CPG RAG Assistant',
    highlights: [
      'Expanded screening scope to 17 thoracic pathology labels and 4 image QA checks aligned with LHI 2025–2030.',
      'Added OpenAI CLIP ViT-B/32 CXR modality validator, 12/16-bit DICOM ingestion, and MOH CPG RAG chat.',
    ],
  },
  {
    version: 'v1.x',
    date: '2025–2026',
    badge: 'Initial Release',
    title: 'Initial SPECTRA AI-TB Prototype (DenseNet121 TFLite 224px)',
    highlights: [
      'First web/mobile screening prototype for Unit Tibi & Kusta PKD Kuala Nerus powered by DenseNet121 TFLite (224x224).',
      'Core pulmonary TB probability triage and baseline clinical report generation.',
    ],
  },
];
