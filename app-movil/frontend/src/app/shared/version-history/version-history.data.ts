export const CURRENT_APP_VERSION = 'v2.6.1';
export const VERSION_SEEN_STORAGE_KEY = 'spectra_seen_changelog_version';

export interface VersionReleaseEntry {
  version: string;
  date: string;
  isLatest?: boolean;
  badgeMs: string;
  badgeEn: string;
  titleMs: string;
  titleEn: string;
  highlightsMs: string[];
  highlightsEn: string[];
}

export const VERSION_HISTORY_ENTRIES: VersionReleaseEntry[] = [
  {
    version: 'v2.6.1',
    date: '2026-12-12',
    isLatest: true,
    badgeMs: 'TERKINI',
    badgeEn: 'LATEST',
    titleMs: 'Enjin Tunggal RAD-DINO ViT-B/14 (Potensi Generalisasi Merentas Hospital)',
    titleEn: 'Single-Engine RAD-DINO ViT-B/14 (Cross-Hospital Generalization)',
    highlightsMs: [
      'Enjin baharu microsoft/rad-dino (ViT-B/14, 518px) + Patch Attention Pooling & pra-pemprosesan Lung-ROI menggantikan ConvNeXt-Tiny v2.1.1 sebagai enjin CXR tunggal.',
      'Ujian luaran bebas kebocoran Tier-1 (N=800, 0 kebocoran): AUROC 0.9500, Sensitivity 89.1%, Specificity 91.6%, dan PPV 91.2%.',
      'Pemulihan pengesanan Pneumothorax (PTX) tertentukur (ECE 0.0174, normal FP <= 0.5%, ambang amaran 89.9%) dan Nodul SPN (ECE 0.0389).',
      'Peta haba spatial 37x37 dipetakan semula ke koordinat asal paru-paru bersama kawalan anti-saturation (4.75%) dan pelayar Verified CPG Q&A (99).',
    ],
    highlightsEn: [
      'New microsoft/rad-dino (ViT-B/14, 518px) + Patch Attention Pooling and Lung-ROI preprocessing replacing ConvNeXt-Tiny v2.1.1 as sole primary CXR engine.',
      'Zero-leakage frozen Tier-1 external validation (N=800): AUROC 0.9500, Sensitivity 89.1%, Specificity 91.6%, PPV 91.2%.',
      'Restored calibrated Pneumothorax (PTX, ECE 0.0174, normal FP <= 0.5%, banner 89.9%) and Solitary Pulmonary Nodule (SPN, ECE 0.0389) heads.',
      'Inverse-projected 37x37 lung-parenchyma attention heatmap with anti-saturation guard (4.75%) and zero-cost Verified CPG Q&A (99) drawer.',
    ],
  },
  {
    version: 'v2.5',
    date: '2026-12-11',
    badgeMs: 'Penyelidikan Multi-Hospital',
    badgeEn: 'Multi-Hospital Validation',
    titleMs: 'Seni Bina Anti-Shortcut 3-Hospital & Penilaian Tier-1 Berstrata',
    titleEn: '3-Hospital Anti-Shortcut Architecture & Bootstrap Tier-1 Audit',
    highlightsMs: [
      'Menggabungkan label konsensus radiologi VinDr-CXR (>=2/3), TBX11K (termasuk s* bukan-TB), dan India NITRD dengan 0/50,724 kebocoran.',
      'Mencapai lulus pertama anti-saturation (3.75%) dan AUROC Tier-1 0.8322 dengan ConvNeXt-Tiny IN22K + ModelEMA.',
      'Memperkenalkan ambang pengawalan normal PTX <= 0.5% dan diagnostik pemindahan merentas hospital.',
    ],
    highlightsEn: [
      'Integrated >=2/3 radiologist consensus VinDr-CXR, TBX11K non-TB sick hard negatives, and India NITRD cohorts with 0/50,724 leakage.',
      'Achieved first anti-saturation pass (3.75%) and Tier-1 AUROC 0.8322 with ConvNeXt-Tiny IN22K + ModelEMA.',
      'Enforced <= 0.5% normal-only PTX false-positive guardrail and cross-hospital transfer diagnostics.',
    ],
  },
  {
    version: 'v2.4',
    date: '2026-12-07',
    badgeMs: 'Pemulihan Data',
    badgeEn: 'Data Remediation',
    titleMs: 'Pemulihan 3,620 Kes Bukan-TB TBX11K & Regularisasi Domain Pengimbas',
    titleEn: 'TBX11K Sick Non-TB Recovery & Scanner-Domain Regularization',
    highlightsMs: [
      'Memulihkan ~3,620 imej s* (sakit bukan-TB) TBX11K dan mengecualikan dataset Rahman_TB bagi menghapuskan pintasan sumber.',
      'Meningkatkan sensitiviti Tier-1 sebanyak 4.8x ganda berbanding v2.3 menerusi pelicinan label dan augmentasi gamma/CLAHE.',
    ],
    highlightsEn: [
      'Recovered 3,620 TBX11K sick non-TB hard negatives and excluded Rahman_TB to eliminate intra-dataset shortcuts.',
      'Boosted Tier-1 sensitivity 4.8x over v2.3 via TB label smoothing and scanner-domain augmentation.',
    ],
  },
  {
    version: 'v2.3',
    date: '2026-12-06',
    badgeMs: 'Kalibrasi Platt',
    badgeEn: 'Platt Calibration',
    titleMs: 'Penguatkuasaan Kalibrasi Platt Lancar & Penyahgandingan NIH14 Infiltration',
    titleEn: 'Strict Parametric Platt Enforcement & NIH14 Infiltration Decoupling',
    highlightsMs: [
      'Mewajibkan penskalaan Platt berparameter pada kesemua 6 kepala triaj utama dan menyahgandingkan label bising NIH14 Infiltration.',
      'Mencapai AUROC Tier-1 0.8340 dan kadar positif palsu normal PTX sebanyak 0.25% (1/406).',
    ],
    highlightsEn: [
      'Enforced smooth parametric Platt scaling on all 6 primary triage heads and decoupled noisy NIH14 Infiltration labels.',
      'Achieved Tier-1 AUROC 0.8340 with 0.25% (1/406) normal-only PTX banner false-positive rate.',
    ],
  },
  {
    version: 'v2.2',
    date: '2026-12-03',
    badgeMs: 'Asas Bebas Kebocoran',
    badgeEn: 'Leak-Free Foundation',
    titleMs: 'Peti Simpanan Anti-Kebocoran SHA-256/pHash/dHash & Sekatan 6 Kepala',
    titleEn: 'SHA-256/pHash/dHash Anti-Leakage Vault & 6-Head Suppression',
    highlightsMs: [
      'Melindungi kesemua 800 imej pengesahan luaran Tier-1 (Shenzhen + Montgomery) daripada kebocoran set latihan.',
      'Menghapuskan sekatan siling paparan 88%/99% dan menyekat 6 kepala tidak tertentukur pada 0.0 secara deterministik.',
      'Melaksanakan pengiraan efusi sisi tulen max(Kanan, Kiri) berteras model TorchScript.',
    ],
    highlightsEn: [
      'Shielded all 800 frozen Tier-1 external CXRs (Shenzhen + Montgomery) via SHA-256 + perceptual hash deduplication.',
      'Removed artificial 88%/99% score saturation clamps and suppressed 6 uncalibrated heads strictly to 0.0.',
      'Locked model-native per-side effusion calculation max(Right, Left).',
    ],
  },
  {
    version: 'v2.1.1',
    date: '2026-11-28',
    badgeMs: 'Keselamatan Klinikal',
    badgeEn: 'Clinical Safety Gate',
    titleMs: 'Enjin Peraturan Keselamatan Deterministik, Pariti PDF & Gerbang Google Sign-In',
    titleEn: 'Deterministic Safety Rule Engine, PDF Parity & Google Sign-In Gate',
    highlightsMs: [
      'Enjin peraturan keselamatan BS-1 hingga BS-4 serta JS-1 hingga JS-4 dan pemastian konsistensi Efusi KL-1/ZK-3.',
      'Menjamin pariti sepanduk antara skrin Web dan laporan PDF A4 rasmi (2 halaman ketat, nombor rujukan unik 8-digit REF).',
      'Gerbang log masuk Akaun Google untuk analisis & penebusan laporan bersama panel pembangun serta arkib GCS.',
    ],
    highlightsEn: [
      'Implemented deterministic safety rule engine (BS-1–BS-4, JS-1–JS-4) and KL-1/ZK-3 effusion consistency enforcement.',
      'Guaranteed Screen = PDF banner parity across strict 2-page bilingual A4 reports with collision-free 8-digit REF IDs.',
      'Added Google Sign-In analyze/report gate, Zero-PII audit trail, and verified CPG Q&A assistance.',
    ],
  },
  {
    version: 'v2.1',
    date: '2026-11',
    badgeMs: 'ConvNeXt 512px FT2',
    badgeEn: 'ConvNeXt 512px FT2',
    titleMs: 'ConvNeXt-Tiny 512px, Segmentasi Anatomi 6-Topeng & CTR',
    titleEn: 'ConvNeXt-Tiny 512px, 6-Mask Segmentation & Biometric CTR',
    highlightsMs: [
      'Naik taraf kepada ConvNeXt-Tiny 512x512 TorchScript dengan MaskedLogSumExpPool2d dan penapis FFT anti-moire monitor CR/PACS.',
      'Pengukuran automatik Nisbah Kardiotorasik (CTR) bersama kalibrasi Vector Platt + Anjakan Prior Bayes LHI.',
    ],
    highlightsEn: [
      'Upgraded backbone to ConvNeXt-Tiny 512x512 TorchScript with MaskedLogSumExpPool2d and 2D FFT CR monitor restoration.',
      'Added automated Cardiothoracic Ratio (CTR) measurement and Vector Platt + Bayes LHI prior-shift calibration.',
    ],
  },
  {
    version: 'v2.0',
    date: '2026',
    badgeMs: 'Platform LHI Bersepadu',
    badgeEn: 'Integrated LHI Platform',
    titleMs: 'Ontologi LHI 2025–2030, Pengesah Modaliti CLIP & Pembantu CPG RAG',
    titleEn: 'LHI 2025–2030 Ontology, CLIP Modality Gate & CPG RAG Assistant',
    highlightsMs: [
      'Mengembangkan saringan kepada 17 label patologi toraks dan 4 metrik kawalan kualiti (QA) LHI 2025–2030.',
      'Memperkenalkan pengesah modaliti OpenAI CLIP ViT-B/32, penukar DICOM 12/16-bit, dan pembantu klinikal CPG TB KKM.',
    ],
    highlightsEn: [
      'Expanded screening scope to the 17-class LHI 2025–2030 ontology + 4 QA checks.',
      'Introduced OpenAI CLIP ViT-B/32 CXR validator, 12/16-bit DICOM ingestion, and CPG RAG clinical chat.',
    ],
  },
  {
    version: 'v1.x',
    date: '2025–2026',
    badgeMs: 'Prototaip Awal',
    badgeEn: 'Initial Release',
    titleMs: 'Prototaip Asas SPECTRA AI-TB (DenseNet121 TFLite 224px)',
    titleEn: 'Initial SPECTRA AI-TB Prototype (DenseNet121 TFLite 224px)',
    highlightsMs: [
      'Pelancaran awal sistem web/mudah alih Unit Tibi & Kusta PKD Kuala Nerus berasaskan model ringan DenseNet121 TFLite (224x224).',
      'Saringan asas kebarangkalian tibi paru-paru dan penjanaan laporan klinikal awal.',
    ],
    highlightsEn: [
      'Initial web/mobile release for Unit Tibi & Kusta PKD Kuala Nerus powered by lightweight DenseNet121 TFLite (224x224).',
      'Foundational pulmonary TB probability triage and initial clinical report generation.',
    ],
  },
];
