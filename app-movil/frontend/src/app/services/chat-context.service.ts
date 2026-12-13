import { Injectable } from '@angular/core';
import {
  CalibrationBayes,
  DetectedZone,
  LhiTriage,
  QualityAssessment,
  SpectraV2Telemetry,
} from './image.service';

export interface DiagnosisContext {
  probability: number;        // Nilai 0..1 (contoh: 0.82 bersamaan 82%)
  imageUrl?: string;          // Pilihan: pratonton atau rujukan imej
  patientId?: string;         // Pilihan: ID pesakit
  timestamp?: string;         // Pilihan: masa analisis dalam format ISO
  diagnosis?: string;
  modelVersion?: string;
  neuralTbPct?: number;
  tbFlag?: boolean;
  headlinePriorityTier?: number;
  topClassEn?: string;
  topClassMs?: string;
  topClassPct?: number;
  patientAge?: string;
  patientGender?: string;
  patientCategory?: string;
  safetyBanners?: any[];
  triggeredRules?: string[];
  detailScores?: Record<string, number>;
  detectedZones?: DetectedZone[];
  calibrationBayes?: CalibrationBayes | null;
  spectraV2?: SpectraV2Telemetry | null;
  qualityAssessment?: QualityAssessment;
  lhiTriage?: LhiTriage;
  lhiSetting?: string;
  riskFactors?: string[];
  symptoms?: string[];
  spirometryStatus?: string;
  lang?: 'ms' | 'en';
}

/**
 * ChatContextService
 *
 * Perkhidmatan global untuk berkongsi konteks diagnosis
 * antara halaman analisis imej dan modul sembang cadangan klinikal.
 *
 * Menyediakan:
 * - Storan sementara kebarangkalian Tibi dan pratonton imej.
 * - Komunikasi antara komponen tanpa bergantung kepada @Input atau parameter laluan.
 */
@Injectable({
  providedIn: 'root',
})
export class ChatContextService {
  private ctx?: DiagnosisContext;

  /** Menetapkan konteks diagnosis apabila membuka modal sembang */
  setDiagnosisContext(ctx: DiagnosisContext) {
    this.ctx = { ...ctx };
  }

  /** Mengembalikan konteks semasa; jika tiada, menjana konteks kosong yang selamat */
  getDiagnosisContext(): DiagnosisContext {
    return this.ctx ?? { probability: 0 };
  }

  /**
   * Membina mesej alu-aluan pembantu AI berdasarkan kebarangkalian Tibi & bahasa aktif (BM KKM / Medical EN).
   */
  buildIntroMessage(lang?: 'ms' | 'en'): string {
    const ctx = this.getDiagnosisContext();
    const code: 'ms' | 'en' = (lang ?? ctx.lang ?? 'ms') === 'en' ? 'en' : 'ms';
    const {
      probability,
      detailScores,
      qualityAssessment,
      diagnosis,
      calibrationBayes,
      spectraV2,
      modelVersion,
    } = ctx;
    const p = Math.max(0, Math.min(1, probability));
    const pct = (p * 100).toFixed(1);
    const neuralTb = ctx.neuralTbPct != null ? ctx.neuralTbPct : p * 100;
    const neuralTbStr = neuralTb.toFixed(1);
    const isV26 = (modelVersion || '').toLowerCase().includes('v2.6') || (spectraV2?.model_version || '').toLowerCase().includes('v2_6');
    const eff = Number(detailScores?.['effusion'] ?? 0);
    const cav = Number(detailScores?.['cavitation'] ?? 0);
    const nod = Number(detailScores?.['nodules'] ?? 0);
    const engineTag = modelVersion ? ` (${modelVersion})` : '';
    const ppvPart =
      calibrationBayes?.posterior_ppv_pct != null
        ? ` | **Bayes PPV:** ${calibrationBayes.posterior_ppv_pct.toFixed(1)}%`
        : '';
    const ctrVal = spectraV2?.ctr;
    const ctrPart =
      ctrVal != null && spectraV2?.ctr_valid
        ? code === 'en'
          ? ` | **CTR:** ${ctrVal.toFixed(2)} (${ctrVal > 0.5 ? 'Cardiomegaly > 0.50' : 'Normal ≤ 0.50'})`
          : ` | **Nisbah CTR:** ${ctrVal.toFixed(2)} (${ctrVal > 0.5 ? 'Jantung Membesar > 0.50' : 'Normal ≤ 0.50'})`
        : '';

    const telemetryAlerts: string[] = [];
    const sup = spectraV2?.supported_classes_pct;
    const ptxVal = sup?.['CRIT_PNEUMOTHORAX'] ?? 0;
    const ptxEmergThr = isV26 ? 89.9 : 20;
    if (sup) {
      if (ptxVal >= ptxEmergThr) {
        telemetryAlerts.push(
          code === 'en'
            ? `*Pneumothorax* emergency alert (${ptxVal.toFixed(1)}%) — immediate pleural check; DO NOT perform spirometry.`
            : `Amaran kecemasan *Pneumotoraks* (${ptxVal.toFixed(1)}%) — semakan pleura segera; JANGAN lakukan spirometri.`
        );
      } else if (isV26 && ptxVal >= 40) {
        telemetryAlerts.push(
          code === 'en'
            ? `*Pneumothorax* review band (${ptxVal.toFixed(1)}%) — urgent MO pleural review; defer spirometry.`
            : `Julat semakan *Pneumotoraks* (${ptxVal.toFixed(1)}%) — semakan segera MO; tangguhkan spirometri.`
        );
      }
      const spnThr = isV26 ? 35 : 25;
      const massThr = isV26 ? 40 : 25;
      if ((sup['CA_SPN_NODULE'] ?? 0) >= spnThr || (sup['CA_MASS'] ?? 0) >= massThr) {
        const mx = Math.max(sup['CA_SPN_NODULE'] ?? 0, sup['CA_MASS'] ?? 0);
        telemetryAlerts.push(
          code === 'en'
            ? `Pulmonary Nodule/Mass signal (${mx.toFixed(1)}%) — consider **LDCT (LHI Tier 2)** escalation.`
            : `Isyarat Nodul/Ketulan Paru-paru (${mx.toFixed(1)}%) — pertimbangkan rujukan **LDCT (LHI Tier 2)**.`
        );
      }
      if ((sup['CARDIO_CARDIOMEGALY'] ?? 0) >= 50 || (ctrVal != null && ctrVal > 0.5 && spectraV2?.ctr_valid)) {
        telemetryAlerts.push(
          code === 'en'
            ? `Cardiomegaly detected — correlate clinically and consider echocardiography.`
            : `Jantung membesar (kardiomegali) — padankan secara klinikal & pertimbangkan ekokardiografi.`
        );
      }
    }

    const qaLine = qualityAssessment?.has_artifact
      ? code === 'en'
        ? `\n- **Image Quality Alert (QA):** ${qualityAssessment.status || qualityAssessment.artifact_type}.`
        : `\n- **Amaran Kualiti Imej (QA):** ${qualityAssessment.status || qualityAssessment.artifact_type}.`
      : '';
    const extraLine = telemetryAlerts.length
      ? code === 'en'
        ? `\n- **SPECTRA-LHI v2 Secondary Signals:** ${telemetryAlerts.join(' ')}`
        : `\n- **Isyarat Tambahan SPECTRA-LHI v2:** ${telemetryAlerts.join(' ')}`
      : '';

    if (isV26 && (ptxVal >= ptxEmergThr || ptxVal >= 40 || (sup?.['CA_MASS'] ?? 0) >= 40 || (ctx.headlinePriorityTier != null && ctx.headlinePriorityTier <= 3 && !ctx.tbFlag))) {
      const topLabelEn = ctx.topClassEn || diagnosis || 'Non-TB Thoracic Finding';
      const topLabelMs = ctx.topClassMs || diagnosis || 'Kelainan Toraks Bukan TB';
      const topPctStr = (ctx.topClassPct ?? Math.max(ptxVal, sup?.['CA_MASS'] ?? 0, eff)).toFixed(1);
      if (code === 'en') {
        return [
          `**CXR Triage Assessment${engineTag}:** ${topLabelEn} (**${topPctStr}%** | *Calibrated TB: ${neuralTbStr}%*)${ppvPart}.${qaLine}${extraLine}`,
          '',
          `Urgent **Medical Officer (MO)** clinical review is required for **${topLabelEn}**. Do **NOT** interpret this scan as normal or perform spirometry if pneumothorax/acute thoracic emergency is suspected.`,
          `Note: This tool provides *Clinical Decision Support* only and **does not replace** formal Medical Officer diagnosis.`,
        ].join('\n');
      }
      return [
        `**Keputusan Saringan X-Ray${engineTag}:** ${topLabelMs} (**${topPctStr}%** | *Skor TB Dikalibrasi: ${neuralTbStr}%*)${ppvPart}.${qaLine}${extraLine}`,
        '',
        `Semakan segera **Pegawai Perubatan (MO)** diperlukan bagi **${topLabelMs}**. JANGAN anggap imbasan ini normal dan tangguhkan spirometri jika kecemasan pleura/toraks disyaki.`,
        `Nota: Maklumat ini adalah panduan saringan awal (CDSS) dan **tidak menggantikan** pengesahan rasmi Pegawai Perubatan.`,
      ].join('\n');
    }

    if (eff >= (isV26 ? 40 : 35) && cav < 25 && nod < (isV26 ? 35 : 25) && (p > 0.3 || isV26)) {
      if (code === 'en') {
        return [
          `**CXR Triage Assessment${engineTag}:** ${diagnosis || 'Pleural Effusion / Basal Opacity'} (**Risk Score: ${pct}%**, *Pleural Effusion: ${eff.toFixed(1)}%*) ${ppvPart}${ctrPart}.${qaLine}${extraLine}`,
          '',
          `In line with **LHI Malaysia 2025–2030** and **MOH TB CPG**, urgent **Medical Officer (MO)** review is required to evaluate underlying etiology (*Parapneumonic Effusion* vs *Tuberculous Pleurisy*) via bedside pleural ultrasound / *thoracentesis*, and collect **Sputum AFB ×3 / GeneXpert MTB/RIF** as indicated.`,
          `Note: This tool provides *Clinical Decision Support* only and **does not replace** formal Medical Officer diagnosis.`,
        ].join('\n');
      }
      return [
        `**Keputusan Saringan X-Ray${engineTag}:** ${diagnosis || 'Efusi Pleura / Cecair Pleura'} (**Skor Risiko: ${pct}%**, *Efusi Pleura: ${eff.toFixed(1)}%*) ${ppvPart}${ctrPart}.${qaLine}${extraLine}`,
        '',
        `Mengikut garis panduan **CPG KKM & LHI Malaysia 2025–2030**, semakan segera **Pegawai Perubatan (MO)** diperlukan bagi menilai punca efusi (*Parapneumonic* berbanding *TB Pleuritis*) melalui ultrasound pleura serta ujian **Kahak AFB x3 / GeneXpert MTB/RIF** mengikut indikasi.`,
        `Nota: Maklumat ini adalah panduan saringan awal (CDSS) dan **tidak menggantikan** pengesahan rasmi Pegawai Perubatan.`,
      ].join('\n');
    }

    if (p <= 0.3 && Math.max(eff, Number(detailScores?.['consolidation'] ?? 0), cav, nod) < 35) {
      if (code === 'en') {
        const ctrScopeNote =
          ctrVal != null && spectraV2?.ctr_valid
            ? `Note: **Automated CTR is measured at ${ctrVal.toFixed(2)} (${ctrVal > 0.5 ? 'Cardiomegaly > 0.50' : 'Normal ≤ 0.50'})**; formal visual review of the mediastinum, pleura, and bony thorax by a Medical Officer (MO) remains mandatory.`
            : `Note: Automated CTR is unavailable for this projection — direct **Medical Officer (MO)** review of cardiac silhouette/CTR, pneumothorax, and bony thorax remains mandatory.`;

        return [
          `**CXR Triage Assessment${engineTag}:** AI TB Triage Probability is **${pct}%** (*Low Probability Within AI Scope*)${ppvPart}${ctrPart}.${qaLine}${extraLine}`,
          '',
          `Aligned with the **National Strategic Plan for Lung Health Initiative (LHI) Malaysia 2025–2030 (WHA78.5)** and **MOH TB CPG**, I can assist with:`,
          `- **Tier 1 (Prevention & Screening):** Smoking cessation (*Act 852 / mQuit*), baseline **Spirometry**, and targeted immunisation (*Influenza, Pneumococcal, RSV*).`,
          `- **Tier 2 & 3 (Molecular & Care Pathway):** Rapid molecular assays (**GeneXpert MTB/RIF, TB-LAMP, IGRA**) and integrated management (*TB, Lung Cancer, COPD, Asthma*).`,
          ctrScopeNote,
        ].join('\n');
      }

      const ctrScopeNote =
        ctrVal != null && spectraV2?.ctr_valid
          ? `Nota: **Nisbah saiz jantung (CTR) dianggarkan pada ${ctrVal.toFixed(2)} (${ctrVal > 0.5 ? 'Jantung Membesar > 0.50' : 'Normal ≤ 0.50'})**; namun pengesahan **Pegawai Perubatan (MO)** bagi mediastinum, pleura dan tulang dada tetap wajib.`
          : `Nota: Kiraan saiz jantung (CTR) automatik tidak dapat dilakukan bagi imej ini — semakan **Pegawai Perubatan (MO)** terhadap jantung, pneumotoraks dan tulang dada tetap wajib.`;

      return [
        `**Keputusan Saringan X-Ray${engineTag}:** Skor Kebarangkalian Tibi AI ialah **${pct}%** (*Risiko Rendah dalam Skop AI*)${ppvPart}${ctrPart}.${qaLine}${extraLine}`,
        '',
        `Selaras dengan **Pelan Strategik Lung Health Initiative (LHI) Malaysia 2025–2030 (WHA78.5)** dan **CPG KKM**, saya boleh membantu menerangkan:`,
        `- **Fasa 1 (Pencegahan & Saringan):** Khidmat berhenti merokok (*Akta 852 / mQuit*), ujian fungsi paru-paru (**Spirometri**), dan vaksinasi dewasa (*Influenza, Pneumococcal, RSV*).`,
        `- **Fasa 2 & 3 (Ujian & Rawatan):** Ujian pengesahan (**GeneXpert MTB/RIF, TB-LAMP, IGRA**) serta laluan rujukan bersepadu (*TB, Kanser Paru-paru, COPD, Asma*).`,
        ctrScopeNote,
      ].join('\n');
    }

    if (p <= 0.7) {
      if (code === 'en') {
        return [
          `**CXR Triage Assessment${engineTag}:** AI TB Triage Probability is **${pct}%** (*Indeterminate / Moderate Risk*)${ppvPart}${ctrPart}.${qaLine}${extraLine}`,
          '',
          `In line with **LHI Malaysia 2025–2030** and **MOH TB CPG**, clinical symptom correlation and **Medical Officer (MO)** review are recommended:`,
          `- **Tier 3 Rapid Molecular:** Consider **Sputum AFB ×3**, **GeneXpert MTB/RIF**, or **TB-LAMP**.`,
          `- **Integrated Workup:** Assess lung function (**Spirometry**) for COPD/Asthma or **Low-Dose CT (LDCT)** if persistent nodules are present.`,
          `Note: This assessment is **not a definitive diagnosis**.`,
        ].join('\n');
      }
      return [
        `**Keputusan Saringan X-Ray${engineTag}:** Skor Kebarangkalian Tibi ialah **${pct}%** (*Risiko Sederhana — Perlu Semakan MO*)${ppvPart}${ctrPart}.${qaLine}${extraLine}`,
        '',
        `Mengikut garis panduan **CPG KKM & LHI Malaysia 2025–2030**, sila padankan dengan gejala pesakit dan dapatkan penilaian **Pegawai Perubatan (MO)**:`,
        `- **Ujian Pengesahan (Tier 3):** Pertimbangkan **Kahak AFB x3**, **GeneXpert MTB/RIF**, atau **TB-LAMP**.`,
        `- **Pemeriksaan Bersepadu:** Jalankan ujian **Spirometri** (COPD/Asma) atau **Low-Dose CT (LDCT)** sekiranya terdapat nodul berterusan.`,
        `Nota: Keputusan ini **bukan diagnosis muktamad**.`,
      ].join('\n');
    }

    if (code === 'en') {
      return [
        `**CXR Triage Assessment${engineTag}:** AI TB Triage Probability is **${pct}%** (*High Probability*)${ppvPart}${ctrPart}.${qaLine}${extraLine}`,
        '',
        `Prompt referral to a **Medical Officer (MO)** is indicated under **MOH TB CPG** & **LHI Malaysia 2025–2030 (MOH/K/EPI/88.26(BP)-e)**:`,
        `- **Tier 2–3 (Triage & Registry):** Collect **Sputum AFB ×3**, run **GeneXpert MTB/RIF / TB-LAMP**, and notify via the *National Lung Health Registry*.`,
        `- **Management & Access:** Initiate **DOT / VOT**, consider **LDCT Thorax** if comorbid malignancy is suspected, and assess **OTA Program & PFET** eligibility.`,
        `Important: This provides *Clinical Decision Support* only and **does not substitute** formal clinical diagnosis.`,
      ].join('\n');
    }

    return [
      `**Keputusan Saringan X-Ray${engineTag}:** Skor Kebarangkalian Tibi ialah **${pct}%** (*Risiko Tinggi*)${ppvPart}${ctrPart}.${qaLine}${extraLine}`,
      '',
      `Kes ini perlu **dirujuk segera kepada Pegawai Perubatan (MO)** mengikut **CPG TB KKM & LHI Malaysia 2025–2030 (MOH/K/EPI/88.26(BP)-e)**:`,
      `- **Fasa 2 (Ujian & Pendaftaran):** Hantar sampel **Kahak AFB x3**, buat **GeneXpert MTB/RIF / TB-LAMP**, dan rekod dalam *National Lung Health Registry*.`,
      `- **Fasa 3 (Rawatan & Rujukan):** Mulakan rawatan (**DOT / VOT**), pertimbangkan **LDCT Thorax** jika terdapat nodul/ketulan, dan semak kelayakan bantuan **Program OTA & PFET**.`,
      `Penting: Keputusan ini adalah panduan saringan awal (CDSS) dan **tidak menggantikan** pengesahan rasmi Pegawai Perubatan.`,
    ].join('\n');
  }

  /** Mengosongkan konteks diagnosis yang disimpan */
  clear() {
    this.ctx = { probability: 0 };
  }
}
