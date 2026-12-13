import { Injectable } from '@angular/core';
import { BehaviorSubject } from 'rxjs';
import { QualityAssessment } from './image.service';

export type AppLang = 'ms' | 'en';

const STORAGE_KEY = 'spectra_lang';

/**
 * LanguageService
 *
 * Menguruskan penukaran bahasa antara Bahasa Melayu Rasmi (Standard KKM)
 * dan Medical English secara serta-merta tanpa terjemahan langsung.
 */
@Injectable({
  providedIn: 'root',
})
export class LanguageService {
  private readonly langSubject = new BehaviorSubject<AppLang>(this.loadInitialLang());
  readonly lang$ = this.langSubject.asObservable();

  constructor() {
    this.syncDocumentLang(this.langSubject.value);
  }

  private loadInitialLang(): AppLang {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      return saved === 'en' ? 'en' : 'ms';
    } catch {
      return 'ms';
    }
  }

  private syncDocumentLang(lang: AppLang) {
    if (typeof document !== 'undefined' && document.documentElement) {
      document.documentElement.lang = lang;
    }
  }

  getLang(): AppLang {
    return this.langSubject.value;
  }

  isEn(): boolean {
    return this.langSubject.value === 'en';
  }

  setLang(lang: AppLang): void {
    const code: AppLang = lang === 'en' ? 'en' : 'ms';
    if (this.langSubject.value === code) return;
    try {
      localStorage.setItem(STORAGE_KEY, code);
    } catch {
      // Abaikan sekatan storan jika mod privasi aktif
    }
    this.syncDocumentLang(code);
    this.langSubject.next(code);
  }

  /** Pilih teks antara BM (Standard KKM) dan Medical English. */
  t(ms: string, en: string, lang: AppLang = this.langSubject.value): string {
    return lang === 'en' ? en : ms;
  }

  /** Penterjemahan label diagnosis utama untuk kemas kini segera apabila menukar bahasa. */
  translateDiagnosisLabel(
    probPct: number,
    effPct: number = 0,
    cavPct: number = 0,
    nodPct: number = 0,
    lang: AppLang = this.langSubject.value
  ): string {
    const effDom = effPct >= 45 && cavPct < 25 && nodPct < 25;
    const effMod = effPct >= 35 && cavPct < 25 && nodPct < 25;
    if (probPct > 70) {
      if (effDom) {
        return lang === 'en'
          ? 'High Probability — Significant Pleural Effusion / Consolidation (Evaluate TB Pleurisy)'
          : 'Risiko Tinggi — Cecair Pleura / Tompokan Ketara (Saring TB Pleuritis)';
      }
      return lang === 'en'
        ? 'High Probability of Active Pulmonary TB'
        : 'Risiko Tinggi Tibi Paru-paru (PTB) Aktif';
    }
    if (probPct > 30) {
      if (effMod) {
        return lang === 'en'
          ? 'Indeterminate / Moderate Risk — Pleural Effusion / Basal Opacity (MO Review)'
          : 'Risiko Sederhana — Cecair Pleura / Tompokan Bawah Paru-paru (Semakan MO)';
      }
      return lang === 'en'
        ? 'Indeterminate / Moderate Probability of CXR Abnormality (MO Review)'
        : 'Risiko Sederhana — Kelainan X-Ray Dada (Perlu Semakan MO)';
    }
    return lang === 'en'
      ? 'Low Probability of Active Pulmonary TB (Within AI Scope)'
      : 'Risiko Rendah / Tiada Tanda Tibi Aktif (Dalam Skop AI)';
  }

  /** Penterjemahan zon paru-paru tanpa bergantung pada panggilan pelayan baharu. */
  translateZoneName(rawZone: string, lang: AppLang = this.langSubject.value): string {
    const z = (rawZone || '').trim();
    const low = z.toLowerCase();
    if (!z) return z;

    if (lang === 'en') {
      if (low.includes('ruz') || low.includes('r upper') || low.includes('kanan atas') || (low.includes('apical') && low.includes('right'))) return 'Right Upper Zone (Apical)';
      if (low.includes('rmz') || low.includes('r mid') || low.includes('kanan tengah')) return 'Right Mid Zone';
      if (low.includes('rlz') || low.includes('r lower') || low.includes('kanan bawah') || (low.includes('basal') && low.includes('right'))) return 'Right Lower Zone (Basal)';
      if (low.includes('luz') || low.includes('l upper') || low.includes('kiri atas') || (low.includes('apical') && low.includes('left'))) return 'Left Upper Zone (Apical)';
      if (low.includes('lmz') || low.includes('l mid') || low.includes('kiri tengah')) return 'Left Mid Zone';
      if (low.includes('llz') || low.includes('l lower') || low.includes('kiri bawah') || (low.includes('basal') && low.includes('left'))) return 'Left Lower Zone (Basal)';
      if (low.includes('hilar') || low.includes('mediastin')) return 'Mediastinal / Hilar Region';
      if (low.includes('kedua-dua medan') || low.includes('clear')) return 'Bilateral Lung Fields Clear (Within AI Scope)';
      if (low.includes('efusi') || low.includes('effusion')) return 'Pleural Effusion / Costophrenic Blunting';
      if (low.includes('kelegapan basal') || low.includes('basal')) return 'Basal Opacification / Costophrenic Blunting';
      return z;
    }

    if (low.includes('right upper') || low.includes('r upper') || (low.includes('apical') && low.includes('right'))) return 'Paru-paru Kanan Atas (RUZ)';
    if (low.includes('right mid') || low.includes('r mid')) return 'Paru-paru Kanan Tengah (RMZ)';
    if (low.includes('right lower') || low.includes('r lower') || (low.includes('basal') && low.includes('right'))) return 'Paru-paru Kanan Bawah (RLZ)';
    if (low.includes('left upper') || low.includes('l upper') || (low.includes('apical') && low.includes('left'))) return 'Paru-paru Kiri Atas (LUZ)';
    if (low.includes('left mid') || low.includes('l mid')) return 'Paru-paru Kiri Tengah (LMZ)';
    if (low.includes('left lower') || low.includes('l lower') || (low.includes('basal') && low.includes('left'))) return 'Paru-paru Kiri Bawah (LLZ)';
    if (low.includes('hilar') || low.includes('mediastin')) return 'Kawasan Mediastinum / Hilar';
    if (low.includes('bilateral') || low.includes('clear')) return 'Kedua-dua Medan Paru-paru Bersih (Dalam Skop AI)';
    return z;
  }

  /** Penterjemahan penilaian kualiti imej CXR (QA). */
  translateQualityAssessment(qa: QualityAssessment, lang: AppLang = this.langSubject.value): QualityAssessment {
    const hasArt = Boolean(qa?.has_artifact);
    const comb = `${qa?.status || ''} ${qa?.artifact_type || ''}`.toLowerCase();

    if (!hasArt) {
      return lang === 'en'
        ? {
            has_artifact: false,
            status: 'Adequate Radiographic Quality (No Significant Artifacts)',
            artifact_type: 'None',
            warning_title: '',
            warning_message: '',
          }
        : {
            has_artifact: false,
            status: 'Kualiti Radiograf Memuaskan (Tiada Artifak Ketara)',
            artifact_type: 'Tiada',
            warning_title: '',
            warning_message: '',
          };
    }

    if (comb.includes('moiré') || comb.includes('moire') || comb.includes('monitor')) {
      if (comb.includes('ecg') || comb.includes('wayar') || comb.includes('lead')) {
        return lang === 'en'
          ? {
              has_artifact: true,
              status: 'Suboptimal / Repeat CXR (Monitor Moiré & ECG Leads)',
              artifact_type: 'PACS Monitor Photograph (Moiré/UI) + ECG Leads/Electrodes',
              warning_title: 'Image Quality Alert: Monitor Moiré Pattern & ECG Leads Detected',
              warning_message:
                'This image was captured off a PACS display monitor with overlying ECG leads. Please export the native DICOM/PNG radiograph directly from PACS.',
            }
          : {
              has_artifact: true,
              status: 'Kualiti Suboptimum / Ulang (Foto Monitor Moiré & Wayar ECG)',
              artifact_type: 'Foto Skrin Monitor PACS (Moiré/UI) + Wayar/Elektrod ECG',
              warning_title: 'Amaran Kualiti Imej: Foto Skrin Monitor & Wayar ECG Dikesan',
              warning_message:
                'Imej ini ialah foto skrin monitor PACS dan memaparkan wayar ECG pada dada pesakit. Sila eksport fail DICOM/PNG asal daripada PACS.',
            };
      }
      return lang === 'en'
        ? {
            has_artifact: true,
            status: 'Suboptimal / Repeat CXR (PACS Monitor Photograph)',
            artifact_type: 'PACS Monitor Screen Capture / Moiré Grid',
            warning_title: 'Image Quality Alert: Monitor Photograph & Moiré Pattern Detected',
            warning_message:
              'This radiograph appears to be photographed off a monitor screen, introducing moiré lines or PACS glare. Upload the native DICOM/PNG file instead.',
          }
        : {
            has_artifact: true,
            status: 'Kualiti Suboptimum / Ulang (Foto Skrin Monitor PACS)',
            artifact_type: 'Foto Skrin Monitor PACS / Corak Moiré',
            warning_title: 'Amaran Kualiti Imej: Foto Skrin Monitor & Corak Moiré Dikesan',
            warning_message:
              'Imej ini dikesan sebagai foto skrin monitor PACS dengan corak grid moiré. Sila muat naik fail DICOM atau PNG asal PACS.',
          };
    }

    return lang === 'en'
      ? {
          has_artifact: true,
          status: 'Suboptimal Quality (External Artifacts / Foreign Body Detected)',
          artifact_type: 'External Medical Hardware (ECG Leads / Electrodes / Tubes)',
          warning_title: 'Image Quality Alert: ECG Leads / External Objects Detected',
          warning_message:
            'External hardware (such as ECG leads or electrodes) overlies the lung field. Review the native CXR carefully or repeat if needed.',
        }
      : {
          has_artifact: true,
          status: 'Kualiti Suboptimum (Artifak / Foreign Body Dikesan)',
          artifact_type: 'Artifak Perubatan Luaran (Wayar / Elektrod ECG)',
          warning_title: 'Amaran Kualiti Imej: Artifak Wayar ECG / Objek Luaran Dikesan',
          warning_message:
            'Imej ini mengandungi artifak luaran seperti wayar ECG pada dada. Sila semak imej asal dengan teliti atau ulang X-Ray jika perlu.',
        };
  }
}
