import { Injectable } from '@angular/core';
import { AppLang } from './language.service';

export interface PendingAnalysisState {
  payloadBase64: string;
  imageDataUrl?: string | null;
  isDicomSelected: boolean;
  dicomSelectedName?: string;
  patientName: string;
  patientAge: string;
  patientGender: string;
  patientCategory: string;
  lhiSetting: string;
  spirometryStatus: string;
  selectedRiskFactors: string[];
  selectedSymptoms: string[];
  currentLang: AppLang;
  autoResume: boolean;
  savedAt: number;
}

const META_SESSION_KEY = 'spectra_pending_analysis_meta_v1';
const DB_NAME = 'spectra_pending_db';
const STORE_NAME = 'pending_payloads';
const RECORD_KEY = 'active_pending_cxr';
const MAX_AGE_MS = 30 * 60 * 1000; // 30 minit

/**
 * PendingAnalysisService
 *
 * Menyimpan imej X-Ray / fail DICOM bersaiz besar dalam IndexedDB berserta medan borang pesakit
 * dalam sessionStorage secara sementara supaya aliran `signInWithRedirect` (pelayar mudah alih Chrome/Safari)
 * tidak menghilangkan fail yang dimuat naik dan boleh menyambung analisis secara automatik selepas log masuk Google.
 */
@Injectable({
  providedIn: 'root',
})
export class PendingAnalysisService {
  private memoryFallback: PendingAnalysisState | null = null;

  hasPendingAutoResume(): boolean {
    try {
      const raw = sessionStorage.getItem(META_SESSION_KEY);
      if (raw) {
        const meta = JSON.parse(raw) as Partial<PendingAnalysisState>;
        if (!meta?.autoResume) return false;
        if (meta.savedAt && Date.now() - Number(meta.savedAt) > MAX_AGE_MS) {
          void this.clearPendingAnalysis();
          return false;
        }
        return true;
      }
    } catch {
      // Abaikan ralat storan
    }
    return Boolean(this.memoryFallback?.autoResume);
  }

  async savePendingAnalysis(state: PendingAnalysisState): Promise<void> {
    this.memoryFallback = { ...state };
    const metaOnly = {
      isDicomSelected: state.isDicomSelected,
      dicomSelectedName: state.dicomSelectedName,
      patientName: state.patientName,
      patientAge: state.patientAge,
      patientGender: state.patientGender,
      patientCategory: state.patientCategory,
      lhiSetting: state.lhiSetting,
      spirometryStatus: state.spirometryStatus,
      selectedRiskFactors: state.selectedRiskFactors,
      selectedSymptoms: state.selectedSymptoms,
      currentLang: state.currentLang,
      autoResume: state.autoResume,
      savedAt: state.savedAt,
    };

    try {
      sessionStorage.setItem(META_SESSION_KEY, JSON.stringify(metaOnly));
    } catch {
      // Abaikan sekatan sessionStorage
    }

    try {
      await this.idbPut(RECORD_KEY, {
        payloadBase64: state.payloadBase64,
        imageDataUrl: state.imageDataUrl ?? null,
        savedAt: state.savedAt,
      });
    } catch {
      // Jika IndexedDB disekat, cuba simpan penuh dalam sessionStorage jika saiz membenarkan
      try {
        sessionStorage.setItem(META_SESSION_KEY, JSON.stringify(state));
      } catch {
        // Fallback ke memori dalam-sesi sahaja
      }
    }
  }

  async loadPendingAnalysis(): Promise<PendingAnalysisState | null> {
    let meta: Partial<PendingAnalysisState> | null = null;
    try {
      const raw = sessionStorage.getItem(META_SESSION_KEY);
      if (raw) {
        meta = JSON.parse(raw) as Partial<PendingAnalysisState>;
      }
    } catch {
      meta = null;
    }

    if (!meta && this.memoryFallback) {
      return this.memoryFallback;
    }
    if (!meta) return null;

    if (meta.savedAt && Date.now() - Number(meta.savedAt) > MAX_AGE_MS) {
      await this.clearPendingAnalysis();
      return null;
    }

    let payloadBase64 = typeof meta.payloadBase64 === 'string' ? meta.payloadBase64 : '';
    let imageDataUrl = meta.imageDataUrl ?? null;

    if (!payloadBase64) {
      try {
        const blobRec = await this.idbGet(RECORD_KEY);
        if (blobRec?.payloadBase64) {
          payloadBase64 = blobRec.payloadBase64;
          imageDataUrl = blobRec.imageDataUrl ?? imageDataUrl;
        }
      } catch {
        // Abaikan ralat IndexedDB
      }
    }

    if (!payloadBase64 && this.memoryFallback?.payloadBase64) {
      payloadBase64 = this.memoryFallback.payloadBase64;
      imageDataUrl = this.memoryFallback.imageDataUrl ?? imageDataUrl;
    }

    if (!payloadBase64) return null;

    return {
      payloadBase64,
      imageDataUrl,
      isDicomSelected: Boolean(meta.isDicomSelected),
      dicomSelectedName: meta.dicomSelectedName,
      patientName: meta.patientName || '',
      patientAge: meta.patientAge || '',
      patientGender: meta.patientGender || '—',
      patientCategory: meta.patientCategory || 'Contact Tracing',
      lhiSetting: meta.lhiSetting || 'Health Facility (Klinik Kesihatan / Hospital / NHSI)',
      spirometryStatus: meta.spirometryStatus || 'Belum Dilakukan (Saringan Disyorkan)',
      selectedRiskFactors: Array.isArray(meta.selectedRiskFactors) ? meta.selectedRiskFactors : [],
      selectedSymptoms: Array.isArray(meta.selectedSymptoms) ? meta.selectedSymptoms : [],
      currentLang: meta.currentLang === 'en' ? 'en' : 'ms',
      autoResume: Boolean(meta.autoResume),
      savedAt: Number(meta.savedAt || Date.now()),
    };
  }

  markAutoResumeDisabled(): void {
    if (this.memoryFallback) {
      this.memoryFallback.autoResume = false;
    }
    try {
      const raw = sessionStorage.getItem(META_SESSION_KEY);
      if (raw) {
        const meta = JSON.parse(raw);
        meta.autoResume = false;
        sessionStorage.setItem(META_SESSION_KEY, JSON.stringify(meta));
      }
    } catch {
      // Abaikan ralat
    }
  }

  async clearPendingAnalysis(): Promise<void> {
    this.memoryFallback = null;
    try {
      sessionStorage.removeItem(META_SESSION_KEY);
    } catch {
      // Abaikan
    }
    try {
      await this.idbDelete(RECORD_KEY);
    } catch {
      // Abaikan
    }
  }

  private openDb(): Promise<IDBDatabase> {
    return new Promise((resolve, reject) => {
      if (typeof indexedDB === 'undefined') {
        reject(new Error('IndexedDB unavailable'));
        return;
      }
      const req = indexedDB.open(DB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          db.createObjectStore(STORE_NAME);
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error || new Error('IndexedDB open failed'));
    });
  }

  private async idbPut(key: string, value: any): Promise<void> {
    const db = await this.openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).put(value, key);
      tx.oncomplete = () => {
        db.close();
        resolve();
      };
      tx.onerror = () => {
        db.close();
        reject(tx.error);
      };
    });
  }

  private async idbGet(key: string): Promise<any> {
    const db = await this.openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).get(key);
      req.onsuccess = () => {
        db.close();
        resolve(req.result ?? null);
      };
      req.onerror = () => {
        db.close();
        reject(req.error);
      };
    });
  }

  private async idbDelete(key: string): Promise<void> {
    const db = await this.openDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).delete(key);
      tx.oncomplete = () => {
        db.close();
        resolve();
      };
      tx.onerror = () => {
        db.close();
        reject(tx.error);
      };
    });
  }
}
