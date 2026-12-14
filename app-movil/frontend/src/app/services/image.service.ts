import { Injectable } from '@angular/core';
import { HttpClient, HttpHeaders } from '@angular/common/http';
import { Observable, timeout } from 'rxjs';
import { environment } from 'src/environments/environment';

/** Data muatan yang dihantar ke titik akhir /analyze-image. */
export interface AnalyzePayload {
  image: string;               // Kandungan X-Ray Base64 (mentah atau Data URL)
  xray_image_b64?: string;     // Data URL penuh untuk dipaparkan dalam laporan HTML
  patient_name?: string;
  patient_age?: string;
  patient_gender?: string;
  patient_category?: string;
  lhi_setting?: string;        // Lokasi Saringan LHI 2025-2030 (Klinik, Tempat Kerja, NHSI)
  risk_factors?: string[];     // Faktor Risiko Pesakit (Merokok/Akta 852, Pekerjaan, Alam Sekitar, Komorbid)
  symptoms?: string[];         // Gejala Klinikal
  spirometry_status?: string;  // Status Ujian Fungsi Paru-paru (Spirometri Tier 1)
  lang?: 'ms' | 'en';          // Bahasa laporan & keputusan saringan ('ms' | 'en')
}

export interface DetectedZone {
  zone: string;
  confidence: number;
}

export interface QualityAssessment {
  has_artifact: boolean;
  status: string;
  artifact_type: string;
  warning_title: string;
  warning_message: string;
}

export interface LhiTriage {
  stage1: string;
  stage2: string;
  stage3: string;
  ldct_recommended: boolean;
  spirometry_recommended: boolean;
  molecular_tests: string[];
  ota_eligible_note: string;
}

export interface CalibrationBayes {
  calibration_method: string;
  setting_profile: string;
  assumed_prevalence_pct: number;
  platt_balanced_pct: number;
  posterior_ppv_pct: number;
}

export interface SpectraV2SegCoverage {
  right_lung: number;
  left_lung: number;
  heart: number;
}

export interface SafetyBanner {
  rule_id: string;
  severity: 'EMERGENCY' | 'SAFETY_REVIEW' | string;
  title_ms: string;
  title_en: string;
  text_ms: string;
  text_en: string;
}

export interface SpectraV2Telemetry {
  app_version?: string;
  model_version?: string;
  schema_version?: string;
  is_v2_6?: boolean;
  banner_threshold_pneumo_pct?: number;
  tb_threshold_pct?: number;
  tb_flag?: boolean;
  neural_tb_pct?: number;
  headline_priority_tier?: number | null;
  headline_priority_subtier?: string;
  headline_subnote_en?: string;
  headline_subnote_ms?: string;
  top_class?: string;
  top_class_en?: string;
  top_class_ms?: string;
  top_class_pct?: number;
  ptx_banner?: boolean;
  unilateral_whiteout_detected?: boolean;
  unilateral_whiteout_side?: string;
  unilateral_whiteout_pct?: number;
  ctr: number | null;
  ctr_valid: boolean;
  ctr_reason?: string;
  primary_risk_driver?: 'tb' | 'non_tb_effusion' | string;
  non_tb_safety_net?: boolean;
  non_tb_safety_reasons?: string[];
  triggered_rules?: string[];
  safety_banners?: SafetyBanner[];
  mass_anatomical_compartment?: 'MEDIASTINAL_HILAR' | 'PARENCHYMAL' | string;
  right_effusion_pct?: number;
  left_effusion_pct?: number;
  hemithorax_asymmetry_detected?: boolean;
  hemithorax_asymmetry_pct?: number;
  hyperinflation_flag?: boolean;
  hyperinflation_pct?: number;
  v2_effusion_side?: string;
  seg_coverage: SpectraV2SegCoverage;
  qa_portable_ap_low_insp_pct: number;
  supported_classes_pct: { [key: string]: number };
  calibrated_scores_pct?: { [key: string]: number };
  untrained_classes_excluded?: string[];
}

/** Respons yang dikembalikan oleh titik akhir /analyze-image. */
export interface AnalyzeResponse {
  schema_version?: string;
  app_version?: string;
  lang?: 'ms' | 'en';
  model_version?: string;
  ref_id?: string;
  probability: number;         // Nilai peratusan 0–100 (1 titik perpuluhan)
  raw_probability?: number;    // Kebarangkalian sigmoid mentah [0..1]
  diagnosis: string;
  headline_en?: string;
  headline_ms?: string;
  headline_priority_tier?: number | null;
  headline_priority_subtier?: string;
  headline_subnote_en?: string;
  headline_subnote_ms?: string;
  calibrated_scores_pct?: { [key: string]: number };
  report: string | null;       // Rentetan HTML laporan penuh (atau null jika dikunci sebelum log masuk)
  report_locked?: boolean;     // True jika laporan ditahan di pelayan sehingga pengguna log masuk
  report_token?: string | null; // Token sekali guna untuk menuntut laporan selepas log masuk
  annotated_image?: string;    // Data URL imej CXR dengan penandaan AI CAD (Heatmap + ROI)
  original_image?: string;     // Data URL imej radiograf CXR bersih (dikupas dari sempadan/PACS)
  detected_zones?: DetectedZone[];
  detail_scores?: Record<string, number>;
  calibration_bayes?: CalibrationBayes;
  spectra_v2?: SpectraV2Telemetry | null;
  quality_assessment?: QualityAssessment;
  lhi_triage?: LhiTriage;
  triggered_rules?: string[];
  safety_banners?: SafetyBanner[];
  cdss_disclaimer?: string;
}

/**
 * ImageService
 *
 * Perkhidmatan yang bertanggungjawab mengurus imej yang dipilih atau dimuat naik oleh pengguna
 * dan menghantarnya ke pelayan CNN untuk analisis menggunakan model kecerdasan buatan.
 */
@Injectable({
  providedIn: 'root'
})
export class ImageService {
  private readonly apiUrl = `${environment.cnnApiUrl}/analyze-image`;

  constructor(private http: HttpClient) {}

  /**
   * Menghantar imej dan maklumat pilihan pesakit ke pelayan untuk analisis Tibi.
   */
  sendImage(payload: AnalyzePayload): Observable<AnalyzeResponse> {
    const headers = new HttpHeaders({ 'Content-Type': 'application/json' });
    return this.http.post<AnalyzeResponse>(this.apiUrl, payload, { headers }).pipe(timeout(90_000));
  }

  downloadOfficialReportPdf(payload: {
    ref_id?: string;
    report_html?: string;
    lang?: 'ms' | 'en';
  }): Observable<Blob> {
    const headers = new HttpHeaders({ 'Content-Type': 'application/json' });
    return this.http.post(`${environment.cnnApiUrl}/report-pdf`, payload, {
      headers,
      responseType: 'blob',
    }).pipe(timeout(60_000));
  }
}
