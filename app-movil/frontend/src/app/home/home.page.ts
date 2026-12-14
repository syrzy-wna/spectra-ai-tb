import { Component, ElementRef, HostListener, OnDestroy, OnInit, ViewChild } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { Subscription, lastValueFrom } from 'rxjs';
import {
  IonHeader,
  IonContent,
  IonIcon,
  IonSpinner,
  LoadingController,
  ToastController,
  ModalController,
  ActionSheetController,
  AlertController,
  IonFooter,
} from '@ionic/angular/standalone';
import { addIcons } from 'ionicons';
import {
  camera,
  imageOutline,
  homeOutline,
  refreshOutline,
  chatbubblesOutline,
  closeOutline,
  send,
  syncOutline,
  closeCircleOutline,
  checkmarkCircleOutline,
  alertCircleOutline,
  helpCircleOutline,
  informationCircleOutline,
  documentTextOutline,
  scanOutline,
  cloudUploadOutline,
  shieldCheckmarkOutline,
  pulseOutline,
  medicalOutline,
  sparklesOutline,
  hardwareChipOutline,
  addOutline,
  documentOutline,
  layersOutline,
  eyeOutline,
  chevronDownOutline,
  chevronUpOutline,
  printOutline,
  analyticsOutline,
  personOutline,
  personCircleOutline,
  logInOutline,
  logOutOutline,
  lockClosedOutline,
  terminalOutline,
  warningOutline,
  shareSocialOutline,
  copyOutline,
  downloadOutline,
  contrastOutline,
  searchOutline,
  expandOutline,
  createOutline,
  arrowBackOutline,
  flashOutline,
  heartOutline,
  checkmarkOutline,
  gitCompareOutline,
  statsChartOutline,
  mailOutline,
  logoWhatsapp,
} from 'ionicons/icons';
import {
  ImageService,
  AnalyzeResponse,
  CalibrationBayes,
  DetectedZone,
  LhiTriage,
  QualityAssessment,
  SafetyBanner,
  SpectraV2Telemetry,
} from '../services/image.service';
import { ChatService } from '../services/chat.service';
import { ChatRecommendationPage } from '../chat-recommendation/chat-recommendation.page';
import { ChatContextService } from '../services/chat-context.service';
import { CircleProgressModule } from '../shared/circle-progress/circle-progress.module';
import { ValidateImageService } from '../services/validate-image.service';
import { ValidateXrayResponse } from '../shared/resources/files-utils';
import { UploadService } from '../services/payload-upload-dicom.service';
import { ChatStateService } from '../services/chat-state.service';
import { AppLang, LanguageService } from '../services/language.service';
import { AuthService, AuthUser, PendingReportAction } from '../services/auth.service';
import { PendingAnalysisService } from '../services/pending-analysis.service';
import { AuthModalComponent } from '../shared/auth-modal/auth-modal.component';
import { AdminPanelModalComponent } from '../shared/admin-panel-modal/admin-panel-modal.component';
import { VersionHistoryModalComponent } from '../shared/version-history/version-history-modal.component';
import {
  CURRENT_APP_VERSION,
  VERSION_SEEN_STORAGE_KEY,
} from '../shared/version-history/version-history.data';

@Component({
  selector: 'app-home',
  templateUrl: './home.page.html',
  styleUrls: ['./home.page.scss'],
  standalone: true,
  imports: [
    IonHeader,
    IonIcon,
    IonSpinner,
    IonContent,
    IonFooter,
    CommonModule,
    FormsModule,
    CircleProgressModule,
  ],
})
export class HomePage implements OnInit, OnDestroy {
  @ViewChild('fileInput') fileInput!: any;
  @ViewChild('tip') tipRef!: ElementRef<HTMLSpanElement>;
  @ViewChild(IonContent) mainContent?: IonContent;
  tipVisible = false;
  tipBelow = false;

  readonly logoKkmUrl = 'https://i.imgur.com/RilrhDJ.png';
  readonly logoPkdknUrl = 'https://i.imgur.com/288XoKY.png';
  readonly logoSpectraUrl = 'https://i.imgur.com/GCCfVRq.png';

  hasSelectedImage = false;
  isUploading = false;
  isValidating = false;
  isDraggingOver = false;
  isDemoLoading = false;
  validationStatus: 'idle' | 'loading' | 'valid' | 'invalid' = 'idle';
  currentStep = ''; // 'validating' | 'analyzing'
  analysisPhase = 0; // 1 = Pengesahan CLIP, 2 = Inferens ConvNeXt-384 & CAM

  // Maklumat Pesakit & Profil Saringan Bersepadu LHI 2025–2030 (Pilihan)
  patientName = '';
  patientAge = '';
  patientGender = '—';
  patientCategory = 'Contact Tracing';
  lhiSetting = 'Health Facility (Klinik Kesihatan / Hospital / NHSI)';
  spirometryStatus = 'Belum Dilakukan (Saringan Disyorkan)';

  readonly availableRiskFactors: string[] = [
    'Merokok / Vape (Akta 852)',
    'Pendedahan Pekerjaan (Silika/Asbestos/Kimia/Diesel)',
    'Pendedahan Alam Sekitar (Pencemaran Udara/Biomass)',
    'Komorbid / Kumpulan Rentan (Warga Emas/DM/COPD/Asma)',
  ];
  selectedRiskFactors: string[] = [];

  readonly availableSymptoms: string[] = [
    'Batuk ≥ 2 Minggu',
    'Hemoptisis (Batuk Berdarah)',
    'Demam Malam / Susut Berat Badan',
    'Sesak Nafas / Wheezing',
  ];
  selectedSymptoms: string[] = [];

  // Kawalan Antara Muka Mesra Pengguna (UI State) & Kunci Sesi Inferens (State Lock / Fail-Safe)
  showLhiInfo = false;
  showAdvancedLhiForm = false;
  activeResultTab: 'metrics' | 'lhi' | 'telemetry' = 'metrics';
  inferenceSessionId = 0;
  isInferenceLocked = false;
  failSafeDiscrepancyReason: string | null = null;

  // Bahasa aktif aplikasi ('ms' = BM Rasmi Standard KKM | 'en' = Medical English)
  currentLang: AppLang = 'ms';
  private analysisLang: AppLang = 'ms';
  private langSub?: Subscription;
  private userSub?: Subscription;

  // Akaun Pengguna & Gerbang Laporan Terlindung
  currentUser: AuthUser | null = null;
  isReportLocked = false;
  pendingReportToken: string | null = null;
  isAuthModalOpen = false;
  readonly currentAppVersion = CURRENT_APP_VERSION;
  isVersionModalOpen = false;
  private splashDismissedListener?: () => void;

  // Keputusan Diagnosis & Telemetri SPECTRA-LHI v2
  showResults = false;
  tbProbability = 0;
  neuralTbPct = 0;
  topClassEn = '';
  topClassMs = '';
  topClassPct = 0;
  patientDetailsDirty = false;
  isExportingPdf = false;
  isAuthenticating = false;
  diagnosisLabel = '';
  headlineEn = '';
  headlineMs = '';
  headlineSubnoteEn = '';
  headlineSubnoteMs = '';
  headlinePriorityTier: number | null = null;
  headlinePrioritySubtier = '';
  reportRefId = '';
  schemaVersion = '';
  modelVersion = '';
  circleKey = true;
  generatedRecommendation: string = '';
  isLoadingRecommendation = false;
  generatedReportHtml: string | null = null;
  annotatedImageDataUrl: string | null = null;
  cleanOriginalImageUrl: string | null = null;
  showAnnotatedView = true;

  get hasReportAvailable(): boolean {
    return Boolean(this.generatedReportHtml) || (this.isReportLocked && Boolean(this.pendingReportToken));
  }

  // Stesen Kerja Diagnostik PACS (Langkah 3)
  xrayViewMode: 'ai' | 'original' | 'split' = 'ai';
  isXrayInverted = false;
  isHighContrast = false;
  xrayZoomLevel = 1;
  xrayPanX = 0;
  xrayPanY = 0;
  private isDraggingPan = false;
  private panStartX = 0;
  private panStartY = 0;
  private panOriginX = 0;
  private panOriginY = 0;
  private dicomPreviewSub?: Subscription;

  detectedZones: DetectedZone[] = [];
  detailScores: Record<string, number> | null = null;
  calibrationBayes: CalibrationBayes | null = null;
  spectraV2: SpectraV2Telemetry | null = null;
  qualityAssessment: QualityAssessment | null = null;
  lhiTriage: LhiTriage | null = null;
  safetyBanners: SafetyBanner[] = [];
  triggeredRules: string[] = [];
  readonly experimentalWarningMs =
    'EKSPERIMEN — sensitiviti belum terbukti; nilai rendah TIDAK menyingkirkan penyakit ini';
  readonly experimentalWarningEn =
    'EXPERIMENTAL — sensitivity unproven; low values do NOT exclude this condition';
  readonly cdssDisclaimerMs =
    'SPECTRA ialah alat sokongan saringan (CDSS), bukan alat diagnostik. Keputusan klinikal muktamad ialah tanggungjawab Pegawai Perubatan yang menyemak.';
  readonly cdssDisclaimerEn =
    'SPECTRA is a clinical decision support screening tool (CDSS), not a diagnostic device. Final clinical decisions remain the responsibility of the reviewing Medical Officer.';

  imageDataUrl?: string | null;
  loading = false;
  errorMsg?: string;
  result?: ValidateXrayResponse;

  dicomSelectedName?: string;
  selectedFile?: File;
  payloadBase64?: string;
  isDicomSelected = false;

  constructor(
    private imageService: ImageService,
    private loadingController: LoadingController,
    private toastController: ToastController,
    private chatService: ChatService,
    private modalController: ModalController,
    private actionSheetController: ActionSheetController,
    private alertController: AlertController,
    private chatContext: ChatContextService,
    private validatorService: ValidateImageService,
    private upload: UploadService,
    private chatState: ChatStateService,
    public langSvc: LanguageService,
    public authService: AuthService,
    private pendingAnalysis: PendingAnalysisService
  ) {
    addIcons({
      imageOutline,
      helpCircleOutline,
      refreshOutline,
      informationCircleOutline,
      chatbubblesOutline,
      alertCircleOutline,
      syncOutline,
      checkmarkCircleOutline,
      closeCircleOutline,
      closeOutline,
      send,
      camera,
      homeOutline,
      documentTextOutline,
      scanOutline,
      cloudUploadOutline,
      shieldCheckmarkOutline,
      pulseOutline,
      medicalOutline,
      sparklesOutline,
      hardwareChipOutline,
      addOutline,
      documentOutline,
      layersOutline,
      eyeOutline,
      chevronDownOutline,
      chevronUpOutline,
      printOutline,
      analyticsOutline,
      personOutline,
      personCircleOutline,
      logInOutline,
      logOutOutline,
      lockClosedOutline,
      terminalOutline,
      warningOutline,
      shareSocialOutline,
      copyOutline,
      downloadOutline,
      contrastOutline,
      searchOutline,
      expandOutline,
      createOutline,
      arrowBackOutline,
      flashOutline,
      heartOutline,
      checkmarkOutline,
      gitCompareOutline,
      statsChartOutline,
      mailOutline,
      logoWhatsapp,
    });
  }

  async ngOnInit(): Promise<void> {
    this.currentLang = this.langSvc.getLang();
    this.langSub = this.langSvc.lang$.subscribe((lang) => {
      if (lang !== this.currentLang) {
        this.applyLanguageChange(lang);
      }
    });
    this.currentUser = this.authService.currentUser;
    this.userSub = this.authService.user$.subscribe((user) => {
      this.currentUser = user;
    });

    await this.authService.initSession();

    // Sambung semula muat naik X-Ray & analisis secara automatik jika pengguna baru kembali daripada Google Redirect Sign-In
    if (this.pendingAnalysis.hasPendingAutoResume()) {
      const pending = await this.pendingAnalysis.loadPendingAnalysis();
      if (pending && pending.payloadBase64) {
        this.payloadBase64 = pending.payloadBase64;
        this.imageDataUrl = pending.imageDataUrl ?? null;
        this.isDicomSelected = Boolean(pending.isDicomSelected);
        this.dicomSelectedName = pending.dicomSelectedName;
        this.patientName = pending.patientName || '';
        this.patientAge = pending.patientAge || '';
        this.patientGender = pending.patientGender || '—';
        this.patientCategory = pending.patientCategory || 'Contact Tracing';
        this.lhiSetting = pending.lhiSetting || 'Health Facility (Klinik Kesihatan / Hospital / NHSI)';
        this.spirometryStatus = pending.spirometryStatus || 'Belum Dilakukan (Saringan Disyorkan)';
        this.selectedRiskFactors = [...(pending.selectedRiskFactors || [])];
        this.selectedSymptoms = [...(pending.selectedSymptoms || [])];
        this.currentLang = pending.currentLang || this.currentLang;
        this.hasSelectedImage = true;

        if (this.authService.isAuthenticated) {
          await this.pendingAnalysis.clearPendingAnalysis();
          await this.presentToast(
            this.t(
              'Log masuk Google berjaya. Menyambung semula analisis X-Ray AI anda secara automatik...',
              'Google Sign-In succeeded. Resuming your AI X-Ray analysis automatically...'
            )
          );
          void this.analyzeImage();
          return;
        }
      }
      this.pendingAnalysis.markAutoResumeDisabled();
    }

    this.scheduleFirstVisitVersionPopup();
  }

  ngOnDestroy(): void {
    this.langSub?.unsubscribe();
    this.userSub?.unsubscribe();
    this.dicomPreviewSub?.unsubscribe();
    if (this.splashDismissedListener) {
      window.removeEventListener('spectra:splash-dismissed', this.splashDismissedListener);
      this.splashDismissedListener = undefined;
    }
  }

  t(ms: string, en: string): string {
    return this.currentLang === 'en' ? en : ms;
  }

  setLanguage(lang: AppLang): void {
    if (lang === this.currentLang) return;
    this.langSvc.setLang(lang);
    this.presentToast(
      lang === 'en'
        ? 'Language switched to Medical English.'
        : 'Bahasa ditukar ke Bahasa Melayu Rasmi (Standard KKM).'
    );
  }

  private applyLanguageChange(lang: AppLang): void {
    this.currentLang = lang;

    // Segerakkan bahasa di dalam laporan HTML rasmi yang sedia dijana
    if (this.generatedReportHtml) {
      let html = this.generatedReportHtml
        .replace(/<html\s+lang="(?:ms|en)"\s+data-lang="(?:ms|en)">/, `<html lang="${lang}" data-lang="${lang}">`)
        .replace(
          /<button([^>]*id="btn-lang-ms"[^>]*class=")[^"]*(")/,
          `$1lang-pill-btn${lang === 'ms' ? ' active' : ''}$2`
        )
        .replace(
          /<button([^>]*id="btn-lang-en"[^>]*class=")[^"]*(")/,
          `$1lang-pill-btn${lang === 'en' ? ' active' : ''}$2`
        );
      this.generatedReportHtml = html;
    }

    if (!this.showResults && !this.isInferenceLocked) {
      return;
    }

    const eff = this.detailScores?.['effusion'] ?? 0;
    const cav = this.detailScores?.['cavitation'] ?? 0;
    const nod = this.detailScores?.['nodules'] ?? 0;

    if (this.isV26Engine() && (this.headlineEn || this.headlineMs)) {
      this.diagnosisLabel = lang === 'en' ? (this.headlineEn || this.diagnosisLabel) : (this.headlineMs || this.diagnosisLabel);
    } else {
      this.diagnosisLabel = this.langSvc.translateDiagnosisLabel(
        this.tbProbability,
        eff,
        cav,
        nod,
        lang
      );
    }

    if (this.detectedZones?.length) {
      this.detectedZones = Object.freeze(
        this.detectedZones.map((z) => ({
          ...z,
          zone: this.langSvc.translateZoneName(z.zone, lang),
        }))
      ) as any;
    }

    if (this.qualityAssessment) {
      this.qualityAssessment = Object.freeze(
        this.langSvc.translateQualityAssessment(this.qualityAssessment, lang)
      );
    }

    if (this.failSafeDiscrepancyReason) {
      const failSafe = this.evaluateClinicalFailSafe();
      this.failSafeDiscrepancyReason = failSafe.reason;
    }

    if (this.showResults) {
      this.generatedRecommendation = this.getFallbackRecommendation(this.tbProbability);
      this.chatState.clear();
      this.syncChatContext();
      this.refreshRecommendationAsync(this.tbProbability);
    }
  }

  private async refreshRecommendationAsync(prob: number): Promise<void> {
    this.isLoadingRecommendation = true;
    try {
      this.generatedRecommendation = await this.getDynamicRecommendation(prob);
    } catch {
      this.generatedRecommendation = this.getFallbackRecommendation(prob);
    } finally {
      this.isLoadingRecommendation = false;
    }
  }

  private syncChatContext(): void {
    const activeImage =
      this.showAnnotatedView && this.annotatedImageDataUrl
        ? this.annotatedImageDataUrl
        : this.cleanOriginalImageUrl || this.imageDataUrl || undefined;
    this.chatContext.setDiagnosisContext({
      probability: Math.max(0, Math.min(1, this.tbProbability / 100)),
      neuralTbPct: this.neuralTbPct,
      tbFlag: Boolean(this.spectraV2?.tb_flag),
      headlinePriorityTier: this.headlinePriorityTier ?? undefined,
      topClassEn: this.topClassEn || this.headlineEn || this.diagnosisLabel || undefined,
      topClassMs: this.topClassMs || this.headlineMs || this.diagnosisLabel || undefined,
      topClassPct: this.topClassPct || undefined,
      patientAge: this.patientAge.trim() || undefined,
      patientGender: this.patientGender || undefined,
      patientCategory: this.patientCategory || undefined,
      safetyBanners: [...(this.safetyBanners || [])],
      triggeredRules: [...(this.triggeredRules || [])],
      imageUrl: activeImage,
      diagnosis: this.diagnosisLabel || undefined,
      modelVersion: this.modelVersion || undefined,
      detailScores: this.detailScores ?? undefined,
      detectedZones: this.detectedZones,
      calibrationBayes: this.calibrationBayes,
      spectraV2: this.spectraV2,
      qualityAssessment: this.qualityAssessment ?? undefined,
      lhiTriage: this.lhiTriage ?? undefined,
      lhiSetting: this.lhiSetting,
      riskFactors: [...this.selectedRiskFactors],
      symptoms: [...this.selectedSymptoms],
      spirometryStatus: this.spirometryStatus,
      lang: this.currentLang,
    });
  }

  markPatientDetailsDirty(): void {
    if (this.isInferenceLocked) {
      this.patientDetailsDirty = true;
    }
  }

  displayRiskFactor(rf: string): string {
    if (this.currentLang === 'en') {
      if (rf.includes('Merokok')) return 'Smoking / Vaping (Act 852)';
      if (rf.includes('Pekerjaan')) return 'Occupational Exposure (Silica/Asbestos/Fumes)';
      if (rf.includes('Alam Sekitar')) return 'Environmental / Biomass Smoke Exposure';
      if (rf.includes('Komorbid')) return 'High-Risk / Comorbid (Elderly/DM/COPD/Asthma)';
      return rf;
    }
    if (rf.includes('Pekerjaan')) return 'Pendedahan Pekerjaan (Silika/Habuk/Kimia)';
    if (rf.includes('Alam Sekitar')) return 'Pencemaran Udara / Asap Dapur';
    if (rf.includes('Komorbid')) return 'Pesakit Komorbid / Warga Emas (DM/COPD/Asma)';
    return rf;
  }

  displaySymptom(sym: string): string {
    if (this.currentLang === 'en') {
      if (sym.includes('Batuk')) return 'Prolonged Cough (≥ 2 Weeks)';
      if (sym.includes('Hemoptisis')) return 'Hemoptysis (Blood-Stained Sputum)';
      if (sym.includes('Demam')) return 'Fever / Night Sweats / Weight Loss';
      if (sym.includes('Sesak Nafas')) return 'Dyspnoea / Wheezing';
      return sym;
    }
    if (sym.includes('Hemoptisis')) return 'Batuk Berdarah (Hemoptisis)';
    if (sym.includes('Demam')) return 'Demam / Berpeluh Malam / Susut Berat Badan';
    if (sym.includes('Sesak Nafas')) return 'Sesak Nafas / Nafas Berbunyi (Wheezing)';
    return sym;
  }

  displayPatientAge(ageRaw: string): string {
    const a = (ageRaw || '').trim();
    if (!a || a === '—') return '—';
    if (this.currentLang === 'en') {
      return a.replace(/\bTahun\b/gi, 'Years');
    }
    return a.replace(/\bYears?\b/gi, 'Tahun');
  }

  displayPatientGender(genderRaw: string): string {
    const low = (genderRaw || '').trim().toLowerCase();
    const isFemale = low === 'f' || low.includes('female') || low.includes('perempuan');
    const isMale = !isFemale && (low === 'm' || low === 'male' || low.includes('lelaki'));
    if (this.currentLang === 'en') {
      if (isFemale) return 'Female';
      if (isMale) return 'Male';
      return 'Not Specified';
    }
    if (isFemale) return 'Perempuan';
    if (isMale) return 'Lelaki';
    return 'Tidak Dinyatakan';
  }

  displayCategoryLabel(catRaw: string): string {
    const low = (catRaw || '').toLowerCase();
    if (this.currentLang === 'en') {
      if (low.includes('contact')) return 'TB Contact Tracing';
      if (low.includes('acd') || low.includes('symptomatic')) return 'Active Case Detection (Symptomatic)';
      if (low.includes('nhsi')) return 'NHSI Health Screening';
      if (low.includes('ltbi')) return 'LTBI / High-Risk Screening';
      if (low.includes('occupational')) return 'Occupational / Smoker Lung Screening';
      return catRaw;
    }
    if (low.includes('contact')) return 'Saringan Kontak Rapat TB (Contact Tracing)';
    if (low.includes('acd') || low.includes('symptomatic')) return 'Kes Bergejala / Pengesanan Kes Aktif (ACD)';
    if (low.includes('nhsi')) return 'Saringan Kesihatan Kebangsaan (NHSI)';
    if (low.includes('ltbi')) return 'Saringan Tibi Laten (LTBI) / Berisiko Tinggi';
    if (low.includes('occupational')) return 'Saringan Pekerja Berisiko / Perokok';
    return catRaw;
  }

  displaySettingLabel(settingRaw: string): string {
    const low = (settingRaw || '').toLowerCase();
    if (this.currentLang === 'en') {
      if (low.includes('workplace') || low.includes('industri')) return 'High-Risk Workplace (Industrial Sector)';
      if (low.includes('outreach') || low.includes('komuniti')) return 'Community / Rural Outreach Programme';
      return 'Primary Care / Hospital / NHSI Facility';
    }
    if (low.includes('workplace') || low.includes('industri')) return 'Tempat Kerja Berisiko (Sektor Industri)';
    if (low.includes('outreach') || low.includes('komuniti')) return 'Program Saringan Komuniti / Luar Bandar';
    return 'Klinik Kesihatan / Hospital / Saringan NHSI';
  }

  displaySpiroLabel(spiroRaw: string): string {
    const low = (spiroRaw || '').toLowerCase();
    if (this.currentLang === 'en') {
      if (low.includes('belum') || low.includes('not')) return 'Not Performed (Screening Advised)';
      if (low.includes('normal')) return 'Normal (FEV1/FVC ≥ 0.70)';
      if (low.includes('obstruk')) return 'Obstructive Pattern (COPD / Asthma)';
      return 'Restrictive / Other';
    }
    if (low.includes('belum') || low.includes('not')) return 'Belum Dilakukan (Disyorkan)';
    if (low.includes('normal')) return 'Normal (FEV1/FVC ≥ 0.70)';
    if (low.includes('obstruk')) return 'Obstruktif (COPD / Asma)';
    return 'Restriktif / Lain-lain';
  }

  private scrollToTopSmooth(): void {
    setTimeout(() => {
      this.mainContent?.scrollToTop(320);
    }, 40);
  }

  onLogoError(event: Event, fallbackUrl: string): void {
    const img = event.target as HTMLImageElement;
    if (img && img.src !== fallbackUrl) {
      img.referrerPolicy = 'no-referrer';
      img.src = fallbackUrl;
    }
  }

  // Navigasi Stepper Interaktif & Aliran Kerja 3-Langkah
  getActiveStep(): 1 | 2 | 3 {
    if (this.showResults) return 3;
    if (this.hasSelectedImage) return 2;
    return 1;
  }

  canNavigateToStep(step: 1 | 2 | 3): boolean {
    if (this.isValidating) return false;
    if (step === 1) return true;
    if (step === 2) return this.hasSelectedImage || this.showResults;
    if (step === 3) return Boolean(this.generatedReportHtml) && this.isInferenceLocked;
    return false;
  }

  goToStep(step: 1 | 2 | 3): void {
    if (!this.canNavigateToStep(step)) return;
    if (step === 1) {
      if (this.hasSelectedImage || this.showResults) {
        this.resetPage();
      }
      return;
    }
    if (step === 2) {
      this.backToPatientForm();
      return;
    }
    if (step === 3 && this.generatedReportHtml) {
      this.showResults = true;
      this.scrollToTopSmooth();
    }
  }

  backToPatientForm(): void {
    if (this.isValidating) return;
    this.showResults = false;
    this.scrollToTopSmooth();
  }

  // Pengendalian Seret & Lepas (Drag-and-Drop Sebenar)
  onDragOver(event: DragEvent): void {
    event.preventDefault();
    event.stopPropagation();
    if (!this.isDraggingOver) {
      this.isDraggingOver = true;
    }
  }

  onDragLeave(event: DragEvent): void {
    event.preventDefault();
    event.stopPropagation();
    this.isDraggingOver = false;
  }

  async onDrop(event: DragEvent): Promise<void> {
    event.preventDefault();
    event.stopPropagation();
    this.isDraggingOver = false;
    const file = event.dataTransfer?.files?.[0];
    if (file) {
      await this.loadSelectedFile(file);
    }
  }

  // Pengendalian fail yang dipilih oleh pengguna
  async onFileChange(evt: Event) {
    const input = evt.target as HTMLInputElement;
    const file = input.files?.[0];
    if (!file) return;
    await this.loadSelectedFile(file);
    input.value = '';
  }

  async loadSelectedFile(file: File): Promise<void> {
    this.errorMsg = undefined;
    this.result = undefined;
    this.imageDataUrl = null;
    this.dicomSelectedName = undefined;

    const MAX_MB = 50;
    if (file.size > MAX_MB * 1024 * 1024) {
      this.errorMsg = this.t(
        `Saiz fail melebihi had maksimum ${MAX_MB} MB.`,
        `File size exceeds the maximum ${MAX_MB} MB limit.`
      );
      this.presentToast(this.errorMsg);
      return;
    }

    this.loading = true;
    try {
      this.selectedFile = file;
      const payload = await this.upload.buildPayload(file);

      this.payloadBase64 = payload.image;
      this.isDicomSelected = !!payload.isDicom;

      if (this.isDicomSelected) {
        this.dicomSelectedName = file.name;
        this.dicomPreviewSub?.unsubscribe();
        this.dicomPreviewSub = this.validatorService.getPreview(this.payloadBase64!).subscribe({
          next: (dataUrl) => (this.imageDataUrl = dataUrl),
          error: (err) => {
            this.imageDataUrl = null;
            this.errorMsg =
              err?.error?.error ||
              this.t(
                'Pratonton fail DICOM tidak dapat dipaparkan.',
                'Unable to render DICOM file preview.'
              );
          },
        });
      } else {
        this.imageDataUrl = payload.previewDataUrl ?? null;
      }

      this.hasSelectedImage = true;
      this.showResults = false;
      this.scrollToTopSmooth();
    } catch (e: any) {
      this.errorMsg =
        e?.message ||
        this.t(
          'Ralat semasa membaca fail imej.',
          'Error reading the selected image file.'
        );
      this.presentToast(this.errorMsg!);
    } finally {
      this.loading = false;
    }
  }

  /** Kes Ujian Pantas (Demo KKM 1-Klik) untuk latihan & demonstrasi pantas. */
  async loadQuickDemoCase(preset: 'normal' | 'tb_apical' | 'pleural_effusion'): Promise<void> {
    if (this.isDemoLoading || this.isValidating) return;
    this.isDemoLoading = true;
    this.showAdvancedLhiForm = true;

    try {
      if (preset === 'normal') {
        this.patientName = 'Siti Aminah binti Ismail (Demo)';
        this.patientAge = this.t('32 Tahun', '32 Years');
        this.patientGender = 'Perempuan';
        this.patientCategory = 'NHSI (National Health Screening Initiative)';
        this.lhiSetting = 'Health Facility (Klinik Kesihatan / Hospital / NHSI)';
        this.spirometryStatus = 'Normal (FEV1/FVC >= 0.70)';
        this.selectedRiskFactors = [];
        this.selectedSymptoms = [];

        const resp = await fetch('assets/sample.dcm');
        if (resp.ok) {
          const blob = await resp.blob();
          const demoFile = new File([blob], 'demo_normal_nhsi.dcm', { type: 'application/dicom' });
          await this.loadSelectedFile(demoFile);
          this.presentToast(
            this.t(
              'Kes Demo 1: CXR Normal (Saringan NHSI) berjaya dimuatkan.',
              'Demo Case 1: Normal Control Thorax (NHSI) loaded.'
            )
          );
          return;
        }
      } else if (preset === 'tb_apical') {
        this.patientName = 'Ahmad bin Razak (Demo TB)';
        this.patientAge = this.t('54 Tahun', '54 Years');
        this.patientGender = 'Lelaki';
        this.patientCategory = 'Active Case Detection (ACD) / Symptomatic';
        this.lhiSetting = 'Health Facility (Klinik Kesihatan / Hospital / NHSI)';
        this.spirometryStatus = 'Belum Dilakukan (Saringan Disyorkan)';
        this.selectedRiskFactors = ['Merokok / Vape (Akta 852)'];
        this.selectedSymptoms = ['Batuk ≥ 2 Minggu', 'Demam Malam / Susut Berat Badan'];
      } else {
        this.patientName = 'Muthu a/l Raman (Demo Efusi)';
        this.patientAge = this.t('63 Tahun', '63 Years');
        this.patientGender = 'Lelaki';
        this.patientCategory = 'Active Case Detection (ACD) / Symptomatic';
        this.lhiSetting = 'Health Facility (Klinik Kesihatan / Hospital / NHSI)';
        this.spirometryStatus = 'Belum Dilakukan (Saringan Disyorkan)';
        this.selectedRiskFactors = ['Komorbid / Kumpulan Rentan (Warga Emas/DM/COPD/Asma)'];
        this.selectedSymptoms = ['Sesak Nafas / Wheezing', 'Batuk ≥ 2 Minggu'];
      }

      // Jana radiograf ujian realistik berasaskan sample.dcm (+ overlay patologi halus) atau phantom toraks
      const demoFile = await this.buildDemoRadiographFile(preset);
      await this.loadSelectedFile(demoFile);
      this.presentToast(
        preset === 'tb_apical'
          ? this.t(
              'Kes Demo 2: Suspek PTB Aktif (Zon Atas) sedia dianalisis.',
              'Demo Case 2: Suspected Active Apical PTB ready for analysis.'
            )
          : this.t(
              'Kes Demo 3: Efusi Pleura (Cecair Pleura) sedia dianalisis.',
              'Demo Case 3: Basal Pleural Effusion ready for analysis.'
            )
      );
    } catch (err) {
      console.error('Ralat memuatkan kes demo:', err);
      this.presentToast(
        this.t(
          'Gagal memuatkan kes demo. Sila muat naik fail X-Ray secara manual.',
          'Failed to load demo case. Please select a CXR file manually.'
        )
      );
    } finally {
      this.isDemoLoading = false;
    }
  }

  private async buildDemoRadiographFile(
    preset: 'normal' | 'tb_apical' | 'pleural_effusion'
  ): Promise<File> {
    let baseDataUrl: string | null = null;
    try {
      const resp = await fetch('assets/sample.dcm');
      if (resp.ok) {
        const blob = await resp.blob();
        const rawFile = new File([blob], 'sample.dcm', { type: 'application/dicom' });
        const payload = await this.upload.buildPayload(rawFile);
        if (payload.isDicom && payload.image) {
          baseDataUrl = await lastValueFrom(this.validatorService.getPreview(payload.image));
        }
      }
    } catch {
      baseDataUrl = null;
    }

    const canvas = document.createElement('canvas');
    canvas.width = 512;
    canvas.height = 512;
    const ctx = canvas.getContext('2d');
    if (ctx) {
      if (baseDataUrl) {
        await new Promise<void>((resolve) => {
          const img = new Image();
          img.onload = () => {
            ctx.drawImage(img, 0, 0, 512, 512);
            resolve();
          };
          img.onerror = () => {
            this.paintSyntheticThoraxPhantom(ctx);
            resolve();
          };
          img.src = baseDataUrl!;
        });
      } else {
        this.paintSyntheticThoraxPhantom(ctx);
      }

      // Tambah ciri radiologi fokus bagi kes demo patologi tanpa menjejaskan anatomi asas
      if (preset === 'tb_apical') {
        const g1 = ctx.createRadialGradient(168, 138, 6, 168, 138, 52);
        g1.addColorStop(0, 'rgba(232, 232, 232, 0.78)');
        g1.addColorStop(0.55, 'rgba(215, 215, 215, 0.45)');
        g1.addColorStop(1, 'rgba(200, 200, 200, 0)');
        ctx.fillStyle = g1;
        ctx.beginPath();
        ctx.arc(168, 138, 52, 0, Math.PI * 2);
        ctx.fill();
      } else if (preset === 'pleural_effusion') {
        const gEff = ctx.createLinearGradient(0, 270, 0, 425);
        gEff.addColorStop(0, 'rgba(205, 205, 205, 0)');
        gEff.addColorStop(0.35, 'rgba(220, 220, 220, 0.85)');
        gEff.addColorStop(1, 'rgba(235, 235, 235, 0.96)');
        ctx.fillStyle = gEff;
        ctx.beginPath();
        ctx.moveTo(88, 285);
        ctx.quadraticCurveTo(155, 340, 228, 355);
        ctx.lineTo(228, 430);
        ctx.lineTo(88, 430);
        ctx.closePath();
        ctx.fill();
      }
    }

    const outBlob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob((b) => resolve(b), 'image/png')
    );
    const filename =
      preset === 'tb_apical'
        ? 'demo_tb_apikal_aktif.png'
        : preset === 'pleural_effusion'
          ? 'demo_efusi_pleura_basal.png'
          : 'demo_normal_cxr.png';
    return new File([outBlob ?? new Blob()], filename, { type: 'image/png' });
  }

  private paintSyntheticThoraxPhantom(ctx: CanvasRenderingContext2D): void {
    ctx.fillStyle = '#181818';
    ctx.fillRect(0, 0, 512, 512);
    // Medan paru-paru kanan & kiri
    ctx.fillStyle = '#484848';
    ctx.beginPath();
    ctx.ellipse(160, 245, 78, 155, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.ellipse(352, 245, 78, 155, 0, 0, Math.PI * 2);
    ctx.fill();
    // Siluet mediastinum & jantung
    ctx.fillStyle = '#b4b4b4';
    ctx.fillRect(236, 95, 40, 290);
    ctx.beginPath();
    ctx.ellipse(275, 310, 54, 72, 0.12, 0, Math.PI * 2);
    ctx.fill();
  }

  placeTip(ev: MouseEvent | FocusEvent) {
    const tip = this.tipRef?.nativeElement;
    const trigger = ev.currentTarget as HTMLElement;
    if (!tip || !trigger) return;

    this.tipVisible = true;
    tip.style.position = 'fixed';

    setTimeout(() => {
      const vv = (window as any).visualViewport;
      const vw = vv?.width ?? window.innerWidth;
      const vh = vv?.height ?? window.innerHeight;
      const offsetX = vv?.offsetLeft ?? 0;
      const offsetY = vv?.offsetTop ?? 0;

      const margin = 12;
      const desiredW = Math.min(200, vw - 2 * margin);

      tip.style.width = desiredW + 'px';

      const btn = trigger.getBoundingClientRect();
      const tipRect = tip.getBoundingClientRect();
      const centerX = btn.left + btn.width / 2;

      let left = centerX - desiredW / 2;
      let top = btn.top - tipRect.height - 10;

      const minLeft = offsetX + margin;
      const maxLeft = offsetX + vw - margin - desiredW;
      if (left < minLeft) left = minLeft;
      if (left > maxLeft) left = maxLeft;

      if (top < offsetY + margin) {
        top = btn.bottom + 10;
        this.tipBelow = true;
      } else {
        this.tipBelow = false;
      }

      tip.style.left = `${left}px`;
      tip.style.top = `${top}px`;
    }, 0);
  }

  hideTip() {
    this.tipVisible = false;
  }

  @HostListener('window:scroll') onScroll() {
    this.hideTip();
  }
  @HostListener('window:resize') onResize() {
    this.hideTip();
  }
  @HostListener('window:keydown', ['$event']) onKeyDown(event: KeyboardEvent) {
    if (!this.showResults || this.isAuthModalOpen || this.isVersionModalOpen) return;
    if (typeof document !== 'undefined' && document.querySelector('ion-modal')) return;
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    const target = event.target as HTMLElement | null;
    const tag = target?.tagName?.toUpperCase() || '';
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || target?.isContentEditable) {
      return;
    }

    const key = event.key.toLowerCase();
    if (key === 't') {
      event.preventDefault();
      this.setXrayViewMode(this.xrayViewMode === 'original' ? 'ai' : 'original');
    } else if (key === 's') {
      event.preventDefault();
      this.setXrayViewMode(this.xrayViewMode === 'split' ? 'ai' : 'split');
    } else if (key === 'i') {
      event.preventDefault();
      this.toggleXrayInvert();
    } else if (key === 'h') {
      event.preventDefault();
      this.toggleHighContrast();
    } else if (key === 'z') {
      event.preventDefault();
      this.cycleXrayZoom();
    } else if (key === 'r') {
      event.preventDefault();
      this.resetXrayOptics();
    } else if (key === 'p') {
      event.preventDefault();
      this.viewReport();
    } else if (key === 'c') {
      event.preventDefault();
      this.copyClinicalSummary();
    }
  }

  hasSmokeOrOccRisk(): boolean {
    return this.selectedRiskFactors.some((r) => /merokok|vape|pekerjaan|habuk|smok|occupational|852/i.test(r));
  }

  hasHighRiskProfile(): boolean {
    const age = this.parsePatientAgeYears();
    return (
      this.hasSmokeOrOccRisk() ||
      this.selectedSymptoms.length > 0 ||
      (age !== null && age >= 40) ||
      this.selectedRiskFactors.some((r) => /kontak|contact|hiv|diabet|dm|kanser|cancer|imun/i.test(r))
    );
  }

  isQaSuboptimal(): boolean {
    const qa = this.qualityAssessment;
    return Boolean(qa && (qa.has_artifact || /suboptim/i.test(qa.status || '')));
  }

  isNonTbSafetyNetTriggered(): boolean {
    if (this.safetyBanners.length > 0) {
      return true;
    }
    if (this.spectraV2?.non_tb_safety_net !== undefined) {
      return Boolean(this.spectraV2.non_tb_safety_net);
    }
    const cls = this.spectraV2?.supported_classes_pct;
    if (!cls) return false;
    const fib = cls['TB_INACT_FIBROSIS'] ?? 0;
    const mass = cls['CA_MASS'] ?? 0;
    const spn = cls['CA_SPN_NODULE'] ?? 0;
    const ptx = cls['CRIT_PNEUMOTHORAX'] ?? 0;
    const ptxThr = this.getPneumoBannerThresholdPct();
    const age = this.parsePatientAgeYears();
    const spnThresh = this.hasSmokeOrOccRisk() || (age !== null && age >= 40) ? 22.0 : 28.0;
    return fib >= 35.0 || mass >= 20.0 || ptx >= ptxThr || spn >= spnThresh;
  }

  isV26Engine(): boolean {
    return (
      Boolean(this.spectraV2?.is_v2_6) ||
      (this.schemaVersion || '').toLowerCase().includes('v2.6') ||
      (this.modelVersion || '').toLowerCase().includes('v2.6') ||
      this.isRadDinoCtrNotApplicable()
    );
  }

  getPneumoBannerThresholdPct(): number {
    if (typeof this.spectraV2?.banner_threshold_pneumo_pct === 'number') {
      return this.spectraV2.banner_threshold_pneumo_pct;
    }
    return this.isV26Engine() ? 89.9 : 20.0;
  }

  isRadDinoCtrNotApplicable(): boolean {
    return (this.spectraV2?.ctr_reason || '').trim().toLowerCase() === 'not_applicable_raddino';
  }

  isPartialViewCtr(): boolean {
    return (this.spectraV2?.ctr_reason || '').trim().toLowerCase() === 'partial_view';
  }

  hasValidSegCoverage(): boolean {
    if (this.isRadDinoCtrNotApplicable() || this.isPartialViewCtr()) {
      return false;
    }
    const seg = this.spectraV2?.seg_coverage;
    if (!seg) return false;
    return (seg.right_lung ?? 0) > 0 || (seg.left_lung ?? 0) > 0 || (seg.heart ?? 0) > 0;
  }

  isV26HighFindingDetected(): boolean {
    const cls = this.spectraV2?.supported_classes_pct;
    if (!cls) return false;
    const maxCal = Object.values(cls).reduce((acc, v) => Math.max(acc, typeof v === 'number' ? v : 0), 0);
    return maxCal >= 40 || Boolean(this.spectraV2?.tb_flag) || Boolean(this.spectraV2?.unilateral_whiteout_detected);
  }

  getPrimaryHeadline(): string {
    if (this.isV26Engine() && (this.headlineEn || this.headlineMs)) {
      return this.currentLang === 'en'
        ? (this.headlineEn || this.diagnosisLabel)
        : (this.headlineMs || this.diagnosisLabel);
    }
    if (this.failSafeDiscrepancyReason) {
      return this.t('Amaran Semakan Keselamatan (Semakan MO Diperlukan)', 'Discrepancy Alert (MO Review Mandatory)');
    }
    if (this.isEffusionDominant()) {
      return this.t('Tanda Cecair Pleura / Efusi Pleura Ketara (Semakan MO)', 'Significant Pleural Effusion / Basal Opacity (MO Review)');
    }
    if (this.tbProbability > 70) {
      return this.t('Risiko Tinggi Tibi Paru-paru (PTB) Aktif', 'High Probability of Active Pulmonary TB');
    }
    if (this.tbProbability > 30) {
      return this.t('Risiko Sederhana Kelainan X-Ray Dada', 'Indeterminate / Moderate Probability CXR Finding');
    }
    if (this.isNonTbSafetyNetTriggered()) {
      return this.t('Perubahan Radiologi Bukan-TB Dikesan — Semakan MO Diperlukan', 'Non-TB Radiographic Change Detected — MO Review Required');
    }
    if (this.isHyperinflationFlagged()) {
      return this.t('Tanda Hiperinflasi / COPD Dikesan — Semakan MO & Spirometri', 'Hyperinflation / COPD Signal Detected — MO & Spirometry Review');
    }
    return this.t('Tiada Tanda Tibi Aktif (Dalam Skop AI)', 'Low Probability of Active Pulmonary TB');
  }

  getPrimarySubnote(): string {
    if (!this.isV26Engine()) return '';
    return this.currentLang === 'en'
      ? (this.headlineSubnoteEn || '')
      : (this.headlineSubnoteMs || '');
  }

  isHyperinflationFlagged(): boolean {
    if (this.spectraV2?.hyperinflation_flag !== undefined) {
      return Boolean(this.spectraV2.hyperinflation_flag);
    }
    const hyper = this.spectraV2?.supported_classes_pct?.['AIR_HYPERINFLATION'] ?? 0;
    return hyper >= 20.0 || (hyper >= 15.0 && (this.hasSmokeOrOccRisk() || this.selectedSymptoms.length > 0));
  }

  getRiskClass(prob: number): string {
    const hyper = this.spectraV2?.supported_classes_pct?.['AIR_HYPERINFLATION'] ?? 0;
    const hasEmg = this.safetyBanners.some((b) => b?.severity === 'EMERGENCY');
    if (prob > 70 || hasEmg || this.headlinePriorityTier === 1 || this.headlinePriorityTier === 2) return 'high-risk';
    if (
      prob > 30 ||
      this.headlinePriorityTier === 3 ||
      this.headlinePriorityTier === 4 ||
      this.headlinePrioritySubtier === 'nontb_high' ||
      this.headlinePrioritySubtier === 'safety_net' ||
      this.isNonTbSafetyNetTriggered() ||
      this.isV26HighFindingDetected() ||
      (this.isHyperinflationFlagged() && hyper >= 20)
    ) {
      return 'medium-risk';
    }
    return 'low-risk';
  }

  getRiskColor(prob: number): string {
    const hyper = this.spectraV2?.supported_classes_pct?.['AIR_HYPERINFLATION'] ?? 0;
    const hasEmg = this.safetyBanners.some((b) => b?.severity === 'EMERGENCY');
    if (prob > 70 || hasEmg || this.headlinePriorityTier === 1 || this.headlinePriorityTier === 2) return '#dc2626';
    if (
      prob > 30 ||
      this.headlinePriorityTier === 3 ||
      this.headlinePriorityTier === 4 ||
      this.headlinePrioritySubtier === 'nontb_high' ||
      this.headlinePrioritySubtier === 'safety_net' ||
      this.isNonTbSafetyNetTriggered() ||
      this.isV26HighFindingDetected() ||
      (this.isHyperinflationFlagged() && hyper >= 20)
    ) {
      return '#d97706';
    }
    return '#16a34a';
  }

  async openChatRecommendation() {
    if (this.isDicomSelected && !this.imageDataUrl && this.payloadBase64) {
      try {
        const dataUrl = await lastValueFrom(
          this.validatorService.getPreview(this.payloadBase64)
        );
        this.imageDataUrl = dataUrl;
      } catch (e) {
        console.warn('Tidak dapat memperoleh pratonton DICOM sebelum membuka sembang', e);
      }
    }

    this.syncChatContext();

    const modal = await this.modalController.create({
      component: ChatRecommendationPage,
      cssClass: 'sp-clinical-chat-modal',
    });
    await modal.present();
  }

  async showLoading(message: string) {
    const loading = await this.loadingController.create({
      message,
      spinner: 'circles',
      cssClass: 'custom-loading',
      translucent: true,
      animated: true,
      backdropDismiss: false,
    });
    await loading.present();
    return loading;
  }

  private async ensureSignedInForAnalyze(): Promise<boolean> {
    if (this.isAuthenticating) return false;
    this.isAuthenticating = true;
    try {
      await this.authService.initSession();
      if (this.authService.isAuthenticated) {
        await this.pendingAnalysis.clearPendingAnalysis();
        return true;
      }

      await this.pendingAnalysis.savePendingAnalysis({
        payloadBase64: this.payloadBase64 || '',
        imageDataUrl: this.imageDataUrl ?? null,
        isDicomSelected: this.isDicomSelected,
        dicomSelectedName: this.dicomSelectedName,
        patientName: this.patientName,
        patientAge: this.patientAge,
        patientGender: this.patientGender,
        patientCategory: this.patientCategory,
        lhiSetting: this.lhiSetting,
        spirometryStatus: this.spirometryStatus,
        selectedRiskFactors: [...this.selectedRiskFactors],
        selectedSymptoms: [...this.selectedSymptoms],
        currentLang: this.currentLang,
        autoResume: true,
        savedAt: Date.now(),
      });

      const signedIn = await this.openAuthModal('analyze', 'login');
      if (signedIn) {
        await this.pendingAnalysis.clearPendingAnalysis();
        return true;
      }
      this.pendingAnalysis.markAutoResumeDisabled();
      return false;
    } finally {
      this.isAuthenticating = false;
    }
  }

  async analyzeImage() {
    if (!this.payloadBase64 || this.isValidating) return;

    const authed = await this.ensureSignedInForAnalyze();
    if (!authed) return;

    this.isValidating = true;
    this.currentStep = 'validating';
    this.analysisPhase = 1;
    this.validationStatus = 'loading';

    try {
      const valRes = await lastValueFrom(
        this.upload.validateXray({ image: this.payloadBase64 })
      );

      if (!valRes?.is_xray) {
        this.validationStatus = 'invalid';
        this.presentToast(
          this.t(
            'Fail yang dimuat naik bukan imej X-Ray Dada (CXR) yang sah. Sila muat naik imej CXR yang jelas.',
            'The uploaded file does not appear to be a valid Chest X-Ray (CXR). Please upload a clear chest radiograph.'
          )
        );
        this.currentStep = '';
        this.analysisPhase = 0;
        this.isValidating = false;
        return;
      }

      this.validationStatus = 'valid';
      this.currentStep = 'analyzing';
      this.analysisPhase = 2;

      // Kunci Sesi Inferens: Cipta ID sesi unik & kosongkan state lama supaya tiada kebocoran data (state leak)
      const currentSessionId = ++this.inferenceSessionId;
      this.isInferenceLocked = false;
      this.failSafeDiscrepancyReason = null;
      this.generatedReportHtml = null;
      this.isReportLocked = false;
      this.pendingReportToken = null;

      this.imageService.sendImage({
        image: this.payloadBase64,
        patient_name: this.patientName.trim() || this.t('Tidak Dinyatakan', 'Not Provided'),
        patient_age: this.patientAge.trim() || '—',
        patient_gender: this.patientGender || '—',
        patient_category: this.patientCategory || 'Contact Tracing',
        lhi_setting: this.lhiSetting,
        risk_factors: this.selectedRiskFactors,
        symptoms: this.selectedSymptoms,
        spirometry_status: this.spirometryStatus,
        lang: this.currentLang,
      }).subscribe(
        async (res: AnalyzeResponse) => {
          // Abaikan respons jika pengguna telah memulakan sesi saringan baharu (Race Condition Guard)
          if (currentSessionId !== this.inferenceSessionId) {
            return;
          }

          this.analysisLang = res.lang || this.currentLang;
          this.tbProbability = +Number(res.probability || 0).toFixed(1);
          const sv2: any = res.spectra_v2 || {};
          this.neuralTbPct = +(
            sv2.neural_tb_pct != null
              ? Number(sv2.neural_tb_pct)
              : Number(sv2.supported_classes_pct?.['TB_ACT_INFILTRATE'] ?? res.probability ?? 0)
          ).toFixed(1);
          this.topClassEn = sv2.top_class_en || res.headline_en || res.diagnosis || '';
          this.topClassMs = sv2.top_class_ms || res.headline_ms || res.diagnosis || '';
          this.topClassPct = sv2.top_class_pct != null ? +Number(sv2.top_class_pct).toFixed(1) : this.tbProbability;
          this.patientDetailsDirty = false;
          this.diagnosisLabel = res.diagnosis || '';
          this.headlineEn = res.headline_en || res.diagnosis || '';
          this.headlineMs = res.headline_ms || res.diagnosis || '';
          this.headlineSubnoteEn = res.headline_subnote_en || sv2.headline_subnote_en || '';
          this.headlineSubnoteMs = res.headline_subnote_ms || sv2.headline_subnote_ms || '';
          this.headlinePriorityTier = res.headline_priority_tier ?? sv2.headline_priority_tier ?? null;
          this.headlinePrioritySubtier = res.headline_priority_subtier || sv2.headline_priority_subtier || '';
          this.reportRefId = res.ref_id || '';
          this.schemaVersion = res.schema_version || 'spectra-v2.6.5';
          this.modelVersion = res.model_version || 'SPECTRA-LHI v2.6.5 (RAD-DINO ViT-B/14 518px)';
          this.generatedReportHtml = res.report || null;
          this.isReportLocked = Boolean(res.report_locked && !res.report);
          this.pendingReportToken = res.report_token || null;
          this.annotatedImageDataUrl = res.annotated_image || null;
          this.cleanOriginalImageUrl = res.original_image || this.imageDataUrl || null;
          this.xrayViewMode = 'ai';
          this.showAnnotatedView = true;
          this.resetXrayOptics();
          this.detectedZones = Object.freeze([...(res.detected_zones || [])]) as any;
          this.detailScores = res.detail_scores ? Object.freeze({ ...res.detail_scores }) : null;
          this.calibrationBayes = res.calibration_bayes ? Object.freeze({ ...res.calibration_bayes }) : null;
          this.spectraV2 = res.spectra_v2 ? Object.freeze({ ...res.spectra_v2 }) : null;
          this.qualityAssessment = res.quality_assessment ? Object.freeze({ ...res.quality_assessment }) : null;
          this.lhiTriage = res.lhi_triage ? Object.freeze({ ...res.lhi_triage }) : null;
          this.safetyBanners = Object.freeze([...(res.safety_banners || res.spectra_v2?.safety_banners || [])]) as any;
          this.triggeredRules = Object.freeze([...(res.triggered_rules || res.spectra_v2?.triggered_rules || [])]) as any;
          this.isInferenceLocked = true;

          // Segerakkan bahasa jika pengguna menukar pill sewaktu analisis sedang berjalan
          if (this.currentLang !== this.analysisLang) {
            this.applyLanguageChange(this.currentLang);
          }

          const failSafe = this.evaluateClinicalFailSafe();
          this.failSafeDiscrepancyReason = failSafe.reason;

          this.circleKey = false;
          setTimeout(() => (this.circleKey = true), 0);

          this.showResults = true;
          this.isValidating = false;
          this.currentStep = '';
          this.analysisPhase = 0;
          this.scrollToTopSmooth();
          this.isLoadingRecommendation = true;
          try {
            this.generatedRecommendation = await this.getDynamicRecommendation(
              this.tbProbability
            );
          } catch {
            this.generatedRecommendation = this.getFallbackRecommendation(
              this.tbProbability
            );
          } finally {
            this.isLoadingRecommendation = false;
          }
        },
        (err: any) => {
          console.error('Ralat semasa analisis diagnosis:', err);
          this.isValidating = false;
          this.currentStep = '';
          this.analysisPhase = 0;
          const st = Number(err?.status || 0);
          if (st === 401) {
            void this.authService.logout();
            this.presentToast(
              this.t(
                'Sila log masuk menggunakan akaun Google untuk meneruskan analisis X-Ray AI.',
                'Please sign in with your Google account to run AI X-Ray analysis.'
              )
            );
            return;
          }
          let errText = this.t(
            'Ralat semasa menganalisis imej X-Ray Dada.',
            'An error occurred while analysing the Chest X-Ray image.'
          );
          if (st === 413) {
            errText = this.t('Saiz fail terlalu besar (had maksimum pelayan 75 MB).', 'File payload exceeds the 75 MB upload limit.');
          } else if (st === 415 || st === 422) {
            errText = err?.error?.error || this.t('Format fail imej atau DICOM tidak sah / rosak.', 'Invalid or unreadable image / DICOM format.');
          } else if (st === 503 || st === 504 || err?.name === 'TimeoutError') {
            errText = this.t('Pelayan AI sibuk atau tamat masa (90s). Sila cuba sebentar lagi.', 'AI server busy or timed out (90s). Please retry shortly.');
          } else if (err?.error?.error) {
            errText = String(err.error.error);
          }
          this.errorMsg = errText;
          this.presentToast(errText);
        }
      );
    } catch (err) {
      this.presentToast(
        this.t(
          'Ralat semasa mengesahkan imej CXR. Pastikan pelayan pengesahan sedang aktif.',
          'Error verifying the CXR image. Please ensure the validation service is running.'
        )
      );
      this.isValidating = false;
      this.currentStep = '';
      this.analysisPhase = 0;
    }
  }

  getFixedProbability(): number {
    return +this.tbProbability.toFixed(1);
  }

  getDisplayedProbability(): string {
    return this.tbProbability < 0.1 ? '< 0.1' : `${this.tbProbability.toFixed(1)}`;
  }

  resetImage() {
    this.inferenceSessionId++;
    this.isInferenceLocked = false;
    this.failSafeDiscrepancyReason = null;
    this.selectedFile = undefined;
    this.payloadBase64 = undefined;
    this.isDicomSelected = false;
    this.dicomSelectedName = undefined;

    this.imageDataUrl = null;
    this.annotatedImageDataUrl = null;
    this.cleanOriginalImageUrl = null;
    this.xrayViewMode = 'ai';
    this.showAnnotatedView = true;
    this.resetXrayOptics();
    this.detectedZones = [];
    this.detailScores = null;
    this.calibrationBayes = null;
    this.spectraV2 = null;
    this.schemaVersion = '';
    this.modelVersion = '';
    this.headlineEn = '';
    this.headlineMs = '';
    this.headlineSubnoteEn = '';
    this.headlineSubnoteMs = '';
    this.headlinePriorityTier = null;
    this.headlinePrioritySubtier = '';
    this.reportRefId = '';
    this.qualityAssessment = null;
    this.lhiTriage = null;
    this.safetyBanners = [];
    this.triggeredRules = [];

    this.hasSelectedImage = false;
    this.errorMsg = undefined;
    this.generatedReportHtml = null;
    this.isReportLocked = false;
    this.pendingReportToken = null;
    void this.pendingAnalysis.clearPendingAnalysis();
    this.scrollToTopSmooth();
  }

  resetPage() {
    this.resetImage();
    this.patientName = '';
    this.patientAge = '';
    this.patientGender = '—';
    this.patientCategory = 'Contact Tracing';
    this.lhiSetting = 'Health Facility (Klinik Kesihatan / Hospital / NHSI)';
    this.spirometryStatus = 'Belum Dilakukan (Saringan Disyorkan)';
    this.selectedRiskFactors = [];
    this.selectedSymptoms = [];
    this.showAdvancedLhiForm = false;
    this.activeResultTab = 'metrics';
    this.tbProbability = 0;
    this.neuralTbPct = 0;
    this.topClassEn = '';
    this.topClassMs = '';
    this.topClassPct = 0;
    this.patientDetailsDirty = false;
    this.diagnosisLabel = '';
    this.headlineEn = '';
    this.headlineMs = '';
    this.headlineSubnoteEn = '';
    this.headlineSubnoteMs = '';
    this.headlinePriorityTier = null;
    this.headlinePrioritySubtier = '';
    this.reportRefId = '';
    this.failSafeDiscrepancyReason = null;
    this.detailScores = null;
    this.calibrationBayes = null;
    this.spectraV2 = null;
    this.schemaVersion = '';
    this.modelVersion = '';
    this.detectedZones = [];
    this.qualityAssessment = null;
    this.lhiTriage = null;
    this.showResults = false;
    this.generatedRecommendation = '';
    this.validationStatus = 'idle';
    this.currentStep = '';
    this.analysisPhase = 0;

    this.chatContext.setDiagnosisContext({ probability: 0 });
    this.chatState.clear();
  }

  toggleRiskFactor(rf: string): void {
    const idx = this.selectedRiskFactors.indexOf(rf);
    if (idx >= 0) {
      this.selectedRiskFactors.splice(idx, 1);
    } else {
      this.selectedRiskFactors.push(rf);
    }
  }

  isRiskFactorSelected(rf: string): boolean {
    return this.selectedRiskFactors.includes(rf);
  }

  toggleSymptom(sym: string): void {
    const idx = this.selectedSymptoms.indexOf(sym);
    if (idx >= 0) {
      this.selectedSymptoms.splice(idx, 1);
    } else {
      this.selectedSymptoms.push(sym);
    }
  }

  isSymptomSelected(sym: string): boolean {
    return this.selectedSymptoms.includes(sym);
  }

  getGaugeTitle(): string {
    return this.tbProbability < 0.1 && this.tbProbability > 0
      ? '< 0.1'
      : `${this.tbProbability.toFixed(1)}`;
  }

  getGaugeSubtitle(): string {
    if (this.isV26Engine()) {
      if (
        this.headlinePriorityTier === 1 ||
        this.headlinePriorityTier === 3 ||
        this.headlinePrioritySubtier === 'nontb_high'
      ) {
        const clsName = this.currentLang === 'en' ? (this.topClassEn || 'Non-TB Thoracic Signal') : (this.topClassMs || 'Isyarat Toraks Bukan TB');
        return `${clsName} · ${this.t('TB:', 'TB:')} ${this.neuralTbPct.toFixed(1)}%`;
      }
      return this.t(
        `Skor TB Dikalibrasi (Suhu): ${this.neuralTbPct.toFixed(1)}%`,
        `Calibrated TB (Temp): ${this.neuralTbPct.toFixed(1)}%`
      );
    }
    return this.t('Kebarangkalian TB AI', 'AI TB Triage Prob.');
  }

  getMetricScore(key: string): string {
    if (this.isV26Engine() && key === 'fibrosis') {
      const fib = this.detailScores?.['fibrosis'];
      const ild = this.spectraV2?.supported_classes_pct?.['ILD_RETICULAR'];
      const nums = [fib, ild].filter((v): v is number => v != null && !Number.isNaN(v));
      if (nums.length > 0) return `${Math.max(...nums).toFixed(1)}%`;
    }
    const val = this.detailScores?.[key];
    if (this.isV26Engine() && key === 'cavitation' && val == null) {
      return this.t('Tidak Dinilai (v2.6)', 'Not Evaluated (v2.6)');
    }
    return val != null ? `${val.toFixed(1)}%` : '—';
  }

  getMetricNumeric(key: string): number {
    if (this.isV26Engine() && key === 'fibrosis') {
      const fib = this.detailScores?.['fibrosis'];
      const ild = this.spectraV2?.supported_classes_pct?.['ILD_RETICULAR'];
      const nums = [fib, ild].filter((v): v is number => v != null && !Number.isNaN(v));
      if (nums.length > 0) return Math.max(0, Math.min(100, Math.max(...nums)));
    }
    const val = this.detailScores?.[key];
    return val != null ? Math.max(0, Math.min(100, val)) : 0;
  }

  getMetricStatusLabel(key: string): string {
    const val = this.getMetricNumeric(key);
    if (this.isV26Engine() && key === 'cavitation' && this.detailScores?.[key] == null) {
      return this.t('Ditinggalkan (v2.6)', 'Withheld (v2.6)');
    }
    if (val >= 45) return this.t('Tinggi', 'High');
    if (val >= 15) return this.t('Sederhana', 'Moderate');
    return this.t('Rendah / Tiada', 'Low / Minimal');
  }

  getMetricStatusClass(key: string): string {
    if (this.isV26Engine() && key === 'cavitation' && this.detailScores?.[key] == null) {
      return 'metric-clear';
    }
    const val = this.getMetricNumeric(key);
    if (val >= 45) return 'metric-high';
    if (val >= 15) return 'metric-mod';
    return 'metric-clear';
  }

  getV26AdditionalChips(): Array<{ label: string; pct: number; high: boolean }> {
    const sup = this.spectraV2?.supported_classes_pct;
    if (!this.isV26Engine() || !sup) return [];
    const items: Array<{ label: string; pct: number; high: boolean }> = [
      { label: this.t('Pneumotoraks (PTX)', 'Pneumothorax (PTX)'), pct: Number(sup['CRIT_PNEUMOTHORAX'] ?? 0), high: Number(sup['CRIT_PNEUMOTHORAX'] ?? 0) >= 40 },
      { label: this.t('Ketulan / Massa', 'Lung Mass'), pct: Number(sup['CA_MASS'] ?? 0), high: Number(sup['CA_MASS'] ?? 0) >= 40 },
      { label: this.t('Kardiomegali', 'Cardiomegaly'), pct: Number(sup['CARDIO_CARDIOMEGALY'] ?? 0), high: Number(sup['CARDIO_CARDIOMEGALY'] ?? 0) >= 50 },
      { label: this.t('Hiperinflasi (COPD)', 'Hyperinflation'), pct: Number(sup['AIR_HYPERINFLATION'] ?? 0), high: Number(sup['AIR_HYPERINFLATION'] ?? 0) >= 40 },
    ];
    return items.filter((x) => !Number.isNaN(x.pct));
  }

  isLdctRecommended(): boolean {
    if (this.lhiTriage) return this.lhiTriage.ldct_recommended;
    const nod = this.detailScores?.['nodules'] ?? 0;
    const hasLungCaRisk = this.selectedRiskFactors.some((r) =>
      /merokok|pekerjaan|smok|occupational|45|kanser|cancer/i.test(r)
    );
    return nod >= 35 || (this.tbProbability > 50 && hasLungCaRisk);
  }

  isSpirometryRecommended(): boolean {
    if (this.lhiTriage) return this.lhiTriage.spirometry_recommended;
    return (
      this.isHyperinflationFlagged() ||
      /belum|not performed|obstruk|obstructive/i.test(this.spirometryStatus) ||
      this.selectedRiskFactors.some((r) => /merokok|vape|pekerjaan|smok|occupational|852/i.test(r))
    );
  }

  getLhiStage1Text(): string {
    if (this.lhiTriage?.stage1 && this.currentLang === this.analysisLang) {
      return this.lhiTriage.stage1;
    }
    const loc = this.displaySettingLabel(this.lhiSetting);
    return this.t(
      `Lokasi Saringan (${loc}): Saringan X-Ray Dada AI & ujian Spirometri (Tier 1), khidmat berhenti merokok (Akta 852 / mQuit), serta vaksinasi golongan berisiko (Influenza, Pneumococcal, RSV — sasaran 95%).`,
      `Care Setting (${loc}): Integrated AI-assisted CXR & Tier 1 Spirometry screening, tobacco cessation (Act 852 / mQuit), and high-risk adult immunisation (Influenza, Pneumococcal, RSV — 95% target).`
    );
  }

  getLhiStage2Text(): string {
    if (this.lhiTriage?.stage2 && this.currentLang === this.analysisLang) {
      return this.lhiTriage.stage2;
    }
    if (this.tbProbability > 70) {
      return this.t(
        'Ujian pengesahan pantas Tier 3 (GeneXpert MTB/RIF, TB-LAMP, IGRA), ujian kahak AFB x3, ujian Spirometri selepas stabil, serta pendaftaran dalam National Lung Health Registry.',
        'Tier 3 rapid molecular testing (GeneXpert MTB/RIF, TB-LAMP, IGRA), Sputum AFB ×3, baseline Tier 1 Spirometry once non-infectious, and logging into the National Lung Health Registry.'
      );
    }
    if (this.tbProbability > 30) {
      return this.t(
        'Pertimbangkan ujian pengesahan Tier 3 (GeneXpert MTB/RIF, TB-LAMP, IGRA), ujian kahak AFB x3, ujian fungsi paru-paru (Spirometri / FeNO), serta rekod ke National Lung Health Registry.',
        'Consider Tier 3 rapid molecular assays (GeneXpert MTB/RIF, TB-LAMP, IGRA), Sputum AFB ×3, pulmonary function testing (Spirometry / FeNO), and National Lung Health Registry entry.'
      );
    }
    if (this.isHyperinflationFlagged() || this.isNonTbSafetyNetTriggered()) {
      return this.t(
        'Jalankan ujian fungsi paru-paru Spirometri (Tier 1) bagi menilai saluran udara / COPD, semakan klinikal Pegawai Perubatan terhadap perubahan bukan-TB, serta daftarkan ke National Lung Health Registry.',
        'Perform Tier 1 Spirometry to evaluate airway obstruction / COPD, obtain Medical Officer clinical review for non-TB radiographic changes, and log into the National Lung Health Registry.'
      );
    }
    return this.t(
      'Rekodkan keputusan saringan ke National Lung Health Registry, tawarkan Spirometri asas jika berisiko, serta jalankan saringan LTBI (IGRA / Mantoux) bagi kontak rapat TB.',
      'Record screening findings in the National Lung Health Registry, offer baseline Tier 1 Spirometry if at risk, and perform LTBI screening (IGRA / Mantoux) for close TB contacts.'
    );
  }

  getLhiStage3Text(): string {
    if (this.lhiTriage?.stage3 && this.currentLang === this.analysisLang) {
      return this.lhiTriage.stage3;
    }
    if (this.tbProbability > 70) {
      return this.t(
        'Rujukan segera Pegawai Perubatan / Pakar Respiratori: mulakan rawatan anti-TB (DOT atau VOT), pertimbangkan imbasan Low-Dose CT (LDCT) jika terdapat nodul/ketulan, dan semak kelayakan Program OTA & PFET.',
        'Urgent Medical Officer / Respiratory escalation: initiate guideline-directed TB therapy (DOT or VOT), consider Low-Dose CT (LDCT) if nodular/mass lesions warrant malignancy downstaging (Stage 1–2), and assess OTA Program & PFET eligibility.'
      );
    }
    if (this.tbProbability > 30 || this.isNonTbSafetyNetTriggered() || this.isHyperinflationFlagged()) {
      return this.t(
        'Semakan klinikal Pegawai Perubatan (MO): pertimbangkan Low-Dose CT (LDCT) jika ada nodul/ketulan/parut bukan-TB berterusan, optimumkan terapi penyedut COPD/asma berasaskan Spirometri, & pemulihan pernafasan jika perlu.',
        'MO clinical correlation: consider Low-Dose CT (LDCT) for persistent nodules/mass/non-TB changes, optimise Spirometry-guided COPD/Asthma inhaler therapy, & offer Pulmonary Rehabilitation.'
      );
    }
    if (this.isQaSuboptimal() || this.hasHighRiskProfile()) {
      return this.t(
        'Semakan klinikal Pegawai Perubatan (MO) tetap disyorkan (kualiti filem suboptimum / faktor risiko aktif), ulang CXR atau ujian fungsi paru-paru jika perlu, serta sokongan berhenti merokok (Akta 852).',
        'Clinical Medical Officer (MO) correlation remains advised (suboptimal film quality / active risk factors), repeat CXR or lung function testing if indicated, alongside Act 852 cessation support.'
      );
    }
    return this.t(
      'Pemantauan berkala di Klinik Kesihatan / saringan NHSI, sokongan berhenti merokok (Akta 852), dan rujuk segera sekiranya bergejala.',
      'Continue routine primary care surveillance (NHSI / Klinik Kesihatan), reinforce risk-factor prevention (Act 852 cessation), and advise prompt review if symptoms develop.'
    );
  }

  isEffusionDominant(): boolean {
    if (this.headlinePriorityTier === 1) return false;
    const ptx = this.spectraV2?.supported_classes_pct?.['CRIT_PNEUMOTHORAX'] ?? 0;
    if (ptx >= this.getPneumoBannerThresholdPct()) return false;
    if (this.spectraV2?.primary_risk_driver === 'non_tb_effusion') {
      return true;
    }
    const eff = this.detailScores?.['effusion'] ?? 0;
    const cav = this.detailScores?.['cavitation'] ?? 0;
    const nod = this.detailScores?.['nodules'] ?? 0;
    const effMin = this.isV26Engine() ? 40 : 35;
    const nodMax = this.isV26Engine() ? 35 : 25;
    return eff >= effMin && cav < 50 && nod < nodMax && (this.isV26Engine() || this.tbProbability > 30);
  }

  getProbabilityDescription(): string {
    const ptx = this.spectraV2?.supported_classes_pct?.['CRIT_PNEUMOTHORAX'] ?? 0;
    const ptxThr = this.getPneumoBannerThresholdPct();
    const spn = this.spectraV2?.supported_classes_pct?.['CA_SPN_NODULE'] ?? 0;
    const mass = this.spectraV2?.supported_classes_pct?.['CA_MASS'] ?? 0;

    if (ptx >= ptxThr) {
      return this.t(
        `AMARAN KECEMASAN [BS-1] (Pneumotoraks ${ptx.toFixed(1)}%): Dikesan tanda kecemasan pada ruang pleura. Sila dapatkan semakan segera Pegawai Perubatan (MO) sekarang.`,
        `EMERGENCY ALERT [BS-1] (Pneumothorax ${ptx.toFixed(1)}%): Acute pleural abnormality suspected. Obtain immediate bedside Medical Officer (MO) assessment.`
      );
    }
    if (this.isV26Engine()) {
      const tbNeural = this.neuralTbPct;
      if (this.headlinePriorityTier === 2 || tbNeural >= 50) {
        return this.t(
          `Risiko tinggi Tibi Paru-paru (PTB) aktif disyaki (Skor TB ${tbNeural.toFixed(1)}%). Rujuk segera Pegawai Perubatan (MO) untuk ujian Kahak AFB x3 & GeneXpert MTB/RIF.`,
          `High-risk active Pulmonary TB suspected (TB score ${tbNeural.toFixed(1)}%). Refer urgently to a Medical Officer (MO) for Sputum AFB ×3 & GeneXpert MTB/RIF.`
        );
      }
      if (this.headlinePriorityTier === 3 || this.headlinePrioritySubtier === 'nontb_high') {
        const tbNoteMs = this.headlinePriorityTier === 3 ? ` berserta Isyarat TB Sempadan (${tbNeural.toFixed(1)}% >= 3.6%)` : ` (TB Dikalibrasi ${tbNeural.toFixed(1)}%)`;
        const tbNoteEn = this.headlinePriorityTier === 3 ? ` alongside a Borderline TB Signal (${tbNeural.toFixed(1)}% >= 3.6% floor)` : ` (Calibrated TB ${tbNeural.toFixed(1)}%)`;
        return this.t(
          `Kelainan toraks bukan-TB dominan dikesan (${this.topClassMs || this.diagnosisLabel})${tbNoteMs}. Utamakan siasatan kelainan bukan-TB (LDCT / pneumonia / ultrasound) serta korelasi klinikal MO untuk menyingkirkan PTB serentak.`,
          `Dominant non-TB thoracic finding detected (${this.topClassEn || this.diagnosisLabel})${tbNoteEn}. Prioritise targeted non-TB workup (LDCT / pneumonia / ultrasound) alongside clinical correlation to exclude coexisting PTB.`
        );
      }
      if (this.headlinePriorityTier === 4 || this.spectraV2?.tb_flag || tbNeural >= 3.6) {
        return this.t(
          `Saringan TB sempadan / tidak pasti (${tbNeural.toFixed(1)}% >= ambang sensitif 3.6%). Padankan dengan gejala klinikal pesakit dan dapatkan semakan Pegawai Perubatan (MO) sebelum ujian Kahak AFB / GeneXpert.`,
          `Indeterminate / Borderline TB triage (${tbNeural.toFixed(1)}% >= 3.6% floor). Correlate clinically and obtain Medical Officer (MO) review prior to targeted Sputum AFB / GeneXpert testing.`
        );
      }
    }

    if (this.isEffusionDominant()) {
      return this.t(
        'Tanda cecair pleura / Efusi Pleura ketara dikesan. Rujuk segera Pegawai Perubatan (MO) untuk ultrasound pleura bagi membezakan jangkitan bakteria (Parapneumonic) atau TB Pleuritis.',
        'Significant pleural effusion / basal opacity detected. Refer urgently to a Medical Officer (MO) for bedside pleural ultrasound and differentiation of parapneumonic vs tuberculous pleurisy.'
      );
    }
    if (this.tbProbability > 70) {
      return this.t(
        'Risiko tinggi Tibi Paru-paru (PTB) aktif dikesan pada imej X-Ray. Rujuk segera Pegawai Perubatan (MO) untuk pemeriksaan klinikal dan ujian pengesahan kahak.',
        'High probability of active Pulmonary TB detected across lung parenchyma. Refer urgently to a Medical Officer (MO) for clinical evaluation and microbiological confirmation.'
      );
    } else if (this.tbProbability > 30) {
      return this.t(
        'Terdapat tompokan atau perubahan sederhana pada paru-paru. Padankan dengan gejala pesakit dan pertimbangkan ujian kahak AFB atau GeneXpert MTB/RIF.',
        'Indeterminate or moderate parenchymal changes detected. Correlate clinically with symptoms and consider Sputum AFB, GeneXpert MTB/RIF, or interval follow-up CXR.'
      );
    } else if (this.isNonTbSafetyNetTriggered()) {
      const fib = this.spectraV2?.supported_classes_pct?.['TB_INACT_FIBROSIS'] ?? 0;
      const hyper = this.spectraV2?.supported_classes_pct?.['AIR_HYPERINFLATION'] ?? 0;
      const flagsMs: string[] = [];
      const flagsEn: string[] = [];
      if (fib >= 35) {
        flagsMs.push(`Fibrosis/Parut (${fib.toFixed(1)}%)`);
        flagsEn.push(`Fibrosis/Scarring (${fib.toFixed(1)}%)`);
      }
      if (mass >= 20) {
        flagsMs.push(`Ketulan (${mass.toFixed(1)}%)`);
        flagsEn.push(`Mass (${mass.toFixed(1)}%)`);
      }
      if (spn >= 22) {
        flagsMs.push(`Nodul SPN (${spn.toFixed(1)}%)`);
        flagsEn.push(`SPN Nodule (${spn.toFixed(1)}%)`);
      }
      if (ptx >= 25) {
        flagsMs.push(`Pneumotoraks (${ptx.toFixed(1)}%)`);
        flagsEn.push(`Pneumothorax (${ptx.toFixed(1)}%)`);
      }
      if (hyper >= 15 && this.isHyperinflationFlagged()) {
        flagsMs.push(`Hiperinflasi/COPD (${hyper.toFixed(1)}%)`);
        flagsEn.push(`Hyperinflation/COPD (${hyper.toFixed(1)}%)`);
      }
      const listMs = flagsMs.length ? flagsMs.join(', ') : `SPN ${spn.toFixed(1)}% / Ketulan ${mass.toFixed(1)}%`;
      const listEn = flagsEn.length ? flagsEn.join(', ') : `SPN ${spn.toFixed(1)}% / Mass ${mass.toFixed(1)}%`;
      return this.t(
        `Risiko TB aktif rendah, namun SPECTRA-LHI v2 mengesan perubahan radiologi bukan-TB ketara (${listMs}). Semakan klinikal Pegawai Perubatan (MO), penilaian LDCT mengikut LHI 2025–2030, atau ulangan CXR amat disyorkan.`,
        `Low AI TB probability, but SPECTRA-LHI v2 flagged significant non-TB radiographic changes (${listEn}). Mandatory Medical Officer (MO) evaluation, interval CXR, or LHI 2025–2030 LDCT workup is advised.`
      );
    } else if (this.isHyperinflationFlagged()) {
      const hyper = this.spectraV2?.supported_classes_pct?.['AIR_HYPERINFLATION'] ?? 0;
      return this.t(
        `Tiada tanda TB aktif dikesan, namun dikesan isyarat Hiperinflasi / Paru-paru Mengembang (${hyper.toFixed(1)}%) yang serasi dengan perubahan saluran udara atau COPD. Disyorkan ujian Spirometri (Tier 1) serta semakan Pegawai Perubatan (MO).`,
        `No active TB infiltrate detected, however pulmonary hyperinflation (${hyper.toFixed(1)}%) compatible with airway disease / COPD was flagged. Tier 1 Spirometry and Medical Officer (MO) clinical review are advised.`
      );
    } else if (this.isQaSuboptimal()) {
      return this.t(
        'Skor TB AI rendah dalam imbasan ini, namun kualiti teknikal imej adalah Suboptimum (artifak / penanda anatomi terhalang). Semakan Pegawai Perubatan (MO) dan pertimbangan ulangan filem CXR tetap diperlukan sebelum menolak kelainan klinikal.',
        'Low AI TB probability in this scan, however technical image quality is Suboptimal (artifact / obscured landmark). Formal Medical Officer (MO) review and consideration of a repeat CXR remain necessary before excluding pathology.'
      );
    } else {
      return this.t(
        'Tiada tanda Tibi Paru-paru aktif dikesan dalam skop saringan AI. Semakan Pegawai Perubatan (MO) tetap diperlukan bagi mengesahkan saiz jantung (CTR), mediastinum dan struktur tulang dada.',
        'No active TB parenchymal infiltrate detected within AI triage scope. Formal Medical Officer review of the cardiothoracic ratio (CTR), mediastinum, and bony thorax remains mandatory.'
      );
    }
  }

  cleanRecommendation(text: string): string {
    return text
      .replace(/ImageLayout.*$/gi, '')
      .replace(/^(Cadangan|Jawapan|Recommendation|Answer):?\s*/gi, '')
      .replace(/\*\*/g, '')
      .trim();
  }

  async getDynamicRecommendation(prob: number): Promise<string> {
    const eff = this.detailScores?.['effusion'] ?? 0;
    const nod = this.detailScores?.['nodules'] ?? 0;

    let question: string;
    if (this.currentLang === 'en') {
      const riskTier =
        prob > 70
          ? 'HIGH RISK (High probability of active PTB — urgent MO referral, Sputum AFB x3 & GeneXpert MTB/RIF)'
          : prob > 30
            ? 'MODERATE RISK (Indeterminate/moderate CXR abnormality — correlate clinically & consider Sputum AFB / GeneXpert or repeat CXR)'
            : 'LOW RISK (Low AI probability of active TB — routine surveillance)';
      const extraEn: string[] = [];
      if (this.isV26Engine()) {
        const ptxEn = this.spectraV2?.supported_classes_pct?.['CRIT_PNEUMOTHORAX'] ?? 0;
        if (this.headlinePriorityTier === 1 || ptxEn >= this.getPneumoBannerThresholdPct()) {
          extraEn.push(`CRITICAL EMERGENCY [BS-1]: Acute Pneumothorax (${ptxEn.toFixed(1)}%). Emphasise urgent bedside MO assessment and strict spirometry contraindication.`);
        } else if (this.headlinePriorityTier === 3) {
          extraEn.push(`PRIMARY NON-TB FINDING: ${this.topClassEn || this.diagnosisLabel} (${this.topClassPct.toFixed(1)}%), calibrated TB ${this.neuralTbPct.toFixed(1)}%.`);
        } else if (this.headlinePriorityTier === 4 || this.spectraV2?.tb_flag) {
          extraEn.push(`SENSITIVE TB SCREEN POSITIVE: Calibrated TB ${this.neuralTbPct.toFixed(1)}% (>=3.6% threshold).`);
        }
      }
      if (this.isEffusionDominant()) {
        extraEn.push(
          `CLINICAL PRIORITY: Dominant Pleural Effusion / Basal Opacity (${eff.toFixed(1)}%). Highlight urgent MO assessment & pleural ultrasound.`
        );
      }
      if (nod >= 35 || this.isLdctRecommended()) {
        extraEn.push(`Elevated Nodule/LHI score (${nod.toFixed(1)}%) supports considering Low-Dose CT (LDCT).`);
      }
      question = `
You are an MOH Clinical Assistant. Based on the Chest Radiograph (CXR), AI TB Triage Probability is ${prob.toFixed(1)}% (${riskTier}).${extraEn.length ? '\n' + extraEn.join(' ') : ''}

Provide ONLY one concise clinical sentence in Medical English (using standard clinical terms: Sputum AFB, GeneXpert MTB/RIF, CXR, Medical Officer, Pleural Ultrasound, LDCT) — one sentence only, with no headings or prefix.
`;
    } else {
      const riskTier =
        prob > 70
          ? 'RISIKO TINGGI (Kebarangkalian Tinggi PTB — rujukan segera Pegawai Perubatan, Kahak AFB x3 & GeneXpert MTB/RIF)'
          : prob > 30
            ? 'RISIKO SEDERHANA (Kelainan CXR sederhana — padankan dengan gejala & pertimbang ujian Kahak AFB / GeneXpert atau ulang CXR)'
            : 'RISIKO RENDAH (Tiada tanda TB aktif dalam skop AI — pantau rutin)';
      const extraFindings: string[] = [];
      if (this.isV26Engine()) {
        const ptxMs = this.spectraV2?.supported_classes_pct?.['CRIT_PNEUMOTHORAX'] ?? 0;
        if (this.headlinePriorityTier === 1 || ptxMs >= this.getPneumoBannerThresholdPct()) {
          extraFindings.push(`KECEMASAN KRITIKAL [BS-1]: Pneumotoraks (${ptxMs.toFixed(1)}%). Tekankan semakan segera MO dan JANGAN lakukan spirometri.`);
        } else if (this.headlinePriorityTier === 3) {
          extraFindings.push(`KELAINAN UTAMA BUKAN-TB: ${this.topClassMs || this.diagnosisLabel} (${this.topClassPct.toFixed(1)}%), skor TB berkalibrasi ${this.neuralTbPct.toFixed(1)}%.`);
        } else if (this.headlinePriorityTier === 4 || this.spectraV2?.tb_flag) {
          extraFindings.push(`SARINGAN TB SENSITIF POSITIF: Skor TB berkalibrasi ${this.neuralTbPct.toFixed(1)}% (melepasi ambang 3.6%).`);
        }
      }
      if (this.isEffusionDominant()) {
        extraFindings.push(
          `KEUTAMAAN KLINIKAL: Efusi Pleura / Cecair Pleura dominan (${eff.toFixed(1)}%). Tekankan semakan segera Pegawai Perubatan & ultrasound pleura untuk membezakan punca Parapneumonic atau TB Pleuritis.`
        );
      } else if (eff >= 35) {
        extraFindings.push(`Sub-skor Efusi Pleura meningkat (${eff.toFixed(1)}%); pastikan penilaian cecair pleura turut disebut.`);
      }
      if (nod >= 35 || this.isLdctRecommended()) {
        extraFindings.push(`Sub-skor Nodul / faktor risiko LHI (${nod.toFixed(1)}%) menyokong pertimbangan imbasan Low-Dose CT (LDCT) mengikut LHI Malaysia 2025–2030.`);
      }
      question = `
Anda ialah Pegawai Perubatan / Pembantu Klinikal KKM. Berdasarkan analisis X-Ray Dada (CXR), Skor Kebarangkalian Tibi ialah ${prob.toFixed(
        1
      )}% (${riskTier}).${extraFindings.length ? '\n' + extraFindings.join(' ') : ''}

Berikan HANYA satu **ayat pendek dalam Bahasa Melayu rasmi standard KKM (boleh guna istilah perubatan biasa seperti Kahak AFB, GeneXpert MTB/RIF, CXR, Pegawai Perubatan, Ultrasound Pleura, LDCT)** yang selari sepenuhnya dengan kategori risiko serta sub-skor sebenar tersebut.

Jawapan anda mestilah:
- **Ringkas** (satu baris sahaja).
- Tidak mengandungi tajuk, label, atau penjelasan panjang.
- Tidak menyertakan frasa seperti "Jawapan:" atau "Cadangan:".
`;
    }

    try {
      const markdown = await this.chatService.askRecommendation(
        question,
        {
          probability: Math.max(0, Math.min(1, prob / 100)),
          diagnosis: this.diagnosisLabel || undefined,
          modelVersion: this.modelVersion || undefined,
          detailScores: this.detailScores ?? undefined,
          detectedZones: this.detectedZones,
          calibrationBayes: this.calibrationBayes,
          spectraV2: this.spectraV2,
          qualityAssessment: this.qualityAssessment ?? undefined,
          lhiTriage: this.lhiTriage ?? undefined,
          lhiSetting: this.lhiSetting,
          riskFactors: [...this.selectedRiskFactors],
          symptoms: [...this.selectedSymptoms],
          spirometryStatus: this.spirometryStatus,
          lang: this.currentLang,
        },
        this.currentLang
      );

      if (
        !markdown ||
        markdown.includes('tidak dapat dihubungi') ||
        markdown.includes('tidak tersedia') ||
        markdown.includes('Ralat pelayan') ||
        markdown.includes('Masa menunggu tamat') ||
        markdown.includes('unreachable') ||
        markdown.includes('unavailable') ||
        markdown.includes('Server error') ||
        markdown.includes('timed out')
      ) {
        return this.getFallbackRecommendation(prob);
      }

      const cleaned = this.cleanRecommendation(markdown);
      return cleaned || this.getFallbackRecommendation(prob);
    } catch (err) {
      console.error('Ralat semasa menjana cadangan dinamik:', err);
      return this.getFallbackRecommendation(prob);
    }
  }

  getFallbackRecommendation(prob: number): string {
    const ptx = this.spectraV2?.supported_classes_pct?.['CRIT_PNEUMOTHORAX'] ?? 0;
    const ptxThr = this.getPneumoBannerThresholdPct();
    const hasJs5 = this.safetyBanners.some((b) => b?.rule_id === 'JS-5') || Boolean(this.spectraV2?.unilateral_whiteout_detected);
    if (this.headlinePriorityTier === 1 || ptx >= ptxThr) {
      return this.t(
        `AMARAN KECEMASAN PNEUMOTORAKS (${ptx.toFixed(1)}%): Penilaian serta-merta Pegawai Perubatan (MO), pemantauan tanda vital/SpO2 dan pertimbangan dekompresi / tiub dada BTS 2023. JANGAN lakukan ujian spirometri.`,
        `EMERGENCY PNEUMOTHORAX ALERT (${ptx.toFixed(1)}%): Arrange immediate bedside Medical Officer (MO) assessment, vitals/SpO2, and BTS 2023 pleural intervention. DO NOT perform spirometry.`
      );
    }
    if (hasJs5 || (this.isV26Engine() && ptx >= 40)) {
      return this.t(
        'Semakan SEGERA Pegawai Perubatan (MO) diperlukan bagi kelegapan hemitoraks / kelainan pleura bukan-TB. Tangguhkan spirometri sehingga kecemasan toraks dan pneumotoraks diketepikan.',
        'Urgent Medical Officer (MO) assessment is required for hemithorax white-out / elevated pleural signal. Defer spirometry until acute thoracic emergency and pneumothorax are excluded.'
      );
    }

    const ldctSuffix = this.isLdctRecommended()
      ? this.t(
          ' Pertimbangkan rujukan imbasan Low-Dose CT (LDCT) bagi menilai risiko kanser paru-paru mengikut LHI Malaysia 2025–2030.',
          ' Consider Low-Dose CT (LDCT) evaluation for lung cancer screening under LHI Malaysia 2025–2030.'
        )
      : '';

    if (this.isV26Engine()) {
      const tbNeural = this.neuralTbPct;
      if (this.headlinePriorityTier === 2 || tbNeural >= 50) {
        return this.t(
          `Rujuk segera kepada Pegawai Perubatan (MO) untuk penilaian klinikal serta ujian pengesahan Kahak AFB x3 dan GeneXpert MTB/RIF mengikut garis panduan CPG TB KKM.${ldctSuffix}`,
          `Refer urgently to a Medical Officer (MO) for clinical assessment, Sputum AFB ×3, and GeneXpert MTB/RIF confirmation per MOH TB CPG.${ldctSuffix}`
        );
      }
      if (this.headlinePriorityTier === 3 || this.headlinePrioritySubtier === 'nontb_high') {
        return this.t(
          `Kelainan bukan-TB dominan dikesan (${this.topClassMs || this.diagnosisLabel}). Utamakan semakan MO dan pengimejan sasaran (LDCT / ultrasound) serta korelasi klinikal untuk menyingkirkan PTB serentak.${ldctSuffix}`,
          `Dominant non-TB thoracic finding detected (${this.topClassEn || this.diagnosisLabel}). Prioritise MO review and targeted imaging (LDCT / ultrasound) alongside clinical exclusion of coexisting PTB.${ldctSuffix}`
        );
      }
      if (this.headlinePriorityTier === 4 || this.spectraV2?.tb_flag || tbNeural >= 3.6) {
        return this.t(
          `Skor TB berkalibrasi berada dalam julat sempadan (${tbNeural.toFixed(1)}% >= 3.6%). Dapatkan semakan Pegawai Perubatan (MO), padankan dengan gejala klinikal, dan pertimbangkan ujian Kahak AFB / GeneXpert MTB/RIF.${ldctSuffix}`,
          `Indeterminate / Borderline TB triage (${tbNeural.toFixed(1)}% >= 3.6% floor). Obtain Medical Officer (MO) correlation and consider targeted Sputum AFB / GeneXpert MTB/RIF if symptomatic.${ldctSuffix}`
        );
      }
    }

    if (this.isEffusionDominant()) {
      return this.t(
        `Tanda cecair pleura / Efusi Pleura ketara dikesan. Rujuk segera Pegawai Perubatan (MO) untuk ultrasound pleura bagi mengenal pasti punca (Parapneumonic atau TB Pleuritis) serta ujian Kahak AFB / GeneXpert.${ldctSuffix}`,
        `Significant pleural effusion / basal opacity detected. Refer urgently to a Medical Officer (MO) for bedside pleural ultrasound (parapneumonic vs tuberculous pleurisy) and Sputum AFB / GeneXpert testing.${ldctSuffix}`
      );
    }
    if (prob > 70) {
      return this.t(
        `Rujuk segera kepada Pegawai Perubatan (MO) untuk penilaian klinikal serta ujian pengesahan Kahak AFB x3 dan GeneXpert MTB/RIF mengikut garis panduan CPG TB KKM.${ldctSuffix}`,
        `Refer urgently to a Medical Officer (MO) for clinical assessment, Sputum AFB ×3, and GeneXpert MTB/RIF confirmation per MOH TB CPG.${ldctSuffix}`
      );
    } else if (prob > 30) {
      return this.t(
        `Padankan keputusan X-Ray dengan gejala pesakit dan pertimbangkan ujian Kahak AFB / GeneXpert MTB/RIF atau ulangan CXR mengikut penilaian Pegawai Perubatan (MO).${ldctSuffix}`,
        `Correlate findings with clinical symptoms and consider Sputum AFB / GeneXpert MTB/RIF or interval follow-up CXR under Medical Officer (MO) guidance.${ldctSuffix}`
      );
    } else if (this.isNonTbSafetyNetTriggered()) {
      return this.t(
        `Skor TB aktif rendah, namun perubahan radiologi bukan-TB ketara dikesan (${(this.spectraV2?.non_tb_safety_reasons ?? []).join(', ') || 'kelainan setempat'}). Semakan klinikal Pegawai Perubatan (MO) dan pertimbangan ulangan CXR / LDCT amat diperlukan.${ldctSuffix}`,
        `Low active TB probability, but significant non-TB radiographic changes were detected. Formal Medical Officer (MO) assessment and interval CXR / LDCT correlation are mandatory.${ldctSuffix}`
      );
    } else if (this.isHyperinflationFlagged()) {
      return this.t(
        `Tiada tanda TB aktif dikesan, namun dikesan isyarat Hiperinflasi / COPD. Sila rujuk Pegawai Perubatan (MO) dan jalankan ujian Spirometri (Tier 1) mengikut penilaian klinikal LHI.${ldctSuffix}`,
        `No active TB detected, however hyperinflation / COPD changes are present. Refer for Medical Officer (MO) review and Tier 1 Spirometry per LHI guidance.${ldctSuffix}`
      );
    } else if (this.isQaSuboptimal() || this.hasHighRiskProfile()) {
      return this.t(
        `Tiada tanda Tibi Paru-paru aktif dikesan dalam skop AI, namun oleh kerana kualiti imej suboptimum / faktor risiko atau gejala pesakit aktif, semakan Pegawai Perubatan (MO) dan pertimbangan ulangan CXR / ujian lanjut tetap perlu (atau jika batuk >= 2 minggu).${ldctSuffix}`,
        `No active PTB lesion detected within AI scope, however given suboptimal film quality or active risk factors/symptoms, formal Medical Officer (MO) review and repeat CXR / targeted workup remain required (or if cough >= 2 weeks).${ldctSuffix}`
      );
    } else {
      return this.t(
        `Tiada tanda Tibi Paru-paru aktif dikesan dalam skop AI. Semakan Pegawai Perubatan (MO) tetap perlu bagi saiz jantung (CTR), mediastinum, pneumotoraks kecil, atau jika pesakit mengalami batuk >= 2 minggu.${ldctSuffix}`,
        `No active PTB lesion detected within AI triage scope. Formal Medical Officer review remains mandatory for CTR/cardiac silhouette, mediastinum, subtle pneumothorax, or persistent cough >= 2 weeks.${ldctSuffix}`
      );
    }
  }

  async presentToast(message: string) {
    const toast = await this.toastController.create({
      cssClass: 'toast-white',
      message: message,
      duration: 3000,
      position: 'bottom',
    });
    await toast.present();
  }

  /**
   * Mekanisme Fail-Safe Klinikal: Menahan penjanaan/cetakan laporan jika wujud percanggahan
   * kritikal di antara skor keseluruhan TB, sub-skor patologi (cth. Pleural Effusion / Consolidation),
   * atau keaktifan zon Grad-CAM.
   */
  evaluateClinicalFailSafe(): { blocked: boolean; reason: string | null } {
    if (!this.isInferenceLocked) {
      return {
        blocked: true,
        reason: this.t(
          'Sesi analisis masih berjalan atau belum dikunci.',
          'Inference session is not yet locked (analysis still running or incomplete).'
        ),
      };
    }

    const eff = this.detailScores?.['effusion'] ?? 0;
    const con = this.detailScores?.['consolidation'] ?? 0;
    const cav = this.detailScores?.['cavitation'] ?? 0;
    const maxSubScore = Math.max(eff, con, cav);
    const maxZoneCam = this.detectedZones.reduce(
      (acc, z) => (z.zone.includes('Bersih') || z.zone.includes('Clear') ? acc : Math.max(acc, z.confidence)),
      0
    );

    const hasEmergencyOrJs5 =
      this.safetyBanners.some((b) => b?.severity === 'EMERGENCY' || b?.rule_id === 'JS-5') ||
      Boolean(this.spectraV2?.unilateral_whiteout_detected);

    // Percanggahan 1: Klasifikasi rendah (<= 30%) tetapi Sub-Skor Patologi tinggi (>= 35%)
    // Catatan keselamatan klinikal: Kekalkan amaran wajib MO pada UI, SBAR & laporan HTML tanpa mengunci capaian cetak/muat turun laporan.
    if (this.tbProbability <= 30 && maxSubScore >= 35 && !hasEmergencyOrJs5) {
      return {
        blocked: false,
        reason: this.t(
          `[JS-1] AMARAN SEMAKAN KESELAMATAN: Terdapat percanggahan antara skor risiko TB (${this.tbProbability.toFixed(
            1
          )}%) dan petunjuk radiologi lain (Efusi: ${eff.toFixed(1)}%, Konsolidasi: ${con.toFixed(
            1
          )}%). Wajib disemak oleh Pegawai Perubatan (MO).`,
          `[JS-1] CLINICAL SAFETY REVIEW ALERT: Discrepancy detected between overall TB score (${this.tbProbability.toFixed(
            1
          )}%) and elevated sub-scores (Effusion: ${eff.toFixed(1)}%, Consolidation: ${con.toFixed(
            1
          )}%). Direct Medical Officer review required.`
        ),
      };
    }

    // Percanggahan 2: Peta haba / perhatian spatial tinggi (>= 50%) tetapi Skor TB rendah (<= 30%)
    const clsMap = this.spectraV2?.calibrated_scores_pct ?? this.spectraV2?.supported_classes_pct;
    const maxCalClass = clsMap
      ? Object.values(clsMap).reduce((acc, v) => Math.max(acc, typeof v === 'number' ? v : 0), 0)
      : 100;
    const allowSaliencyAlert = !this.isV26Engine() || (maxCalClass >= 35 && maxCalClass < 50 && !hasEmergencyOrJs5);
    if (this.tbProbability <= 30 && maxZoneCam >= 50 && allowSaliencyAlert) {
      const salLabelMs = this.isV26Engine() ? 'Peta Perhatian Ruang RAD-DINO' : 'Peta haba AI';
      const salLabelEn = this.isV26Engine() ? 'RAD-DINO Spatial Attention' : 'High spatial saliency activity';
      return {
        blocked: false,
        reason: this.t(
          `[JS-1] AMARAN SEMAKAN KESELAMATAN: ${salLabelMs} mengesan kawasan mencurigakan tinggi (${maxZoneCam.toFixed(
            1
          )}%) walaupun skor TB keseluruhan rendah (${this.tbProbability.toFixed(1)}%). Sila semak manual oleh Pegawai Perubatan.`,
          `[JS-1] CLINICAL SAFETY REVIEW ALERT: ${salLabelEn} (${maxZoneCam.toFixed(
            1
          )}%) despite a low overall score (${this.tbProbability.toFixed(1)}%). Manual Medical Officer review required.`
        ),
      };
    }

    return { blocked: false, reason: null };
  }

  // ==========================================================
  // Kawalan Stesen Kerja PACS (Optik Radiologi & Zum)
  // ==========================================================
  setXrayViewMode(mode: 'ai' | 'original' | 'split'): void {
    this.xrayViewMode = mode;
    this.showAnnotatedView = mode !== 'original';
  }

  toggleXrayInvert(): void {
    this.isXrayInverted = !this.isXrayInverted;
  }

  toggleHighContrast(): void {
    this.isHighContrast = !this.isHighContrast;
  }

  cycleXrayZoom(): void {
    if (this.xrayZoomLevel < 1.25) {
      this.xrayZoomLevel = 1.5;
    } else if (this.xrayZoomLevel < 2.0) {
      this.xrayZoomLevel = 2.2;
    } else {
      this.xrayZoomLevel = 1;
      this.xrayPanX = 0;
      this.xrayPanY = 0;
    }
  }

  resetXrayOptics(): void {
    this.isXrayInverted = false;
    this.isHighContrast = false;
    this.xrayZoomLevel = 1;
    this.xrayPanX = 0;
    this.xrayPanY = 0;
    this.isDraggingPan = false;
  }

  onXrayPointerDown(ev: PointerEvent): void {
    if (this.xrayZoomLevel <= 1) return;
    this.isDraggingPan = true;
    this.panStartX = ev.clientX;
    this.panStartY = ev.clientY;
    this.panOriginX = this.xrayPanX;
    this.panOriginY = this.xrayPanY;
  }

  onXrayPointerMove(ev: PointerEvent): void {
    if (!this.isDraggingPan || this.xrayZoomLevel <= 1) return;
    const maxPan = 160 * (this.xrayZoomLevel - 1);
    const dx = ev.clientX - this.panStartX;
    const dy = ev.clientY - this.panStartY;
    this.xrayPanX = Math.max(-maxPan, Math.min(maxPan, this.panOriginX + dx));
    this.xrayPanY = Math.max(-maxPan, Math.min(maxPan, this.panOriginY + dy));
  }

  onXrayPointerUp(): void {
    this.isDraggingPan = false;
  }

  getXrayImageStyle(): Record<string, string> {
    const filters: string[] = [];
    if (this.isXrayInverted) {
      filters.push('invert(1)');
    }
    if (this.isHighContrast) {
      filters.push('contrast(1.32) brightness(1.06)');
    }
    return {
      filter: filters.length > 0 ? filters.join(' ') : 'none',
      transform: `translate(${this.xrayPanX}px, ${this.xrayPanY}px) scale(${this.xrayZoomLevel})`,
      transformOrigin: 'center center',
      cursor: this.xrayZoomLevel > 1 ? (this.isDraggingPan ? 'grabbing' : 'grab') : 'default',
    };
  }

  // ==========================================================
  // Pembantu Telemetri SPECTRA-LHI v2 & Kalibrasi Bayes
  // ==========================================================
  parsePatientAgeYears(): number | null {
    const s = (this.patientAge || '').trim().toLowerCase();
    if (!s) return null;
    const m = s.match(/(\d+(?:\.\d+)?)/);
    if (!m) return null;
    const num = parseFloat(m[1]);
    if (Number.isNaN(num) || num < 0) return null;
    if (/(hari|day)/.test(s)) return num / 365;
    if (/(minggu|week|wk)/.test(s)) return num / 52;
    if (/(bulan|bln|month|mo)/.test(s) || /\d\s*m\b/.test(s)) return num / 12;
    return num;
  }

  getCtrDisplay(): string {
    if (this.isRadDinoCtrNotApplicable()) {
      return this.t('Tidak Dikira', 'Not Computed');
    }
    if (this.isPartialViewCtr()) {
      return this.t('Tidak Dapat Diukur', 'Not Measurable');
    }
    if (!this.spectraV2 || this.spectraV2.ctr == null || this.spectraV2.ctr_valid === false) {
      return this.t('Tidak Dapat Diukur', 'Not Measurable');
    }
    return this.spectraV2.ctr.toFixed(2);
  }

  getCtrStatus(): { label: string; cssClass: string; note: string } {
    const v2 = this.spectraV2;
    if (this.isRadDinoCtrNotApplicable()) {
      return {
        label: this.t('Mod RAD-DINO — Semakan Visual MO', 'RAD-DINO Mode — Visual MO Check'),
        cssClass: 'ctr-neutral',
        note: this.t(
          'Tidak Dikira (Mod RAD-DINO — Semakan Visual MO). Pengukuran CTR automatik tidak tersedia.',
          'Not Computed (RAD-DINO Mode — Visual MO Check). Automated CTR biometry unavailable.'
        ),
      };
    }
    if (this.isPartialViewCtr()) {
      return {
        label: this.t('Pandangan Separa / Tidak Piawai', 'Partial / Non-Standard View'),
        cssClass: 'ctr-warn',
        note: this.t(
          'CTR Tidak Dapat Diukur (Pandangan Separa / Tidak Piawai) — hanya sebahagian medan toraks dikesan.',
          'Not Measurable (Partial / Non-Standard View) — incomplete thoracic coverage detected.'
        ),
      };
    }
    if (!v2 || v2.ctr == null || v2.ctr_valid === false) {
      return {
        label: this.t('Siluet Jantung Kabur — Semakan MO', 'Cardiac Silhouette Obscured — MO Review'),
        cssClass: 'ctr-warn',
        note: this.t(
          'Sempadan jantung atau hemidiafragma terlindung oleh kelegapan atau projeksi AP — sila sahkan saiz jantung secara manual oleh Pegawai Perubatan (MO).',
          'Cardiac or hemidiaphragmatic silhouette is obscured by opacity or AP projection — manual Medical Officer (MO) review is required.'
        ),
      };
    }

    const ageYears = this.parsePatientAgeYears();
    const isInfant = ageYears !== null && ageYears < 1;
    const isPediatric = ageYears !== null && ageYears < 18;
    const ctrLimit = isInfant ? 0.6 : isPediatric ? 0.55 : 0.5;
    const cardioPct = v2.supported_classes_pct?.['CARDIO_CARDIOMEGALY'];
    const apCaveat = v2.ctr > ctrLimit && cardioPct !== undefined && cardioPct < 25;

    const pedNote = isPediatric
      ? this.t(
          ' Julat normal CTR kanak-kanak lebih tinggi daripada dewasa; sahkan mengikut umur.',
          ' Normal pediatric CTR ranges are higher than adult thresholds; correlate with patient age.'
        )
      : '';
    const apNote = apCaveat
      ? this.t(
          ' Nilai CTR mungkin meningkat jika filem diambil secara pandangan AP atau kurang tarik nafas — sila sahkan secara klinikal.',
          ' CTR may appear elevated on AP projections or with suboptimal inspiration — correlate clinically.'
        )
      : '';

    if (v2.ctr > ctrLimit) {
      return {
        label: isPediatric
          ? this.t(`Melebihi Julat Pediatrik (> ${ctrLimit.toFixed(2)})`, `Above Pediatric Range (> ${ctrLimit.toFixed(2)})`)
          : v2.ctr >= 0.55
            ? this.t('Jantung Membesar (Kardiomegali)', 'Marked Cardiomegaly')
            : this.t('Sempadan Membesar (> 0.50)', 'Borderline Cardiomegaly (> 0.50)'),
        cssClass: 'ctr-high',
        note:
          this.t(
            `Nisbah CTR ${v2.ctr.toFixed(2)} melebihi paras rujukan ${ctrLimit.toFixed(2)}. Disyorkan semakan Pegawai Perubatan untuk menilai saiz jantung.`,
            `CTR ${v2.ctr.toFixed(2)} exceeds the ${ctrLimit.toFixed(2)} upper threshold. Clinician correlation for cardiomegaly is advised.`
          ) +
          pedNote +
          apNote,
      };
    }

    const normalLabel = isInfant
      ? this.t('Normal Bayi (≤ 0.60)', 'Normal Infant (≤ 0.60)')
      : isPediatric
        ? this.t('Normal Pediatrik (≤ 0.55)', 'Normal Pediatric (≤ 0.55)')
        : 'Normal (≤ 0.50)';

    return {
      label: normalLabel,
      cssClass: 'ctr-normal',
      note:
        this.t(
          `Nisbah CTR ${v2.ctr.toFixed(2)} berada dalam paras normal bagi julat rujukan (≤ ${ctrLimit.toFixed(2)}).`,
          `CTR ${v2.ctr.toFixed(2)} lies within reference range (≤ ${ctrLimit.toFixed(2)}).`
        ) +
        pedNote +
        apNote,
    };
  }

  getSegCoveragePct(region: 'right_lung' | 'left_lung' | 'heart'): number {
    const raw = this.spectraV2?.seg_coverage?.[region];
    if (raw == null || Number.isNaN(raw)) return 0;
    const pct = raw <= 1 ? raw * 100 : raw;
    return Math.max(0, Math.min(100, +pct.toFixed(1)));
  }

  getSupportedPathologyList(): Array<{
    code: string;
    label: string;
    pct: number;
    statusClass: string;
    isExperimental: boolean;
  }> {
    const supported = this.spectraV2?.supported_classes_pct;
    if (!supported) return [];
    const isMedMass =
      this.spectraV2?.mass_anatomical_compartment === 'MEDIASTINAL_HILAR' ||
      (supported['TB_ACT_HILAR_ADENOPATHY'] ?? 0) >= 20 ||
      (supported['CA_MEDIASTINAL_WIDENING'] ?? 0) >= 25;
    const isV26 = this.isV26Engine();
    const labelMap: Record<string, string> =
      this.currentLang === 'en'
        ? {
            TB_ACT_INFILTRATE: 'Active Parenchymal Infiltrate',
            TB_ACT_CONSOLIDATION: 'Alveolar / Lobar Consolidation',
            TB_INACT_FIBROSIS: isV26 ? 'Fibrosis / Reticular Scarring' : 'Fibrotic Scarring / Apical Cap',
            CA_SPN_NODULE: 'Solitary Pulmonary Nodule (SPN)',
            CA_MASS: isMedMass ? 'Mediastinal / Hilar Mass — MO Review' : 'Parenchymal Lung Mass',
            AIR_HYPERINFLATION: 'Pulmonary Hyperinflation (COPD)',
            CRIT_PNEUMOTHORAX: 'Pneumothorax (Critical Alert)',
            CARDIO_CARDIOMEGALY: 'Cardiomegaly (CTR > 0.50)',
            PLEURA_EFFUSION_RIGHT: 'Right Pleural Effusion',
            PLEURA_EFFUSION_LEFT: 'Left Pleural Effusion',
            CA_MEDIASTINAL_WIDENING: 'Mediastinal Widening',
            TB_ACT_HILAR_ADENOPATHY: 'Hilar Adenopathy',
            ILD_RETICULAR: 'Reticular / Interstitial (ILD)',
          }
        : {
            TB_ACT_INFILTRATE: 'Tompokan / Infiltrat PTB Aktif',
            TB_ACT_CONSOLIDATION: 'Konsolidasi Paru-paru',
            TB_INACT_FIBROSIS: isV26 ? 'Fibrosis / Parut Retikular' : 'Parut Lama / Fibrosis',
            CA_SPN_NODULE: 'Nodul Paru-paru Tunggal (SPN)',
            CA_MASS: isMedMass ? 'Massa Mediastinum / Hilar — Semakan MO' : 'Ketulan / Massa Parenkim Paru-paru',
            AIR_HYPERINFLATION: 'Paru-paru Mengembang (COPD)',
            CRIT_PNEUMOTHORAX: 'Pneumotoraks (Kecemasan)',
            CARDIO_CARDIOMEGALY: 'Jantung Membesar (Kardiomegali)',
            PLEURA_EFFUSION_RIGHT: 'Efusi Pleura Kanan',
            PLEURA_EFFUSION_LEFT: 'Efusi Pleura Kiri',
            CA_MEDIASTINAL_WIDENING: 'Pelebaran Mediastinum',
            TB_ACT_HILAR_ADENOPATHY: 'Pembesaran / Adenopati Hilar',
            ILD_RETICULAR: 'Corak Retikular / ILD',
          };

    const entries = Object.entries(supported).filter(([code]) => !(isV26 && code === 'ILD_RETICULAR'));
    const fibRaw = typeof supported['TB_INACT_FIBROSIS'] === 'number' ? supported['TB_INACT_FIBROSIS'] : 0;
    const ildRaw = typeof supported['ILD_RETICULAR'] === 'number' ? supported['ILD_RETICULAR'] : 0;

    return entries
      .map(([code, pct]) => {
        const rawVal = typeof pct === 'number' ? pct : 0;
        const val = isV26 && code === 'TB_INACT_FIBROSIS' ? Math.max(fibRaw, ildRaw) : rawVal;
        const statusClass =
          val >= 45 ? 'chip-high' : val >= 15 ? 'chip-mod' : 'chip-clear';
        return {
          code,
          label: labelMap[code] || code.replace(/_/g, ' '),
          pct: +val.toFixed(1),
          statusClass,
          isExperimental: !isV26 && (code === 'CRIT_PNEUMOTHORAX' || code === 'CA_SPN_NODULE'),
        };
      })
      .sort((a, b) => b.pct - a.pct);
  }

  getBayesianSummary(): {
    prevalence: string;
    platt: string;
    ppv: string;
    profile: string;
  } {
    const b = this.calibrationBayes;
    if (!b) {
      return {
        prevalence: '—',
        platt: `${this.getDisplayedProbability()}%`,
        ppv: '—',
        profile: this.displaySettingLabel(this.lhiSetting),
      };
    }
    return {
      prevalence: `${b.assumed_prevalence_pct.toFixed(1)}%`,
      platt: `${b.platt_balanced_pct.toFixed(1)}%`,
      ppv: `${b.posterior_ppv_pct.toFixed(1)}%`,
      profile: this.displaySettingLabel(b.setting_profile || this.lhiSetting),
    };
  }

  // ==========================================================
  // Perkongsian Klinikal KKM (SBAR, WhatsApp, Muat Turun HTML & PDF)
  // ==========================================================
  private async copyTextWithFeedback(
    text: string,
    successMsg: string
  ): Promise<boolean> {
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
        await this.presentToast(successMsg);
        return true;
      }
      const textarea = document.createElement('textarea');
      textarea.value = text;
      textarea.style.position = 'fixed';
      textarea.style.left = '-9999px';
      document.body.appendChild(textarea);
      textarea.focus();
      textarea.select();
      const ok = document.execCommand('copy');
      document.body.removeChild(textarea);
      if (ok) {
        await this.presentToast(successMsg);
        return true;
      }
    } catch (err) {
      console.warn('Gagal menyalin ke papan keratan:', err);
    }
    await this.presentToast(
      this.t(
        'Tidak dapat menyalin secara automatik. Sila salin teks daripada laporan HTML.',
        'Automatic copy unavailable. Please copy directly from the HTML report.'
      )
    );
    return false;
  }

  buildSbarSummaryText(): string {
    const nama = this.patientName?.trim() || this.t('Tidak Dinyatakan', 'Not Provided');
    const umur = this.displayPatientAge(this.patientAge);
    const jantina = this.displayPatientGender(this.patientGender);
    const kategori = this.displayCategoryLabel(this.patientCategory);
    const lokasi = this.displaySettingLabel(this.lhiSetting);

    const riskTier =
      this.headlinePriorityTier === 1
        ? this.t('KECEMASAN [BS-1]', 'EMERGENCY [BS-1]')
        : this.headlinePriorityTier === 2 || this.tbProbability > 70
          ? this.t('RISIKO TINGGI', 'HIGH RISK')
          : this.headlinePriorityTier === 3 || this.headlinePriorityTier === 4 || this.tbProbability > 30 || this.isV26HighFindingDetected()
            ? this.t('SEMAKAN MO / SEDERHANA', 'MO REVIEW / MODERATE')
            : this.t('RISIKO RENDAH', 'LOW RISK');

    const zonesText =
      this.detectedZones
        ?.filter((z) => !z.zone.includes('Bersih') && !z.zone.includes('Clear'))
        .map((z) => `${z.zone} (${z.confidence.toFixed(1)}%)`)
        .join(', ') || this.t('Tiada tompokan khusus dikesan', 'No focal lesion detected');

    const riskStr = this.selectedRiskFactors.length
      ? this.selectedRiskFactors.map((r) => this.displayRiskFactor(r)).join(', ')
      : this.t('Tiada faktor risiko direkodkan', 'None recorded');
    const symStr = this.selectedSymptoms.length
      ? this.selectedSymptoms.map((s) => this.displaySymptom(s)).join(', ')
      : this.t('Tiada gejala aktif direkodkan', 'Asymptomatic');

    if (this.currentLang === 'en') {
      const bayesText = this.calibrationBayes
        ? `Bayes PPV: ${this.calibrationBayes.posterior_ppv_pct.toFixed(1)}% (Prior ${this.calibrationBayes.assumed_prevalence_pct.toFixed(1)}%)`
        : 'Bayes PPV: —';
      const ctrText = this.isRadDinoCtrNotApplicable()
        ? 'CTR: Not Computed (RAD-DINO Mode — Visual MO Check)'
        : this.spectraV2?.ctr != null
          ? `CTR ${this.spectraV2.ctr.toFixed(2)} (${this.getCtrStatus().label})`
          : 'CTR: Manual MO review';
      const lines = [
        '[CLINICAL SBAR HANDOVER NOTE — SPECTRA AI-TB (MOH MALAYSIA)]',
        `S (Situation): ${nama} (${umur} / ${jantina}) | Indication: ${kategori}`,
        `B (Background): Setting ${lokasi} | Risk Exposures: ${riskStr} | Symptoms: ${symStr}`,
        `A (Assessment): ${this.getPrimaryHeadline() || riskTier} — Primary Score ${this.getDisplayedProbability()}% | Calibrated TB ${this.neuralTbPct.toFixed(1)}% (${riskTier}) | ${bayesText} | ${ctrText}`,
        `   Engine: ${this.modelVersion || 'SPECTRA-LHI'} | Flagged Zones: ${zonesText}`,
        `R (Recommendation): ${this.generatedRecommendation || this.getFallbackRecommendation(this.tbProbability)}`,
        ...this.getAlertSbarLines(),
        'Governance Note: AI CDSS triage support only; formal Medical Officer (MO) & microbiological confirmation remain mandatory.',
      ];
      return lines.join('\n');
    }

    const bayesText = this.calibrationBayes
      ? `Anggaran PPV: ${this.calibrationBayes.posterior_ppv_pct.toFixed(1)}% (Prevalens ${this.calibrationBayes.assumed_prevalence_pct.toFixed(1)}%)`
      : 'Anggaran PPV: —';
    const ctrText = this.isRadDinoCtrNotApplicable()
      ? 'CTR: Tidak Dikira (Mod RAD-DINO — Semakan Visual MO)'
      : this.spectraV2?.ctr != null
        ? `CTR ${this.spectraV2.ctr.toFixed(2)} (${this.getCtrStatus().label})`
        : 'CTR: Perlu semakan MO';

    return [
      '[NOTA RUJUKAN SBAR KLINIKAL — SPECTRA AI-TB KKM]',
      `S (Situation): ${nama} (${umur} / ${jantina}) | Kategori: ${kategori}`,
      `B (Background): Lokasi Saringan: ${lokasi} | Faktor Risiko: ${riskStr} | Gejala: ${symStr}`,
      `A (Assessment): ${this.getPrimaryHeadline() || riskTier} — Skor Utama ${this.getDisplayedProbability()}% | TB Dikalibrasi ${this.neuralTbPct.toFixed(1)}% (${riskTier}) | ${bayesText} | ${ctrText}`,
      `   Model AI: ${this.modelVersion || 'SPECTRA-LHI'} | Zon Dikesan: ${zonesText}`,
      `R (Recommendation): ${this.generatedRecommendation || this.getFallbackRecommendation(this.tbProbability)}`,
      ...this.getAlertSbarLines(),
      'Nota: Laporan sokongan saringan awal sahaja; pengesahan Pegawai Perubatan (MO) & ujian kahak (AFB/GeneXpert) tetap wajib.',
    ].join('\n');
  }

  private getAlertSbarLines(): string[] {
    const alerts: string[] = [];
    if (this.qualityAssessment?.has_artifact) {
      const qaDetail =
        this.qualityAssessment.warning_message ||
        this.qualityAssessment.warning_title ||
        this.qualityAssessment.status;
      if (qaDetail) {
        alerts.push(
          this.t(
            `Amaran Kualiti Imej (QA): ${qaDetail}`,
            `Image Quality Alert (QA): ${qaDetail}`
          )
        );
      }
    }
    for (const b of this.safetyBanners || []) {
      const title = this.currentLang === 'en' ? (b.title_en || b.title_ms) : (b.title_ms || b.title_en);
      const body = this.currentLang === 'en' ? (b.text_en || b.text_ms) : (b.text_ms || b.text_en);
      alerts.push(`[${b.rule_id}] ${title}: ${body}`);
    }
    if (this.failSafeDiscrepancyReason && (this.safetyBanners || []).length === 0) {
      alerts.push(this.failSafeDiscrepancyReason);
    }
    return alerts;
  }

  private getReportFilename(): string {
    const cleanName = (this.patientName || this.t('Pesakit', 'Patient'))
      .trim()
      .replace(/[^a-zA-Z0-9_-]+/g, '_')
      .slice(0, 32);
    const stamp = new Date().toISOString().slice(0, 10);
    return this.currentLang === 'en'
      ? `SPECTRA_AI_TB_Report_${cleanName}_${stamp}.html`
      : `Laporan_SPECTRA_AI_TB_${cleanName}_${stamp}.html`;
  }

  private triggerHtmlBlobDownload(html: string, filename: string): void {
    const blob = new Blob([html], { type: 'text/html;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    this.triggerBlobUrlDownload(url, filename);
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  }

  private triggerBlobUrlDownload(url: string, filename: string): void {
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = filename;
    document.body.appendChild(anchor);
    anchor.click();
    document.body.removeChild(anchor);
  }

  // ==========================================================
  // Akaun Pengguna, Gerbang Laporan & Panel Pembangun
  // ==========================================================
  getUserInitials(): string {
    const raw = (this.currentUser?.full_name || this.currentUser?.email || 'U').trim();
    const parts = raw.split(/\s+/).filter(Boolean);
    if (parts.length >= 2) {
      return `${parts[0][0]}${parts[1][0]}`.toUpperCase();
    }
    return raw.slice(0, 2).toUpperCase();
  }

  getUserShortName(): string {
    const name = (this.currentUser?.full_name || '').trim();
    if (name) {
      const parts = name.split(/\s+/).filter(Boolean);
      const compact = parts.slice(0, 2).join(' ');
      return compact.length > 22 ? `${compact.slice(0, 21)}…` : compact;
    }
    const email = (this.currentUser?.email || '').trim();
    const local = email.includes('@') ? email.split('@')[0] : email;
    return local.length > 22 ? `${local.slice(0, 21)}…` : local;
  }

  async openAuthModal(
    pendingAction: PendingReportAction | null = null,
    initialMode: 'login' | 'register' = 'login'
  ): Promise<AuthUser | null> {
    if (this.isAuthModalOpen) return null;
    this.isAuthModalOpen = true;
    try {
      const modal = await this.modalController.create({
        component: AuthModalComponent,
        cssClass: 'sp-auth-modal',
        componentProps: { pendingAction, initialMode },
      });
      await modal.present();
      const { data } = await modal.onDidDismiss();
      const user: AuthUser | null = data?.user || this.authService.currentUser || null;
      if (user) {
        const displayName = user.full_name || user.email;
        await this.presentToast(
          pendingAction
            ? this.t(
                'Log masuk berjaya. Meneruskan akses laporan anda...',
                'Signed in successfully. Opening your requested report action...'
              )
            : data?.mode === 'register'
              ? this.t(
                  `Akaun berjaya didaftarkan. Selamat datang, ${displayName}.`,
                  `Account created successfully. Welcome, ${displayName}.`
                )
              : this.t(
                  `Selamat datang, ${displayName}. Akses penuh laporan klinikal telah diaktifkan.`,
                  `Welcome, ${displayName}. Full clinical report access is now active.`
                )
        );
      }
      return user;
    } catch (err) {
      console.error('Gagal membuka modal log masuk:', err);
      await this.presentToast(
        this.t(
          'Tidak dapat memaparkan tetingkap log masuk. Sila segar semula halaman dan cuba lagi.',
          'Unable to display the sign-in dialog. Please refresh the page and try again.'
        )
      );
      return null;
    } finally {
      this.isAuthModalOpen = false;
    }
  }

  async openAdminPanel(): Promise<void> {
    if (!this.currentUser?.is_admin) return;
    const modal = await this.modalController.create({
      component: AdminPanelModalComponent,
      cssClass: 'sp-admin-modal',
    });
    await modal.present();
  }

  private hasSeenCurrentVersion(): boolean {
    try {
      return localStorage.getItem(VERSION_SEEN_STORAGE_KEY) === CURRENT_APP_VERSION;
    } catch {
      return true;
    }
  }

  private markCurrentVersionSeen(): void {
    try {
      localStorage.setItem(VERSION_SEEN_STORAGE_KEY, CURRENT_APP_VERSION);
    } catch {
      // Ignore storage restrictions in private browsing mode
    }
  }

  private scheduleFirstVisitVersionPopup(): void {
    if (this.hasSeenCurrentVersion()) return;
    const tryPresent = () => {
      setTimeout(() => {
        void this.maybeAutoOpenVersionHistory();
      }, 250);
    };
    if (sessionStorage.getItem('spectra_splash_seen') === '1') {
      tryPresent();
      return;
    }
    this.splashDismissedListener = () => {
      if (this.splashDismissedListener) {
        window.removeEventListener('spectra:splash-dismissed', this.splashDismissedListener);
        this.splashDismissedListener = undefined;
      }
      tryPresent();
    };
    window.addEventListener('spectra:splash-dismissed', this.splashDismissedListener);
  }

  private async maybeAutoOpenVersionHistory(): Promise<void> {
    if (this.hasSeenCurrentVersion() || this.isAuthModalOpen || this.isVersionModalOpen) return;
    const topModal = await this.modalController.getTop();
    if (topModal) return;
    await this.openVersionHistoryModal(true);
  }

  async openVersionHistoryModal(markSeenOnDismiss = true): Promise<void> {
    if (this.isVersionModalOpen) return;
    this.isVersionModalOpen = true;
    try {
      const modal = await this.modalController.create({
        component: VersionHistoryModalComponent,
        cssClass: 'sp-version-modal',
        backdropDismiss: true,
      });
      await modal.present();
      await modal.onDidDismiss();
      if (markSeenOnDismiss) {
        this.markCurrentVersionSeen();
      }
    } catch (err) {
      console.error('Gagal membuka modal sejarah versi:', err);
    } finally {
      this.isVersionModalOpen = false;
    }
  }

  async openUpdateProfilePrompt(): Promise<void> {
    if (!this.currentUser) return;
    const alert = await this.alertController.create({
      header: this.t('Kemas Kini Profil Pengguna', 'Update User Profile'),
      inputs: [
        {
          name: 'full_name',
          type: 'text',
          value: this.currentUser.full_name || '',
          placeholder: this.t('Nama Penuh / Gelaran', 'Full Name / Title'),
        },
        {
          name: 'facility',
          type: 'text',
          value: this.currentUser.facility || '',
          placeholder: this.t('Fasiliti / Klinik Kesihatan', 'Facility / Health Clinic'),
        },
      ],
      buttons: [
        { text: this.t('Batal', 'Cancel'), role: 'cancel' },
        {
          text: this.t('Simpan', 'Save'),
          handler: async (vals: { full_name?: string; facility?: string }) => {
            try {
              await this.authService.updateProfile({
                full_name: vals?.full_name?.trim(),
                facility: vals?.facility?.trim(),
              });
              await this.presentToast(
                this.t('Profil pengguna berjaya dikemas kini.', 'User profile updated.')
              );
            } catch {
              await this.presentToast(
                this.t('Gagal mengemas kini profil.', 'Failed to update profile.')
              );
            }
          },
        },
      ],
    });
    await alert.present();
  }

  async openAccountMenu(): Promise<void> {
    if (!this.currentUser) {
      await this.openAuthModal();
      return;
    }
    const u = this.currentUser;
    const subParts = [u.email];
    if (u.facility) subParts.push(u.facility);
    subParts.push(`${this.t('Imbasan', 'Scans')}: ${u.scan_count || 0}`);

    const buttons: any[] = [
      {
        text: this.t('Kemas Kini Nama & Fasiliti', 'Update Name & Facility'),
        icon: 'create-outline',
        handler: () => {
          void this.openUpdateProfilePrompt();
        },
      },
    ];
    if (u.is_admin) {
      buttons.unshift({
        text: this.t('Buka Panel Pembangun (Pengguna & GCS)', 'Open Developer Console (Users & GCS)'),
        icon: 'terminal-outline',
        handler: () => {
          void this.openAdminPanel();
        },
      });
    }
    buttons.push(
      {
        text: this.t('Log Keluar', 'Sign Out'),
        role: 'destructive',
        icon: 'log-out-outline',
        handler: async () => {
          await this.authService.logout();
          await this.presentToast(
            this.t('Anda telah log keluar daripada sesi pengguna.', 'You have been signed out.')
          );
        },
      },
      {
        text: this.t('Tutup', 'Cancel'),
        role: 'cancel',
        icon: 'close-outline',
      }
    );

    const sheet = await this.actionSheetController.create({
      header: u.full_name || u.email,
      subHeader: subParts.join(' · '),
      buttons,
    });
    await sheet.present();
  }

  async signOutUser(): Promise<void> {
    await this.authService.logout();
    await this.pendingAnalysis.clearPendingAnalysis();
    await this.presentToast(
      this.t(
        'Anda telah log keluar daripada sesi Google anda.',
        'You have been signed out of your session.'
      )
    );
  }

  private async ensureAuthenticatedForReport(action: PendingReportAction): Promise<boolean> {
    if (!this.currentUser) {
      const signedIn = await this.openAuthModal(action, 'login');
      if (!signedIn) return false;
    }

    if (this.isReportLocked && this.pendingReportToken) {
      try {
        const html = await this.authService.claimPendingReport(this.pendingReportToken, action);
        this.generatedReportHtml = html;
        this.isReportLocked = false;
        this.pendingReportToken = null;
        if (this.currentLang !== this.analysisLang) {
          this.applyLanguageChange(this.currentLang);
        }
      } catch (err: any) {
        const msg =
          err?.error?.error ||
          this.t(
            'Sesi laporan ini telah tamat tempoh. Sila tekan analisis semula.',
            'This report session has expired. Please run analysis again.'
          );
        await this.presentToast(msg);
        return false;
      }
    } else {
      void this.authService.auditReportAccess(action);
    }

    return true;
  }

  async copyClinicalSummary(): Promise<void> {
    const failSafe = this.evaluateClinicalFailSafe();
    if (failSafe.blocked && failSafe.reason) {
      await this.presentToast(failSafe.reason);
      return;
    }
    if (!(await this.ensureAuthenticatedForReport('copy'))) return;
    await this.copyTextWithFeedback(
      this.buildSbarSummaryText(),
      failSafe.reason
        ? this.t(
            'Nota Rujukan SBAR disalin (sertakan semakan wajib MO).',
            'SBAR handover note copied (includes mandatory MO review notice).'
          )
        : this.t(
            'Nota Rujukan SBAR berjaya disalin.',
            'SBAR clinical handover note copied to clipboard.'
          )
    );
  }

  async downloadReportHtml(): Promise<void> {
    if (!this.hasReportAvailable) return;
    const failSafe = this.evaluateClinicalFailSafe();
    if (failSafe.blocked && failSafe.reason) {
      await this.presentToast(failSafe.reason);
      return;
    }
    if (!(await this.ensureAuthenticatedForReport('download'))) return;
    if (!this.generatedReportHtml) return;
    const filename = this.getReportFilename();
    this.triggerHtmlBlobDownload(this.generatedReportHtml, filename);
    await this.presentToast(
      failSafe.reason
        ? this.t(
            `Laporan dimuat turun (${filename}). Semakan MO wajib kerana amaran keselamatan.`,
            `Report downloaded (${filename}). Direct MO review required per safety notice.`
          )
        : this.t(`Fail laporan dimuat turun: ${filename}`, `Official report downloaded: ${filename}`)
    );
  }

  async shareReport(): Promise<void> {
    if (!this.hasReportAvailable) return;
    const failSafe = this.evaluateClinicalFailSafe();
    if (failSafe.blocked && failSafe.reason) {
      await this.presentToast(failSafe.reason);
      return;
    }
    if (!(await this.ensureAuthenticatedForReport('share'))) return;
    if (!this.generatedReportHtml) return;

    const sbarText = this.buildSbarSummaryText();
    const fallbackPatient = this.patientName || this.t('Tidak Dinyatakan', 'Not Provided');
    const sheet = await this.actionSheetController.create({
      header: this.t(
        'Kongsi Keputusan & Nota Rujukan SBAR',
        'Share CXR Triage & SBAR Handover Note'
      ),
      subHeader: `${fallbackPatient} • ${this.t('Skor TB', 'TB Score')} ${this.getDisplayedProbability()}%`,
      buttons: [
        {
          text: this.t('Kongsi Fail / Aplikasi (Web Share)', 'Share Report / Via App (Web Share)'),
          icon: 'share-social-outline',
          handler: async () => {
            if (navigator.share) {
              try {
                const fileName = this.getReportFilename();
                const file = new File([this.generatedReportHtml!], fileName, {
                  type: 'text/html',
                });
                if (navigator.canShare && navigator.canShare({ files: [file] })) {
                  await navigator.share({
                    title: this.t(
                      'Laporan Saringan X-Ray SPECTRA AI-TB',
                      'SPECTRA AI-TB Clinical CXR Report'
                    ),
                    text: sbarText,
                    files: [file],
                  });
                } else {
                  await navigator.share({
                    title: this.t(
                      'Nota Rujukan SBAR X-Ray SPECTRA AI-TB',
                      'SPECTRA AI-TB Clinical SBAR Handover'
                    ),
                    text: sbarText,
                  });
                }
              } catch (err: any) {
                if (err?.name !== 'AbortError') {
                  await this.copyTextWithFeedback(
                    sbarText,
                    this.t(
                      'Perkongsian terus tidak disokong; nota SBAR telah disalin.',
                      'Direct share unavailable; SBAR handover note copied instead.'
                    )
                  );
                }
              }
            } else {
              await this.copyTextWithFeedback(
                sbarText,
                this.t(
                  'Web Share tidak disokong pada pelayar ini; nota SBAR telah disalin.',
                  'Web Share is unsupported on this browser; SBAR note copied instead.'
                )
              );
            }
          },
        },
        {
          text: this.t(
            'Salin Nota SBAR (Untuk WhatsApp / Sistem HIS)',
            'Copy SBAR Note (For WhatsApp / EMR)'
          ),
          icon: 'copy-outline',
          handler: () => {
            this.copyTextWithFeedback(
              sbarText,
              this.t(
                'Nota SBAR berjaya disalin untuk rujukan Pegawai Perubatan.',
                'SBAR handover note copied for clinician referral.'
              )
            );
          },
        },
        {
          text: this.t(
            'Kongsi melalui WhatsApp (Teks SBAR Sahaja)',
            'Send via WhatsApp (SBAR Text Only)'
          ),
          icon: 'logo-whatsapp',
          handler: () => {
            const url = `https://wa.me/?text=${encodeURIComponent(sbarText)}`;
            window.open(url, '_blank', 'noopener,noreferrer');
          },
        },
        {
          text: this.t('Hantar E-mel Rujukan', 'Send Clinical Referral Email'),
          icon: 'mail-outline',
          handler: () => {
            const subject = encodeURIComponent(
              `[SBAR CXR AI] ${this.patientName || this.t('Pesakit', 'Patient')} — ${this.t('Skor TB', 'TB Score')} ${this.getDisplayedProbability()}%`
            );
            const body = encodeURIComponent(sbarText);
            window.location.href = `mailto:?subject=${subject}&body=${body}`;
          },
        },
        {
          text: this.t('Muat Turun Laporan HTML Rasmi', 'Download Official HTML Report'),
          icon: 'download-outline',
          handler: () => {
            this.downloadReportHtml();
          },
        },
        {
          text: this.t('Buka & Cetak / Simpan PDF', 'View & Print / Save PDF'),
          icon: 'print-outline',
          handler: () => {
            this.viewReport();
          },
        },
        {
          text: this.t('Tutup', 'Cancel'),
          role: 'cancel',
          icon: 'close-outline',
        },
      ],
    });
    await sheet.present();
  }

  async viewReport() {
    if (!this.hasReportAvailable || this.isExportingPdf) return;
    const failSafe = this.evaluateClinicalFailSafe();
    if (failSafe.blocked && failSafe.reason) {
      await this.presentToast(failSafe.reason);
      return;
    }
    if (!(await this.ensureAuthenticatedForReport('view'))) {
      return;
    }
    if (!this.generatedReportHtml) {
      return;
    }

    this.isExportingPdf = true;
    const safeRef = (this.reportRefId || 'REF-00000000').replace(/[^A-Za-z0-9_-]/g, '');
    const pdfFilename = `SPECTRA_Report_${safeRef}.pdf`;
    try {
      const pdfBlob = await lastValueFrom(
        this.imageService.downloadOfficialReportPdf({
          ref_id: this.reportRefId || undefined,
          report_html: this.generatedReportHtml,
          lang: this.currentLang,
        })
      );
      if (pdfBlob && pdfBlob.size >= 5) {
        const magic = new Uint8Array(await pdfBlob.slice(0, 5).arrayBuffer());
        const isPdf = magic[0] === 0x25 && magic[1] === 0x50 && magic[2] === 0x44 && magic[3] === 0x46 && magic[4] === 0x2d;
        if (isPdf) {
          const pdfUrl = URL.createObjectURL(pdfBlob);
          this.triggerBlobUrlDownload(pdfUrl, pdfFilename);
          await this.presentToast(
            failSafe.reason
              ? this.t(
                  `Laporan PDF rasmi dimuat turun (${pdfFilename}). Semakan MO wajib kerana amaran keselamatan.`,
                  `Official PDF report downloaded (${pdfFilename}). Direct MO review required per safety notice.`
                )
              : this.t(
                  `Laporan PDF rasmi dimuat turun: ${pdfFilename}.`,
                  `Official PDF report downloaded: ${pdfFilename}.`
                )
          );
          setTimeout(() => URL.revokeObjectURL(pdfUrl), 60000);
          return;
        }
      }
      throw new Error('Invalid PDF magic header');
    } catch (pdfErr) {
      console.warn('PDF export fallback to HTML report:', pdfErr);
      const filename = this.getReportFilename();
      this.triggerHtmlBlobDownload(this.generatedReportHtml, filename);
      await this.presentToast(
        this.t(
          `Eksport PDF gagal sementara — laporan rasmi HTML dimuat turun sebagai ${filename}.`,
          `PDF export temporarily unavailable — official HTML report downloaded as ${filename}.`
        )
      );
    } finally {
      this.isExportingPdf = false;
    }
  }
}
