/**
 * ChatRecommendationPage
 *
 * Komponen yang membenarkan interaksi pengguna dengan pembantu klinikal berasaskan AI,
 * yang menawarkan cadangan klinikal berdasarkan kebarangkalian anggaran tuberkulosis (tibi).
 *
 * Fungsi utama:
 * - Mengambil konteks diagnosis (kebarangkalian + imej) daripada `ChatContextService`.
 * - Memaparkan mesej permulaan berdasarkan tahap risiko tuberkulosis.
 * - Menghantar soalan pengguna ke pelayan menggunakan `ChatService` dan memaparkan respons model.
 * - Respons pembantu AI diformat menggunakan Markdown di halaman ini.
 * - Menyediakan butang untuk menutup tetingkap modal perbualan.
 */

import { Component, OnDestroy, OnInit, Optional, ViewChild } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { Router } from '@angular/router';
import { Subscription } from 'rxjs';
import {
  IonContent,
  IonToolbar,
  IonButtons,
  IonInput,
  IonIcon,
  ModalController,
  ToastController,
} from '@ionic/angular/standalone';
import { addIcons } from 'ionicons';
import {
  closeOutline,
  send,
  sparklesOutline,
  hardwareChipOutline,
  documentOutline,
  shieldCheckmarkOutline,
  copyOutline,
  refreshOutline,
  heartOutline,
  alertCircleOutline,
  bookOutline,
  checkmarkCircleOutline,
  flashOutline,
  warningOutline,
  libraryOutline,
  searchOutline,
  chevronDownOutline,
  chevronUpOutline,
} from 'ionicons/icons';
import { ChatService } from '../services/chat.service';
import { ChatContextService } from '../services/chat-context.service';
import { AppLang, LanguageService } from '../services/language.service';
import { MarkdownFormatPipe } from 'src/app/pipes/markdown-format.pipe';
import { TypewriterService } from '../services/typewriter.service';
import { ChatMsg, VerifiedQAItem } from 'src/models/chat.model';
import { ChatStateService } from '../services/chat-state.service';

@Component({
  selector: 'app-chat-recommendation',
  templateUrl: './chat-recommendation.page.html',
  styleUrls: ['./chat-recommendation.page.scss'],
  standalone: true,
  imports: [
    CommonModule,
    FormsModule,
    IonContent,
    IonToolbar,
    IonButtons,
    IonInput,
    IonIcon,
    MarkdownFormatPipe,
  ],
})
export class ChatRecommendationPage implements OnInit, OnDestroy {
  tbProbability: number = 0;
  neuralTbProbability: number | null = null;
  primaryBadgeLabelMs = 'Skor Tibi:';
  primaryBadgeLabelEn = 'TB Score:';
  isSending = false;
  imagePreview: string | null = null;
  isDicom = false;
  fileName?: string;
  ctrDisplay = '';
  ctrElevated = false;
  bayesPpvDisplay = '';
  modelVersionLabel = '';
  currentLang: AppLang = 'ms';

  chatMessages: ChatMsg[] = [];
  currentMessage = '';
  serverQuickPrompts: string[] = [];

  qaPanelOpen = false;
  qaLoading = false;
  qaError = '';
  verifiedQaItems: VerifiedQAItem[] = [];
  verifiedQaTotal = 0;
  verifiedQaDomainCounts: Record<string, number> = {};
  qaSearchText = '';
  qaSelectedDomain = 'all';
  qaSelectedLang: 'all' | 'ms' | 'en' = 'all';

  private readonly domainLabelsMs: Record<string, string> = {
    tb_active_workup: 'Saringan & Rawatan PTB',
    pkd_contact_ltbi: 'PKD Kontak & LTBI',
    lhi_nodule_cancer: 'LHI Nodul / LDCT',
    pleural_pneumothorax: 'Pleura & Pneumotoraks',
    cap_copd_ild_hf: 'CAP / COPD / ILD / HF',
    out_of_scope: 'Luar Skop Klinikal',
  };

  private readonly domainLabelsEn: Record<string, string> = {
    tb_active_workup: 'Active TB Workup',
    pkd_contact_ltbi: 'PKD Contact & LTBI',
    lhi_nodule_cancer: 'LHI Nodule / LDCT',
    pleural_pneumothorax: 'Pleura & Pneumothorax',
    cap_copd_ild_hf: 'CAP / COPD / ILD / HF',
    out_of_scope: 'Out of Clinical Scope',
  };

  get quickPrompts(): string[] {
    if (this.serverQuickPrompts.length > 0) {
      return this.serverQuickPrompts;
    }
    const ctx = this.chatContext.getDiagnosisContext?.();
    const isV26 = (ctx?.modelVersion || '').toLowerCase().includes('v2.6') || (ctx?.spectraV2?.model_version || '').toLowerCase().includes('v2_6');
    const sup = ctx?.spectraV2?.supported_classes_pct;
    const eff = Number(ctx?.detailScores?.['effusion'] ?? 0);
    const nod = Number(ctx?.detailScores?.['nodules'] ?? 0);
    const chips: string[] = [];
    const ptxThr = isV26 ? 40 : 20;
    const spnThr = isV26 ? 35 : 25;
    const massThr = isV26 ? 40 : 25;
    const effThr = isV26 ? 40 : 35;
    if ((sup?.['CRIT_PNEUMOTHORAX'] ?? 0) >= ptxThr) {
      chips.push(
        this.currentLang === 'en'
          ? 'Urgent Pneumothorax management & decompression criteria (BTS 2023)'
          : 'Tindakan kecemasan Pneumotoraks & kriteria dekompresi (BTS 2023)'
      );
    }
    if ((sup?.['CA_SPN_NODULE'] ?? 0) >= spnThr || (sup?.['CA_MASS'] ?? 0) >= massThr || nod >= spnThr) {
      chips.push(
        this.currentLang === 'en'
          ? 'Fleischner 2017 & LCNM LDCT referral criteria for nodule/mass'
          : 'Kriteria Fleischner 2017 & rujukan LDCT bagi nodul/ketulan'
      );
    }
    if (eff >= effThr || (sup?.['PLEURA_EFFUSION_RIGHT'] ?? 0) >= effThr || (sup?.['PLEURA_EFFUSION_LEFT'] ?? 0) >= effThr) {
      chips.push(
        this.currentLang === 'en'
          ? 'TB pleurisy vs parapneumonic effusion diagnostic workup'
          : 'Pembezaan Efusi Pleura TB berbanding Parapneumonic (BTS 2023)'
      );
    }
    if (this.ctrElevated || (sup?.['CARDIO_CARDIOMEGALY'] ?? 0) >= 50) {
      chips.push(
        this.currentLang === 'en'
          ? 'KKM Heart Failure 5th Ed evaluation for elevated CTR'
          : 'Penilaian Kardiomegali / CTR meningkat mengikut CPG Heart Failure KKM'
      );
    }
    const defaults = this.currentLang === 'en'
      ? [
          'MOH TB CPG 4th Ed: Sputum AFB x3 & GeneXpert MTB/RIF workup',
          'PKD contact tracing, MyTB notification & IGRA/LTBI pathway',
          'LHI 2025–2030: Spirometry, Act 852 cessation & OTA/PFET',
          'Standard 2HRZE / 4HR weight-band doses & monitoring',
        ]
      : [
          'CPG TB KKM Edisi ke-4: Ujian Kahak AFB x3 & GeneXpert MTB/RIF',
          'Tindakan PKD: Pengesanan kontak rapat, MyTB & saringan LTBI',
          'LHI 2025–2030 & GP 2026: Spirometri, Akta 852 & OTA/PFET',
          'Regimen 2HRZE / 4HR, pemantauan LFT & DOT/VOT KKM',
        ];
    return [...chips, ...defaults].slice(0, 4);
  }

  formatDomainLabel(domain?: string): string {
    if (!domain) return '';
    return (this.currentLang === 'en' ? this.domainLabelsEn[domain] : this.domainLabelsMs[domain]) || domain;
  }

  @ViewChild(IonContent) content!: IonContent;
  private cancelTyping?: () => void;
  private langSub?: Subscription;

  constructor(
    private chatService: ChatService,
    private chatContext: ChatContextService,
    private modalController: ModalController,
    private toastController: ToastController,
    private typewriter: TypewriterService,
    private chatState: ChatStateService,
    public langSvc: LanguageService,
    @Optional() private router?: Router
  ) {
    addIcons({
      closeOutline,
      send,
      sparklesOutline,
      hardwareChipOutline,
      documentOutline,
      shieldCheckmarkOutline,
      copyOutline,
      refreshOutline,
      heartOutline,
      alertCircleOutline,
      bookOutline,
      checkmarkCircleOutline,
      flashOutline,
      warningOutline,
      libraryOutline,
      searchOutline,
      chevronDownOutline,
      chevronUpOutline,
    });
  }

  ngOnInit() {
    this.currentLang = this.langSvc.getLang();
    this.langSub = this.langSvc.lang$.subscribe((lang) => {
      if (lang !== this.currentLang) {
        this.currentLang = lang;
      }
    });

    // Ambil konteks diagnosis semasa (kebarangkalian + pratonton imej + telemetri v2)
    const ctx = this.chatContext.getDiagnosisContext?.();
    if (ctx?.neuralTbPct != null) {
      this.neuralTbProbability = +Number(ctx.neuralTbPct).toFixed(1);
    }
    if (ctx?.topClassPct != null && ctx?.headlinePriorityTier != null && ctx.headlinePriorityTier <= 3 && !ctx?.tbFlag) {
      this.tbProbability = +Number(ctx.topClassPct).toFixed(1);
      this.primaryBadgeLabelMs = `${ctx.topClassMs || 'Temuan Utama'}:`;
      this.primaryBadgeLabelEn = `${ctx.topClassEn || 'Primary Finding'}:`;
    } else if (ctx?.probability != null) {
      this.tbProbability = +((ctx.probability || 0) * 100).toFixed(1);
      this.primaryBadgeLabelMs = 'Skor Tibi:';
      this.primaryBadgeLabelEn = 'TB Score:';
    }
    this.imagePreview = ctx?.imageUrl ?? null;
    this.modelVersionLabel = ctx?.modelVersion || '';
    if (ctx?.spectraV2?.ctr != null) {
      this.ctrDisplay = ctx.spectraV2.ctr.toFixed(2);
      this.ctrElevated = Boolean(ctx.spectraV2.ctr_valid !== false && ctx.spectraV2.ctr > 0.5);
    } else {
      this.ctrDisplay = '';
      this.ctrElevated = false;
    }
    if (ctx?.calibrationBayes?.posterior_ppv_pct != null) {
      this.bayesPpvDisplay = `${ctx.calibrationBayes.posterior_ppv_pct.toFixed(1)}%`;
    } else {
      this.bayesPpvDisplay = '';
    }

    // Muatkan mesej yang disimpan jika ada; jika tiada, mulakan dengan mesej alu-aluan
    const cached = this.chatState.getAll();

    if (cached.length > 0) {
      this.chatMessages = [...cached];
    } else {
      const intro: ChatMsg = {
        isUser: false,
        text: this.chatContext.buildIntroMessage(this.currentLang),
        renderedText: '',
        isTyping: true,
      };
      this.chatMessages.push(intro);

      this.cancelTyping = this.typewriter.animateMsg(intro, {
        typingSpeedMs: 14,
        smartPauses: true,
        onTick: () => this.scrollToBottom(),
      });
    }
    this.chatState.setAll(this.chatMessages);
    void this.loadVerifiedQa(false);
  }

  toggleQaPanel(): void {
    this.qaPanelOpen = !this.qaPanelOpen;
    if (this.qaPanelOpen && this.verifiedQaItems.length === 0 && !this.qaLoading) {
      void this.loadVerifiedQa(false);
    }
  }

  async loadVerifiedQa(forceRefresh = false): Promise<void> {
    if (this.qaLoading) return;
    this.qaLoading = true;
    this.qaError = '';
    try {
      const res = await this.chatService.fetchVerifiedQA(forceRefresh);
      if (res?.ok && Array.isArray(res.items)) {
        this.verifiedQaItems = res.items;
        this.verifiedQaTotal = res.total_count ?? res.items.length;
        this.verifiedQaDomainCounts = res.domains ?? {};
      }
    } catch {
      this.qaError = this.t(
        'Tidak dapat memuatkan bank Q&A disahkan.',
        'Unable to load verified Q&A bank.'
      );
    } finally {
      this.qaLoading = false;
    }
  }

  get filteredVerifiedQa(): VerifiedQAItem[] {
    const kw = (this.qaSearchText || '').trim().toLowerCase();
    return this.verifiedQaItems.filter((it) => {
      if (this.qaSelectedDomain !== 'all' && it.clinical_domain !== this.qaSelectedDomain) {
        return false;
      }
      if (this.qaSelectedLang !== 'all' && String(it.lang || '').toLowerCase() !== this.qaSelectedLang) {
        return false;
      }
      if (kw) {
        const citeStr = (it.citations || []).map((c) => c.title || '').join(' ').toLowerCase();
        if (
          !it.question.toLowerCase().includes(kw)
          && !it.answer.toLowerCase().includes(kw)
          && !citeStr.includes(kw)
        ) {
          return false;
        }
      }
      return true;
    });
  }

  selectVerifiedQA(item: VerifiedQAItem): void {
    if (!item?.question || !item?.answer) return;
    this.cancelTyping?.();
    this.qaPanelOpen = false;

    this.chatMessages.push({
      isUser: true,
      text: item.question,
      renderedText: item.question,
    });
    this.chatMessages.push({
      isUser: false,
      text: item.answer,
      renderedText: item.answer,
      isTyping: false,
      metadata: {
        clinical_domain: item.clinical_domain,
        thinking_effort: 'LOW',
        emergency_banner: false,
        grounding_score: item.grounding_score,
        grounding_passed: true,
        decision_confidence: 1.0,
        decision_source: 'verified_qa_cache',
        clinical_model: item.model || 'gemini-4-hydrogen',
        retrieval_source: 'verified_qa_cache',
        cache_hit: true,
        degraded_mode: false,
        degraded_reason: null,
        safety_intervention: false,
        citations: item.citations || [],
        latency_ms: 0,
      },
    });
    this.chatState.setAll(this.chatMessages);
    setTimeout(() => this.scrollToBottom(), 40);
  }

  ngOnDestroy(): void {
    this.langSub?.unsubscribe();
    this.cancelTyping?.();
  }

  t(ms: string, en: string): string {
    return this.currentLang === 'en' ? en : ms;
  }

  setLanguage(lang: AppLang): void {
    if (lang === this.currentLang) return;
    this.currentLang = lang;
    this.langSvc.setLang(lang);
    const hasOnlyIntro = this.chatMessages.length <= 1 && !this.chatMessages[0]?.isUser;
    if (hasOnlyIntro) {
      this.resetChatConversation();
    }
  }

  async copyMessage(text: string): Promise<void> {
    if (!text) return;
    const clean = text.replace(/\*\*/g, '').trim();
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(clean);
      } else {
        const ta = document.createElement('textarea');
        ta.value = clean;
        ta.style.position = 'fixed';
        ta.style.left = '-9999px';
        document.body.appendChild(ta);
        ta.select();
        document.execCommand('copy');
        document.body.removeChild(ta);
      }
      const toast = await this.toastController.create({
        message: this.t(
          'Nota klinikal berjaya disalin.',
          'Clinical note copied to clipboard.'
        ),
        duration: 2200,
        position: 'bottom',
        cssClass: 'toast-white',
      });
      await toast.present();
    } catch (err) {
      console.warn('Gagal menyalin nota:', err);
    }
  }

  resetChatConversation(): void {
    this.cancelTyping?.();
    this.chatState.clear();
    const intro: ChatMsg = {
      isUser: false,
      text: this.chatContext.buildIntroMessage(this.currentLang),
      renderedText: '',
      isTyping: true,
    };
    this.chatMessages = [intro];
    this.cancelTyping = this.typewriter.animateMsg(intro, {
      typingSpeedMs: 14,
      smartPauses: true,
      onTick: () => this.scrollToBottom(),
    });
    this.chatState.setAll(this.chatMessages);
  }

  askQuickPrompt(promptText: string) {
    this.currentMessage = promptText;
    this.sendMessage();
  }

  async sendMessage() {
    const q = (this.currentMessage || '').trim();
    if (!q || this.isSending) return;
    this.isSending = true;

    const historyTurns = this.chatMessages
      .filter((m) => !m.isTyping && Boolean(m.text?.trim()))
      .slice(-6)
      .map((m) => ({ role: (m.isUser ? 'user' : 'assistant') as 'user' | 'assistant', text: m.text }));

    // 1) Tambah mesej pengguna (tanpa animasi)
    this.chatMessages.push({
      isUser: true,
      text: q,
      renderedText: q,
    });
    this.chatState.setAll(this.chatMessages);
    this.currentMessage = '';
    this.scrollToBottom();

    // 2) Ruang letak mesej pembantu AI dengan animasi penaipan
    const bot: ChatMsg = {
      isUser: false,
      text: '',
      renderedText: '',
      isTyping: true,
    };
    this.chatMessages.push(bot);
    this.chatState.setAll(this.chatMessages);
    this.scrollToBottom();

    try {
      // 3) Hantar soalan melalui laluan SSE streaming + sandaran /recommendation
      const ctx = this.chatContext.getDiagnosisContext();
      let streamedAny = false;
      const reply = await this.chatService.streamClinicalAssistant(q, ctx, this.currentLang, {
        onTriage: (triageMeta) => {
          bot.metadata = { ...(bot.metadata || {}), ...triageMeta };
        },
        onDelta: (deltaText) => {
          if (!streamedAny) {
            this.cancelTyping?.();
            streamedAny = true;
          }
          bot.text += deltaText;
          bot.renderedText = bot.text;
          this.scrollToBottom();
        },
      }, historyTurns);

      this.cancelTyping?.();
      bot.metadata = reply.metadata;
      if (reply.metadata?.quick_chips?.length) {
        this.serverQuickPrompts = [...reply.metadata.quick_chips];
      }

      const finalText = reply.content || this.t('(Tiada jawapan diterima)', '(No response received)');
      if (streamedAny) {
        bot.isTyping = false;
        bot.text = finalText;
        bot.renderedText = finalText;
        this.scrollToBottom();
      } else {
        bot.text = finalText;
        this.cancelTyping = this.typewriter.animateMsg(bot, {
          typingSpeedMs: 12,
          smartPauses: true,
          onTick: () => this.scrollToBottom(),
        });
      }
      this.chatState.setAll(this.chatMessages);

    } catch (e) {
      this.cancelTyping?.();
      bot.isTyping = false;
      bot.text = this.t(
        '**Ralat:** Tidak dapat memperoleh jawapan buat masa ini. Sila cuba lagi.',
        '**Error:** Unable to retrieve a clinical response right now. Please try again.'
      );
      bot.renderedText = bot.text;
      this.chatState.setAll(this.chatMessages);
    } finally {
      this.isSending = false;
    }
  }

  async scrollToBottom() {
    try {
      await this.content?.scrollToBottom(200);
    } catch {}
  }

  async closeModal() {
    this.cancelTyping?.();
    for (const msg of this.chatMessages) {
      if (msg.isTyping && msg.text) {
        msg.isTyping = false;
        msg.renderedText = msg.text;
      }
    }
    this.chatState.setAll(this.chatMessages);
    try {
      const dismissed = await this.modalController.dismiss();
      if (!dismissed && this.router) {
        await this.router.navigateByUrl('/home');
      }
    } catch {
      await this.router?.navigateByUrl('/home');
    }
  }
}
