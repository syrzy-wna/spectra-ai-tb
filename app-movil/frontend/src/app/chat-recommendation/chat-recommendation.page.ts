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

import { Component, OnDestroy, OnInit, ViewChild } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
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
} from 'ionicons/icons';
import { ChatService } from '../services/chat.service';
import { ChatContextService } from '../services/chat-context.service';
import { AppLang, LanguageService } from '../services/language.service';
import { MarkdownFormatPipe } from 'src/app/pipes/markdown-format.pipe';
import { TypewriterService } from '../services/typewriter.service';
import { ChatMsg } from 'src/models/chat.model';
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

  private readonly quickPromptsMs: string[] = [
    'Apakah laluan saringan LHI 2025–2030?',
    'Ujian GeneXpert, TB-LAMP & LDCT',
    'Program On-Time Access (OTA) & DOT/VOT',
    'Akta 852, Spirometri & Vaksinasi LHI',
  ];

  private readonly quickPromptsEn: string[] = [
    'Explain the LHI 2025–2030 care pathway',
    'GeneXpert, TB-LAMP & LDCT indications',
    'On-Time Access (OTA), PFET & DOT/VOT',
    'Act 852 cessation, Spirometry & vaccines',
  ];

  get quickPrompts(): string[] {
    return this.currentLang === 'en' ? this.quickPromptsEn : this.quickPromptsMs;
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
    public langSvc: LanguageService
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
    if (ctx?.probability != null) {
      this.tbProbability = +((ctx.probability || 0) * 100).toFixed(1);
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
    if (!q) return;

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
      // 3) Hantar soalan ke pelayan
      const ctx = this.chatContext.getDiagnosisContext();
      const markdown = await this.chatService.askRecommendation(q, ctx, this.currentLang);

      // Hentikan animasi sebelumnya jika masih berjalan
      this.cancelTyping?.();

      // 4) Tetapkan teks penuh dan animasikan paparan
      bot.text = markdown || this.t('(Tiada jawapan diterima)', '(No response received)');
      this.cancelTyping = this.typewriter.animateMsg(bot, {
        typingSpeedMs: 12,
        smartPauses: true,
        onTick: () => this.scrollToBottom(),
      });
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
    }
  }

  async scrollToBottom() {
    try {
      await this.content?.scrollToBottom(200);
    } catch {}
  }

  closeModal() {
    this.cancelTyping?.();
    this.modalController.dismiss();
  }
}
