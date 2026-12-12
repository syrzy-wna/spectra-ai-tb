import { Component, HostListener, OnDestroy, OnInit } from '@angular/core';
import { CommonModule } from '@angular/common';
import { Subscription } from 'rxjs';
import { IonIcon, ModalController } from '@ionic/angular/standalone';
import { addIcons } from 'ionicons';
import { closeOutline, sparklesOutline, shieldCheckmarkOutline, rocketOutline } from 'ionicons/icons';
import { AppLang, LanguageService } from '../../services/language.service';
import {
  CURRENT_APP_VERSION,
  VERSION_HISTORY_ENTRIES,
  VersionReleaseEntry,
} from './version-history.data';

@Component({
  selector: 'app-version-history-modal',
  standalone: true,
  imports: [CommonModule, IonIcon],
  template: `
    <div
      class="sp-vh-shell"
      role="dialog"
      aria-modal="true"
      aria-labelledby="sp-vh-title"
    >
      <div class="sp-vh-accent"></div>

      <!-- Sticky Header -->
      <header class="sp-vh-header">
        <div class="sp-vh-header__left">
          <div class="sp-vh-eyebrow">
            <ion-icon name="sparkles-outline"></ion-icon>
            <span>SPECTRA AI-TB · {{ currentVersion }}</span>
          </div>
          <h2 id="sp-vh-title">
            {{ t('Apa Yang Baharu & Sejarah Versi', "What's New & Version History") }}
          </h2>
          <p class="sp-vh-subtitle">
            {{
              t(
                'Evolusi penuh sistem sokongan saringan radiografi dada KKM / PKD Kuala Nerus dari v1.x hingga v2.6.1.',
                'Complete evolution of the MOH / PKD Kuala Nerus CXR screening CDSS from v1.x to v2.6.1.'
              )
            }}
          </p>
        </div>
        <button
          type="button"
          class="sp-vh-close-btn"
          [attr.aria-label]="t('Tutup sejarah versi', 'Close version history')"
          (click)="dismiss()"
        >
          <ion-icon name="close-outline"></ion-icon>
        </button>
      </header>

      <!-- Scrollable Version Timeline Body -->
      <div class="sp-vh-body">
        <article
          class="sp-vh-card"
          *ngFor="let entry of entries"
          [class.sp-vh-card--latest]="entry.isLatest"
        >
          <div class="sp-vh-card__head">
            <div class="sp-vh-card__ver-wrap">
              <span class="sp-vh-version">{{ entry.version }}</span>
              <span
                class="sp-vh-badge"
                [class.sp-vh-badge--latest]="entry.isLatest"
              >
                {{ currentLang === 'en' ? entry.badgeEn : entry.badgeMs }}
              </span>
            </div>
            <span class="sp-vh-date">{{ entry.date }}</span>
          </div>

          <h3 class="sp-vh-card__title">
            {{ currentLang === 'en' ? entry.titleEn : entry.titleMs }}
          </h3>

          <ul class="sp-vh-list">
            <li
              *ngFor="
                let bullet of currentLang === 'en'
                  ? entry.highlightsEn
                  : entry.highlightsMs
              "
            >
              {{ bullet }}
            </li>
          </ul>
        </article>
      </div>

      <!-- Sticky Footer CTA -->
      <footer class="sp-vh-footer">
        <div class="sp-vh-footer__note">
          <ion-icon name="shield-checkmark-outline"></ion-icon>
          <span>
            {{
              t(
                'CDSS sokongan saringan · Keputusan klinikal kekal tanggungjawab Pegawai Perubatan (MO).',
                'Clinical screening CDSS · Final clinical decisions remain with the reviewing Medical Officer.'
              )
            }}
          </span>
        </div>
        <button type="button" class="sp-vh-cta-btn" (click)="dismiss()">
          {{ t('Faham & Teruskan', 'Got It & Continue') }}
        </button>
      </footer>
    </div>
  `,
  styles: [
    `
      :host {
        display: flex;
        flex-direction: column;
        width: 100%;
        height: 100%;
        background: #ffffff;
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
      }

      .sp-vh-shell {
        display: flex;
        flex-direction: column;
        height: 100%;
        max-height: 92vh;
        overflow: hidden;
        color: #0f172a;
      }

      .sp-vh-accent {
        height: 4px;
        flex-shrink: 0;
        background: linear-gradient(90deg, #005bac, #0d9488);
      }

      .sp-vh-header {
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        gap: 12px;
        padding: 16px 20px 14px;
        background: #ffffff;
        border-bottom: 1px solid #e2e8f0;
        flex-shrink: 0;
      }

      .sp-vh-eyebrow {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        color: #005bac;
        text-transform: uppercase;
        margin-bottom: 4px;
      }

      .sp-vh-header h2 {
        margin: 0;
        font-size: 1.15rem;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.25;
      }

      .sp-vh-subtitle {
        margin: 4px 0 0;
        font-size: 0.8rem;
        color: #475569;
        line-height: 1.45;
      }

      .sp-vh-close-btn {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 34px;
        height: 34px;
        border-radius: 999px;
        border: 1px solid #cbd5e1;
        background: #f8fafc;
        color: #334155;
        font-size: 1.15rem;
        cursor: pointer;
        flex-shrink: 0;
        transition: background 150ms ease, color 150ms ease;
      }

      .sp-vh-close-btn:hover {
        background: #e2e8f0;
        color: #0f172a;
      }

      .sp-vh-body {
        flex: 1 1 auto;
        max-height: 70vh;
        overflow-y: auto;
        padding: 16px 20px;
        display: flex;
        flex-direction: column;
        gap: 12px;
        background: #f8fafc;
      }

      .sp-vh-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 14px 16px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
      }

      .sp-vh-card--latest {
        border-color: #005bac;
        background: linear-gradient(180deg, #f0f7ff 0%, #ffffff 38%);
        box-shadow: 0 6px 18px rgba(0, 91, 172, 0.12);
      }

      .sp-vh-card__head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        flex-wrap: wrap;
        margin-bottom: 6px;
      }

      .sp-vh-card__ver-wrap {
        display: inline-flex;
        align-items: center;
        gap: 8px;
      }

      .sp-vh-version {
        font-size: 0.96rem;
        font-weight: 800;
        color: #0f172a;
      }

      .sp-vh-badge {
        display: inline-flex;
        align-items: center;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        background: #e2e8f0;
        color: #334155;
      }

      .sp-vh-badge--latest {
        background: #10b981;
        color: #ffffff;
      }

      .sp-vh-date {
        font-size: 0.74rem;
        font-weight: 600;
        color: #64748b;
      }

      .sp-vh-card__title {
        margin: 0 0 8px;
        font-size: 0.88rem;
        font-weight: 700;
        color: #1e293b;
      }

      .sp-vh-list {
        margin: 0;
        padding-left: 18px;
        display: flex;
        flex-direction: column;
        gap: 4px;
      }

      .sp-vh-list li {
        font-size: 0.8rem;
        line-height: 1.48;
        color: #334155;
      }

      .sp-vh-footer {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        padding: 12px 20px;
        background: #ffffff;
        border-top: 1px solid #e2e8f0;
        flex-shrink: 0;
        flex-wrap: wrap;
      }

      .sp-vh-footer__note {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 0.72rem;
        color: #475569;
        flex: 1 1 240px;
      }

      .sp-vh-footer__note ion-icon {
        color: #005bac;
        font-size: 0.95rem;
        flex-shrink: 0;
      }

      .sp-vh-cta-btn {
        padding: 10px 18px;
        border-radius: 10px;
        border: none;
        background: linear-gradient(135deg, #005bac, #004687);
        color: #ffffff;
        font-size: 0.84rem;
        font-weight: 700;
        cursor: pointer;
        white-space: nowrap;
        box-shadow: 0 4px 12px rgba(0, 91, 172, 0.22);
      }

      .sp-vh-cta-btn:hover {
        filter: brightness(1.06);
      }

      @media (max-width: 520px) {
        .sp-vh-header,
        .sp-vh-body,
        .sp-vh-footer {
          padding-left: 14px;
          padding-right: 14px;
        }
        .sp-vh-cta-btn {
          width: 100%;
          text-align: center;
        }
      }
    `,
  ],
})
export class VersionHistoryModalComponent implements OnInit, OnDestroy {
  readonly currentVersion = CURRENT_APP_VERSION;
  readonly entries: VersionReleaseEntry[] = VERSION_HISTORY_ENTRIES;
  currentLang: AppLang = 'ms';
  private langSub?: Subscription;

  constructor(
    private modalController: ModalController,
    private langSvc: LanguageService
  ) {
    addIcons({ closeOutline, sparklesOutline, shieldCheckmarkOutline, rocketOutline });
  }

  ngOnInit(): void {
    this.currentLang = this.langSvc.getLang();
    this.langSub = this.langSvc.lang$.subscribe((lang) => {
      this.currentLang = lang;
    });
  }

  ngOnDestroy(): void {
    this.langSub?.unsubscribe();
  }

  @HostListener('document:keydown.escape')
  onEscapeKey(): void {
    void this.dismiss();
  }

  t(ms: string, en: string): string {
    return this.currentLang === 'en' ? en : ms;
  }

  async dismiss(): Promise<void> {
    await this.modalController.dismiss({ seenVersion: this.currentVersion });
  }
}
