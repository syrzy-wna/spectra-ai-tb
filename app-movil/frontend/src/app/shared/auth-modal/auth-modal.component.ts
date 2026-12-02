import { Component, Input, OnDestroy, OnInit } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { Subscription } from 'rxjs';
import {
  IonContent,
  IonIcon,
  IonSpinner,
  ModalController,
} from '@ionic/angular/standalone';
import { addIcons } from 'ionicons';
import {
  closeOutline,
  eyeOutline,
  eyeOffOutline,
  lockClosedOutline,
  mailOutline,
  shieldCheckmarkOutline,
  personOutline,
  businessOutline,
  alertCircleOutline,
} from 'ionicons/icons';
import { AuthService, AuthUser, PendingReportAction } from '../../services/auth.service';
import { AppLang, LanguageService } from '../../services/language.service';

@Component({
  selector: 'app-auth-modal',
  standalone: true,
  imports: [CommonModule, FormsModule, IonContent, IonIcon, IonSpinner],
  template: `
    <ion-content class="sp-auth-content">
      <div class="sp-auth-shell">
        <div class="sp-auth-accent"></div>

        <!-- Pengepala Modal -->
        <div class="sp-auth-header">
          <div class="sp-auth-header__title-wrap">
            <div class="sp-auth-header__badge">
              <ion-icon name="shield-checkmark-outline"></ion-icon>
              <span>SPECTRA AI-TB · KKM</span>
            </div>
            <h2>{{ modalTitle }}</h2>
            <p class="sp-auth-header__sub">
              {{
                pendingAction === 'analyze'
                  ? t(
                      'Sila log masuk menggunakan akaun Google untuk meneruskan analisis X-Ray AI.',
                      'Please sign in with your Google account to run AI X-Ray analysis.'
                    )
                  : pendingAction
                    ? t('Log masuk untuk meneruskan akses dokumen klinikal anda.', 'Sign in to continue accessing your clinical document.')
                    : t('Log masuk dengan Akaun Google untuk menjalankan analisis X-Ray AI & menjana laporan klinikal rasmi PDF.', 'Sign in with your Google account to run AI X-Ray analysis and generate official clinical PDF reports.')
              }}
            </p>
          </div>
          <button
            type="button"
            class="sp-auth-close-btn"
            [attr.aria-label]="t('Tutup', 'Close')"
            (click)="dismiss()"
          >
            <ion-icon name="close-outline"></ion-icon>
          </button>
        </div>

        <!-- Sepanduk Konteks (Jika dibuka daripada tindakan laporan) -->
        <div class="sp-auth-context" *ngIf="pendingAction">
          <ion-icon name="lock-closed-outline"></ion-icon>
          <span [innerHTML]="contextBannerHtml"></span>
        </div>

        <!-- Log Masuk Pantas Akaun Google -->
        <div class="sp-auth-google-wrap" *ngIf="googleEnabled">
          <button
            type="button"
            class="sp-google-btn"
            [disabled]="isSubmitting"
            (click)="onGoogleLogin()"
          >
            <svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true">
              <path fill="#4285F4" d="M23.745 12.27c0-.7-.06-1.4-.19-2.07H12v4.51h6.6c-.29 1.52-1.14 2.82-2.4 3.68v3.05h3.88c2.27-2.09 3.665-5.17 3.665-9.17Z"/>
              <path fill="#34A853" d="M12 24c3.3 0 6.08-1.09 8.1-2.96l-3.88-3.05c-1.08.72-2.45 1.16-4.22 1.16-3.24 0-5.99-2.19-6.97-5.14H1.05v3.14C3.05 21.14 7.21 24 12 24Z"/>
              <path fill="#FBBC05" d="M5.03 14.01c-.25-.72-.39-1.49-.39-2.29s.14-1.57.39-2.29V6.29H1.05C.38 7.64 0 9.15 0 11.72s.38 4.08 1.05 5.43l3.98-3.14Z"/>
              <path fill="#EA4335" d="M12 4.75c1.79 0 3.41.62 4.68 1.83l3.51-3.51C18.07 1.19 15.3 0 12 0 7.21 0 3.05 2.86 1.05 6.97l3.98 3.14c.98-2.95 3.73-5.36 6.97-5.36Z"/>
            </svg>
            <ion-spinner *ngIf="isGoogleLoading" name="crescent" style="width:16px;height:16px;"></ion-spinner>
            <span>
              {{
                isGoogleLoading
                  ? t('Menghubungkan Akaun Google...', 'Connecting Google Account...')
                  : t('Teruskan dengan Akaun Google', 'Continue with Google')
              }}
            </span>
          </button>

          <div class="sp-auth-divider">
            <span>{{ t('atau guna alamat e-mel', 'or continue with email') }}</span>
          </div>
        </div>

        <!-- Suis Segmen Log Masuk | Daftar Akaun -->
        <div class="sp-auth-tabs" role="tablist">
          <button
            type="button"
            role="tab"
            [class.active]="mode === 'login'"
            (click)="switchMode('login')"
          >
            {{ t('Log Masuk', 'Sign In') }}
          </button>
          <button
            type="button"
            role="tab"
            [class.active]="mode === 'register'"
            (click)="switchMode('register')"
          >
            {{ t('Daftar Akaun', 'Create Account') }}
          </button>
        </div>

        <!-- Mesej Ralat -->
        <div class="sp-auth-error" *ngIf="errorMessage" role="alert">
          <ion-icon name="alert-circle-outline"></ion-icon>
          <span>{{ errorMessage }}</span>
        </div>

        <!-- Borang E-mel & Kata Laluan -->
        <form class="sp-auth-form" (ngSubmit)="onEmailSubmit()">
          <div class="sp-auth-field">
            <label for="sp-auth-email">
              <ion-icon name="mail-outline"></ion-icon>
              <span>{{ t('Alamat E-mel', 'Email Address') }}</span>
            </label>
            <input
              id="sp-auth-email"
              name="email"
              type="email"
              autocomplete="email"
              required
              [(ngModel)]="email"
              [placeholder]="t('Contoh: dr.aiman@moh.gov.my', 'e.g., dr.aiman@moh.gov.my')"
            />
          </div>

          <div class="sp-auth-field">
            <label for="sp-auth-password">
              <ion-icon name="lock-closed-outline"></ion-icon>
              <span>{{ t('Kata Laluan', 'Password') }}</span>
            </label>
            <div class="sp-auth-pw-wrap">
              <input
                id="sp-auth-password"
                name="password"
                [type]="showPassword ? 'text' : 'password'"
                [attr.autocomplete]="mode === 'login' ? 'current-password' : 'new-password'"
                required
                [(ngModel)]="password"
                [placeholder]="
                  mode === 'login'
                    ? t('Masukkan kata laluan anda', 'Enter your password')
                    : t('Minimum 8 aksara (huruf & nombor)', 'Minimum 8 characters (letters & numbers)')
                "
              />
              <button
                type="button"
                class="sp-auth-pw-eye"
                [attr.aria-label]="showPassword ? t('Sembunyi kata laluan', 'Hide password') : t('Papar kata laluan', 'Show password')"
                (click)="showPassword = !showPassword"
              >
                <ion-icon [name]="showPassword ? 'eye-off-outline' : 'eye-outline'"></ion-icon>
              </button>
            </div>
          </div>

          <ng-container *ngIf="mode === 'register'">
            <div class="sp-auth-field">
              <label for="sp-auth-confirm">
                <ion-icon name="lock-closed-outline"></ion-icon>
                <span>{{ t('Sahkan Kata Laluan', 'Confirm Password') }}</span>
              </label>
              <input
                id="sp-auth-confirm"
                name="confirmPassword"
                [type]="showPassword ? 'text' : 'password'"
                autocomplete="new-password"
                required
                [(ngModel)]="confirmPassword"
                [placeholder]="t('Masukkan semula kata laluan', 'Re-enter your password')"
              />
            </div>

            <div class="sp-auth-row2">
              <div class="sp-auth-field">
                <label for="sp-auth-name">
                  <ion-icon name="person-outline"></ion-icon>
                  <span>{{ t('Nama Penuh / Gelaran', 'Full Name / Title') }}</span>
                  <em class="sp-opt-tag">{{ t('Pilihan', 'Optional') }}</em>
                </label>
                <input
                  id="sp-auth-name"
                  name="fullName"
                  type="text"
                  autocomplete="name"
                  [(ngModel)]="fullName"
                  [placeholder]="t('Cth: Dr. Siti', 'e.g., Dr. Siti')"
                />
              </div>

              <div class="sp-auth-field">
                <label for="sp-auth-facility">
                  <ion-icon name="business-outline"></ion-icon>
                  <span>{{ t('Fasiliti / Klinik', 'Facility / Clinic') }}</span>
                  <em class="sp-opt-tag">{{ t('Pilihan', 'Optional') }}</em>
                </label>
                <input
                  id="sp-auth-facility"
                  name="facility"
                  type="text"
                  [(ngModel)]="facility"
                  [placeholder]="t('Cth: KK Kuala Nerus', 'e.g., KK Kuala Nerus')"
                />
              </div>
            </div>
            <p class="sp-auth-opt-note">
              {{ t('Nama & fasiliti digunakan bagi paparan profil dan rekod rujukan klinikal.', 'Name & facility are used for your profile badge and clinical report reference.') }}
            </p>
          </ng-container>

          <button
            type="submit"
            class="sp-btn-primary sp-auth-submit"
            [disabled]="isSubmitting"
          >
            <ion-spinner *ngIf="isEmailLoading" name="crescent" style="width:16px;height:16px;"></ion-spinner>
            <span>{{ primaryCtaLabel }}</span>
          </button>
        </form>

        <div class="sp-auth-switch-link">
          <span *ngIf="mode === 'login'" (click)="switchMode('register')">
            <ng-container *ngIf="currentLang !== 'en'; else regLinkEn">
              Belum mempunyai akaun? <strong>Daftar sekarang</strong>
            </ng-container>
            <ng-template #regLinkEn>
              Don't have an account? <strong>Create one</strong>
            </ng-template>
          </span>
          <span *ngIf="mode === 'register'" (click)="switchMode('login')">
            <ng-container *ngIf="currentLang !== 'en'; else loginLinkEn">
              Sudah mempunyai akaun? <strong>Log masuk</strong>
            </ng-container>
            <ng-template #loginLinkEn>
              Already have an account? <strong>Sign in</strong>
            </ng-template>
          </span>
        </div>

        <div class="sp-auth-footer">
          <p class="sp-auth-gov-note">
            {{ t('Akaun diperlukan bagi rekod capaian laporan klinikal serta pematuhan keselamatan data KKM.', 'Sign-in supports clinical report access auditing and MOH data governance compliance.') }}
          </p>
          <button type="button" class="sp-auth-later-btn" (click)="dismiss()">
            {{ t('Nanti Dahulu', 'Not Now') }}
          </button>
        </div>
      </div>
    </ion-content>
  `,
})
export class AuthModalComponent implements OnInit, OnDestroy {
  @Input() pendingAction: PendingReportAction | null = null;
  @Input() initialMode: 'login' | 'register' = 'login';

  mode: 'login' | 'register' = 'login';
  currentLang: AppLang = 'ms';
  googleEnabled = false;

  email = '';
  password = '';
  confirmPassword = '';
  fullName = '';
  facility = '';
  showPassword = false;

  isEmailLoading = false;
  isGoogleLoading = false;
  errorMessage = '';

  private langSub?: Subscription;
  private cfgSub?: Subscription;

  constructor(
    private modalCtrl: ModalController,
    private authService: AuthService,
    private langSvc: LanguageService
  ) {
    addIcons({
      closeOutline,
      eyeOutline,
      eyeOffOutline,
      lockClosedOutline,
      mailOutline,
      shieldCheckmarkOutline,
      personOutline,
      businessOutline,
      alertCircleOutline,
    });
  }

  ngOnInit(): void {
    this.mode = this.initialMode || 'login';
    this.currentLang = this.langSvc.getLang();
    this.langSub = this.langSvc.lang$.subscribe((l) => (this.currentLang = l));
    this.googleEnabled = this.authService.googleEnabled;
    this.cfgSub = this.authService.config$.subscribe((c) => {
      this.googleEnabled = Boolean(c?.google_enabled && c?.firebase);
    });
    if (!this.googleEnabled) {
      void this.authService.initSession();
    }
  }

  ngOnDestroy(): void {
    this.langSub?.unsubscribe();
    this.cfgSub?.unsubscribe();
  }

  t(ms: string, en: string): string {
    return this.langSvc.t(ms, en, this.currentLang);
  }

  get isSubmitting(): boolean {
    return this.isEmailLoading || this.isGoogleLoading;
  }

  get modalTitle(): string {
    if (this.pendingAction === 'analyze') {
      return this.t('Log Masuk untuk Analisis X-Ray AI', 'Sign In to Run AI X-Ray Analysis');
    }
    if (this.pendingAction) {
      return this.t('Log Masuk untuk Akses Laporan', 'Sign In to Access Clinical Report');
    }
    return this.mode === 'register'
      ? this.t('Daftar Akaun Pengguna', 'Create User Account')
      : this.t('Log Masuk Akaun Pengguna', 'Sign In to SPECTRA AI-TB');
  }

  get primaryCtaLabel(): string {
    if (this.isEmailLoading) {
      return this.t('Mengesahkan akaun...', 'Authenticating...');
    }
    if (this.mode === 'register') {
      return this.pendingAction
        ? this.t('Daftar & Teruskan', 'Create Account & Continue')
        : this.t('Daftar Akaun', 'Create Account');
    }
    return this.pendingAction
      ? this.t('Log Masuk & Teruskan', 'Sign In & Continue')
      : this.t('Log Masuk', 'Sign In');
  }

  get contextBannerHtml(): string {
    if (this.currentLang === 'en') {
      const map: Record<PendingReportAction, string> = {
        analyze: 'Please sign in with your Google account to run <strong>AI X-Ray analysis</strong>. Your uploaded CXR and patient form details remain safely preserved.',
        view: 'Sign in to <strong>view &amp; print the Official Clinical Report (PDF)</strong>. Your current CXR triage results remain safely preserved.',
        download: 'Sign in to <strong>download the Official HTML Report</strong>. Your current CXR triage results remain safely preserved.',
        share: 'Sign in to <strong>share the triage report &amp; SBAR handover note</strong>. Your current CXR triage results remain safely preserved.',
        copy: 'Sign in to <strong>copy the Clinical SBAR Handover Note</strong>. Your current CXR triage results remain safely preserved.',
      };
      return map[this.pendingAction || 'analyze'];
    }
    const mapMs: Record<PendingReportAction, string> = {
      analyze: 'Sila log masuk menggunakan akaun Google untuk meneruskan <strong>analisis X-Ray AI</strong>. Fail X-Ray dan maklumat pesakit anda kekal disimpan dengan selamat.',
      view: 'Log masuk pantas untuk <strong>membuka &amp; mencetak Laporan Rasmi (PDF)</strong>. Keputusan X-Ray anda kekal disimpan pada skrin ini.',
      download: 'Log masuk pantas untuk <strong>memuat turun fail Laporan Rasmi (HTML)</strong>. Keputusan X-Ray anda kekal disimpan.',
      share: 'Log masuk pantas untuk <strong>berkongsi laporan &amp; nota rujukan SBAR</strong>. Keputusan X-Ray anda kekal disimpan.',
      copy: 'Log masuk pantas untuk <strong>menyalin Nota Rujukan SBAR</strong>. Keputusan X-Ray anda kekal disimpan.',
    };
    return mapMs[this.pendingAction || 'analyze'];
  }

  switchMode(next: 'login' | 'register'): void {
    this.mode = next;
    this.errorMessage = '';
  }

  async onGoogleLogin(): Promise<void> {
    if (this.isSubmitting) return;
    this.errorMessage = '';
    this.isGoogleLoading = true;
    try {
      const user = await this.authService.loginWithGoogle();
      await this.modalCtrl.dismiss({ user, mode: 'google' });
    } catch (err: any) {
      const msg = String(err?.message || '');
      const code = String(err?.code || '');
      if (msg === 'REDIRECT_STARTED') {
        return;
      }
      if (code === 'auth/popup-closed-by-user' || code === 'auth/cancelled-popup-request') {
        this.errorMessage = this.t(
          'Log masuk Google tidak diselesaikan. Sila cuba semula atau guna alamat e-mel.',
          'Google sign-in was not completed. Please retry or use your email.'
        );
      } else {
        this.errorMessage =
          err?.error?.error ||
          this.t(
            'Pengesahan Akaun Google gagal. Sila cuba semula atau daftar guna e-mel.',
            'Google authentication failed. Please retry or sign in with email.'
          );
      }
    } finally {
      this.isGoogleLoading = false;
    }
  }

  async onEmailSubmit(): Promise<void> {
    if (this.isSubmitting) return;
    this.errorMessage = '';

    const cleanEmail = this.email.trim();
    if (!cleanEmail || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(cleanEmail)) {
      this.errorMessage = this.t(
        'Sila masukkan alamat e-mel yang sah.',
        'Please enter a valid email address.'
      );
      return;
    }
    if (!this.password || this.password.length < 8) {
      this.errorMessage = this.t(
        'Kata laluan mestilah sekurang-kurangnya 8 aksara.',
        'Password must be at least 8 characters long.'
      );
      return;
    }
    if (this.mode === 'register' && this.password !== this.confirmPassword) {
      this.errorMessage = this.t(
        'Kata laluan dan pengesahan kata laluan tidak sepadan.',
        'Passwords do not match.'
      );
      return;
    }

    this.isEmailLoading = true;
    try {
      let user: AuthUser;
      if (this.mode === 'register') {
        user = await this.authService.registerWithEmail({
          email: cleanEmail,
          password: this.password,
          full_name: this.fullName.trim() || undefined,
          facility: this.facility.trim() || undefined,
        });
      } else {
        user = await this.authService.loginWithEmail(cleanEmail, this.password);
      }
      await this.modalCtrl.dismiss({ user, mode: this.mode });
    } catch (err: any) {
      const status = Number(err?.status || 0);
      const serverMsg = String(err?.error?.error || '');
      if (status === 409) {
        this.errorMessage = this.t(
          'Alamat e-mel ini telah didaftarkan. Sila log masuk menggunakan e-mel tersebut.',
          'This email is already registered. Please sign in instead.'
        );
      } else if (status === 401) {
        this.errorMessage = this.t(
          'Alamat e-mel atau kata laluan tidak tepat. Sila cuba semula.',
          'Incorrect email or password. Please try again.'
        );
      } else if (serverMsg) {
        this.errorMessage = serverMsg;
      } else {
        this.errorMessage = this.t(
          'Sambungan pelayan terganggu. Sila semak rangkaian anda dan cuba semula.',
          'Unable to reach the authentication server. Please check your connection and retry.'
        );
      }
    } finally {
      this.isEmailLoading = false;
    }
  }

  async dismiss(): Promise<void> {
    await this.modalCtrl.dismiss(null);
  }
}
