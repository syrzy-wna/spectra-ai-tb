import { Component, OnDestroy, OnInit } from '@angular/core';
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
  peopleOutline,
  cloudOutline,
  downloadOutline,
  refreshOutline,
  searchOutline,
  openOutline,
  shieldCheckmarkOutline,
  logoGoogle,
  mailOutline,
} from 'ionicons/icons';
import {
  AdminArchivedUpload,
  AdminUsersResponse,
  AuthService,
  AuthUser,
} from '../../services/auth.service';
import { AppLang, LanguageService } from '../../services/language.service';

@Component({
  selector: 'app-admin-panel-modal',
  standalone: true,
  imports: [CommonModule, FormsModule, IonContent, IonIcon, IonSpinner],
  template: `
    <ion-content class="sp-admin-content">
      <div class="sp-admin-shell">
        <div class="sp-admin-header">
          <div>
            <div class="sp-admin-badge">
              <ion-icon name="shield-checkmark-outline"></ion-icon>
              <span>{{ t('PANEL PEMBANGUN EKSKLUSIF', 'DEVELOPER-ONLY CONSOLE') }}</span>
            </div>
            <h2>{{ t('Pengguna Berdaftar & Arkib GCS', 'User Registry & Private GCS Archive') }}</h2>
          </div>
          <button type="button" class="sp-auth-close-btn" (click)="dismiss()">
            <ion-icon name="close-outline"></ion-icon>
          </button>
        </div>

        <!-- Tab Penukar -->
        <div class="sp-admin-tabs">
          <button
            type="button"
            [class.active]="activeTab === 'users'"
            (click)="activeTab = 'users'"
          >
            <ion-icon name="people-outline"></ion-icon>
            <span>{{ t('Akaun Pengguna', 'User Accounts') }} ({{ usersData?.summary?.total_users ?? 0 }})</span>
          </button>
          <button
            type="button"
            [class.active]="activeTab === 'uploads'"
            (click)="switchToUploads()"
          >
            <ion-icon name="cloud-outline"></ion-icon>
            <span>{{ t('Arkib X-Ray & Laporan', 'CXR & Report Archive') }}</span>
          </button>
        </div>

        <!-- Pautan Terus Bucket GCS Pembangun -->
        <div class="sp-admin-gcs-bar" *ngIf="usersData?.gcs_console?.bucket_name">
          <span>
            <strong>{{ t('Bucket Peribadi:', 'Private Bucket:') }}</strong>
            <code>{{ usersData!.gcs_console.bucket_name }}</code>
          </span>
          <div class="sp-admin-gcs-links">
            <a
              *ngIf="usersData!.gcs_console.uploads_url"
              [href]="usersData!.gcs_console.uploads_url"
              target="_blank"
              rel="noopener noreferrer"
            >
              <ion-icon name="open-outline"></ion-icon>
              {{ t('Folder Gambar & Laporan', 'Uploads & Reports') }}
            </a>
            <a
              *ngIf="usersData!.gcs_console.users_url"
              [href]="usersData!.gcs_console.users_url"
              target="_blank"
              rel="noopener noreferrer"
            >
              <ion-icon name="open-outline"></ion-icon>
              {{ t('Rekod Pengguna', 'Users Folder') }}
            </a>
          </div>
        </div>

        <!-- TAB 1: AKAUN PENGGUNA -->
        <div *ngIf="activeTab === 'users'">
          <div class="sp-admin-kpis" *ngIf="usersData?.summary as s">
            <div class="sp-kpi-card">
              <span>{{ t('Jumlah Akaun', 'Total Users') }}</span>
              <strong>{{ s.total_users }}</strong>
            </div>
            <div class="sp-kpi-card">
              <span>{{ t('Akaun Google', 'Google Sign-In') }}</span>
              <strong>{{ s.google_users }}</strong>
            </div>
            <div class="sp-kpi-card">
              <span>{{ t('Akaun E-mel', 'Email Accounts') }}</span>
              <strong>{{ s.email_users }}</strong>
            </div>
            <div class="sp-kpi-card">
              <span>{{ t('Jumlah Imbasan', 'Total Scans') }}</span>
              <strong>{{ s.total_scans }}</strong>
            </div>
            <div class="sp-kpi-card">
              <span>{{ t('Capaian Laporan', 'Report Accesses') }}</span>
              <strong>{{ s.total_report_accesses }}</strong>
            </div>
          </div>

          <div class="sp-admin-toolbar">
            <div class="sp-admin-search">
              <ion-icon name="search-outline"></ion-icon>
              <input
                type="text"
                [(ngModel)]="searchQuery"
                (keyup.enter)="loadUsers()"
                [placeholder]="t('Cari nama, e-mel atau fasiliti...', 'Search name, email or facility...')"
              />
            </div>
            <select [(ngModel)]="providerFilter" (change)="loadUsers()">
              <option value="all">{{ t('Semua Kaedah', 'All Providers') }}</option>
              <option value="google">Google</option>
              <option value="email">{{ t('E-mel', 'Email') }}</option>
            </select>
            <button type="button" class="sp-admin-btn" (click)="loadUsers()">
              <ion-icon name="refresh-outline"></ion-icon>
              <span>{{ t('Segar Semula', 'Refresh') }}</span>
            </button>
            <button type="button" class="sp-admin-btn sp-admin-btn--primary" (click)="downloadCsv()">
              <ion-icon name="download-outline"></ion-icon>
              <span>CSV</span>
            </button>
          </div>

          <div class="sp-admin-loading" *ngIf="isLoadingUsers">
            <ion-spinner name="crescent"></ion-spinner>
          </div>

          <div class="sp-admin-error" *ngIf="errorMsg">{{ errorMsg }}</div>

          <div class="sp-admin-table-wrap" *ngIf="!isLoadingUsers && usersData">
            <table class="sp-admin-table">
              <thead>
                <tr>
                  <th>{{ t('Nama & Jawatan', 'Name & Title') }}</th>
                  <th>{{ t('E-mel', 'Email') }}</th>
                  <th>{{ t('Kaedah', 'Method') }}</th>
                  <th>{{ t('Fasiliti', 'Facility') }}</th>
                  <th>{{ t('Tarikh Daftar', 'Registered') }}</th>
                  <th>{{ t('Log Masuk Terakhir', 'Last Login') }}</th>
                  <th>{{ t('Imbasan', 'Scans') }}</th>
                </tr>
              </thead>
              <tbody>
                <tr *ngFor="let u of usersData.users">
                  <td>
                    <div><strong>{{ u.full_name || '—' }}</strong> <span class="sp-role-pill" *ngIf="u.is_admin">DEV</span></div>
                    <small *ngIf="u.designation" style="color:#64748b;">{{ u.designation }}</small>
                  </td>
                  <td>{{ u.email }}</td>
                  <td>
                    <span class="sp-method-pill">{{ (u.auth_methods || [u.auth_provider]).join(' + ') }}</span>
                  </td>
                  <td>{{ u.facility || '—' }}</td>
                  <td>{{ formatDate(u.created_at) }}</td>
                  <td>{{ formatDate(u.last_login_at) }}</td>
                  <td><strong>{{ u.scan_count }}</strong></td>
                </tr>
                <tr *ngIf="usersData.users.length === 0">
                  <td colspan="7" style="text-align:center;color:#64748b;padding:18px;">
                    {{ t('Tiada rekod pengguna sepadan.', 'No matching user records found.') }}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        <!-- TAB 2: ARKIB X-RAY & LAPORAN DI GCS -->
        <div *ngIf="activeTab === 'uploads'">
          <div style="display:flex;justify-content:flex-end;margin-bottom:8px;">
            <button type="button" class="sp-admin-btn" (click)="loadUploads()" [disabled]="isLoadingUploads">
              <ion-icon name="refresh-outline"></ion-icon>
              <span>{{ t('Segar Semula Arkib', 'Refresh Archive') }}</span>
            </button>
          </div>
          <div class="sp-admin-loading" *ngIf="isLoadingUploads">
            <ion-spinner name="crescent"></ion-spinner>
          </div>
          <div class="sp-admin-error" *ngIf="uploadsError">{{ uploadsError }}</div>

          <div class="sp-admin-table-wrap" *ngIf="!isLoadingUploads">
            <table class="sp-admin-table">
              <thead>
                <tr>
                  <th>{{ t('Tarikh (MYT)', 'Timestamp (MYT)') }}</th>
                  <th>{{ t('Pengguna', 'Uploader') }}</th>
                  <th>{{ t('Diagnosis & Skor', 'Diagnosis & Score') }}</th>
                  <th>CTR</th>
                  <th>{{ t('Bucket GCS', 'GCS Folder') }}</th>
                </tr>
              </thead>
              <tbody>
                <tr *ngFor="let item of uploadsList">
                  <td>{{ item.archived_at_myt ? (item.archived_at_myt + ' (MYT)') : (item.archived_at_utc ? (item.archived_at_utc + ' (UTC)') : '—') }}</td>
                  <td>
                    <div><strong>{{ item.uploader_name }}</strong></div>
                    <small>{{ item.uploader_email }}</small>
                  </td>
                  <td>
                    <div><strong>{{ item.probability_pct }}%</strong> — {{ item.diagnosis }}</div>
                    <small>ID: {{ item.case_id }}</small>
                  </td>
                  <td>{{ item.ctr != null ? item.ctr : '—' }}</td>
                  <td>
                    <a [href]="item.console_folder_url" target="_blank" rel="noopener noreferrer" class="sp-gcs-link">
                      <ion-icon name="open-outline"></ion-icon>
                      {{ t('Buka Kes', 'Open Folder') }}
                    </a>
                  </td>
                </tr>
                <tr *ngIf="uploadsList.length === 0">
                  <td colspan="5" style="text-align:center;color:#64748b;padding:18px;">
                    {{ t('Tiada rekod muat naik arkib GCS ditemui buat masa ini.', 'No GCS archive uploads recorded yet.') }}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </ion-content>
  `,
})
export class AdminPanelModalComponent implements OnInit, OnDestroy {
  activeTab: 'users' | 'uploads' = 'users';
  currentLang: AppLang = 'ms';

  searchQuery = '';
  providerFilter = 'all';

  isLoadingUsers = false;
  usersData: AdminUsersResponse | null = null;
  errorMsg = '';

  isLoadingUploads = false;
  uploadsList: AdminArchivedUpload[] = [];
  uploadsError = '';

  private langSub?: Subscription;

  constructor(
    private modalCtrl: ModalController,
    private authService: AuthService,
    private langSvc: LanguageService
  ) {
    addIcons({
      closeOutline,
      peopleOutline,
      cloudOutline,
      downloadOutline,
      refreshOutline,
      searchOutline,
      openOutline,
      shieldCheckmarkOutline,
      logoGoogle,
      mailOutline,
    });
  }

  ngOnInit(): void {
    this.currentLang = this.langSvc.getLang();
    this.langSub = this.langSvc.lang$.subscribe((l) => (this.currentLang = l));
    this.loadUsers();
  }

  ngOnDestroy(): void {
    this.langSub?.unsubscribe();
  }

  t(ms: string, en: string): string {
    return this.langSvc.t(ms, en, this.currentLang);
  }

  formatDate(iso?: string | null): string {
    if (!iso) return '—';
    return iso.replace('T', ' ').replace('Z', '');
  }

  async loadUsers(): Promise<void> {
    this.isLoadingUsers = true;
    this.errorMsg = '';
    try {
      this.usersData = await this.authService.getAdminUsers(this.searchQuery, this.providerFilter);
    } catch (err: any) {
      this.errorMsg =
        err?.error?.error ||
        this.t('Gagal memuatkan senarai pengguna.', 'Failed to load user registry.');
    } finally {
      this.isLoadingUsers = false;
    }
  }

  async switchToUploads(): Promise<void> {
    this.activeTab = 'uploads';
    await this.loadUploads();
  }

  async loadUploads(): Promise<void> {
    this.isLoadingUploads = true;
    this.uploadsError = '';
    try {
      const res = await this.authService.getAdminUploads(60);
      this.uploadsList = res.uploads || [];
    } catch (err: any) {
      this.uploadsError =
        err?.error?.error ||
        this.t('Gagal memuatkan senarai arkib GCS.', 'Failed to load GCS upload archive.');
    } finally {
      this.isLoadingUploads = false;
    }
  }

  async downloadCsv(): Promise<void> {
    try {
      const blob = await this.authService.exportAdminUsersCsv(this.searchQuery, this.providerFilter);
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `spectra_users_${new Date().toISOString().slice(0, 10)}.csv`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(() => URL.revokeObjectURL(url), 4000);
    } catch {
      this.errorMsg = this.t('Gagal mengeksport fail CSV.', 'Failed to export CSV.');
    }
  }

  async dismiss(): Promise<void> {
    await this.modalCtrl.dismiss();
  }
}
