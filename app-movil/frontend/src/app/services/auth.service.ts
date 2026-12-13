import { Injectable } from '@angular/core';
import { HttpClient, HttpParams } from '@angular/common/http';
import { BehaviorSubject, firstValueFrom } from 'rxjs';
import { environment } from 'src/environments/environment';

export type PendingReportAction = 'analyze' | 'view' | 'download' | 'share' | 'copy';

export interface AuthUser {
  user_id: string;
  email: string;
  full_name: string;
  auth_provider: 'email' | 'google' | string;
  auth_methods: string[];
  avatar_url?: string | null;
  facility?: string;
  designation?: string;
  is_active: boolean;
  email_verified: boolean;
  is_admin: boolean;
  created_at?: string | null;
  last_login_at?: string | null;
  last_login_method?: string | null;
  login_count: number;
  scan_count: number;
  report_access_count: number;
  last_scan_at?: string | null;
}

export interface FirebasePublicConfig {
  apiKey: string;
  authDomain: string;
  projectId: string;
  appId: string;
}

export interface AuthPublicConfig {
  ok: boolean;
  google_enabled: boolean;
  analyze_auth_enabled?: boolean;
  report_gate_enabled: boolean;
  firebase?: FirebasePublicConfig | null;
}

export interface AdminUsersResponse {
  ok: boolean;
  summary: {
    total_users: number;
    google_users: number;
    email_users: number;
    active_last_7d: number;
    total_scans: number;
    total_report_accesses: number;
    storage_backend: string;
  };
  gcs_console: {
    bucket_name: string | null;
    bucket_url: string | null;
    uploads_url: string | null;
    users_url: string | null;
  };
  users: AuthUser[];
}

export interface AdminArchivedUpload {
  case_id: string;
  archived_at_myt?: string;
  archived_at_utc?: string;
  uploader_email: string;
  uploader_name: string;
  uploader_facility: string;
  probability_pct: number;
  diagnosis: string;
  ctr?: number | null;
  console_folder_url: string;
}

export interface AdminUploadsResponse {
  ok: boolean;
  gcs_console: {
    bucket_name: string | null;
    bucket_url: string | null;
    uploads_url: string | null;
    users_url: string | null;
  };
  uploads: AdminArchivedUpload[];
}

const TOKEN_STORAGE_KEY = 'spectra_auth_token';
const FIREBASE_TOKEN_STORAGE_KEY = 'spectra_firebase_id_token';

/**
 * AuthService
 *
 * Mengurus pengesahan identiti pengguna (E-mel/Kata Laluan & Google Account Firebase),
 * penebusan laporan klinikal terlindung, log audit, dan Panel Pembangun (Admin).
 */
@Injectable({
  providedIn: 'root',
})
export class AuthService {
  private readonly baseUrl = environment.authApiUrl;
  private readonly userSubject = new BehaviorSubject<AuthUser | null>(null);
  private readonly configSubject = new BehaviorSubject<AuthPublicConfig>({
    ok: false,
    google_enabled: false,
    report_gate_enabled: true,
    firebase: null,
  });

  readonly user$ = this.userSubject.asObservable();
  readonly config$ = this.configSubject.asObservable();

  private firebaseInitPromise: Promise<any> | null = null;
  private initPromise: Promise<void> | null = null;
  private redirectCompleted = false;

  constructor(private http: HttpClient) {}

  get didCompleteRedirectSignIn(): boolean {
    return this.redirectCompleted;
  }

  getToken(): string | null {
    try {
      return localStorage.getItem(TOKEN_STORAGE_KEY);
    } catch {
      return null;
    }
  }

  private saveToken(token: string | null): void {
    try {
      if (token) {
        localStorage.setItem(TOKEN_STORAGE_KEY, token);
      } else {
        localStorage.removeItem(TOKEN_STORAGE_KEY);
        localStorage.removeItem(FIREBASE_TOKEN_STORAGE_KEY);
      }
    } catch {
      // Abaikan sekatan storan jika pelayar dalam mod privasi ketat
    }
  }

  private saveFirebaseIdToken(idToken: string | null): void {
    try {
      if (idToken) {
        localStorage.setItem(FIREBASE_TOKEN_STORAGE_KEY, idToken);
      } else {
        localStorage.removeItem(FIREBASE_TOKEN_STORAGE_KEY);
      }
    } catch {
      // Abaikan sekatan storan
    }
  }

  get currentUser(): AuthUser | null {
    return this.userSubject.value;
  }

  get isAuthenticated(): boolean {
    return this.userSubject.value !== null;
  }

  get isAdmin(): boolean {
    return Boolean(this.userSubject.value?.is_admin);
  }

  get googleEnabled(): boolean {
    return Boolean(this.configSubject.value?.google_enabled && this.configSubject.value?.firebase);
  }

  async initSession(): Promise<void> {
    if (this.initPromise) {
      return this.initPromise;
    }
    this.initPromise = (async () => {
      try {
        try {
          const cfg = await firstValueFrom(
            this.http.get<AuthPublicConfig>(`${this.baseUrl}/auth/config`)
          );
          if (cfg?.ok) {
            this.configSubject.next(cfg);
          }
        } catch {
          // Kekalkan konfigurasi lalai jika luar talian sementara
        }

        // Semak jika pengguna baru kembali daripada Google signInWithRedirect
        if (this.googleEnabled) {
          try {
            const { auth, getRedirectResult } = await this.getFirebaseAuthClient();
            const redirectRes = await getRedirectResult(auth);
            if (redirectRes?.user) {
              const idToken = await redirectRes.user.getIdToken();
              this.redirectCompleted = true;
              await this.exchangeGoogleIdToken(idToken);
              return;
            }
          } catch {
            // Tiada redirect aktif
          }
        }

        await this.refreshMe();
      } catch (err) {
        this.initPromise = null;
        throw err;
      }
    })();
    return this.initPromise;
  }

  async refreshMe(): Promise<AuthUser | null> {
    try {
      const res = await firstValueFrom(
        this.http.get<{ ok: boolean; authenticated: boolean; user: AuthUser | null }>(
          `${this.baseUrl}/auth/me`
        )
      );
      if (res?.authenticated && res.user) {
        this.userSubject.next(res.user);
        return res.user;
      }
      this.saveToken(null);
      this.userSubject.next(null);
      return null;
    } catch {
      return this.userSubject.value;
    }
  }

  async registerWithEmail(payload: {
    email: string;
    password: string;
    full_name?: string;
    facility?: string;
    designation?: string;
  }): Promise<AuthUser> {
    const res = await firstValueFrom(
      this.http.post<{ ok: boolean; token: string; user: AuthUser }>(
        `${this.baseUrl}/auth/register`,
        payload
      )
    );
    this.saveToken(res.token);
    this.userSubject.next(res.user);
    return res.user;
  }

  async loginWithEmail(email: string, password: string): Promise<AuthUser> {
    const res = await firstValueFrom(
      this.http.post<{ ok: boolean; token: string; user: AuthUser }>(
        `${this.baseUrl}/auth/login`,
        { email, password }
      )
    );
    this.saveToken(res.token);
    this.userSubject.next(res.user);
    return res.user;
  }

  private async getFirebaseAuthClient(): Promise<any> {
    if (!this.firebaseInitPromise) {
      this.firebaseInitPromise = (async () => {
        try {
          const fbCfg = this.configSubject.value?.firebase;
          if (!fbCfg?.apiKey || !fbCfg?.projectId) {
            throw new Error('Konfigurasi Google Sign-In tidak tersedia.');
          }
          const [{ initializeApp, getApps }, authMod] = await Promise.all([
            import('firebase/app'),
            import('firebase/auth'),
          ]);
          const app = getApps().length ? getApps()[0] : initializeApp(fbCfg);
          const auth = authMod.getAuth(app);
          return {
            auth,
            GoogleAuthProvider: authMod.GoogleAuthProvider,
            signInWithPopup: authMod.signInWithPopup,
            signInWithRedirect: authMod.signInWithRedirect,
            getRedirectResult: authMod.getRedirectResult,
            signOut: authMod.signOut,
          };
        } catch (err) {
          this.firebaseInitPromise = null;
          throw err;
        }
      })();
    }
    return this.firebaseInitPromise;
  }

  async loginWithGoogle(): Promise<AuthUser> {
    if (!this.googleEnabled) {
      await this.initSession();
    }
    const { auth, GoogleAuthProvider, signInWithPopup, signInWithRedirect } =
      await this.getFirebaseAuthClient();
    const provider = new GoogleAuthProvider();
    provider.setCustomParameters({ prompt: 'select_account' });

    try {
      const cred = await signInWithPopup(auth, provider);
      const idToken = await cred.user.getIdToken();
      return await this.exchangeGoogleIdToken(idToken);
    } catch (err: any) {
      const code = String(err?.code || '');
      const shouldFallbackRedirect =
        code === 'auth/popup-blocked' ||
        code === 'auth/operation-not-supported-in-this-environment' ||
        code === 'auth/web-storage-unsupported';
      if (shouldFallbackRedirect) {
        await signInWithRedirect(auth, provider);
        throw new Error('REDIRECT_STARTED');
      }
      throw err;
    }
  }

  private async exchangeGoogleIdToken(idToken: string): Promise<AuthUser> {
    this.saveFirebaseIdToken(idToken);
    const res = await firstValueFrom(
      this.http.post<{ ok: boolean; token: string; user: AuthUser }>(
        `${this.baseUrl}/auth/google`,
        { id_token: idToken }
      )
    );
    this.saveToken(res.token);
    this.userSubject.next(res.user);
    return res.user;
  }

  async updateProfile(payload: {
    full_name?: string;
    facility?: string;
    designation?: string;
  }): Promise<AuthUser> {
    const res = await firstValueFrom(
      this.http.patch<{ ok: boolean; user: AuthUser }>(
        `${this.baseUrl}/auth/profile`,
        payload
      )
    );
    this.userSubject.next(res.user);
    return res.user;
  }

  async logout(): Promise<void> {
    try {
      await firstValueFrom(this.http.post(`${this.baseUrl}/auth/logout`, {}));
    } catch {
      // Abaikan ralat rangkaian semasa log keluar
    }
    this.saveToken(null);
    this.userSubject.next(null);
    if (this.firebaseInitPromise) {
      try {
        const { auth, signOut } = await this.firebaseInitPromise;
        await signOut(auth);
      } catch {
        // Abaikan jika sesi Firebase sudah kosong
      }
    }
  }

  async claimPendingReport(reportToken: string, action: PendingReportAction): Promise<string> {
    const res = await firstValueFrom(
      this.http.post<{ ok: boolean; report: string; user?: AuthUser }>(
        `${this.baseUrl}/reports/claim`,
        { report_token: reportToken, action }
      )
    );
    if (res.user) {
      this.userSubject.next(res.user);
    }
    return res.report;
  }

  async auditReportAccess(action: PendingReportAction): Promise<void> {
    if (!this.isAuthenticated) return;
    try {
      const res = await firstValueFrom(
        this.http.post<{ ok: boolean; user?: AuthUser }>(
          `${this.baseUrl}/reports/audit`,
          { action }
        )
      );
      if (res?.user) {
        this.userSubject.next(res.user);
      }
    } catch {
      // Jangan ganggu aliran doktor jika panggilan audit latar terganggu
    }
  }

  async getAdminUsers(q: string = '', provider: string = 'all'): Promise<AdminUsersResponse> {
    let params = new HttpParams().set('provider', provider);
    if (q.trim()) {
      params = params.set('q', q.trim());
    }
    return await firstValueFrom(
      this.http.get<AdminUsersResponse>(`${this.baseUrl}/admin/users`, { params })
    );
  }

  async exportAdminUsersCsv(q: string = '', provider: string = 'all'): Promise<Blob> {
    let params = new HttpParams().set('provider', provider);
    if (q.trim()) {
      params = params.set('q', q.trim());
    }
    return await firstValueFrom(
      this.http.get(`${this.baseUrl}/admin/users/export.csv`, {
        params,
        responseType: 'blob',
      })
    );
  }

  async getAdminUploads(limit: number = 50): Promise<AdminUploadsResponse> {
    const params = new HttpParams().set('limit', String(limit));
    return await firstValueFrom(
      this.http.get<AdminUploadsResponse>(`${this.baseUrl}/admin/uploads`, { params })
    );
  }
}
