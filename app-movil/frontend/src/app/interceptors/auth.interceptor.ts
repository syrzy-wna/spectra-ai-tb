import { HttpInterceptorFn } from '@angular/common/http';

const TOKEN_STORAGE_KEY = 'spectra_auth_token';

/**
 * AuthInterceptor
 *
 * Menyuntik pengepala `Authorization: Bearer <token>` secara automatik
 * ke dalam panggilan API SPECTRA (pengesahan, analisis CXR, dan panel admin).
 */
export const authInterceptor: HttpInterceptorFn = (req, next) => {
  let token: string | null = null;
  try {
    token = localStorage.getItem(TOKEN_STORAGE_KEY);
  } catch {
    token = null;
  }

  if (!token) {
    return next(req);
  }

  const isInternalApi =
    req.url.startsWith('/api') ||
    req.url.includes('/api/auth') ||
    req.url.includes('/api/reports') ||
    req.url.includes('/reports/') ||
    req.url.includes('/api/admin') ||
    req.url.includes('/api/cnn') ||
    req.url.includes('/report-pdf') ||
    req.url.includes('/analyze-image') ||
    req.url.startsWith('http://localhost:');

  if (!isInternalApi || req.headers.has('Authorization')) {
    return next(req);
  }

  const cloned = req.clone({
    setHeaders: {
      Authorization: `Bearer ${token}`,
    },
  });
  return next(cloned);
};
