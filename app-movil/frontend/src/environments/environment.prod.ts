// Konfigurasi persekitaran produksi (Production)
// URL boleh ditetapkan secara dinamik melalui window.__SPECTRA_ENV__ semasa deploy
// atau menggunakan laluan proksi relatif (/api/*) di belakang reverse proxy / Nginx / Render.

const runtimeEnv = (globalThis as { __SPECTRA_ENV__?: Record<string, string> }).__SPECTRA_ENV__ ?? {};

export const environment = {
  production: true,
  chatApiUrl: runtimeEnv['chatApiUrl'] ?? '/api/chat',
  validateApiUrl: runtimeEnv['validateApiUrl'] ?? '/api/validate',
  cnnApiUrl: runtimeEnv['cnnApiUrl'] ?? '/api/cnn',
  authApiUrl: runtimeEnv['authApiUrl'] ?? '/api',
};
