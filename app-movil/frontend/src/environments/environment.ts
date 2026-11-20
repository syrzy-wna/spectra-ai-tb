// Konfigurasi persekitaran pembangunan tempatan (Development)
// Fail ini akan digantikan dengan `environment.prod.ts` semasa binaan produksi (`ng build`).

export const environment = {
  production: false,
  chatApiUrl: 'http://localhost:5001',
  validateApiUrl: 'http://localhost:5002',
  cnnApiUrl: 'http://localhost:10000',
  authApiUrl: 'http://localhost:8080/api',
};
