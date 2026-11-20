import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable, from } from 'rxjs';
import { switchMap } from 'rxjs/operators';
import {
  arrayBufferToBase64,
  isDicomFile,
  readAsArrayBuffer,
  readAsDataURL,
  ValidateXrayResponse,
} from '../shared/resources/files-utils';
import { environment } from 'src/environments/environment';

@Injectable({ providedIn: 'root' })
export class UploadService {
  private readonly API_URL = `${environment.validateApiUrl}/validate-xray`;

  constructor(private http: HttpClient) {}

  /**
   * Menyediakan muatan { image: <base64> } daripada fail yang dipilih:
   * - DICOM => membaca tatasusunan mentah sebagai ArrayBuffer dan menukarnya kepada base64
   * - Imej => membaca sebagai DataURL dan mengekstrak kandungan base64
   */
  buildPayload(file: File): Promise<{ image: string; previewDataUrl?: string; isDicom: boolean }> {
    if (isDicomFile(file)) {
      return readAsArrayBuffer(file).then(ab => ({
        image: arrayBufferToBase64(ab),
        isDicom: true,
        previewDataUrl: undefined,
      }));
    } else if ((file.type || '').startsWith('image/')) {
      return readAsDataURL(file).then(dataUrl => {
        const base64 = dataUrl.split(',')[1] || '';
        return { image: base64, isDicom: false, previewDataUrl: dataUrl };
      });
    } else {
      return Promise.reject(new Error('Format tidak disokong. Sila muat naik fail imej atau DICOM (.dcm).'));
    }
  }

  /**
   * Menghantar muatan imej ke titik akhir /validate-xray.
   */
  validateXray(payload: { image: string }): Observable<ValidateXrayResponse> {
    return this.http.post<ValidateXrayResponse>(this.API_URL, payload);
  }

  /**
   * Aliran penuh: Fail -> bina muatan -> hantar permintaan pengesahan -> kembalikan respons.
   */
  analyzeFile(file: File): Observable<ValidateXrayResponse> {
    return from(this.buildPayload(file)).pipe(
      switchMap(({ image }) => this.validateXray({ image }))
    );
  }
}
