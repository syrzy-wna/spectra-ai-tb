import { HttpClient, HttpHeaders } from '@angular/common/http';
import { Injectable } from '@angular/core';
import { lastValueFrom, map, Observable } from 'rxjs';
import { environment } from 'src/environments/environment';

/**
 * ValidateImageService
 *
 * Perkhidmatan yang bertanggungjawab mengesahkan sama ada imej yang dihantar
 * ialah radiograf dada (X-Ray dada) yang sah menggunakan model pengesahan CLIP.
 */
@Injectable({
  providedIn: 'root',
})
export class ValidateImageService {
  private readonly apiUrl = `${environment.validateApiUrl}/validate-xray`;
  private readonly previewUrl = `${environment.validateApiUrl}/preview-image`;

  constructor(private http: HttpClient) {}

  /**
   * Mengesahkan sama ada imej base64 ialah radiograf dada yang sah.
   */
  async validateImage(base64Image: string): Promise<boolean> {
    const headers = new HttpHeaders({ 'Content-Type': 'application/json' });
    try {
      const result = await lastValueFrom(
        this.http.post<{ is_xray: boolean }>(
          this.apiUrl,
          { image: base64Image },
          { headers }
        )
      );
      return result?.is_xray === true;
    } catch (err) {
      console.error('Ralat semasa pengesahan imej X-Ray:', err);
      throw err;
    }
  }

  /**
   * Menjana paparan pratonton PNG (Data URL) daripada pelayan.
   * Digunakan khususnya untuk fail format DICOM.
   */
  getPreview(base64Image: string): Observable<string> {
    const headers = new HttpHeaders({ 'Content-Type': 'application/json' });
    return this.http
      .post<{ data_url: string }>(this.previewUrl, { image: base64Image }, { headers })
      .pipe(map((res) => res.data_url));
  }
}
