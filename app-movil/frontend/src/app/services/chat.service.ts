import { HttpClient, HttpErrorResponse, HttpHeaders } from '@angular/common/http';
import { Injectable } from '@angular/core';
import { firstValueFrom, timeout } from 'rxjs';
import { DiagnosisContext } from './chat-context.service';
import { AppLang, LanguageService } from './language.service';
import { environment } from 'src/environments/environment';

/**
 * ChatService
 *
 * Perkhidmatan yang bertanggungjawab menghantar soalan ke pelayan pembantu AI
 * dan menerima cadangan klinikal dalam Bahasa Melayu (KKM) atau Medical English.
 */

export interface AskRecommendationRequest {
  question: string;
  context: DiagnosisContext;
  lang?: AppLang;
}

export interface AskRecommendationResponse {
  ok: boolean;
  content: string;   // Kandungan Markdown yang dijana oleh pelayan
  usage?: {
    promptTokens?: number;
    completionTokens?: number;
    totalTokens?: number;
    model?: string;
    latencyMs?: number;
  };
}

@Injectable({
  providedIn: 'root',
})
export class ChatService {
  private readonly BASE = environment.chatApiUrl;
  private readonly PATH = '/recommendation';
  private readonly TIMEOUT_MS = 45_000;

  constructor(private http: HttpClient, private langSvc: LanguageService) {}

  // Pengekstrak fleksibel yang menyokong pelbagai format respons pelayan
  private extractMarkdown(res: any): string | null {
    if (res == null) return null;

    if (typeof res === 'string') return res;
    if (typeof res.content === 'string' && res.content.trim()) return res.content;
    if (typeof res.answer === 'string' && res.answer.trim()) return res.answer;

    const oa = res?.choices?.[0]?.message?.content
            ?? res?.data?.choices?.[0]?.message?.content;
    if (typeof oa === 'string' && oa.trim()) return oa;

    if (typeof res.message === 'string' && res.message.trim()) return res.message;

    return null;
  }

  async askRecommendation(question: string, context: DiagnosisContext, lang?: AppLang): Promise<string> {
    const code: AppLang = (lang ?? context?.lang ?? this.langSvc.getLang()) === 'en' ? 'en' : 'ms';
    const url = `${this.BASE}${this.PATH}`;
    const payload: AskRecommendationRequest = {
      question: question.trim(),
      context: { ...context, lang: code },
      lang: code,
    };

    const headers = new HttpHeaders({ 'Content-Type': 'application/json' });

    try {
      const res = await firstValueFrom(
        this.http.post<any>(url, payload, { headers }).pipe(timeout(this.TIMEOUT_MS))
      );

      if (res && res.ok === false) {
        const msg = this.extractMarkdown(res);
        return msg ?? (code === 'en'
          ? 'The AI Clinical Assistant service is currently unavailable.'
          : 'Perkhidmatan pembantu AI tidak tersedia buat masa ini.');
      }

      const md = this.extractMarkdown(res);
      if (md && md.trim()) return md;

      return code === 'en'
        ? 'Unable to parse response from the clinical assistant server.'
        : 'Tidak dapat mentafsirkan maklum balas daripada pelayan.';
    } catch (err) {
      const e = err as HttpErrorResponse | Error;

      if (e instanceof HttpErrorResponse) {
        if (e.status === 0) {
          return code === 'en'
            ? '**AI Clinical Assistant is unreachable.**\n\nPlease verify that the chat server is active on port 5001.'
            : '**Pembantu AI tidak dapat dihubungi.**\n\nSila pastikan pelayan pembantu klinikal aktif pada port 5001.';
        }

        const body = e.error;
        const extracted = this.extractMarkdown(body);
        if (extracted) return extracted;

        return code === 'en'
          ? `Server error (${e.status}): ${e.statusText || 'Request failed'}.`
          : `Ralat pelayan (${e.status}): ${e.statusText || 'Permintaan gagal'}.`;
      }

      if (err instanceof Error && err.message.includes('Timeout')) {
        return code === 'en'
          ? 'Request timed out. Please try again shortly.'
          : 'Masa menunggu tamat. Sila cuba lagi sebentar lagi.';
      }
      return (err as Error).message || (code === 'en'
        ? 'Unknown error while retrieving clinical recommendation.'
        : 'Ralat tidak diketahui semasa mendapatkan cadangan klinikal.');
    }
  }
}
