import { HttpClient, HttpErrorResponse, HttpHeaders } from '@angular/common/http';
import { Injectable } from '@angular/core';
import { firstValueFrom, timeout } from 'rxjs';
import { ClinicalAssistantMetadata, VerifiedQAResponse } from 'src/models/chat.model';
import { DiagnosisContext } from './chat-context.service';
import { AppLang, LanguageService } from './language.service';
import { environment } from 'src/environments/environment';

/**
 * ChatService
 *
 * Perkhidmatan Pembantu Klinikal AI 3-Enjin (`gemini-decision-1` + Vertex AI Search/CheckGrounding + `gemini-4-hydrogen`).
 */

export interface ChatHistoryTurn {
  role: 'user' | 'assistant';
  text: string;
}

export interface AskRecommendationRequest {
  question: string;
  context: DiagnosisContext;
  lang?: AppLang;
  history?: ChatHistoryTurn[];
}

export interface AskRecommendationResponse {
  ok: boolean;
  content: string;
  metadata?: ClinicalAssistantMetadata;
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
  private readonly STREAM_PATH = '/stream';
  private readonly VERIFIED_QA_PATH = '/verified-qa';
  private readonly TIMEOUT_MS = 60_000;
  private verifiedQaCache: VerifiedQAResponse | null = null;

  constructor(private http: HttpClient, private langSvc: LanguageService) {}

  async fetchVerifiedQA(forceRefresh = false): Promise<VerifiedQAResponse> {
    if (!forceRefresh && this.verifiedQaCache && this.verifiedQaCache.items?.length) {
      return this.verifiedQaCache;
    }
    const url = `${this.BASE}${this.VERIFIED_QA_PATH}`;
    const res = await firstValueFrom(this.http.get<VerifiedQAResponse>(url).pipe(timeout(15_000)));
    if (res?.ok && Array.isArray(res.items)) {
      this.verifiedQaCache = res;
    }
    return res;
  }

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

  private sanitizeContext(context: DiagnosisContext, code: AppLang): DiagnosisContext {
    const clean: any = { ...(context || {}), lang: code };
    delete clean.patientId;
    return clean;
  }

  async askClinicalAssistant(
    question: string,
    context: DiagnosisContext,
    lang?: AppLang,
    history?: ChatHistoryTurn[]
  ): Promise<AskRecommendationResponse> {
    const code: AppLang = (lang ?? context?.lang ?? this.langSvc.getLang()) === 'en' ? 'en' : 'ms';
    const url = `${this.BASE}${this.PATH}`;
    const payload: AskRecommendationRequest = {
      question: question.trim(),
      context: this.sanitizeContext(context, code),
      lang: code,
      ...(history?.length ? { history: history.slice(-6) } : {}),
    };

    const headers = new HttpHeaders({ 'Content-Type': 'application/json' });

    try {
      const res = await firstValueFrom(
        this.http.post<any>(url, payload, { headers }).pipe(timeout(this.TIMEOUT_MS))
      );

      if (res && res.ok === false) {
        const msg = this.extractMarkdown(res);
        return {
          ok: false,
          content: msg ?? (code === 'en'
            ? 'The AI Clinical Assistant service is currently unavailable.'
            : 'Perkhidmatan pembantu AI tidak tersedia buat masa ini.'),
          metadata: res?.metadata,
        };
      }

      const md = this.extractMarkdown(res);
      if (md && md.trim()) {
        return { ok: true, content: md, metadata: res?.metadata };
      }

      return {
        ok: false,
        content: code === 'en'
          ? 'Unable to parse response from the clinical assistant server.'
          : 'Tidak dapat mentafsirkan maklum balas daripada pelayan.',
      };
    } catch (err) {
      const e = err as HttpErrorResponse | Error;

      if (e instanceof HttpErrorResponse) {
        if (e.status === 0) {
          return {
            ok: false,
            content: code === 'en'
              ? '**AI Clinical Assistant is temporarily unreachable.**\n\nPlease verify your network connection and retry.'
              : '**Pembantu AI tidak dapat dihubungi buat sementara.**\n\nSila pastikan sambungan rangkaian aktif dan cuba semula.',
          };
        }

        const body = e.error;
        const extracted = this.extractMarkdown(body);
        if (extracted) return { ok: false, content: extracted, metadata: body?.metadata };

        return {
          ok: false,
          content: code === 'en'
            ? `Server error (${e.status}): ${e.statusText || 'Request failed'}.`
            : `Ralat pelayan (${e.status}): ${e.statusText || 'Permintaan gagal'}.`,
        };
      }

      if (err instanceof Error && err.message.includes('Timeout')) {
        return {
          ok: false,
          content: code === 'en'
            ? 'Request timed out. Please try again shortly.'
            : 'Masa menunggu tamat. Sila cuba lagi sebentar lagi.',
        };
      }
      return {
        ok: false,
        content: (err as Error).message || (code === 'en'
          ? 'Unknown error while retrieving clinical recommendation.'
          : 'Ralat tidak diketahui semasa mendapatkan cadangan klinikal.'),
      };
    }
  }

  async streamClinicalAssistant(
    question: string,
    context: DiagnosisContext,
    lang: AppLang,
    callbacks: {
      onTriage?: (meta: Partial<ClinicalAssistantMetadata>) => void;
      onDelta?: (deltaText: string) => void;
    } = {},
    history?: ChatHistoryTurn[]
  ): Promise<AskRecommendationResponse> {
    const code: AppLang = (lang ?? context?.lang ?? this.langSvc.getLang()) === 'en' ? 'en' : 'ms';
    const url = `${this.BASE}${this.STREAM_PATH}`;
    const payload: AskRecommendationRequest = {
      question: question.trim(),
      context: this.sanitizeContext(context, code),
      lang: code,
      ...(history?.length ? { history: history.slice(-6) } : {}),
    };

    try {
      const resp = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!resp.ok || !resp.body) {
        return await this.askClinicalAssistant(question, context, code, history);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buffer = '';
      let finalPayload: AskRecommendationResponse | null = null;
      let accumulated = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split('\n\n');
        buffer = events.pop() ?? '';
        for (const evBlock of events) {
          const line = evBlock.split('\n').find((ln) => ln.startsWith('data:'));
          if (!line) continue;
          const jsonStr = line.slice(5).trim();
          if (!jsonStr) continue;
          try {
            const ev = JSON.parse(jsonStr);
            if (ev.type === 'triage') {
              callbacks.onTriage?.(ev);
            } else if (ev.type === 'delta' && typeof ev.text === 'string') {
              accumulated += ev.text;
              callbacks.onDelta?.(ev.text);
            } else if (ev.type === 'done' && ev.payload) {
              finalPayload = {
                ok: Boolean(ev.payload.ok),
                content: ev.payload.content || ev.payload.answer || accumulated,
                metadata: ev.payload.metadata,
              };
            }
          } catch {}
        }
      }

      if (finalPayload) return finalPayload;
      if (accumulated.trim()) return { ok: true, content: accumulated };
    } catch {}

    return await this.askClinicalAssistant(question, context, code, history);
  }

  async askRecommendation(question: string, context: DiagnosisContext, lang?: AppLang): Promise<string> {
    const res = await this.askClinicalAssistant(question, context, lang);
    return res.content;
  }
}
