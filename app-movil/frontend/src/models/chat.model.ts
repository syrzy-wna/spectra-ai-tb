export interface ChatMessage {
  // id: string;
  // role: 'user' | 'assistant';
  contentFull: string;
  contentRendered: string;
  isTyping?: boolean;
}

export interface ClinicalCitation {
  doc_id?: string;
  title: string;
  page: number;
}

export interface ClinicalAssistantMetadata {
  clinical_domain?: string;
  thinking_effort?: string;
  emergency_banner?: boolean;
  asks_drug_dosage?: boolean;
  grounding_score?: number;
  grounding_threshold?: number;
  grounding_passed?: boolean;
  withheld_claims_count?: number;
  decision_confidence?: number;
  decision_source?: string;
  clinical_model?: string;
  retrieval_source?: string;
  cache_hit?: boolean;
  degraded_mode?: boolean;
  degraded_reason?: string | null;
  safety_intervention?: boolean;
  citations?: ClinicalCitation[];
  quick_chips?: string[];
  latency_ms?: number;
}

export interface ChatMsg {
  isUser: boolean;
  text: string;
  renderedText: string;
  isTyping?: boolean;
  metadata?: ClinicalAssistantMetadata;
}

export interface VerifiedQAItem {
  id: string;
  clinical_domain: string;
  lang: 'ms' | 'en' | string;
  question: string;
  answer: string;
  grounding_score: number;
  rubric_score?: number;
  model?: string;
  citations?: ClinicalCitation[];
}

export interface VerifiedQAResponse {
  ok: boolean;
  total_count: number;
  count: number;
  domains?: Record<string, number>;
  langs?: Record<string, number>;
  items: VerifiedQAItem[];
}
