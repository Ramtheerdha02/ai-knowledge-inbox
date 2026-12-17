export type SourceType = "note" | "url";

export interface KnowledgeItem {
  id: string;
  source_type: SourceType;
  title: string;
  source_url: string | null;
  raw_content: string;
  content_preview: string;
  char_count: number;
  chunk_count: number;
  created_at: string;
}

export interface ItemsListResponse {
  items: KnowledgeItem[];
  total: number;
  limit: number;
  offset: number;
}

export interface Citation {
  citation_index: number;
  chunk_id: string;
  item_id: string;
  source_type: SourceType;
  title: string;
  source_url: string | null;
  created_at: string;
  snippet: string;
  score: number;
  chunk_index: number;
}

export interface QueryMeta {
  embedding_provider: string;
  embedding_model: string;
  llm_provider: string;
  llm_model: string;
  chunks_searched: number;
  latency_ms: number;
}

export interface QueryResponse {
  answer: string;
  citations: Citation[];
  meta: QueryMeta;
}

export interface HealthResponse {
  status: "ok";
  embedding_provider: string;
  llm_provider: string;
  item_count: number;
  chunk_count: number;
}

export type IngestPayload =
  | { source_type: "note"; content: string; title?: string }
  | { source_type: "url"; url: string; title?: string };
