import type {
  HealthResponse,
  IngestPayload,
  ItemsListResponse,
  KnowledgeItem,
  QueryResponse,
  SourceType,
} from "../types/api";

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL?.replace(/\/$/, "") || "/api";

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;

  constructor(message: string, status: number, code = "api_error") {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...init?.headers,
    },
  });

  if (!response.ok) {
    let message = `Request failed with status ${response.status}`;
    let code = "api_error";
    try {
      const payload = await response.json();
      if (payload?.error?.message) {
        message = payload.error.message;
        code = payload.error.code || code;
      } else if (typeof payload?.detail === "string") {
        message = payload.detail;
      }
    } catch {
      // Fall back to generic status message when response is not JSON.
    }
    throw new ApiError(message, response.status, code);
  }

  if (response.status === 204) {
    return undefined as T;
  }

  return (await response.json()) as T;
}

export const apiClient = {
  getHealth(): Promise<HealthResponse> {
    return requestJson<HealthResponse>("/health");
  },

  ingest(payload: IngestPayload): Promise<KnowledgeItem> {
    return requestJson<KnowledgeItem>("/ingest", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  listItems(params?: {
    limit?: number;
    offset?: number;
    sourceType?: SourceType | "all";
  }): Promise<ItemsListResponse> {
    const search = new URLSearchParams();
    if (params?.limit) search.set("limit", String(params.limit));
    if (params?.offset) search.set("offset", String(params.offset));
    if (params?.sourceType && params.sourceType !== "all") {
      search.set("source_type", params.sourceType);
    }
    const qs = search.toString();
    return requestJson<ItemsListResponse>(`/items${qs ? `?${qs}` : ""}`);
  },

  deleteItem(itemId: string): Promise<void> {
    return requestJson<void>(`/items/${encodeURIComponent(itemId)}`, {
      method: "DELETE",
    });
  },

  query(question: string, topK = 5): Promise<QueryResponse> {
    return requestJson<QueryResponse>("/query", {
      method: "POST",
      body: JSON.stringify({ question, top_k: topK }),
    });
  },
};
