# AI Knowledge Inbox

A minimal, production-style Retrieval-Augmented Generation (RAG) web application that lets users save plain-text notes or web URLs, inspect their saved knowledge base, and ask questions answered with grounded inline citations and source snippets.

## Architecture Overview

```text
React (Vite + TypeScript)
   │  POST /ingest  |  GET /items  |  DELETE /items/{id}  |  POST /query
   ▼
FastAPI (Async HTTP + Pydantic v2 + Structured JSON Logging)
   ├── URL Fetcher (httpx async streaming + SSRF guard + BeautifulSoup/lxml)
   ├── Recursive Chunker (paragraph -> sentence -> word, 800 chars / 150 overlap)
   ├── Embedding Provider (OpenAI `text-embedding-3-small` or `local` hash-ngram)
   ├── SQLite Store (`aiosqlite` WAL: `items` + `chunks` float32 vector BLOBs)
   ├── Vector Search (NumPy vectorized cosine similarity, top-k + threshold)
   └── LLM Provider (OpenAI `gpt-4o-mini` / compatible API or `local` extractive)
```

### Project Structure

```text
ai-knowledge-inbox/
├── .env.example
├── README.md
├── backend/
│   ├── requirements.txt
│   ├── pyproject.toml
│   ├── app/
│   │   ├── main.py              # FastAPI factory, lifespan, CORS, request ID middleware
│   │   ├── config.py            # Typed environment settings
│   │   ├── logging_config.py    # JSON structured logging with request_id correlation
│   │   ├── errors.py            # Domain exceptions -> HTTP status & error payload
│   │   ├── schemas.py           # Pydantic request/response contracts
│   │   ├── api/routes.py        # /health, /ingest, /items, /query
│   │   ├── db/sqlite_store.py   # Async SQLite persistence (items + float32 BLOB chunks)
│   │   └── services/
│   │       ├── chunker.py       # Paragraph/sentence-aware overlapping chunker
│   │       ├── fetcher.py       # SSRF-safe async URL fetcher & HTML cleaner
│   │       ├── embeddings.py    # OpenAI & offline deterministic embedding providers
│   │       ├── llm.py           # OpenAI & offline grounded extractive LLM providers
│   │       ├── vector_index.py  # NumPy cosine similarity ranking
│   │       └── rag.py           # End-to-end ingestion & RAG query orchestration
│   └── tests/
│       ├── test_chunker.py
│       ├── test_fetcher.py
│       ├── test_vector_index.py
│       ├── test_rag_pipeline.py
│       └── test_api.py
└── frontend/
    ├── package.json
    ├── vite.config.ts
    └── src/
        ├── App.tsx
        ├── api/client.ts
        ├── types/api.ts
        ├── hooks/useKnowledgeInbox.ts
        └── components/
            ├── IngestForm.tsx
            ├── ItemList.tsx
            └── QueryPanel.tsx
```

---

## Local Setup & Running

### Prerequisites

- **Python 3.11+**
- **Node.js 18+ & npm** (for the React frontend)
- *(Optional)* An `OPENAI_API_KEY` (or any OpenAI-compatible endpoint such as Ollama/vLLM via `OPENAI_BASE_URL`).
  - If `OPENAI_API_KEY` is omitted, `EMBEDDING_PROVIDER=auto` and `LLM_PROVIDER=auto` cleanly run in **`local` offline mode** (deterministic feature-hashed embeddings + grounded extractive QA) so you can test the full workflow with zero external API keys.

### 1. Configure Environment

```bash
cp .env.example .env
# Optional: add your OPENAI_API_KEY in .env for OpenAI embeddings + chat completions
```

### 2. Start the Backend (FastAPI)

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Verify health:

```bash
curl http://127.0.0.1:8000/health
```

### 3. Start the Frontend (React + Vite)

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api/*` requests directly to `http://127.0.0.1:8000`.

### 4. Run Backend Tests

```bash
cd backend
pytest -v
```

---

## API Reference

| Method | Path | Purpose | Success Status |
| --- | --- | --- | --- |
| `GET` | `/health` | Service readiness, active providers, item/chunk counts | `200` |
| `POST` | `/ingest` | Ingest a plain-text note or server-fetched URL | `201` |
| `GET` | `/items` | List saved items (`limit`, `offset`, optional `source_type`) | `200` |
| `GET` | `/items/{id}` | Fetch a single saved item by ID | `200` |
| `DELETE` | `/items/{id}` | Delete an item and cascade-delete its chunks | `204` |
| `POST` | `/query` | Retrieve top-k chunks and return grounded answer + citations | `200` |

### Example Requests

**Ingest a Note:**

```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"source_type":"note","title":"RAG Notes","content":"Chunk overlap preserves context across boundaries."}'
```

**Ingest a URL:**

```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"source_type":"url","url":"https://en.wikipedia.org/wiki/Retrieval-augmented_generation"}'
```

**Ask a Question:**

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"Why do we use chunk overlap?","top_k":5}'
```

Errors consistently return structured JSON with a correlation `request_id`:

```json
{
  "error": {
    "code": "url_fetch_failed",
    "message": "Target URL returned HTTP 404.",
    "details": { "url": "https://example.com/missing", "status_code": 404 },
    "request_id": "2c8e1d9e-..."
  }
}
```

---

## Design Decisions & Tradeoffs

### 1. Chunking Approach Rationale

- **Implementation:** Hierarchical recursive character-window chunking (`CHUNK_SIZE=800`, `CHUNK_OVERLAP=150`) that splits along natural boundaries in priority order (`\n\n` paragraphs -> `\n` lines -> `. ! ?` sentences -> word spaces -> hard slice for unbroken tokens) and retains a word-aligned trailing overlap between adjacent chunks.
- **Why this over fixed-length character slicing?** Naive fixed windows frequently sever sentences or key nouns mid-word, degrading embedding quality and producing awkward citation snippets.
- **Why this over semantic/LLM chunking?** Semantic chunking (computing sentence embeddings for every sentence boundary) adds extra latency and API cost per ingested item with marginal gain on short notes and articles. Recursive boundary-aware splitting is deterministic, O(n), easy to debug via stored `start_char`/`end_char` offsets, and fits well inside typical ~200-token embedding windows.

### 2. Vector Store Choice

- **Implementation:** SQLite (`aiosqlite` in WAL mode) storing `items` and `chunks` in a single ACID database, with each chunk's `float32` embedding packed as a binary `BLOB`, searched via vectorized NumPy cosine similarity (`unit_matrix @ query_unit`).
- **Why this over Pinecone / Qdrant / pgvector?** For a single-user Knowledge Inbox, running a separate vector database daemon adds operational complexity without improving latency. At 1,000–20,000 chunks of 1,536 dimensions, loading and computing a single NumPy matrix dot product takes a few milliseconds, and SQLite gives transactional consistency (deleting an item atomically cascades to its chunks, preventing orphaned vectors).
- **Clean Abstraction:** Vector search and persistence are isolated behind `SQLiteKnowledgeStore` and `search_similar_chunks`, making migration to `pgvector` or Qdrant straightforward.

### 3. What Breaks at Scale

1. **Full Table Scan & Memory Growth on `/query`:** `get_all_chunks_with_items()` loads all chunk rows and embeddings into memory on every query. Past ~50k–100k chunks (~300–600 MB of float32 vectors + text), query latency and RAM usage degrade linearly (`O(N * D)`).
2. **Synchronous Request-Time URL Fetching & Embedding:** `POST /ingest` currently waits for URL download, HTML parsing, and embedding API calls before returning `201`. Large pages or slow upstream sites tie up HTTP request workers.
3. **Single-Writer SQLite Contention:** Under multi-user concurrent writes, SQLite's single-writer lock becomes a bottleneck even with WAL mode.
4. **Pure Dense Retrieval Blind Spots:** Pure cosine similarity can miss exact acronyms, error codes, or rare identifiers where lexical matching excels.
5. **Embedding Model Drift:** Changing `OPENAI_EMBEDDING_MODEL` invalidates cosine comparison against older chunks (currently mitigated by skipping mismatched dimensions with a warning rather than crashing).

### 4. Production Changes

If evolving this into a multi-user production service:

- **Storage & ANN Index:** Move to **PostgreSQL + `pgvector` (HNSW index)** or a dedicated vector store (Qdrant/Weaviate) partitioned by `user_id`/`tenant_id` so retrieval is sub-linear `O(log N)` without loading vectors into app memory.
- **Hybrid Search + Reranking:** Combine dense vector search with BM25/FTS (`tsvector` or SQLite FTS5) via Reciprocal Rank Fusion (RRF), plus an optional cross-encoder reranker on top-20 -> top-5.
- **Async Background Ingestion Queue:** Return `202 Accepted` with an `item_id` and `status: "processing"` immediately from `POST /ingest`, dispatching URL fetching (with headless browser fallback for JS-rendered SPAs), chunking, and embedding to a background worker queue (e.g., ARQ/Celery/Cloud Tasks) with status updates via polling or SSE.
- **Deduplication & Re-indexing:** Deduplicate by `content_hash` / canonical URL, and version `embedding_model` per chunk to support zero-downtime background re-indexing when upgrading embedding models.
- **Auth, Quotas & Observability:** Add user authentication, per-user rate limits/token budgets, OpenTelemetry tracing across retrieval/LLM spans, and automated RAG evaluation (faithfulness + context recall) on a golden query set.
