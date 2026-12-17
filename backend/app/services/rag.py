"""Core RAG pipeline orchestrating ingestion, indexing, retrieval, and QA."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from app.config import Settings
from app.db.sqlite_store import ChunkInsert, SourceType, SQLiteKnowledgeStore, StoredItem
from app.errors import NotFoundError, ValidationError
from app.services.chunker import chunk_text, normalize_text
from app.services.embeddings import EmbeddingProvider
from app.services.fetcher import fetch_url_content
from app.services.llm import LLMProvider, RetrievedContext
from app.services.vector_index import ScoredChunk, search_similar_chunks

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CitationItem:
    citation_index: int
    chunk_id: str
    item_id: str
    source_type: SourceType
    title: str
    source_url: str | None
    created_at: str
    snippet: str
    score: float
    chunk_index: int


@dataclass(frozen=True)
class QueryMeta:
    embedding_provider: str
    embedding_model: str
    llm_provider: str
    llm_model: str
    chunks_searched: int
    latency_ms: int


@dataclass(frozen=True)
class QueryResult:
    answer: str
    citations: list[CitationItem]
    meta: QueryMeta


def _derive_note_title(content: str, explicit_title: str | None) -> str:
    if explicit_title and explicit_title.strip():
        return explicit_title.strip()[:200]
    first_line = content.splitlines()[0].strip() if content.splitlines() else content.strip()
    if len(first_line) <= 72:
        return first_line or "Untitled note"
    return first_line[:69].rstrip() + "..."


class KnowledgeInboxService:
    """Coordinates content ingestion, embedding generation, retrieval, and RAG answers."""

    def __init__(
        self,
        *,
        settings: Settings,
        store: SQLiteKnowledgeStore,
        embedder: EmbeddingProvider,
        llm: LLMProvider,
    ) -> None:
        self._settings = settings
        self._store = store
        self._embedder = embedder
        self._llm = llm

    async def ingest_note(self, *, content: str, title: str | None = None) -> StoredItem:
        """Validate, chunk, embed, and persist a plain-text note."""
        normalized = normalize_text(content)
        if not normalized:
            raise ValidationError("Note content cannot be empty.")
        if len(normalized) > self._settings.max_note_chars:
            raise ValidationError(
                f"Note content exceeds maximum length of {self._settings.max_note_chars} characters.",
                details={"max_chars": self._settings.max_note_chars, "actual_chars": len(normalized)},
            )

        resolved_title = _derive_note_title(normalized, title)
        return await self._chunk_embed_and_store(
            source_type="note",
            title=resolved_title,
            source_url=None,
            raw_content=normalized,
        )

    async def ingest_url(self, *, url: str, title: str | None = None) -> StoredItem:
        """Fetch URL server-side, extract readable text, chunk, embed, and persist."""
        fetched = await fetch_url_content(
            url,
            timeout_seconds=self._settings.url_fetch_timeout_seconds,
            max_bytes=self._settings.url_max_bytes,
            allow_private_urls=self._settings.allow_private_urls,
        )
        content = fetched.content
        if len(content) > self._settings.max_note_chars:
            logger.info(
                "ingest_url.truncated",
                extra={"url": fetched.url, "original_chars": len(content)},
            )
            content = content[: self._settings.max_note_chars]

        resolved_title = (title or "").strip()[:200] or fetched.title or fetched.url
        return await self._chunk_embed_and_store(
            source_type="url",
            title=resolved_title,
            source_url=fetched.url,
            raw_content=content,
        )

    async def _chunk_embed_and_store(
        self,
        *,
        source_type: SourceType,
        title: str,
        source_url: str | None,
        raw_content: str,
    ) -> StoredItem:
        text_chunks = chunk_text(
            raw_content,
            chunk_size=self._settings.chunk_size,
            chunk_overlap=self._settings.chunk_overlap,
        )
        if not text_chunks:
            raise ValidationError("No indexable text remained after normalization.")

        logger.info(
            "ingest.chunked",
            extra={
                "source_type": source_type,
                "char_count": len(raw_content),
                "chunk_count": len(text_chunks),
            },
        )

        vectors = await self._embedder.embed_texts([c.content for c in text_chunks])
        logger.info(
            "ingest.embedded",
            extra={
                "provider": self._embedder.provider_name,
                "model": self._embedder.model_name,
                "vector_count": len(vectors),
            },
        )

        chunk_inserts = [
            ChunkInsert(
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                start_char=chunk.start_char,
                end_char=chunk.end_char,
                embedding=vec,
                embedding_model=self._embedder.model_name,
            )
            for chunk, vec in zip(text_chunks, vectors)
        ]

        stored = await self._store.create_item_with_chunks(
            source_type=source_type,
            title=title,
            source_url=source_url,
            raw_content=raw_content,
            chunks=chunk_inserts,
        )
        logger.info(
            "ingest.persisted",
            extra={"item_id": stored.id, "source_type": source_type, "chunk_count": stored.chunk_count},
        )
        return stored

    async def list_items(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        source_type: SourceType | None = None,
    ) -> tuple[list[StoredItem], int]:
        return await self._store.list_items(limit=limit, offset=offset, source_type=source_type)

    async def get_item(self, item_id: str) -> StoredItem:
        item = await self._store.get_item(item_id)
        if item is None:
            raise NotFoundError(f"Item '{item_id}' not found.", details={"item_id": item_id})
        return item

    async def delete_item(self, item_id: str) -> None:
        deleted = await self._store.delete_item(item_id)
        if not deleted:
            raise NotFoundError(f"Item '{item_id}' not found.", details={"item_id": item_id})

    async def query(self, *, question: str, top_k: int | None = None) -> QueryResult:
        """Retrieve top relevant chunks and generate a grounded answer with citations."""
        start = time.perf_counter()
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValidationError("Question cannot be empty.")

        k = top_k if top_k is not None else self._settings.default_top_k
        all_chunks = await self._store.get_all_chunks_with_items()
        if not all_chunks:
            latency_ms = int((time.perf_counter() - start) * 1000)
            return QueryResult(
                answer="Your knowledge inbox is currently empty. Add a note or URL first, then ask a question.",
                citations=[],
                meta=QueryMeta(
                    embedding_provider=self._embedder.provider_name,
                    embedding_model=self._embedder.model_name,
                    llm_provider=self._llm.provider_name,
                    llm_model=self._llm.model_name,
                    chunks_searched=0,
                    latency_ms=latency_ms,
                ),
            )

        query_vec = await self._embedder.embed_query(cleaned_question)
        scored: list[ScoredChunk] = search_similar_chunks(
            query_vec,
            all_chunks,
            top_k=k,
            min_score=self._settings.min_similarity_score,
        )

        logger.info(
            "query.retrieved",
            extra={
                "chunks_searched": len(all_chunks),
                "chunks_matched": len(scored),
                "top_score": round(scored[0].score, 4) if scored else 0.0,
            },
        )

        if not scored:
            latency_ms = int((time.perf_counter() - start) * 1000)
            return QueryResult(
                answer=(
                    "I couldn't find sufficiently relevant passages in your saved notes or URLs "
                    "to answer that question confidently."
                ),
                citations=[],
                meta=QueryMeta(
                    embedding_provider=self._embedder.provider_name,
                    embedding_model=self._embedder.model_name,
                    llm_provider=self._llm.provider_name,
                    llm_model=self._llm.model_name,
                    chunks_searched=len(all_chunks),
                    latency_ms=latency_ms,
                ),
            )

        citations: list[CitationItem] = []
        contexts: list[RetrievedContext] = []
        for idx, entry in enumerate(scored, start=1):
            c = entry.chunk
            citations.append(
                CitationItem(
                    citation_index=idx,
                    chunk_id=c.chunk_id,
                    item_id=c.item_id,
                    source_type=c.source_type,
                    title=c.title,
                    source_url=c.source_url,
                    created_at=c.item_created_at,
                    snippet=c.content,
                    score=round(entry.score, 4),
                    chunk_index=c.chunk_index,
                )
            )
            contexts.append(
                RetrievedContext(
                    citation_index=idx,
                    title=c.title,
                    source_type=c.source_type,
                    source_url=c.source_url,
                    content=c.content,
                    score=entry.score,
                )
            )

        answer = await self._llm.generate_answer(cleaned_question, contexts)
        latency_ms = int((time.perf_counter() - start) * 1000)
        logger.info(
            "query.answered",
            extra={
                "llm_provider": self._llm.provider_name,
                "citations_count": len(citations),
                "latency_ms": latency_ms,
            },
        )

        return QueryResult(
            answer=answer,
            citations=citations,
            meta=QueryMeta(
                embedding_provider=self._embedder.provider_name,
                embedding_model=self._embedder.model_name,
                llm_provider=self._llm.provider_name,
                llm_model=self._llm.model_name,
                chunks_searched=len(all_chunks),
                latency_ms=latency_ms,
            ),
        )
