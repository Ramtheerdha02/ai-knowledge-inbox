"""Integration tests for KnowledgeInboxService (SQLite + embeddings + RAG)."""

import asyncio
from pathlib import Path

import pytest

from app.config import Settings
from app.db.sqlite_store import SQLiteKnowledgeStore
from app.errors import NotFoundError, ValidationError
from app.services import rag as rag_module
from app.services.embeddings import LocalHashEmbeddingProvider
from app.services.fetcher import FetchedPage
from app.services.llm import LocalExtractiveLLMProvider
from app.services.rag import KnowledgeInboxService


async def _build_service(tmp_path: Path) -> tuple[KnowledgeInboxService, SQLiteKnowledgeStore]:
    settings = Settings(
        database_path=tmp_path / "test_inbox.db",
        chunk_size=300,
        chunk_overlap=50,
        min_similarity_score=0.05,
    )
    store = SQLiteKnowledgeStore(settings.database_path)
    await store.initialize()
    service = KnowledgeInboxService(
        settings=settings,
        store=store,
        embedder=LocalHashEmbeddingProvider(),
        llm=LocalExtractiveLLMProvider(),
    )
    return service, store


def test_note_ingestion_query_with_citations_and_delete(tmp_path: Path):
    async def _run() -> None:
        service, store = await _build_service(tmp_path)
        try:
            empty_result = await service.query(question="What is SQLite WAL mode?")
            assert "empty" in empty_result.answer.lower()
            assert empty_result.citations == []

            note1 = await service.ingest_note(
                title="SQLite Performance Notes",
                content=(
                    "Enabling SQLite WAL mode allows concurrent readers while a write "
                    "transaction is in progress. Storing float32 embeddings as BLOBs keeps "
                    "single-node vector search simple and fast."
                ),
            )
            await service.ingest_note(
                title="Grocery List",
                content="Buy espresso beans, oat milk, and sourdough bread.",
            )

            items, total = await service.list_items()
            assert total == 2
            assert items[0].source_type == "note"

            result = await service.query(
                question="How does SQLite WAL mode help concurrent readers?",
                top_k=2,
            )
            assert "[1]" in result.answer
            assert len(result.citations) >= 1
            assert result.citations[0].item_id == note1.id
            assert "WAL mode" in result.citations[0].snippet

            await service.delete_item(note1.id)
            _, remaining_total = await service.list_items()
            assert remaining_total == 1

            with pytest.raises(NotFoundError):
                await service.delete_item(note1.id)
        finally:
            await store.close()

    asyncio.run(_run())


def test_url_ingestion_uses_fetched_content_and_validates_empty_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    async def _fake_fetch(*args, **kwargs) -> FetchedPage:
        return FetchedPage(
            url="https://example.com/rag-guide",
            title="Practical RAG Guide",
            content=(
                "Chunk overlap prevents important facts from being split cleanly in half "
                "at chunk boundaries. Top-k cosine similarity selects the closest chunks."
            ),
            content_type="text/html",
        )

    monkeypatch.setattr(rag_module, "fetch_url_content", _fake_fetch)

    async def _run() -> None:
        service, store = await _build_service(tmp_path)
        try:
            with pytest.raises(ValidationError):
                await service.ingest_note(content="   ")

            stored = await service.ingest_url(url="https://example.com/rag-guide")
            assert stored.source_type == "url"
            assert stored.title == "Practical RAG Guide"
            assert stored.source_url == "https://example.com/rag-guide"

            urls_only, url_count = await service.list_items(source_type="url")
            assert url_count == 1
            assert urls_only[0].id == stored.id

            query_res = await service.query(question="Why use chunk overlap?")
            assert query_res.citations
            assert query_res.citations[0].source_type == "url"
            assert query_res.citations[0].source_url == "https://example.com/rag-guide"
        finally:
            await store.close()

    asyncio.run(_run())
