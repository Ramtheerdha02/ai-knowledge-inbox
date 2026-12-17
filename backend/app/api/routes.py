"""HTTP endpoints for ingesting items, listing inbox items, and running RAG queries."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, Query, Request, Response, status

from app.db.sqlite_store import SQLiteKnowledgeStore
from app.schemas import (
    CitationResponse,
    HealthResponse,
    IngestRequest,
    ItemResponse,
    ItemsListResponse,
    QueryMetaResponse,
    QueryRequest,
    QueryResponse,
)
from app.services.rag import KnowledgeInboxService

router = APIRouter()


def get_inbox_service(request: Request) -> KnowledgeInboxService:
    return request.app.state.inbox_service


def get_store(request: Request) -> SQLiteKnowledgeStore:
    return request.app.state.store


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health_check(
    request: Request,
    store: SQLiteKnowledgeStore = Depends(get_store),
) -> HealthResponse:
    stats = await store.get_stats()
    settings = request.app.state.settings
    return HealthResponse(
        status="ok",
        embedding_provider=settings.resolved_embedding_provider(),
        llm_provider=settings.resolved_llm_provider(),
        item_count=stats["item_count"],
        chunk_count=stats["chunk_count"],
    )


@router.post(
    "/ingest",
    response_model=ItemResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["knowledge"],
)
async def ingest_item(
    payload: IngestRequest,
    service: KnowledgeInboxService = Depends(get_inbox_service),
) -> ItemResponse:
    if payload.source_type == "note":
        stored = await service.ingest_note(
            content=payload.content or "",
            title=payload.title,
        )
    else:
        stored = await service.ingest_url(
            url=payload.url or "",
            title=payload.title,
        )
    return ItemResponse.from_stored(stored)


@router.get("/items", response_model=ItemsListResponse, tags=["knowledge"])
async def list_items(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    source_type: Literal["note", "url"] | None = Query(default=None),
    service: KnowledgeInboxService = Depends(get_inbox_service),
) -> ItemsListResponse:
    items, total = await service.list_items(
        limit=limit,
        offset=offset,
        source_type=source_type,
    )
    return ItemsListResponse(
        items=[ItemResponse.from_stored(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/items/{item_id}", response_model=ItemResponse, tags=["knowledge"])
async def get_item(
    item_id: str,
    service: KnowledgeInboxService = Depends(get_inbox_service),
) -> ItemResponse:
    item = await service.get_item(item_id)
    return ItemResponse.from_stored(item)


@router.delete(
    "/items/{item_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["knowledge"],
)
async def delete_item(
    item_id: str,
    service: KnowledgeInboxService = Depends(get_inbox_service),
) -> Response:
    await service.delete_item(item_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/query", response_model=QueryResponse, tags=["rag"])
async def query_knowledge_inbox(
    payload: QueryRequest,
    service: KnowledgeInboxService = Depends(get_inbox_service),
) -> QueryResponse:
    result = await service.query(question=payload.question, top_k=payload.top_k)
    return QueryResponse(
        answer=result.answer,
        citations=[
            CitationResponse(
                citation_index=c.citation_index,
                chunk_id=c.chunk_id,
                item_id=c.item_id,
                source_type=c.source_type,
                title=c.title,
                source_url=c.source_url,
                created_at=c.created_at,
                snippet=c.snippet,
                score=c.score,
                chunk_index=c.chunk_index,
            )
            for c in result.citations
        ],
        meta=QueryMetaResponse(
            embedding_provider=result.meta.embedding_provider,
            embedding_model=result.meta.embedding_model,
            llm_provider=result.meta.llm_provider,
            llm_model=result.meta.llm_model,
            chunks_searched=result.meta.chunks_searched,
            latency_ms=result.meta.latency_ms,
        ),
    )
