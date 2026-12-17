"""Pydantic request and response schemas for the AI Knowledge Inbox API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from app.db.sqlite_store import StoredItem


class IngestRequest(BaseModel):
    """Payload for POST /ingest supporting plain-text notes and URLs."""

    source_type: Literal["note", "url"]
    content: str | None = Field(default=None, description="Plain-text content when source_type='note'.")
    url: str | None = Field(default=None, description="Target HTTP(S) URL when source_type='url'.")
    title: str | None = Field(default=None, max_length=200, description="Optional human-readable title.")

    @model_validator(mode="after")
    def validate_source_fields(self) -> "IngestRequest":
        if self.source_type == "note":
            if not self.content or not self.content.strip():
                raise ValueError("'content' is required and cannot be blank when source_type is 'note'.")
            if self.url and self.url.strip():
                raise ValueError("'url' must not be provided when source_type is 'note'.")
        elif self.source_type == "url":
            if not self.url or not self.url.strip():
                raise ValueError("'url' is required and cannot be blank when source_type is 'url'.")
            if self.content and self.content.strip():
                raise ValueError("'content' must not be provided when source_type is 'url'.")
        return self


class ItemResponse(BaseModel):
    """Serialized representation of a saved knowledge item."""

    id: str
    source_type: Literal["note", "url"]
    title: str
    source_url: str | None
    raw_content: str
    content_preview: str
    char_count: int
    chunk_count: int
    created_at: str

    @classmethod
    def from_stored(cls, item: StoredItem) -> "ItemResponse":
        preview = item.raw_content[:240].strip()
        if len(item.raw_content) > 240:
            preview = preview.rstrip() + "..."
        return cls(
            id=item.id,
            source_type=item.source_type,
            title=item.title,
            source_url=item.source_url,
            raw_content=item.raw_content,
            content_preview=preview,
            char_count=item.char_count,
            chunk_count=item.chunk_count,
            created_at=item.created_at,
        )


class ItemsListResponse(BaseModel):
    items: list[ItemResponse]
    total: int
    limit: int
    offset: int


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)


class CitationResponse(BaseModel):
    citation_index: int
    chunk_id: str
    item_id: str
    source_type: Literal["note", "url"]
    title: str
    source_url: str | None
    created_at: str
    snippet: str
    score: float
    chunk_index: int


class QueryMetaResponse(BaseModel):
    embedding_provider: str
    embedding_model: str
    llm_provider: str
    llm_model: str
    chunks_searched: int
    latency_ms: int


class QueryResponse(BaseModel):
    answer: str
    citations: list[CitationResponse]
    meta: QueryMetaResponse


class HealthResponse(BaseModel):
    status: Literal["ok"]
    embedding_provider: str
    llm_provider: str
    item_count: int
    chunk_count: int


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
    request_id: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail
