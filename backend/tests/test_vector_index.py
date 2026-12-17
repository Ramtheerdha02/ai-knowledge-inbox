"""Unit tests for NumPy cosine similarity search."""

import numpy as np
import pytest

from app.db.sqlite_store import StoredChunkWithItem
from app.services.vector_index import search_similar_chunks


def _make_chunk(chunk_id: str, vec: list[float]) -> StoredChunkWithItem:
    arr = np.asarray(vec, dtype=np.float32)
    return StoredChunkWithItem(
        chunk_id=chunk_id,
        item_id="item-1",
        chunk_index=0,
        content=f"content for {chunk_id}",
        start_char=0,
        end_char=18,
        embedding=arr,
        embedding_dim=int(arr.shape[0]),
        embedding_model="test-model",
        source_type="note",
        title="Test Note",
        source_url=None,
        item_created_at="2026-12-16T00:00:00+00:00",
    )


def test_search_ranks_by_cosine_similarity_and_respects_threshold():
    query = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    chunks = [
        _make_chunk("orthogonal", [0.0, 1.0, 0.0]),
        _make_chunk("exact", [2.0, 0.0, 0.0]),
        _make_chunk("partial", [0.7, 0.7, 0.0]),
        _make_chunk("wrong-dim", [1.0, 0.0]),
    ]

    results = search_similar_chunks(query, chunks, top_k=3, min_score=0.5)
    assert [r.chunk.chunk_id for r in results] == ["exact", "partial"]
    assert results[0].score == pytest.approx(1.0, rel=1e-5)


def test_search_handles_zero_query_vector():
    query = np.asarray([0.0, 0.0, 0.0], dtype=np.float32)
    chunks = [_make_chunk("c1", [1.0, 0.0, 0.0])]
    assert search_similar_chunks(query, chunks, top_k=5) == []
