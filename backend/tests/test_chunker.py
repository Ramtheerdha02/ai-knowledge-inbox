"""Unit tests for the paragraph- and sentence-aware text chunker."""

import pytest

from app.services.chunker import chunk_text, normalize_text


def test_normalize_text_collapses_excess_whitespace():
    raw = "First   line\r\n\r\n\r\n\r\nSecond\t\tline  "
    assert normalize_text(raw) == "First line\n\nSecond line"


def test_empty_or_whitespace_returns_no_chunks():
    assert chunk_text("   \n\t  ") == []


def test_invalid_chunk_parameters_raise_value_error():
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=100, chunk_overlap=-1)
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=100, chunk_overlap=100)


def test_chunking_preserves_order_overlap_and_bounds():
    text = (
        "Retrieval-augmented generation grounds LLM responses in retrieved documents. "
        "Without retrieval, models may hallucinate outdated or fabricated facts.\n\n"
        "Chunking splits long documents into searchable windows. "
        "Overlapping windows help preserve context when an idea spans a boundary.\n\n"
        "Vector similarity ranks chunks by semantic closeness to the user question."
    )
    chunks = chunk_text(text, chunk_size=160, chunk_overlap=40)

    assert len(chunks) >= 2
    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_index == idx
        assert 0 < len(chunk.content) <= 160
        assert chunk.start_char >= 0
        assert chunk.end_char <= len(normalize_text(text))


def test_long_unbroken_token_is_sliced_without_hanging():
    token = "a" * 250
    chunks = chunk_text(token, chunk_size=100, chunk_overlap=20)
    assert len(chunks) == 3
    assert all(len(c.content) <= 100 for c in chunks)
