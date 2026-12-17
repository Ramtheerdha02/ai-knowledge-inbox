"""Paragraph- and sentence-aware recursive text chunking with overlap."""

from __future__ import annotations

import re
from dataclasses import dataclass

_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_HORIZONTAL_SPACE_RE = re.compile(r"[^\S\n]+")


@dataclass(frozen=True)
class TextChunk:
    """A single chunk of normalized source text with character span metadata."""

    chunk_index: int
    content: str
    start_char: int
    end_char: int


def normalize_text(text: str) -> str:
    """Normalize line endings and excessive whitespace while keeping paragraph breaks."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_HORIZONTAL_SPACE_RE.sub(" ", line).strip() for line in normalized.split("\n")]
    joined = "\n".join(lines)
    joined = _MULTI_NEWLINE_RE.sub("\n\n", joined)
    return joined.strip()


def _split_into_atomic_units(text: str, max_len: int) -> list[str]:
    """Split text hierarchically by paragraphs, lines, sentences, words, then chars."""
    if len(text) <= max_len:
        return [text] if text else []

    units: list[str] = []
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    for para in paragraphs:
        if len(para) <= max_len:
            units.append(para)
            continue

        for line in [ln.strip() for ln in para.split("\n") if ln.strip()]:
            if len(line) <= max_len:
                units.append(line)
                continue

            sentences = [s.strip() for s in _SENTENCE_BOUNDARY_RE.split(line) if s.strip()]
            for sentence in sentences:
                if len(sentence) <= max_len:
                    units.append(sentence)
                    continue

                # Fall back to word boundaries, then hard slice for unbroken tokens.
                words = sentence.split(" ")
                current = ""
                for word in words:
                    if not word:
                        continue
                    if len(word) > max_len:
                        if current:
                            units.append(current)
                            current = ""
                        for i in range(0, len(word), max_len):
                            units.append(word[i : i + max_len])
                        continue
                    candidate = f"{current} {word}".strip() if current else word
                    if len(candidate) <= max_len:
                        current = candidate
                    else:
                        if current:
                            units.append(current)
                        current = word
                if current:
                    units.append(current)
    return units


def _take_tail_overlap(text: str, overlap: int) -> str:
    """Take up to `overlap` trailing characters, snapping forward to a word boundary."""
    if overlap <= 0 or not text:
        return ""
    if len(text) <= overlap:
        return text
    tail = text[-overlap:]
    first_space = tail.find(" ")
    if 0 < first_space < len(tail) - 1:
        return tail[first_space + 1 :].strip()
    return tail.strip()


def chunk_text(
    raw_text: str,
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """
    Split text into overlapping chunks while respecting paragraph/sentence boundaries.

    Raises ValueError if chunking parameters are invalid.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be non-negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be strictly smaller than chunk_size.")

    cleaned = normalize_text(raw_text)
    if not cleaned:
        return []

    units = _split_into_atomic_units(cleaned, chunk_size)
    chunks: list[TextChunk] = []
    buffer = ""
    search_cursor = 0

    def _emit(chunk_str: str) -> None:
        nonlocal search_cursor
        content = chunk_str.strip()
        if not content:
            return
        idx = cleaned.find(content, search_cursor)
        if idx == -1:
            # Overlap prefix may precede search_cursor slightly; fall back to local search.
            fallback_start = max(0, search_cursor - chunk_overlap - 32)
            idx = cleaned.find(content, fallback_start)
        if idx == -1:
            idx = max(0, search_cursor)
        end_idx = min(len(cleaned), idx + len(content))
        chunks.append(
            TextChunk(
                chunk_index=len(chunks),
                content=content,
                start_char=idx,
                end_char=end_idx,
            )
        )
        search_cursor = max(search_cursor, end_idx - chunk_overlap)

    for unit in units:
        separator = "\n\n" if ("\n" in unit or (buffer and len(unit) > 120)) else " "
        candidate = f"{buffer}{separator}{unit}".strip() if buffer else unit
        if len(candidate) <= chunk_size:
            buffer = candidate
            continue

        if buffer:
            _emit(buffer)
            overlap_prefix = _take_tail_overlap(buffer, chunk_overlap)
            # Ensure adding overlap_prefix + unit still fits within chunk_size.
            if overlap_prefix and len(overlap_prefix) + 1 + len(unit) <= chunk_size:
                buffer = f"{overlap_prefix} {unit}".strip()
            else:
                buffer = unit
        else:
            buffer = unit

    if buffer:
        _emit(buffer)

    return chunks
