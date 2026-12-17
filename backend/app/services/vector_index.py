"""Vector similarity search over stored chunk embeddings."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from app.db.sqlite_store import StoredChunkWithItem

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScoredChunk:
    chunk: StoredChunkWithItem
    score: float


def search_similar_chunks(
    query_embedding: np.ndarray,
    chunks: list[StoredChunkWithItem],
    *,
    top_k: int = 5,
    min_score: float = 0.0,
) -> list[ScoredChunk]:
    """
    Compute cosine similarity between query_embedding and stored chunks, returning top-k.

    Chunks whose embedding dimension differs from the query embedding are skipped with
    a warning (e.g., if the user switched embedding providers without re-indexing).
    """
    if not chunks or top_k <= 0:
        return []

    q_vec = np.asarray(query_embedding, dtype=np.float32)
    q_norm = float(np.linalg.norm(q_vec))
    if q_norm == 0.0:
        return []
    q_unit = q_vec / q_norm
    expected_dim = q_unit.shape[0]

    compatible_chunks: list[StoredChunkWithItem] = []
    skipped_dim = 0
    for chunk in chunks:
        if chunk.embedding_dim != expected_dim or chunk.embedding.shape[0] != expected_dim:
            skipped_dim += 1
            continue
        compatible_chunks.append(chunk)

    if skipped_dim:
        logger.warning(
            "vector_index.dimension_mismatch",
            extra={
                "expected_dim": expected_dim,
                "skipped_chunks": skipped_dim,
            },
        )

    if not compatible_chunks:
        return []

    matrix = np.vstack([c.embedding for c in compatible_chunks]).astype(np.float32, copy=False)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    # Guard against zero-norm vectors in storage.
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    unit_matrix = matrix / safe_norms

    scores = unit_matrix @ q_unit
    order = np.argsort(-scores)

    results: list[ScoredChunk] = []
    for idx in order[:top_k]:
        score = float(scores[int(idx)])
        if score < min_score:
            continue
        results.append(ScoredChunk(chunk=compatible_chunks[int(idx)], score=score))

    return results
