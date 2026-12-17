"""Async SQLite persistence for ingested knowledge items and chunk embeddings."""

from __future__ import annotations

import hashlib
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import aiosqlite
import numpy as np

logger = logging.getLogger(__name__)

SourceType = Literal["note", "url"]


@dataclass(frozen=True)
class StoredItem:
    id: str
    source_type: SourceType
    title: str
    source_url: str | None
    raw_content: str
    content_hash: str
    char_count: int
    chunk_count: int
    created_at: str


@dataclass(frozen=True)
class ChunkInsert:
    chunk_index: int
    content: str
    start_char: int
    end_char: int
    embedding: np.ndarray
    embedding_model: str


@dataclass(frozen=True)
class StoredChunkWithItem:
    chunk_id: str
    item_id: str
    chunk_index: int
    content: str
    start_char: int
    end_char: int
    embedding: np.ndarray
    embedding_dim: int
    embedding_model: str
    source_type: SourceType
    title: str
    source_url: str | None
    item_created_at: str


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _row_to_item(row: aiosqlite.Row) -> StoredItem:
    return StoredItem(
        id=row["id"],
        source_type=row["source_type"],
        title=row["title"],
        source_url=row["source_url"],
        raw_content=row["raw_content"],
        content_hash=row["content_hash"],
        char_count=row["char_count"],
        chunk_count=row["chunk_count"],
        created_at=row["created_at"],
    )


class SQLiteKnowledgeStore:
    """SQLite-backed storage for raw documents, metadata, and float32 chunk vectors."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = str(db_path)
        self._conn: aiosqlite.Connection | None = None

    async def initialize(self) -> None:
        """Open connection, enable WAL + foreign keys, and ensure tables exist."""
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)

        self._conn = await aiosqlite.connect(self._db_path)
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute("PRAGMA foreign_keys = ON;")
        if self._db_path != ":memory:":
            await self._conn.execute("PRAGMA journal_mode = WAL;")

        await self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS items (
                id TEXT PRIMARY KEY,
                source_type TEXT NOT NULL CHECK (source_type IN ('note', 'url')),
                title TEXT NOT NULL,
                source_url TEXT,
                raw_content TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                char_count INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_items_created_at ON items (created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_items_source_type ON items (source_type);

            CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY,
                item_id TEXT NOT NULL REFERENCES items(id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                start_char INTEGER NOT NULL,
                end_char INTEGER NOT NULL,
                embedding BLOB NOT NULL,
                embedding_dim INTEGER NOT NULL,
                embedding_model TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_item_id ON chunks (item_id);
            """
        )
        await self._conn.commit()
        logger.info("sqlite_store.initialized", extra={"db_path": self._db_path})

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("SQLiteKnowledgeStore is not initialized.")
        return self._conn

    async def create_item_with_chunks(
        self,
        *,
        source_type: SourceType,
        title: str,
        source_url: str | None,
        raw_content: str,
        chunks: list[ChunkInsert],
    ) -> StoredItem:
        """Atomically persist an ingested item and all of its embedded chunks."""
        item_id = str(uuid.uuid4())
        now = _utc_now_iso()
        content_hash = hashlib.sha256(raw_content.encode("utf-8")).hexdigest()
        char_count = len(raw_content)
        chunk_count = len(chunks)

        try:
            await self.conn.execute("BEGIN;")
            await self.conn.execute(
                """
                INSERT INTO items (
                    id, source_type, title, source_url, raw_content,
                    content_hash, char_count, chunk_count, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item_id,
                    source_type,
                    title,
                    source_url,
                    raw_content,
                    content_hash,
                    char_count,
                    chunk_count,
                    now,
                ),
            )

            chunk_rows = []
            for chunk in chunks:
                vec = np.asarray(chunk.embedding, dtype=np.float32)
                chunk_rows.append(
                    (
                        str(uuid.uuid4()),
                        item_id,
                        chunk.chunk_index,
                        chunk.content,
                        chunk.start_char,
                        chunk.end_char,
                        vec.tobytes(),
                        int(vec.shape[0]),
                        chunk.embedding_model,
                        now,
                    )
                )

            await self.conn.executemany(
                """
                INSERT INTO chunks (
                    id, item_id, chunk_index, content, start_char, end_char,
                    embedding, embedding_dim, embedding_model, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                chunk_rows,
            )
            await self.conn.commit()
        except Exception:
            await self.conn.rollback()
            raise

        return StoredItem(
            id=item_id,
            source_type=source_type,
            title=title,
            source_url=source_url,
            raw_content=raw_content,
            content_hash=content_hash,
            char_count=char_count,
            chunk_count=chunk_count,
            created_at=now,
        )

    async def list_items(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        source_type: SourceType | None = None,
    ) -> tuple[list[StoredItem], int]:
        """Return paginated items newest-first along with total matching count."""
        where_clause = ""
        params: list[object] = []
        if source_type is not None:
            where_clause = "WHERE source_type = ?"
            params.append(source_type)

        count_cursor = await self.conn.execute(
            f"SELECT COUNT(*) AS cnt FROM items {where_clause}", tuple(params)
        )
        count_row = await count_cursor.fetchone()
        total = int(count_row["cnt"]) if count_row else 0

        cursor = await self.conn.execute(
            f"""
            SELECT * FROM items
            {where_clause}
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?
            """,
            (*params, limit, offset),
        )
        rows = await cursor.fetchall()
        return [_row_to_item(row) for row in rows], total

    async def get_item(self, item_id: str) -> StoredItem | None:
        cursor = await self.conn.execute("SELECT * FROM items WHERE id = ?", (item_id,))
        row = await cursor.fetchone()
        return _row_to_item(row) if row else None

    async def delete_item(self, item_id: str) -> bool:
        cursor = await self.conn.execute("DELETE FROM items WHERE id = ?", (item_id,))
        await self.conn.commit()
        return cursor.rowcount > 0

    async def get_all_chunks_with_items(self) -> list[StoredChunkWithItem]:
        """Load all chunks joined with their parent item metadata for similarity search."""
        cursor = await self.conn.execute(
            """
            SELECT
                c.id AS chunk_id,
                c.item_id,
                c.chunk_index,
                c.content,
                c.start_char,
                c.end_char,
                c.embedding,
                c.embedding_dim,
                c.embedding_model,
                i.source_type,
                i.title,
                i.source_url,
                i.created_at AS item_created_at
            FROM chunks c
            JOIN items i ON i.id = c.item_id
            ORDER BY i.created_at DESC, c.chunk_index ASC
            """
        )
        rows = await cursor.fetchall()
        results: list[StoredChunkWithItem] = []
        for row in rows:
            vec = np.frombuffer(row["embedding"], dtype=np.float32).copy()
            results.append(
                StoredChunkWithItem(
                    chunk_id=row["chunk_id"],
                    item_id=row["item_id"],
                    chunk_index=row["chunk_index"],
                    content=row["content"],
                    start_char=row["start_char"],
                    end_char=row["end_char"],
                    embedding=vec,
                    embedding_dim=int(row["embedding_dim"]),
                    embedding_model=row["embedding_model"],
                    source_type=row["source_type"],
                    title=row["title"],
                    source_url=row["source_url"],
                    item_created_at=row["item_created_at"],
                )
            )
        return results

    async def get_stats(self) -> dict[str, int]:
        cursor = await self.conn.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM items) AS item_count,
                (SELECT COUNT(*) FROM chunks) AS chunk_count
            """
        )
        row = await cursor.fetchone()
        return {
            "item_count": int(row["item_count"]) if row else 0,
            "chunk_count": int(row["chunk_count"]) if row else 0,
        }
