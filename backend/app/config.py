"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_list(value: str | None, default: list[str]) -> list[str]:
    if not value:
        return default
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    """Typed runtime settings for the AI Knowledge Inbox backend."""

    app_host: str = "127.0.0.1"
    app_port: int = 8000
    log_level: str = "INFO"
    database_path: Path = Path("./data/knowledge_inbox.db")
    cors_origins: list[str] = field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )

    embedding_provider: str = "auto"
    llm_provider: str = "auto"

    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_embedding_model: str = "text-embedding-3-small"
    openai_chat_model: str = "gpt-4o-mini"
    openai_timeout_seconds: float = 30.0

    chunk_size: int = 800
    chunk_overlap: int = 150
    default_top_k: int = 5
    min_similarity_score: float = 0.15

    url_fetch_timeout_seconds: float = 15.0
    url_max_bytes: int = 2 * 1024 * 1024
    allow_private_urls: bool = False
    max_note_chars: int = 200_000

    @classmethod
    def from_env(cls) -> "Settings":
        """Build Settings from process environment variables."""
        return cls(
            app_host=os.getenv("APP_HOST", "127.0.0.1"),
            app_port=int(os.getenv("APP_PORT", "8000")),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
            database_path=Path(os.getenv("DATABASE_PATH", "./data/knowledge_inbox.db")),
            cors_origins=_parse_list(
                os.getenv("CORS_ORIGINS"),
                ["http://localhost:5173", "http://127.0.0.1:5173"],
            ),
            embedding_provider=os.getenv("EMBEDDING_PROVIDER", "auto").strip().lower(),
            llm_provider=os.getenv("LLM_PROVIDER", "auto").strip().lower(),
            openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            openai_embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            openai_chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
            openai_timeout_seconds=float(os.getenv("OPENAI_TIMEOUT_SECONDS", "30")),
            chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "150")),
            default_top_k=int(os.getenv("DEFAULT_TOP_K", "5")),
            min_similarity_score=float(os.getenv("MIN_SIMILARITY_SCORE", "0.15")),
            url_fetch_timeout_seconds=float(os.getenv("URL_FETCH_TIMEOUT_SECONDS", "15")),
            url_max_bytes=int(os.getenv("URL_MAX_BYTES", str(2 * 1024 * 1024))),
            allow_private_urls=_parse_bool(os.getenv("ALLOW_PRIVATE_URLS"), False),
            max_note_chars=int(os.getenv("MAX_NOTE_CHARS", "200000")),
        )

    def resolved_embedding_provider(self) -> str:
        """Resolve 'auto' to 'openai' when an API key is configured, else 'local'."""
        if self.embedding_provider == "auto":
            return "openai" if self.openai_api_key else "local"
        return self.embedding_provider

    def resolved_llm_provider(self) -> str:
        """Resolve 'auto' to 'openai' when an API key is configured, else 'local'."""
        if self.llm_provider == "auto":
            return "openai" if self.openai_api_key else "local"
        return self.llm_provider
