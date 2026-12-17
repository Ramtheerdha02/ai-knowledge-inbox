"""Embedding provider abstractions: OpenAI API and local deterministic embeddings."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from typing import Protocol

import numpy as np

from app.config import Settings
from app.errors import ExternalServiceError, ValidationError

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


class EmbeddingProvider(Protocol):
    provider_name: str
    model_name: str

    async def embed_texts(self, texts: list[str]) -> list[np.ndarray]:
        """Embed a non-empty batch of document strings."""
        ...

    async def embed_query(self, query: str) -> np.ndarray:
        """Embed a single search query string."""
        ...


def _hash_feature(feature: str, dim: int) -> tuple[int, float]:
    """Deterministically map a string feature to (bucket_index, sign) via Blake2b."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    raw = int.from_bytes(digest, "little")
    bucket = raw % dim
    sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
    return bucket, sign


class LocalHashEmbeddingProvider:
    """
    Zero-dependency deterministic dense embeddings via signed feature hashing.

    Combines word unigrams, bigrams, and character 4-grams into an L2-normalized
    float32 vector so offline demos and tests work without external API keys.
    """

    provider_name = "local"

    def __init__(self, dim: int = 384) -> None:
        self._dim = dim
        self.model_name = f"local-hash-ngram-{dim}"

    def _embed_single(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        lowered = text.lower().strip()
        tokens = _TOKEN_RE.findall(lowered)

        for token in tokens:
            idx, sign = _hash_feature(f"w:{token}", self._dim)
            vec[idx] += sign * 1.0

            if len(token) >= 4:
                for i in range(len(token) - 3):
                    c_idx, c_sign = _hash_feature(f"c:{token[i:i + 4]}", self._dim)
                    vec[c_idx] += c_sign * 0.35

        for i in range(len(tokens) - 1):
            b_idx, b_sign = _hash_feature(f"b:{tokens[i]}_{tokens[i + 1]}", self._dim)
            vec[b_idx] += b_sign * 0.8

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    async def embed_texts(self, texts: list[str]) -> list[np.ndarray]:
        return [self._embed_single(t) for t in texts]

    async def embed_query(self, query: str) -> np.ndarray:
        return self._embed_single(query)


class OpenAIEmbeddingProvider:
    """Async OpenAI (or OpenAI-compatible) embeddings client with batching & retries."""

    provider_name = "openai"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model_name: str = "text-embedding-3-small",
        timeout_seconds: float = 30.0,
        batch_size: int = 64,
    ) -> None:
        if not api_key:
            raise ValidationError(
                "OPENAI_API_KEY must be set when EMBEDDING_PROVIDER=openai.",
                status_code=500,
                code="configuration_error",
            )
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self.model_name = model_name
        self._timeout_seconds = timeout_seconds
        self._batch_size = batch_size

    async def _embed_batch(self, batch: list[str]) -> list[np.ndarray]:
        import httpx

        url = f"{self._base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": self.model_name, "input": batch}

        last_exc: Exception | None = None
        async with httpx.AsyncClient(timeout=httpx.Timeout(self._timeout_seconds)) as client:
            for attempt in range(3):
                try:
                    response = await client.post(url, headers=headers, json=payload)
                except httpx.TimeoutException as exc:
                    last_exc = exc
                    await asyncio.sleep(0.4 * (attempt + 1))
                    continue
                except httpx.RequestError as exc:
                    raise ExternalServiceError(
                        f"Failed to reach embeddings endpoint: {exc}",
                        details={"provider": self.provider_name},
                    ) from exc

                if response.status_code in {429, 500, 502, 503, 504} and attempt < 2:
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue

                if response.status_code >= 400:
                    raise ExternalServiceError(
                        f"Embeddings API returned HTTP {response.status_code}: {response.text[:300]}",
                        details={"provider": self.provider_name, "status_code": response.status_code},
                    )

                data = response.json()
                items = sorted(data.get("data", []), key=lambda d: d["index"])
                if len(items) != len(batch):
                    raise ExternalServiceError(
                        "Embeddings API returned an unexpected number of vectors.",
                        details={"expected": len(batch), "received": len(items)},
                    )
                return [np.asarray(item["embedding"], dtype=np.float32) for item in items]

        raise ExternalServiceError(
            f"Embeddings API request timed out after retries: {last_exc}",
            status_code=504,
            details={"provider": self.provider_name},
        )

    async def embed_texts(self, texts: list[str]) -> list[np.ndarray]:
        if not texts:
            return []
        vectors: list[np.ndarray] = []
        for i in range(0, len(texts), self._batch_size):
            batch = texts[i : i + self._batch_size]
            vectors.extend(await self._embed_batch(batch))
        return vectors

    async def embed_query(self, query: str) -> np.ndarray:
        vectors = await self._embed_batch([query])
        return vectors[0]


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Instantiate the configured embedding provider."""
    provider = settings.resolved_embedding_provider()
    if provider == "openai":
        return OpenAIEmbeddingProvider(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            model_name=settings.openai_embedding_model,
            timeout_seconds=settings.openai_timeout_seconds,
        )
    if provider == "local":
        return LocalHashEmbeddingProvider()
    raise ValidationError(
        f"Unsupported EMBEDDING_PROVIDER '{provider}'. Expected 'auto', 'openai', or 'local'.",
        status_code=500,
        code="configuration_error",
    )
