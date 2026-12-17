"""LLM answer generation abstractions: OpenAI API and local grounded fallback."""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from typing import Protocol

from app.config import Settings
from app.errors import ExternalServiceError, ValidationError

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_RE = re.compile(r"[a-z0-9]{2,}")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "what",
        "when",
        "where",
        "which",
        "how",
        "why",
        "who",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "about",
        "into",
        "your",
        "does",
        "did",
        "can",
    }
)


@dataclass(frozen=True)
class RetrievedContext:
    citation_index: int
    title: str
    source_type: str
    source_url: str | None
    content: str
    score: float


class LLMProvider(Protocol):
    provider_name: str
    model_name: str

    async def generate_answer(self, question: str, contexts: list[RetrievedContext]) -> str:
        """Synthesize a grounded answer citing the provided context blocks."""
        ...


def build_rag_messages(question: str, contexts: list[RetrievedContext]) -> list[dict[str, str]]:
    """Format system + user messages enforcing strict source grounding and inline citations."""
    context_blocks = []
    for ctx in contexts:
        source_meta = f"{ctx.source_type}: {ctx.title}"
        if ctx.source_url:
            source_meta += f" ({ctx.source_url})"
        context_blocks.append(f"[{ctx.citation_index}] ({source_meta})\n{ctx.content}")

    joined_context = "\n\n---\n\n".join(context_blocks)
    system_prompt = (
        "You are an AI Knowledge Inbox assistant. Answer the user's question using ONLY the "
        "retrieved context snippets provided below. Cite supporting snippets inline using square "
        "brackets like [1] or [2]. If the context does not contain enough information to answer "
        "the question, say so clearly without guessing or inventing facts. Keep the answer concise "
        "and accurate."
    )
    user_prompt = f"Context snippets:\n\n{joined_context}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


class LocalExtractiveLLMProvider:
    """
    Zero-key grounded extractive responder for local/offline mode.

    Selects the highest-overlap sentences from retrieved chunks and cites them inline.
    """

    provider_name = "local"
    model_name = "local-extractive-v1"

    async def generate_answer(self, question: str, contexts: list[RetrievedContext]) -> str:
        if not contexts:
            return "No relevant snippets were found in your saved knowledge inbox."

        q_terms = {t for t in _WORD_RE.findall(question.lower()) if t not in _STOPWORDS}
        candidates: list[tuple[float, int, str]] = []
        seen_sentences: set[str] = set()

        for ctx in contexts:
            sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(ctx.content) if len(s.strip()) >= 15]
            if not sentences:
                sentences = [ctx.content.strip()]
            for sentence in sentences:
                norm_key = sentence.lower()
                if norm_key in seen_sentences:
                    continue
                seen_sentences.add(norm_key)
                s_terms = set(_WORD_RE.findall(norm_key))
                overlap = len(q_terms & s_terms) / max(1, len(q_terms)) if q_terms else 0.0
                rank_score = overlap * 0.7 + ctx.score * 0.3
                candidates.append((rank_score, ctx.citation_index, sentence))

        candidates.sort(key=lambda item: item[0], reverse=True)
        top_sentences = candidates[:3]
        if not top_sentences:
            top_ctx = contexts[0]
            return f"{top_ctx.content[:320].strip()} [{top_ctx.citation_index}]"

        lines = [f"{sentence} [{cite_idx}]" for _, cite_idx, sentence in top_sentences]
        return (
            " ".join(lines)
            + "\n\n(Generated in local extractive mode; configure OPENAI_API_KEY for full LLM synthesis.)"
        )


class OpenAILLMProvider:
    """Async OpenAI (or OpenAI-compatible) chat completions client."""

    provider_name = "openai"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model_name: str = "gpt-4o-mini",
        timeout_seconds: float = 30.0,
    ) -> None:
        if not api_key:
            raise ValidationError(
                "OPENAI_API_KEY must be set when LLM_PROVIDER=openai.",
                status_code=500,
                code="configuration_error",
            )
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self.model_name = model_name
        self._timeout_seconds = timeout_seconds

    async def generate_answer(self, question: str, contexts: list[RetrievedContext]) -> str:
        import httpx

        url = f"{self._base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "messages": build_rag_messages(question, contexts),
            "temperature": 0.1,
        }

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
                        f"Failed to reach LLM endpoint: {exc}",
                        details={"provider": self.provider_name},
                    ) from exc

                if response.status_code in {429, 500, 502, 503, 504} and attempt < 2:
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue

                if response.status_code >= 400:
                    raise ExternalServiceError(
                        f"LLM API returned HTTP {response.status_code}: {response.text[:300]}",
                        details={"provider": self.provider_name, "status_code": response.status_code},
                    )

                data = response.json()
                choices = data.get("choices", [])
                if not choices or not choices[0].get("message", {}).get("content"):
                    raise ExternalServiceError(
                        "LLM API returned an empty completion.",
                        details={"provider": self.provider_name},
                    )
                return str(choices[0]["message"]["content"]).strip()

        raise ExternalServiceError(
            f"LLM API request timed out after retries: {last_exc}",
            status_code=504,
            details={"provider": self.provider_name},
        )


def build_llm_provider(settings: Settings) -> LLMProvider:
    """Instantiate the configured LLM provider."""
    provider = settings.resolved_llm_provider()
    if provider == "openai":
        return OpenAILLMProvider(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            model_name=settings.openai_chat_model,
            timeout_seconds=settings.openai_timeout_seconds,
        )
    if provider == "local":
        return LocalExtractiveLLMProvider()
    raise ValidationError(
        f"Unsupported LLM_PROVIDER '{provider}'. Expected 'auto', 'openai', or 'local'.",
        status_code=500,
        code="configuration_error",
    )
