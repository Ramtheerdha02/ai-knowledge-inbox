"""Unit tests for HTML extraction and SSRF URL validation."""

import asyncio

import pytest

from app.errors import ContentExtractionError, ValidationError
from app.services.fetcher import extract_text_from_html, validate_public_url


def test_extract_text_strips_noise_and_prefers_article():
    html = """
    <html>
      <head>
        <title>RAG Design Patterns</title>
        <script>console.log('ignore me');</script>
        <style>body { color: red; }</style>
      </head>
      <body>
        <nav>Home | About | Pricing</nav>
        <article>
          <h1>Chunking Strategies</h1>
          <p>Paragraph-aware recursive splitting keeps related sentences together while bounding token usage per chunk. This improves retrieval precision across technical documentation and long-form articles.</p>
        </article>
        <footer>Copyright 2026</footer>
      </body>
    </html>
    """
    title, text = extract_text_from_html(html)
    assert title == "RAG Design Patterns"
    assert "Chunking Strategies" in text
    assert "Paragraph-aware recursive splitting" in text
    assert "console.log" not in text
    assert "Home | About" not in text
    assert "Copyright 2026" not in text


def test_extract_text_uses_og_title_fallback_and_rejects_empty():
    html = """
    <html>
      <head><meta property="og:title" content="OpenGraph Title" /></head>
      <body><p>Useful body content here.</p></body>
    </html>
    """
    title, text = extract_text_from_html(html)
    assert title == "OpenGraph Title"
    assert "Useful body content here." in text

    with pytest.raises(ContentExtractionError):
        extract_text_from_html("<html><body><script>var x=1;</script></body></html>")


def test_validate_public_url_blocks_private_and_invalid_schemes():
    async def _run() -> None:
        with pytest.raises(ValidationError):
            await validate_public_url("ftp://example.com/file.txt")
        with pytest.raises(ValidationError):
            await validate_public_url("http://localhost:8000/secret")
        with pytest.raises(ValidationError):
            await validate_public_url("http://127.0.0.1/admin")
        with pytest.raises(ValidationError):
            await validate_public_url("http://10.0.0.5/internal")

        allowed = await validate_public_url(
            "http://127.0.0.1:8000/test", allow_private_urls=True
        )
        assert allowed == "http://127.0.0.1:8000/test"

    asyncio.run(_run())
