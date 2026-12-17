"""Async server-side URL fetching and HTML/text extraction with SSRF protections."""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import socket
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

from app.errors import ContentExtractionError, UrlFetchError, ValidationError
from app.services.chunker import normalize_text

logger = logging.getLogger(__name__)

_NOISE_TAGS = (
    "script",
    "style",
    "noscript",
    "svg",
    "iframe",
    "canvas",
    "nav",
    "footer",
    "aside",
    "form",
)
_SUPPORTED_TEXT_MIME_PREFIXES = (
    "text/html",
    "application/xhtml+xml",
    "text/plain",
    "text/markdown",
)
_BLOCKED_HOSTNAMES = frozenset({"localhost", "localhost.localdomain", "metadata.google.internal"})


@dataclass(frozen=True)
class FetchedPage:
    url: str
    title: str
    content: str
    content_type: str


def _is_disallowed_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


async def validate_public_url(url: str, *, allow_private_urls: bool = False) -> str:
    """Validate URL format and optionally block private/loopback SSRF targets."""
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise ValidationError(
            "URL must start with http:// or https:// and include a valid host.",
            details={"url": url},
        )

    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        raise ValidationError("URL must contain a valid hostname.", details={"url": url})

    if allow_private_urls:
        return cleaned

    if hostname in _BLOCKED_HOSTNAMES or hostname.endswith(".local"):
        raise ValidationError(
            "Fetching local or internal network hostnames is disabled.",
            details={"hostname": hostname},
        )

    # Check literal IP addresses immediately.
    try:
        if _is_disallowed_ip(hostname):
            raise ValidationError(
                "Fetching private or loopback IP addresses is disabled.",
                details={"hostname": hostname},
            )
        return cleaned
    except ValueError:
        pass

    # Resolve DNS off the event loop and verify resolved IPs are public.
    try:
        addr_infos = await asyncio.to_thread(
            socket.getaddrinfo, hostname, parsed.port or (443 if parsed.scheme == "https" else 80)
        )
    except socket.gaierror as exc:
        raise UrlFetchError(
            f"Could not resolve hostname '{hostname}'.",
            details={"hostname": hostname},
        ) from exc

    for info in addr_infos:
        resolved_ip = info[4][0]
        # Strip IPv6 zone index if present.
        resolved_ip = resolved_ip.split("%", 1)[0]
        if _is_disallowed_ip(resolved_ip):
            raise ValidationError(
                "Target hostname resolves to a private or internal IP address.",
                details={"hostname": hostname},
            )

    return cleaned


def extract_text_from_html(html: str, *, fallback_title: str = "") -> tuple[str, str]:
    """Extract clean readable title and main text from an HTML document."""
    try:
        soup = BeautifulSoup(html, "lxml")
    except Exception:
        soup = BeautifulSoup(html, "html.parser")

    title = ""
    if soup.title and soup.title.string:
        title = normalize_text(soup.title.string)
    if not title:
        og_title = soup.find("meta", attrs={"property": "og:title"})
        if og_title and og_title.get("content"):
            title = normalize_text(str(og_title["content"]))
    if not title:
        title = fallback_title

    for tag_name in _NOISE_TAGS:
        for tag in soup.find_all(tag_name):
            tag.decompose()

    # Prefer semantic main content containers if they contain substantive text.
    main_candidate = soup.find("article") or soup.find("main")
    root = main_candidate if main_candidate and len(main_candidate.get_text(strip=True)) >= 200 else (soup.body or soup)

    raw_text = root.get_text(separator="\n")
    cleaned = normalize_text(raw_text)
    if not cleaned:
        raise ContentExtractionError(
            "Fetched HTML page did not contain extractable text content."
        )

    return title, cleaned


async def fetch_url_content(
    url: str,
    *,
    timeout_seconds: float = 15.0,
    max_bytes: int = 2 * 1024 * 1024,
    allow_private_urls: bool = False,
    max_redirects: int = 5,
    client: object | None = None,
) -> FetchedPage:
    """Fetch a web page asynchronously, enforcing size limits, timeouts, and SSRF checks."""
    import httpx

    current_url = await validate_public_url(url, allow_private_urls=allow_private_urls)
    headers = {
        "User-Agent": "AIKnowledgeInbox/1.0 (+https://localhost; server-side reader)",
        "Accept": "text/html,application/xhtml+xml,text/plain,text/markdown;q=0.9,*/*;q=0.1",
    }

    owns_client = client is None
    async_client = client if isinstance(client, httpx.AsyncClient) else httpx.AsyncClient(
        timeout=httpx.Timeout(timeout_seconds),
        follow_redirects=False,
    )

    try:
        for _ in range(max_redirects + 1):
            try:
                async with async_client.stream("GET", current_url, headers=headers) as response:
                    if response.status_code in {301, 302, 303, 307, 308}:
                        location = response.headers.get("location")
                        if not location:
                            raise UrlFetchError("Upstream server returned an empty redirect.")
                        next_url = urljoin(current_url, location)
                        current_url = await validate_public_url(
                            next_url, allow_private_urls=allow_private_urls
                        )
                        continue

                    if response.status_code >= 400:
                        raise UrlFetchError(
                            f"Target URL returned HTTP {response.status_code}.",
                            details={"url": current_url, "status_code": response.status_code},
                        )

                    content_type = (
                        response.headers.get("content-type", "text/html").split(";", 1)[0].strip().lower()
                    )
                    if not any(content_type.startswith(prefix) for prefix in _SUPPORTED_TEXT_MIME_PREFIXES):
                        raise ContentExtractionError(
                            f"Unsupported content type '{content_type}'. Only HTML and plain text pages are supported.",
                            details={"url": current_url, "content_type": content_type},
                        )

                    chunks: list[bytes] = []
                    total_bytes = 0
                    async for chunk in response.aiter_bytes():
                        total_bytes += len(chunk)
                        if total_bytes > max_bytes:
                            raise ContentExtractionError(
                                f"Page exceeds maximum allowed size of {max_bytes // 1024} KB.",
                                details={"url": current_url, "max_bytes": max_bytes},
                            )
                        chunks.append(chunk)

                    raw_bytes = b"".join(chunks)
                    encoding = response.encoding or "utf-8"
                    text_body = raw_bytes.decode(encoding, errors="replace")

                    parsed = urlparse(current_url)
                    fallback_title = parsed.netloc or current_url

                    if content_type in {"text/plain", "text/markdown"}:
                        cleaned = normalize_text(text_body)
                        if not cleaned:
                            raise ContentExtractionError(
                                "Fetched text document is empty.", details={"url": current_url}
                            )
                        title = fallback_title
                    else:
                        title, cleaned = extract_text_from_html(
                            text_body, fallback_title=fallback_title
                        )

                    logger.info(
                        "url_fetcher.success",
                        extra={
                            "url": current_url,
                            "content_type": content_type,
                            "bytes_read": total_bytes,
                            "extracted_chars": len(cleaned),
                        },
                    )
                    return FetchedPage(
                        url=current_url,
                        title=title,
                        content=cleaned,
                        content_type=content_type,
                    )
            except (ValidationError, UrlFetchError, ContentExtractionError):
                raise
            except httpx.TimeoutException as exc:
                raise UrlFetchError(
                    f"Timed out fetching URL after {timeout_seconds}s.",
                    status_code=504,
                    code="url_fetch_timeout",
                    details={"url": current_url},
                ) from exc
            except httpx.RequestError as exc:
                raise UrlFetchError(
                    f"Network error while fetching URL: {exc}",
                    details={"url": current_url},
                ) from exc

        raise UrlFetchError("Too many redirects while fetching URL.", details={"url": url})
    finally:
        if owns_client:
            await async_client.aclose()
