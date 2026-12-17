"""Domain exceptions with consistent HTTP status mapping."""

from __future__ import annotations

from typing import Any


class AppError(Exception):
    """Base application exception rendered as structured JSON error responses."""

    status_code: int = 500
    code: str = "internal_error"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        if code is not None:
            self.code = code
        self.details = details or {}


class ValidationError(AppError):
    status_code = 400
    code = "validation_error"


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"


class UrlFetchError(AppError):
    status_code = 502
    code = "url_fetch_failed"


class ContentExtractionError(AppError):
    status_code = 422
    code = "content_extraction_failed"


class ExternalServiceError(AppError):
    status_code = 502
    code = "external_service_error"
