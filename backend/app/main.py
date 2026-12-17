"""FastAPI application entrypoint, lifecycle management, middleware, and error handlers."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.config import Settings
from app.db.sqlite_store import SQLiteKnowledgeStore
from app.errors import AppError
from app.logging_config import configure_logging, request_id_var
from app.schemas import ErrorDetail, ErrorResponse
from app.services.embeddings import EmbeddingProvider, build_embedding_provider
from app.services.llm import LLMProvider, build_llm_provider
from app.services.rag import KnowledgeInboxService

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    embedder: EmbeddingProvider | None = None,
    llm: LLMProvider | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    runtime_settings = settings or Settings.from_env()
    configure_logging(runtime_settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        store = SQLiteKnowledgeStore(runtime_settings.database_path)
        await store.initialize()

        resolved_embedder = embedder or build_embedding_provider(runtime_settings)
        resolved_llm = llm or build_llm_provider(runtime_settings)
        inbox_service = KnowledgeInboxService(
            settings=runtime_settings,
            store=store,
            embedder=resolved_embedder,
            llm=resolved_llm,
        )

        app.state.settings = runtime_settings
        app.state.store = store
        app.state.inbox_service = inbox_service
        logger.info(
            "app.started",
            extra={
                "embedding_provider": resolved_embedder.provider_name,
                "embedding_model": resolved_embedder.model_name,
                "llm_provider": resolved_llm.provider_name,
                "llm_model": resolved_llm.model_name,
            },
        )
        try:
            yield
        finally:
            await store.close()
            logger.info("app.stopped")

    app = FastAPI(
        title="AI Knowledge Inbox",
        version="1.0.0",
        description="Minimal production-style RAG inbox for saving notes/URLs and asking cited questions.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=runtime_settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_logging_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        token = request_id_var.set(req_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            response.headers["X-Request-ID"] = req_id
            logger.info(
                "http.request",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": duration_ms,
                },
            )
            return response
        finally:
            request_id_var.reset(token)

    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        logger.warning(
            "http.app_error",
            extra={
                "code": exc.code,
                "status_code": exc.status_code,
                "error_message": exc.message,
                "path": request.url.path,
            },
        )
        body = ErrorResponse(
            error=ErrorDetail(
                code=exc.code,
                message=exc.message,
                details=exc.details,
                request_id=request_id_var.get(),
            )
        )
        return JSONResponse(status_code=exc.status_code, content=body.model_dump())

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = exc.errors()
        first_msg = errors[0].get("msg", "Invalid request payload.") if errors else "Invalid request payload."
        body = ErrorResponse(
            error=ErrorDetail(
                code="invalid_request",
                message=first_msg,
                details={"validation_errors": errors},
                request_id=request_id_var.get(),
            )
        )
        return JSONResponse(status_code=422, content=body.model_dump())

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("http.unhandled_error", extra={"path": request.url.path})
        body = ErrorResponse(
            error=ErrorDetail(
                code="internal_error",
                message="An unexpected server error occurred.",
                details={},
                request_id=request_id_var.get(),
            )
        )
        return JSONResponse(status_code=500, content=body.model_dump())

    app.include_router(router)
    return app


app = create_app()
