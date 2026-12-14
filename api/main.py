"""Unified GenRAG FastAPI application factory with middleware and structured error handling."""

from __future__ import annotations

import time

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.routers import admin, eval as eval_router, ingest, query
from genrag import __version__
from genrag.core.exceptions import (
    ConfigurationError,
    GenRAGError,
    IngestionError,
    RateLimitError,
    SecurityGuardrailError,
)
from genrag.core.logging import get_logger

logger = get_logger(__name__)


def create_app() -> FastAPI:
    application = FastAPI(
        title="GenRAG Study Material API",
        version=__version__,
        description="Modular, adaptive LangGraph Generative RAG service.",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def add_latency_header(request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        return response

    @application.exception_handler(RateLimitError)
    async def rate_limit_handler(request: Request, exc: RateLimitError):
        return JSONResponse(
            status_code=429,
            content={"error": exc.code, "detail": exc.message, "retry_after": exc.retry_after},
            headers={"Retry-After": str(exc.retry_after)},
        )

    @application.exception_handler(SecurityGuardrailError)
    async def guardrail_handler(request: Request, exc: SecurityGuardrailError):
        return JSONResponse(status_code=400, content={"error": exc.code, "detail": exc.message})

    @application.exception_handler(IngestionError)
    async def ingestion_handler(request: Request, exc: IngestionError):
        return JSONResponse(status_code=400, content={"error": exc.code, "detail": exc.message})

    @application.exception_handler(ConfigurationError)
    async def config_handler(request: Request, exc: ConfigurationError):
        return JSONResponse(status_code=503, content={"error": exc.code, "detail": exc.message})

    @application.exception_handler(GenRAGError)
    async def genrag_error_handler(request: Request, exc: GenRAGError):
        return JSONResponse(status_code=500, content={"error": exc.code, "detail": exc.message})

    @application.get("/health", tags=["System"])
    async def health():
        return {"status": "ok", "service": "genrag-api", "version": __version__}

    application.include_router(ingest.router)
    application.include_router(query.router)
    application.include_router(eval_router.router)
    application.include_router(admin.router)

    return application


app = create_app()
