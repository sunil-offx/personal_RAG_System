"""FastAPI dependency injection, auth, and rate-limiting guards."""

from __future__ import annotations

import os
import secrets
from functools import lru_cache
from typing import Optional

from fastapi import Depends, Header, HTTPException, Request, Security
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from genrag.agents.graph import GenRAGOrchestrator
from genrag.core.config import GenRAGSettings, get_settings
from genrag.core.exceptions import RateLimitError
from genrag.ingestion.pipeline import IngestionPipeline
from genrag.providers.embeddings import create_embedding_provider
from genrag.providers.llm import create_llm_provider
from genrag.providers.reranker import create_reranker
from genrag.security.guardrails import RateLimiter
from genrag.storage.blob_store import BlobStore, create_blob_store
from genrag.storage.vector_store import VectorStore, create_vector_store

_basic_security = HTTPBasic(auto_error=False)


class ServiceContainer:
    """Lazy-initialized singleton services shared across API requests."""

    def __init__(self, settings: Optional[GenRAGSettings] = None):
        self.settings = settings or get_settings()
        self.vector_store: VectorStore = create_vector_store(self.settings)
        self.blob_store: BlobStore = create_blob_store(self.settings)
        self.embedder = create_embedding_provider(self.settings)
        self.reranker = create_reranker(self.settings)
        self.rate_limiter = RateLimiter(
            max_requests=self.settings.rate_limit_requests,
            window_seconds=self.settings.rate_limit_window_seconds,
            redis_url=self.settings.redis_url,
        )
        self._orchestrator: Optional[GenRAGOrchestrator] = None
        self._ingestion: Optional[IngestionPipeline] = None

    def get_orchestrator(self) -> GenRAGOrchestrator:
        if self._orchestrator is None:
            self._orchestrator = GenRAGOrchestrator(
                settings=self.settings,
                embedder=self.embedder,
                reranker=self.reranker,
                vector_store=self.vector_store,
            )
        return self._orchestrator

    def get_ingestion_pipeline(self) -> IngestionPipeline:
        if self._ingestion is None:
            llm = None
            if self.settings.enable_llm_enrichment:
                try:
                    llm = create_llm_provider(self.settings)
                except Exception:
                    llm = None
            self._ingestion = IngestionPipeline(
                settings=self.settings,
                vector_store=self.vector_store,
                embedder=self.embedder,
                llm=llm,
                blob_store=self.blob_store,
            )
        return self._ingestion


@lru_cache(maxsize=1)
def get_container() -> ServiceContainer:
    return ServiceContainer(get_settings())


def verify_api_key(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    settings: GenRAGSettings = Depends(get_settings),
) -> None:
    expected = settings.api_key or os.environ.get("GENRAG_API_KEY")
    if not expected or not expected.strip():
        raise HTTPException(status_code=503, detail="API authentication is not configured.")
    if not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")


def get_current_admin(
    credentials: Optional[HTTPBasicCredentials] = Security(_basic_security),
) -> str:
    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="Admin Basic Authentication required.",
            headers={"WWW-Authenticate": "Basic"},
        )

    pairs = [(os.environ.get("ADMIN_EMAIL"), os.environ.get("ADMIN_PASSWORD"))]
    pairs.extend(
        (os.environ.get(f"ADMIN_EMAIL_{i}"), os.environ.get(f"ADMIN_PASSWORD_{i}"))
        for i in range(1, 9)
    )
    configured = [(email, password) for email, password in pairs
                  if email and email.strip() and password and password.strip()]
    if not configured:
        raise HTTPException(status_code=503, detail="Admin authentication is not configured.")

    for admin_email, admin_password in configured:
        if secrets.compare_digest(credentials.username.encode(), admin_email.encode()) and secrets.compare_digest(
            credentials.password.encode(), admin_password.encode()
        ):
            return credentials.username

    raise HTTPException(status_code=403, detail="Could not validate admin credentials.")


def enforce_rate_limit(
    request: Request,
    container: ServiceContainer = Depends(get_container),
) -> None:
    client_key = request.headers.get("X-User-Id") or (
        request.client.host if request.client else "anonymous"
    )
    allowed, retry_after = container.rate_limiter.is_allowed(client_key)
    if not allowed:
        raise RateLimitError(
            f"Rate limit exceeded. Retry after {retry_after} seconds.", retry_after=retry_after
        )
