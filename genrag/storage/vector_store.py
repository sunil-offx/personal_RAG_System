"""Abstract VectorStore interface supporting hybrid metadata, parent-child links, and room isolation."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from genrag.core.config import GenRAGSettings, get_settings
from genrag.core.models import ChunkLevel, ChunkNode, DocumentMetadata


class VectorStore(ABC):
    """Abstract interface for vector & hierarchical document storage."""

    @abstractmethod
    def upsert_document(
        self,
        document: DocumentMetadata,
        chunks: List[ChunkNode],
        embeddings: np.ndarray,
    ) -> None:
        """Persist document metadata, hierarchical chunks, and embeddings for child/leaf chunks."""
        raise NotImplementedError

    @abstractmethod
    def search_dense(
        self,
        room_code: str,
        query_embedding: np.ndarray,
        top_k: int = 20,
        filters: Optional[Dict[str, Any]] = None,
        levels: Optional[List[ChunkLevel]] = None,
    ) -> List[Tuple[ChunkNode, float]]:
        raise NotImplementedError

    @abstractmethod
    def get_room_chunks(
        self,
        room_code: str,
        levels: Optional[List[ChunkLevel]] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[ChunkNode]:
        raise NotImplementedError

    @abstractmethod
    def get_chunk(self, chunk_id: str) -> Optional[ChunkNode]:
        raise NotImplementedError

    @abstractmethod
    def get_chunks_by_ids(self, chunk_ids: List[str]) -> Dict[str, ChunkNode]:
        raise NotImplementedError

    @abstractmethod
    def get_neighbor_chunks(
        self, chunk: ChunkNode, window: int = 1
    ) -> List[ChunkNode]:
        raise NotImplementedError

    @abstractmethod
    def get_document_summaries(self, room_code: str) -> List[DocumentMetadata]:
        raise NotImplementedError

    @abstractmethod
    def delete_document(self, room_code: str, source: str) -> int:
        raise NotImplementedError

    @abstractmethod
    def delete_room(self, room_code: str) -> None:
        raise NotImplementedError

    async def aupsert_document(
        self,
        document: DocumentMetadata,
        chunks: List[ChunkNode],
        embeddings: np.ndarray,
    ) -> None:
        await asyncio.to_thread(self.upsert_document, document, chunks, embeddings)

    async def asearch_dense(
        self,
        room_code: str,
        query_embedding: np.ndarray,
        top_k: int = 20,
        filters: Optional[Dict[str, Any]] = None,
        levels: Optional[List[ChunkLevel]] = None,
    ) -> List[Tuple[ChunkNode, float]]:
        return await asyncio.to_thread(
            self.search_dense, room_code, query_embedding, top_k, filters, levels
        )


def matches_metadata_filters(chunk: ChunkNode, filters: Optional[Dict[str, Any]]) -> bool:
    """Evaluates structured metadata filters against a ChunkNode."""
    if not filters:
        return True

    if source := filters.get("source"):
        if isinstance(source, list):
            if not any(s.lower() in chunk.source.lower() for s in source):
                return False
        elif str(source).lower() not in chunk.source.lower():
            return False

    if doc_type := filters.get("doc_type"):
        if str(chunk.metadata.get("doc_type", "")).lower() != str(doc_type).lower():
            return False

    if section := filters.get("section_title"):
        if not chunk.section_title or str(section).lower() not in chunk.section_title.lower():
            return False

    if page := filters.get("page"):
        if chunk.page != int(page):
            return False

    if (page_min := filters.get("page_min")) is not None:
        if chunk.page is None or chunk.page < int(page_min):
            return False

    if (page_max := filters.get("page_max")) is not None:
        if chunk.page is None or chunk.page > int(page_max):
            return False

    if kw := filters.get("keyword"):
        haystack = " ".join(chunk.keywords + [chunk.text]).lower()
        if str(kw).lower() not in haystack:
            return False

    return True


def create_vector_store(settings: Optional[GenRAGSettings] = None) -> VectorStore:
    from genrag.storage.local_store import LocalFAISSStore
    from genrag.storage.pgvector_store import PgVectorStore

    cfg = settings or get_settings()
    local_store = LocalFAISSStore(data_dir=cfg.data_dir)
    if cfg.vector_store_backend == "local":
        return local_store
    if cfg.vector_store_backend == "pgvector":
        return PgVectorStore(settings=cfg, fallback_store=local_store)

    # auto: prefer pgvector mirror if Supabase credentials are configured, else pure local FAISS+SQLite
    if cfg.supabase_url and cfg.supabase_key:
        return PgVectorStore(settings=cfg, fallback_store=local_store)
    return local_store
