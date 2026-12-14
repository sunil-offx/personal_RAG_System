"""Supabase pgvector adapter with resilient LocalFAISSStore synchronization & fallback."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from genrag.core.config import GenRAGSettings, get_settings
from genrag.core.logging import get_logger
from genrag.core.models import ChunkLevel, ChunkNode, DocumentMetadata
from genrag.storage.local_store import LocalFAISSStore
from genrag.storage.vector_store import VectorStore, matches_metadata_filters

logger = get_logger(__name__)


class PgVectorStore(VectorStore):
    """
    Synchronizes chunks to Supabase pgvector (`documents` table) while maintaining
    a local FAISS+SQLite hierarchical cache for parent-child links, BM25, and offline resilience.
    """

    def __init__(
        self,
        settings: Optional[GenRAGSettings] = None,
        fallback_store: Optional[LocalFAISSStore] = None,
    ):
        self.settings = settings or get_settings()
        self.local = fallback_store or LocalFAISSStore(data_dir=self.settings.data_dir)

    def _get_client(self):
        if not self.settings.supabase_url or not self.settings.supabase_key:
            return None
        try:
            from supabase import ClientOptions, create_client

            return create_client(
                self.settings.supabase_url,
                self.settings.supabase_key,
                options=ClientOptions(storage_client_timeout=120, postgrest_client_timeout=120),
            )
        except Exception as exc:
            logger.warning(f"Supabase client unavailable ({exc}); operating on local FAISS store.")
            return None

    def upsert_document(
        self,
        document: DocumentMetadata,
        chunks: List[ChunkNode],
        embeddings: np.ndarray,
    ) -> None:
        # Always persist locally for parent-child, hierarchical metadata, and BM25 indexing
        self.local.upsert_document(document, chunks, embeddings)

        client = self._get_client()
        if client is None:
            return

        try:
            # Remove prior rows for this source in the room before inserting
            client.table("documents").delete().eq("room_code", document.room_code).eq(
                "source", document.source
            ).execute()

            batch: List[Dict[str, Any]] = []
            for ch, emb in zip(chunks, embeddings):
                if ch.level == ChunkLevel.DOCUMENT:
                    continue
                batch.append(
                    {
                        "room_code": document.room_code,
                        "source": ch.source,
                        "page": ch.page,
                        "content": ch.searchable_text,
                        "embedding": emb.tolist(),
                    }
                )
            for idx in range(0, len(batch), 100):
                client.table("documents").insert(batch[idx : idx + 100]).execute()
        except Exception as exc:
            logger.warning(f"Supabase pgvector upsert skipped ({exc}); local store updated.")

    def search_dense(
        self,
        room_code: str,
        query_embedding: np.ndarray,
        top_k: int = 20,
        filters: Optional[Dict[str, Any]] = None,
        levels: Optional[List[ChunkLevel]] = None,
    ) -> List[Tuple[ChunkNode, float]]:
        # Local FAISS preserves full hierarchical metadata & level filtering
        local_results = self.local.search_dense(
            room_code=room_code,
            query_embedding=query_embedding,
            top_k=top_k,
            filters=filters,
            levels=levels,
        )
        if local_results:
            return local_results

        # Cloud fallback via Supabase match_documents RPC if local cache is cold
        client = self._get_client()
        if client is None:
            return []
        try:
            res = client.rpc(
                "match_documents",
                {
                    "query_embedding": query_embedding.tolist(),
                    "match_threshold": 0.0,
                    "match_count": top_k * 2,
                    "room_code_filter": room_code,
                },
            ).execute()
            hits: List[Tuple[ChunkNode, float]] = []
            for idx, row in enumerate(res.data or []):
                node = ChunkNode(
                    chunk_id=f"pg_{room_code}_{idx}_{hash(row.get('content', ''))}",
                    doc_id=f"pg_{row.get('source', 'unknown')}",
                    room_code=room_code,
                    text=row.get("content", ""),
                    source=row.get("source", "unknown"),
                    page=row.get("page"),
                    level=ChunkLevel.CHILD,
                    chunk_index=idx,
                )
                if matches_metadata_filters(node, filters):
                    hits.append((node, float(row.get("similarity", 0.5))))
                if len(hits) >= top_k:
                    break
            return hits
        except Exception as exc:
            logger.warning(f"Supabase RPC match_documents failed ({exc}).")
            return []

    def get_room_chunks(
        self,
        room_code: str,
        levels: Optional[List[ChunkLevel]] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[ChunkNode]:
        return self.local.get_room_chunks(room_code, levels=levels, filters=filters)

    def get_chunk(self, chunk_id: str) -> Optional[ChunkNode]:
        return self.local.get_chunk(chunk_id)

    def get_chunks_by_ids(self, chunk_ids: List[str]) -> Dict[str, ChunkNode]:
        return self.local.get_chunks_by_ids(chunk_ids)

    def get_neighbor_chunks(self, chunk: ChunkNode, window: int = 1) -> List[ChunkNode]:
        return self.local.get_neighbor_chunks(chunk, window=window)

    def get_document_summaries(self, room_code: str) -> List[DocumentMetadata]:
        return self.local.get_document_summaries(room_code)

    def delete_document(self, room_code: str, source: str) -> int:
        deleted = self.local.delete_document(room_code, source)
        client = self._get_client()
        if client is not None:
            try:
                client.table("documents").delete().eq("room_code", room_code).eq(
                    "source", source
                ).execute()
            except Exception as exc:
                logger.warning(f"Supabase document delete skipped ({exc}).")
        return deleted

    def delete_room(self, room_code: str) -> None:
        self.local.delete_room(room_code)
        client = self._get_client()
        if client is not None:
            try:
                client.table("documents").delete().eq("room_code", room_code).execute()
            except Exception as exc:
                logger.warning(f"Supabase room delete skipped ({exc}).")
