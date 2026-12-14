"""Unified async RetrievalEngine combining hybrid search, parent-child expansion, and reranking."""

from __future__ import annotations

from typing import List, Optional

from genrag.core.config import GenRAGSettings, get_settings
from genrag.core.logging import UsageTracker, get_logger
from genrag.core.models import QueryAnalysis, RetrievedChunk
from genrag.providers.embeddings import EmbeddingProvider, create_embedding_provider
from genrag.providers.reranker import RerankerProvider, create_reranker
from genrag.retrieval.hybrid import HybridSearcher
from genrag.retrieval.parent_child import ParentChildExpander
from genrag.storage.vector_store import VectorStore, create_vector_store

logger = get_logger(__name__)


class RetrievalEngine:
    """Orchestrates multi-query hybrid search, metadata filter relaxation, parent expansion, and reranking."""

    def __init__(
        self,
        settings: Optional[GenRAGSettings] = None,
        vector_store: Optional[VectorStore] = None,
        embedder: Optional[EmbeddingProvider] = None,
        reranker: Optional[RerankerProvider] = None,
    ):
        self.settings = settings or get_settings()
        self.vector_store = vector_store or create_vector_store(self.settings)
        self.embedder = embedder or create_embedding_provider(self.settings)
        self.reranker = reranker or create_reranker(self.settings)

        self.searcher = HybridSearcher(
            vector_store=self.vector_store,
            embedder=self.embedder,
            rrf_k=self.settings.rrf_k,
            dense_weight=self.settings.dense_weight,
            sparse_weight=self.settings.sparse_weight,
        )
        self.expander = ParentChildExpander(vector_store=self.vector_store, neighbor_window=1)

    async def retrieve_candidates(
        self,
        *,
        room_code: str,
        analysis: QueryAnalysis,
        top_k: Optional[int] = None,
        mode: str = "hybrid",
        extra_queries: Optional[List[str]] = None,
        tracker: Optional[UsageTracker] = None,
    ) -> List[RetrievedChunk]:
        k = top_k or self.settings.retrieval_top_k
        if tracker is not None:
            with tracker.measure_stage("retrieval"):
                candidates = await self._search_with_relaxation(
                    room_code=room_code,
                    analysis=analysis,
                    top_k=k,
                    mode=mode,
                    extra_queries=extra_queries,
                )
        else:
            candidates = await self._search_with_relaxation(
                room_code=room_code,
                analysis=analysis,
                top_k=k,
                mode=mode,
                extra_queries=extra_queries,
            )
        return self.expander.expand(candidates)

    async def _search_with_relaxation(
        self,
        *,
        room_code: str,
        analysis: QueryAnalysis,
        top_k: int,
        mode: str,
        extra_queries: Optional[List[str]],
    ) -> List[RetrievedChunk]:
        hits = await self.searcher.search(
            room_code=room_code,
            analysis=analysis,
            top_k=top_k,
            mode=mode,
            extra_queries=extra_queries,
        )
        if not hits and analysis.metadata_filters:
            logger.info("No hits with metadata filters; retrying without metadata filters.")
            relaxed = analysis.model_copy(update={"metadata_filters": {}})
            hits = await self.searcher.search(
                room_code=room_code,
                analysis=relaxed,
                top_k=top_k,
                mode=mode,
                extra_queries=extra_queries,
            )
        return hits

    async def rerank(
        self,
        *,
        query: str,
        candidates: List[RetrievedChunk],
        top_k: Optional[int] = None,
        tracker: Optional[UsageTracker] = None,
    ) -> List[RetrievedChunk]:
        k = top_k or self.settings.rerank_top_k
        if not candidates:
            return []
        if tracker is not None:
            with tracker.measure_stage("retrieval"):
                return await self.reranker.arerank(query, candidates, top_k=k)
        return await self.reranker.arerank(query, candidates, top_k=k)

    async def retrieve_and_rerank(
        self,
        *,
        room_code: str,
        analysis: QueryAnalysis,
        retrieval_k: Optional[int] = None,
        rerank_k: Optional[int] = None,
        mode: str = "hybrid",
        extra_queries: Optional[List[str]] = None,
        tracker: Optional[UsageTracker] = None,
    ) -> List[RetrievedChunk]:
        candidates = await self.retrieve_candidates(
            room_code=room_code,
            analysis=analysis,
            top_k=retrieval_k,
            mode=mode,
            extra_queries=extra_queries,
            tracker=tracker,
        )
        primary_q = analysis.rewritten_query or analysis.original_query
        return await self.rerank(
            query=primary_q,
            candidates=candidates,
            top_k=rerank_k,
            tracker=tracker,
        )
