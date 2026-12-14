"""Hybrid dense + sparse retrieval with RRF, metadata filtering, multi-query, and HyDE probing."""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional, Tuple

from genrag.core.models import ChunkLevel, ChunkNode, QueryAnalysis, RetrievedChunk
from genrag.providers.embeddings import EmbeddingProvider
from genrag.retrieval.sparse import get_room_bm25_index
from genrag.storage.vector_store import VectorStore


def multi_leg_rrf_fusion(
    ranked_lists: List[Tuple[str, str, float, List[Tuple[ChunkNode, float]]]],
    *,
    rrf_k: int = 60,
) -> List[RetrievedChunk]:
    """
    Fuses arbitrary dense and sparse ranked lists into unified RetrievedChunk candidates.
    Each item in `ranked_lists` is (leg_type: 'dense'|'sparse', query_label, weight, hits).
    """
    agg: Dict[str, Dict[str, Any]] = {}

    for leg_type, query_label, weight, hits in ranked_lists:
        max_raw = max((s for _, s in hits), default=1.0) or 1.0
        for rank, (chunk, raw_score) in enumerate(hits):
            entry = agg.setdefault(
                chunk.chunk_id,
                {
                    "chunk": chunk,
                    "dense_score": 0.0,
                    "sparse_score": 0.0,
                    "rrf_score": 0.0,
                    "matched_queries": [],
                    "methods": set(),
                },
            )
            rrf_contrib = weight * (1.0 / (rrf_k + rank + 1))
            entry["rrf_score"] += rrf_contrib
            norm_raw = max(float(raw_score), 0.0) / max_raw if leg_type == "sparse" else max(float(raw_score), 0.0)
            if leg_type == "dense":
                entry["dense_score"] = max(entry["dense_score"], norm_raw)
            else:
                entry["sparse_score"] = max(entry["sparse_score"], norm_raw)
            entry["methods"].add(leg_type)
            if query_label and query_label not in entry["matched_queries"]:
                entry["matched_queries"].append(query_label)

    max_rrf = max((e["rrf_score"] for e in agg.values()), default=1.0) or 1.0
    results: List[RetrievedChunk] = []
    for entry in agg.values():
        norm_rrf = entry["rrf_score"] / max_rrf
        methods = sorted(entry["methods"])
        method_label = "hybrid" if len(methods) > 1 else (methods[0] if methods else "hybrid")
        results.append(
            RetrievedChunk(
                chunk=entry["chunk"],
                dense_score=round(entry["dense_score"], 4),
                sparse_score=round(entry["sparse_score"], 4),
                rrf_score=round(entry["rrf_score"], 6),
                final_score=round(norm_rrf, 4),
                retrieval_method=method_label,
                matched_queries=entry["matched_queries"],
            )
        )

    results.sort(key=lambda r: (r.rrf_score, r.dense_score + r.sparse_score), reverse=True)
    return results


class HybridSearcher:
    """Executes dense, sparse BM25, multi-query, and HyDE searches concurrently."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedder: EmbeddingProvider,
        *,
        rrf_k: int = 60,
        dense_weight: float = 0.5,
        sparse_weight: float = 0.5,
    ):
        self.vector_store = vector_store
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight

    async def search(
        self,
        *,
        room_code: str,
        analysis: QueryAnalysis,
        top_k: int = 20,
        mode: str = "hybrid",
        extra_queries: Optional[List[str]] = None,
    ) -> List[RetrievedChunk]:
        queries: List[str] = []
        for q in (
            [analysis.rewritten_query or analysis.original_query]
            + list(analysis.multi_queries)
            + list(analysis.sub_queries)
            + list(extra_queries or [])
        ):
            q_clean = (q or "").strip()
            if q_clean and q_clean not in queries:
                queries.append(q_clean)

        if not queries:
            queries = [analysis.original_query]

        filters = analysis.metadata_filters or None
        dense_queries = list(queries)
        if analysis.hyde_document and mode != "sparse":
            dense_queries.append(analysis.hyde_document)

        # Batch embed all dense queries in one call for low latency
        dense_vecs = (
            await self.embedder.aembed_texts(dense_queries)
            if mode != "sparse"
            else []
        )

        bm25_index = (
            await asyncio.to_thread(get_room_bm25_index, self.vector_store, room_code)
            if mode != "dense"
            else None
        )

        ranked_lists: List[Tuple[str, str, float, List[Tuple[ChunkNode, float]]]] = []

        # Concurrent dense legs
        if mode != "sparse":
            async def _dense_leg(q_label: str, vec, weight: float):
                hits = await self.vector_store.asearch_dense(
                    room_code=room_code,
                    query_embedding=vec,
                    top_k=top_k,
                    filters=filters,
                    levels=[ChunkLevel.CHILD],
                )
                if not hits:
                    # Fallback if store has non-child chunks
                    hits = await self.vector_store.asearch_dense(
                        room_code=room_code,
                        query_embedding=vec,
                        top_k=top_k,
                        filters=filters,
                    )
                return ("dense", q_label, weight, hits)

            dense_tasks = []
            for idx, q_text in enumerate(dense_queries):
                is_hyde = analysis.hyde_document and q_text == analysis.hyde_document
                label = "HyDE" if is_hyde else q_text
                weight = self.dense_weight * (0.8 if is_hyde else 1.0)
                dense_tasks.append(_dense_leg(label, dense_vecs[idx], weight))
            ranked_lists.extend(await asyncio.gather(*dense_tasks))

        # Sparse BM25 legs
        if mode != "dense" and bm25_index is not None:
            for q_text in queries:
                sparse_hits = bm25_index.search(q_text, top_k=top_k, filters=filters)
                ranked_lists.append(("sparse", q_text, self.sparse_weight, sparse_hits))

        fused = multi_leg_rrf_fusion(ranked_lists, rrf_k=self.rrf_k)
        return fused[:top_k]
