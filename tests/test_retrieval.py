"""Unit tests for sparse BM25 caching, hybrid RRF, metadata filtering, parent-child, and reranking."""

from __future__ import annotations

import pytest

from genrag.core.config import GenRAGSettings
from genrag.core.models import ChunkLevel, ChunkNode, DocumentMetadata, QueryAnalysis
from genrag.providers.reranker import LexicalFallbackReranker
from genrag.retrieval.engine import RetrievalEngine
from genrag.retrieval.sparse import get_room_bm25_index, invalidate_bm25_cache
from genrag.storage.local_store import LocalFAISSStore


def _seed_store(store: LocalFAISSStore, embedder):
    doc1 = DocumentMetadata(
        doc_id="d1",
        room_code="SCI",
        source="bio.pdf",
        doc_type="pdf",
        content_hash="h1",
    )
    doc2 = DocumentMetadata(
        doc_id="d2",
        room_code="SCI",
        source="physics.pdf",
        doc_type="pdf",
        content_hash="h2",
    )
    p1 = ChunkNode(
        chunk_id="p1",
        doc_id="d1",
        room_code="SCI",
        text="Full parent section: Mitochondria perform oxidative phosphorylation to synthesize ATP using an inner membrane proton gradient.",
        level=ChunkLevel.PARENT,
        chunk_index=0,
        source="bio.pdf",
        page=2,
        section_title="Bioenergetics",
        child_ids=["c1", "c2"],
    )
    c1 = ChunkNode(
        chunk_id="c1",
        doc_id="d1",
        room_code="SCI",
        text="Mitochondria synthesize ATP via oxidative phosphorylation.",
        contextual_text="[bio.pdf | Bioenergetics] Mitochondria synthesize ATP via oxidative phosphorylation.",
        parent_id="p1",
        level=ChunkLevel.CHILD,
        chunk_index=0,
        source="bio.pdf",
        page=2,
        section_title="Bioenergetics",
    )
    c2 = ChunkNode(
        chunk_id="c2",
        doc_id="d1",
        room_code="SCI",
        text="Glycolysis occurs in the cytoplasm and yields pyruvate.",
        contextual_text="[bio.pdf | Glycolysis] Glycolysis occurs in the cytoplasm and yields pyruvate.",
        parent_id="p1",
        level=ChunkLevel.CHILD,
        chunk_index=1,
        source="bio.pdf",
        page=1,
        section_title="Glycolysis",
    )
    c3 = ChunkNode(
        chunk_id="c3",
        doc_id="d2",
        room_code="SCI",
        text="Newtons second law states that force equals mass times acceleration.",
        contextual_text="[physics.pdf | Mechanics] Newtons second law states that force equals mass times acceleration.",
        level=ChunkLevel.CHILD,
        chunk_index=0,
        source="physics.pdf",
        page=5,
        section_title="Mechanics",
    )

    store.upsert_document(doc1, [p1, c1, c2], embedder.embed_texts([p1.searchable_text, c1.searchable_text, c2.searchable_text]))
    store.upsert_document(doc2, [c3], embedder.embed_texts([c3.searchable_text]))


@pytest.mark.asyncio
async def test_hybrid_multi_query_parent_child_and_reranking(tmp_path, det_embedder):
    invalidate_bm25_cache()
    store = LocalFAISSStore(tmp_path / "data")
    _seed_store(store, det_embedder)

    # BM25 index should be cached cleanly across repeated calls
    bm1 = get_room_bm25_index(store, "SCI")
    bm2 = get_room_bm25_index(store, "SCI")
    assert bm1 is bm2

    cfg = GenRAGSettings(GENRAG_DATA_DIR=tmp_path / "data", GENRAG_RERANKER_ENABLED=False)
    engine = RetrievalEngine(
        settings=cfg,
        vector_store=store,
        embedder=det_embedder,
        reranker=LexicalFallbackReranker(),
    )

    analysis = QueryAnalysis(
        original_query="How do mitochondria make ATP?",
        rewritten_query="mitochondria ATP synthesis oxidative phosphorylation",
        multi_queries=["mitochondria ATP", "oxidative phosphorylation proton gradient"],
        hyde_document="In eukaryotic cells, mitochondria produce ATP through oxidative phosphorylation.",
    )
    results = await engine.retrieve_and_rerank(room_code="SCI", analysis=analysis, retrieval_k=5, rerank_k=3)
    assert results
    assert results[0].chunk.chunk_id == "c1"
    # Verify parent-child expansion resolved p1 text
    assert results[0].parent_text is not None
    assert "proton gradient" in results[0].parent_text
    assert results[0].rerank_score is not None

    # Metadata filter test + relaxation fallback when filter misses
    filtered_analysis = QueryAnalysis(
        original_query="force mass acceleration",
        rewritten_query="force mass acceleration",
        metadata_filters={"source": "physics.pdf"},
    )
    phys_hits = await engine.retrieve_and_rerank(room_code="SCI", analysis=filtered_analysis, rerank_k=2)
    assert len(phys_hits) == 1
    assert phys_hits[0].chunk.source == "physics.pdf"

    impossible_filter = QueryAnalysis(
        original_query="mitochondria ATP",
        rewritten_query="mitochondria ATP",
        metadata_filters={"source": "nonexistent.pdf"},
    )
    relaxed_hits = await engine.retrieve_and_rerank(room_code="SCI", analysis=impossible_filter, rerank_k=2)
    assert len(relaxed_hits) >= 1
