"""Unit tests for core config, models, cache, usage tracker, and LocalFAISSStore."""

from __future__ import annotations

import numpy as np

from genrag.core.cache import DiskCacheBackend, MemoryCache, make_cache_key
from genrag.core.config import GenRAGSettings
from genrag.core.logging import UsageTracker
from genrag.core.models import ChunkLevel, ChunkNode, DocumentMetadata
from genrag.storage.local_store import LocalFAISSStore


def test_settings_and_pricing(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-dummy-openai")
    cfg = GenRAGSettings()
    assert cfg.resolve_llm_provider() == "groq"
    in_p, out_p = cfg.get_model_pricing("llama-3.1-8b-instant")
    assert in_p > 0 and out_p > 0


def test_usage_tracker_cost_and_latency():
    tracker = UsageTracker()
    tracker.record_llm_call("llama-3.1-8b-instant", prompt_tokens=1000, completion_tokens=500, stage="generation", latency_ms=25.0)
    metrics = tracker.to_metrics()
    assert metrics.total_tokens == 1500
    assert metrics.estimated_cost_usd > 0
    assert metrics.generation_latency_ms == 25.0


def test_memory_and_disk_cache(tmp_path):
    mem = MemoryCache(default_ttl=60)
    key = make_cache_key("test", {"q": "photosynthesis"})
    mem.set(key, {"answer": "ok"})
    assert mem.get(key) == {"answer": "ok"}
    assert mem.clear_prefix("test:") == 1
    assert mem.get(key) is None

    disk = DiskCacheBackend(tmp_path / "cache", default_ttl=60)
    disk.set(key, [1, 2, 3])
    assert disk.get(key) == [1, 2, 3]
    disk.delete(key)
    assert disk.get(key) is None


def test_local_faiss_store_hierarchical_and_filters(tmp_path, det_embedder):
    store = LocalFAISSStore(tmp_path / "data")
    doc = DocumentMetadata(
        doc_id="doc1",
        room_code="BIO101",
        source="biology.pdf",
        doc_type="pdf",
        title="Cellular Respiration",
        summary="Covers ATP synthesis in mitochondria.",
        keywords=["mitochondria", "ATP"],
        page_count=2,
        content_hash="abc123",
    )
    parent = ChunkNode(
        chunk_id="doc1_p0",
        doc_id="doc1",
        room_code="BIO101",
        text="Mitochondria generate ATP via oxidative phosphorylation in eukaryotic cells.",
        level=ChunkLevel.PARENT,
        chunk_index=0,
        token_count=10,
        source="biology.pdf",
        page=1,
        section_title="Bioenergetics",
        child_ids=["doc1_c0", "doc1_c1"],
    )
    c0 = ChunkNode(
        chunk_id="doc1_c0",
        doc_id="doc1",
        room_code="BIO101",
        text="Mitochondria generate ATP.",
        contextual_text="[Doc: biology.pdf | Section: Bioenergetics] Mitochondria generate ATP.",
        parent_id="doc1_p0",
        level=ChunkLevel.CHILD,
        chunk_index=0,
        token_count=4,
        source="biology.pdf",
        page=1,
        section_title="Bioenergetics",
        keywords=["mitochondria", "ATP"],
    )
    c1 = ChunkNode(
        chunk_id="doc1_c1",
        doc_id="doc1",
        room_code="BIO101",
        text="Chloroplasts carry out photosynthesis in plants.",
        contextual_text="[Doc: biology.pdf | Section: Plant Cells] Chloroplasts carry out photosynthesis in plants.",
        parent_id="doc1_p0",
        level=ChunkLevel.CHILD,
        chunk_index=1,
        token_count=7,
        source="biology.pdf",
        page=2,
        section_title="Plant Cells",
        keywords=["chloroplasts", "photosynthesis"],
    )
    chunks = [parent, c0, c1]
    embs = det_embedder.embed_texts([c.searchable_text for c in chunks])
    store.upsert_document(doc, chunks, embs)

    q_vec = det_embedder.embed_query("mitochondria ATP")
    hits = store.search_dense("BIO101", q_vec, top_k=5, levels=[ChunkLevel.CHILD])
    assert len(hits) == 2
    assert hits[0][0].chunk_id == "doc1_c0"

    # Metadata filter by page
    p2_hits = store.search_dense("BIO101", q_vec, top_k=5, filters={"page": 2}, levels=[ChunkLevel.CHILD])
    assert len(p2_hits) == 1
    assert p2_hits[0][0].chunk_id == "doc1_c1"

    # Parent lookup & neighbor stitching
    fetched_parent = store.get_chunk(hits[0][0].parent_id)
    assert fetched_parent is not None and fetched_parent.level == ChunkLevel.PARENT
    neighbors = store.get_neighbor_chunks(c0, window=1)
    assert [n.chunk_id for n in neighbors] == ["doc1_c0", "doc1_c1"]

    # Document deletion compacts FAISS cleanly
    deleted = store.delete_document("BIO101", "biology.pdf")
    assert deleted == 3
    assert store.search_dense("BIO101", q_vec, top_k=5) == []
