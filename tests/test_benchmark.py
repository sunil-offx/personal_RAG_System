"""Unit test for BenchmarkRunner comparing Baseline RAG vs GenRAG on identical datasets."""

from __future__ import annotations

import json

import pytest

from genrag.agents.graph import GenRAGOrchestrator
from genrag.core.cache import MemoryCache
from genrag.core.config import GenRAGSettings
from genrag.core.models import ChunkLevel, ChunkNode, DocumentMetadata
from genrag.evaluation.benchmark import BenchmarkRunner
from genrag.evaluation.datasets import GoldenQAItem
from genrag.providers.llm import MockLLMProvider
from genrag.providers.reranker import LexicalFallbackReranker
from genrag.storage.local_store import LocalFAISSStore


@pytest.mark.asyncio
async def test_benchmark_runner_baseline_vs_genrag(tmp_path, det_embedder):
    store = LocalFAISSStore(tmp_path / "data")
    doc = DocumentMetadata(
        doc_id="d1",
        room_code="B1",
        source="bio.md",
        doc_type="md",
        content_hash="h1",
    )
    c1 = ChunkNode(
        chunk_id="c1",
        doc_id="d1",
        room_code="B1",
        text="Glycolysis occurs in the cytosol and yields 2 net ATP and 2 NADH per glucose.",
        contextual_text="[bio.md] Glycolysis occurs in the cytosol and yields 2 net ATP and 2 NADH per glucose.",
        level=ChunkLevel.CHILD,
        chunk_index=0,
        source="bio.md",
    )
    store.upsert_document(doc, [c1], det_embedder.embed_texts([c1.searchable_text]))

    def _mock(messages, json_mode):
        sys_msg = messages[0]["content"] if messages else ""
        user_msg = messages[-1]["content"]
        if "query routing analyzer" in sys_msg:
            return json.dumps({
                "intent": "factual_lookup",
                "complexity": "simple",
                "needs_retrieval": True,
                "needs_decomposition": False,
                "needs_hyde": False,
                "rewritten_query": "glycolysis net ATP NADH location",
            })
        if "strict retrieval sufficiency judge" in sys_msg:
            return json.dumps({"relevant_indices": [1], "relevance_score": 0.9, "sufficiency_score": 0.9, "is_sufficient": True})
        if "intermediate study scaffolding" in user_msg:
            return json.dumps({"context_enrichment": "Cytosolic pathway."})
        if "hallucination & citation auditor" in sys_msg:
            return json.dumps({"faithfulness_score": 0.95, "answer_relevancy_score": 0.94, "unsupported_claims": []})
        if "Score this RAG sample" in user_msg:
            return json.dumps({"faithfulness": 0.9, "answer_relevancy": 0.9, "context_precision": 0.9, "context_recall": 0.9})
        return "Glycolysis takes place in the cytosol and yields 2 net ATP and 2 NADH [1]."

    cfg = GenRAGSettings(GENRAG_DATA_DIR=tmp_path / "data", GENRAG_LLM_PROVIDER="mock", GENRAG_RERANKER_ENABLED=False)
    llm = MockLLMProvider(responder=_mock, model_name="llama-3.1-8b-instant")
    orch = GenRAGOrchestrator(
        settings=cfg,
        llm=llm,
        reasoning_llm=llm,
        embedder=det_embedder,
        reranker=LexicalFallbackReranker(),
        vector_store=store,
        cache=MemoryCache(),
    )
    runner = BenchmarkRunner(settings=cfg, orchestrator=orch, vector_store=store, embedder=det_embedder, llm=llm)
    dataset = [
        GoldenQAItem(
            question="What does glycolysis yield and where does it occur?",
            ground_truth="Glycolysis occurs in the cytosol and yields 2 net ATP and 2 NADH.",
        )
    ]
    report = await runner.compare_baseline_vs_genrag(room_code="B1", dataset=dataset, mode="hybrid")
    assert report.baseline.test_count == 1
    assert report.genrag.test_count == 1
    assert report.genrag.avg_tokens_per_query > 0
    assert "faithfulness" in report.deltas
