"""Unit tests for query analyzer, rewriter, decomposition, adaptive reformulation, and HyDE."""

from __future__ import annotations

import json

import pytest

from genrag.core.models import QueryComplexity, QueryIntent
from genrag.providers.llm import MockLLMProvider
from genrag.query.analyzer import QueryAnalyzer
from genrag.query.hyde import HyDEGenerator
from genrag.query.rewriter import QueryRewriter


@pytest.mark.asyncio
async def test_query_analyzer_intent_routing_and_filters():
    def _mock(messages, json_mode):
        return json.dumps({
            "intent": "multi_hop_comparison",
            "complexity": "complex",
            "needs_retrieval": True,
            "needs_decomposition": True,
            "needs_hyde": True,
            "rewritten_query": "Compare aerobic respiration and photosynthesis in biology.pdf page 3",
            "metadata_filters": {"source": "biology.pdf", "page": 3},
            "reasoning": "Comparative question spanning two processes with explicit file and page hints.",
        })

    analyzer = QueryAnalyzer(llm=MockLLMProvider(responder=_mock))
    greeting = await analyzer.analyze("Hello!")
    assert greeting.intent == QueryIntent.DIRECT_CHAT
    assert not greeting.needs_retrieval

    complex_q = await analyzer.analyze(
        "Compare aerobic respiration and photosynthesis on page 3 of biology.pdf",
        available_sources=["biology.pdf", "physics.txt"],
    )
    assert complex_q.intent == QueryIntent.MULTI_HOP_COMPARISON
    assert complex_q.complexity == QueryComplexity.COMPLEX
    assert complex_q.needs_decomposition is True
    assert complex_q.needs_hyde is True
    assert complex_q.metadata_filters["page"] == 3
    assert complex_q.metadata_filters["source"] == "biology.pdf"


@pytest.mark.asyncio
async def test_query_rewriter_decomposition_multi_query_and_reformulation():
    def _mock(messages, json_mode):
        txt = messages[-1]["content"]
        if "Previous retrieval attempts" in txt:
            return json.dumps({
                "reformulated_queries": ["electron transport chain chemiosmosis ATP synthase"]
            })
        return json.dumps({
            "rewritten_query": "Compare ATP synthesis in mitochondria vs chloroplasts",
            "expanded_terms": ["oxidative phosphorylation", "photophosphorylation", "chemiosmosis"],
            "multi_queries": [
                "ATP synthesis mitochondria oxidative phosphorylation",
                "ATP generation chloroplasts light reactions",
                "comparison of chemiosmosis in mitochondria and chloroplasts",
            ],
            "sub_queries": [
                "How do mitochondria synthesize ATP?",
                "How do chloroplasts synthesize ATP?",
            ],
        })

    analyzer = QueryAnalyzer()
    base = await analyzer.analyze("Compare how mitochondria and chloroplasts make ATP and what drives both?")
    rewriter = QueryRewriter(llm=MockLLMProvider(responder=_mock))
    enriched = await rewriter.enrich_query(base, num_multi_queries=3)

    assert len(enriched.multi_queries) == 3
    assert len(enriched.sub_queries) == 2
    assert "chemiosmosis" in enriched.expanded_terms

    reforms = await rewriter.reformulate_for_gap(
        enriched.original_query,
        "missing proton gradient mechanism",
        enriched.multi_queries,
    )
    assert len(reforms) >= 1 and "ATP" in reforms[0]


@pytest.mark.asyncio
async def test_hyde_generator():
    hyde = HyDEGenerator(
        llm=MockLLMProvider(
            responder=lambda m, j: "Mitochondria generate ATP via oxidative phosphorylation across the inner membrane."
        )
    )
    doc = await hyde.generate_hypothetical_document("How do mitochondria produce energy?")
    assert doc is not None and "oxidative phosphorylation" in doc
