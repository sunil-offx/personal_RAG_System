"""Unit tests for SelfEvaluator: sufficiency, faithfulness, citation validation, and abstention."""

from __future__ import annotations

import json

import pytest

from genrag.core.models import ChunkLevel, ChunkNode, QueryAnalysis, RetrievedChunk
from genrag.evaluation.self_eval import SelfEvaluator
from genrag.providers.llm import MockLLMProvider


def _sample_retrieved():
    ch = ChunkNode(
        chunk_id="c1",
        doc_id="d1",
        room_code="BIO",
        text="Mitochondria generate ATP via oxidative phosphorylation in eukaryotic cells.",
        level=ChunkLevel.CHILD,
        chunk_index=0,
        source="bio.pdf",
        page=1,
    )
    return [RetrievedChunk(chunk=ch, final_score=0.88)]


@pytest.mark.asyncio
async def test_self_eval_grounded_vs_hallucinated_and_abstention(det_embedder):
    def _mock_judge(messages, json_mode):
        txt = messages[-1]["content"]
        if "Verify factual faithfulness" in txt:
            if "Mars" in txt:
                return json.dumps({
                    "faithfulness_score": 0.1,
                    "answer_relevance_score": 0.3,
                    "unsupported_claims": ["Mitochondria were discovered on Mars in 1999."],
                    "notes": "Contains fabricated claim.",
                })
            return json.dumps({
                "faithfulness_score": 0.95,
                "answer_relevance_score": 0.96,
                "unsupported_claims": [],
                "notes": "All claims supported by excerpt [1].",
            })
        return json.dumps({
            "relevant_indices": [1],
            "relevance_score": 0.92,
            "sufficiency_score": 0.88,
            "is_sufficient": True,
            "missing_aspects": "",
            "reasoning": "Excerpt covers ATP generation.",
        })

    evaluator = SelfEvaluator(
        llm=MockLLMProvider(responder=_mock_judge),
        embedder=det_embedder,
        min_sufficiency_score=0.60,
        min_faithfulness_score=0.65,
        strict_abstention=True,
    )
    chunks = _sample_retrieved()
    analysis = QueryAnalysis(original_query="How do mitochondria generate ATP?")

    assess = await evaluator.assess_retrieval_sufficiency(
        query="How do mitochondria generate ATP?",
        analysis=analysis,
        chunks=chunks,
    )
    assert assess.is_sufficient is True
    assert assess.sufficiency_score >= 0.8

    good_report = await evaluator.evaluate_answer(
        query="How do mitochondria generate ATP?",
        analysis=analysis,
        answer="Mitochondria generate ATP via oxidative phosphorylation in eukaryotic cells [1].",
        chunks=chunks,
        assessment=assess,
    )
    assert good_report.should_abstain is False
    assert good_report.faithfulness_score >= 0.75
    assert good_report.citation_checks[0].supported is True

    bad_report = await evaluator.evaluate_answer(
        query="How do mitochondria generate ATP?",
        analysis=analysis,
        answer="Mitochondria were discovered on Mars in 1999 [9].",
        chunks=chunks,
        assessment=assess,
    )
    assert bad_report.should_abstain is True
    assert bad_report.unsupported_claims
    assert "Out-of-range citation [9]" in bad_report.evaluation_notes

    empty_report = await evaluator.evaluate_answer(
        query="What is dark energy?",
        analysis=QueryAnalysis(original_query="What is dark energy?"),
        answer="",
        chunks=[],
    )
    assert empty_report.should_abstain is True
