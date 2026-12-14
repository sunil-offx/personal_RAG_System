"""Unit tests for GenerativeContextProcessor, RetrievalAwareContextBuilder, and AnswerSynthesizer."""

from __future__ import annotations

import json

import pytest

from genrag.core.models import ChunkLevel, ChunkNode, QueryAnalysis, QueryIntent, RetrievedChunk
from genrag.generation.context_builder import RetrievalAwareContextBuilder
from genrag.generation.generative_context import GenerativeContextProcessor
from genrag.generation.synthesizer import AnswerSynthesizer
from genrag.providers.llm import MockLLMProvider


def _sample_chunks():
    c1 = ChunkNode(
        chunk_id="c1",
        doc_id="d1",
        room_code="BIO",
        text="ATP synthase phosphorylates ADP into ATP using a proton gradient across the inner mitochondrial membrane.",
        level=ChunkLevel.CHILD,
        chunk_index=0,
        source="bio.pdf",
        page=4,
        section_title="Oxidative Phosphorylation",
    )
    return [
        RetrievedChunk(
            chunk=c1,
            parent_text="Cellular respiration produces ATP via chemiosmosis. ATP synthase phosphorylates ADP into ATP using a proton gradient.",
            final_score=0.91,
        )
    ]


@pytest.mark.asyncio
async def test_generative_context_and_provenance_separation():
    def _mock_llm(messages, json_mode):
        if json_mode:
            return json.dumps({
                "context_enrichment": "Chemiosmosis couples proton motive force to phosphorylation.",
                "intermediate_knowledge": "Link proton gradient directly to ATP synthase.",
                "hypothetical_context": "Analogous mechanism occurs in chloroplast thylakoids.",
            })
        return "ATP synthase converts ADP to ATP powered by the mitochondrial proton gradient [1]."

    llm = MockLLMProvider(responder=_mock_llm)
    proc = GenerativeContextProcessor(llm=llm)
    analysis = QueryAnalysis(
        original_query="How does ATP synthase work?",
        rewritten_query="ATP synthase proton gradient mechanism",
        hyde_document="ATP synthase uses proton flow across membranes to synthesize ATP.",
    )
    chunks = _sample_chunks()
    gen_items = await proc.build_generative_context(
        query="How does ATP synthase work?",
        analysis=analysis,
        retrieved_chunks=chunks,
    )
    assert len(gen_items) == 4
    assert all(g.provenance_tag == "[GENERATED - UNVERIFIED]" for g in gen_items)

    builder = RetrievalAwareContextBuilder()
    ctx = builder.build(chunks, gen_items)
    assert "=== VERIFIED SOURCE DOCUMENTS" in ctx.verified_prompt_block
    assert "=== GENERATED INTERMEDIATE CONTEXT" in ctx.generated_prompt_block
    assert ctx.citations[0].source == "bio.pdf" and ctx.citations[0].page == 4

    synth = AnswerSynthesizer(llm=llm)
    answer, constructed = await synth.synthesize(
        query="How does ATP synthase work?",
        analysis=analysis,
        retrieved_chunks=chunks,
        generated_context=gen_items,
    )
    assert "[1]" in answer
    assert len(constructed.citations) == 1
