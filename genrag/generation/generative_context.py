"""
Generative Retrieval Layer:
Produces query-to-document, hypothetical context, context enrichment, and intermediate knowledge,
strictly tagged as [GENERATED - UNVERIFIED] and never conflated with verified source documents.
"""

from __future__ import annotations

from typing import List, Optional

from genrag.core.logging import UsageTracker, get_logger
from genrag.core.models import GeneratedContextItem, QueryAnalysis, RetrievedChunk
from genrag.providers.llm import LLMProvider

logger = get_logger(__name__)


class GenerativeContextProcessor:
    """Generates explicitly tagged intermediate context to aid synthesis without fabricating citations."""

    def __init__(self, llm: Optional[LLMProvider] = None):
        self.llm = llm

    async def build_generative_context(
        self,
        *,
        query: str,
        analysis: QueryAnalysis,
        retrieved_chunks: List[RetrievedChunk],
        enable_generative_context: bool = True,
        tracker: Optional[UsageTracker] = None,
    ) -> List[GeneratedContextItem]:
        if not enable_generative_context:
            return []

        items: List[GeneratedContextItem] = []

        # Preserve HyDE passage as query-to-doc context if produced during query generation
        if analysis.hyde_document:
            items.append(
                GeneratedContextItem(
                    kind="query_to_doc",
                    content=analysis.hyde_document,
                    provenance_tag="[GENERATED - UNVERIFIED]",
                    rationale="Query-to-document hypothetical passage generated to guide conceptual alignment.",
                )
            )

        if self.llm is None or not retrieved_chunks:
            return items

        evidence_preview = "\n\n".join(
            f"[{i+1}] ({c.chunk.source}): {c.chunk.text[:350]}"
            for i, c in enumerate(retrieved_chunks[:5])
        )
        prompt = f"""You are preparing strictly separated intermediate study scaffolding for a RAG synthesizer.
Given the student's question and verified excerpts, produce:
1. "context_enrichment": concise background definitions or terminology bridges that connect the retrieved excerpts (if helpful).
2. "intermediate_knowledge": structured reasoning notes synthesizing how the verified excerpts relate to each part of the question, noting any gaps.
3. "hypothetical_context": if a concept is only implied, briefly state the standard conceptual frame (clearly unverified relative to the uploaded files).

Question: {query}

Verified Excerpts:
{evidence_preview}

Respond ONLY with JSON:
{{
  "context_enrichment": "...",
  "intermediate_knowledge": "...",
  "hypothetical_context": "..."
}}"""

        try:
            data = await self.llm.agenerate_json(
                [
                    {
                        "role": "system",
                        "content": "Generate concise intermediate analytical scaffolding without inventing citations.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=450,
                tracker=tracker,
                stage="context_generation",
            )
            if isinstance(data, dict):
                if enrich := str(data.get("context_enrichment") or "").strip():
                    items.append(
                        GeneratedContextItem(
                            kind="context_enrichment",
                            content=enrich,
                            provenance_tag="[GENERATED - UNVERIFIED]",
                            rationale="Terminology and conceptual linkage across retrieved passages.",
                        )
                    )
                if ik := str(data.get("intermediate_knowledge") or "").strip():
                    items.append(
                        GeneratedContextItem(
                            kind="intermediate_knowledge",
                            content=ik,
                            provenance_tag="[GENERATED - UNVERIFIED]",
                            rationale="Structured synthesis roadmap connecting evidence to query facets.",
                        )
                    )
                if hypo := str(data.get("hypothetical_context") or "").strip():
                    items.append(
                        GeneratedContextItem(
                            kind="hypothetical_context",
                            content=hypo,
                            provenance_tag="[GENERATED - UNVERIFIED]",
                            rationale="Theoretical framing beyond explicit chunk text.",
                        )
                    )
        except Exception as exc:
            logger.warning(f"GenerativeContextProcessor failed ({exc}); keeping verified chunks only.")

        return items
