"""Retrieval-aware context constructor cleanly separating Verified Sources from Generated Context."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from genrag.core.models import GeneratedContextItem, RetrievedChunk, SourceCitation


@dataclass
class ConstructedContext:
    verified_prompt_block: str
    generated_prompt_block: str
    full_prompt_context: str
    citations: List[SourceCitation]


class RetrievalAwareContextBuilder:
    """Formats verified evidence and tagged generated scaffolding with zero source ambiguity."""

    def build(
        self,
        retrieved_chunks: List[RetrievedChunk],
        generated_items: List[GeneratedContextItem],
        *,
        max_parent_chars: int = 1200,
    ) -> ConstructedContext:
        citations: List[SourceCitation] = []
        verified_parts: List[str] = []

        for idx, rc in enumerate(retrieved_chunks, start=1):
            ch = rc.chunk
            loc_bits = [ch.source]
            if ch.page is not None:
                loc_bits.append(f"page {ch.page}")
            if ch.section_title:
                loc_bits.append(f"section '{ch.section_title}'")
            location = ", ".join(loc_bits)

            block = f"[{idx}] [VERIFIED SOURCE: {location}]\nExcerpt: {ch.text}"
            if rc.parent_text and rc.parent_text.strip() != ch.text.strip():
                parent_snippet = rc.parent_text.strip()[:max_parent_chars]
                block += f"\nSurrounding Section Context: {parent_snippet}"

            verified_parts.append(block)
            citations.append(
                SourceCitation(
                    index=idx,
                    chunk_id=ch.chunk_id,
                    source=ch.source,
                    page=ch.page,
                    section_title=ch.section_title,
                    score=round(float(rc.final_score), 4),
                    snippet=ch.text[:280] + ("..." if len(ch.text) > 280 else ""),
                    full_text=ch.text,
                    parent_text=rc.parent_text,
                    provenance="VERIFIED_SOURCE",
                )
            )

        verified_block = (
            "=== VERIFIED SOURCE DOCUMENTS (Cite ONLY these using [1], [2], ...) ===\n"
            + "\n\n".join(verified_parts)
            if verified_parts
            else "=== VERIFIED SOURCE DOCUMENTS ===\n(No verified study excerpts retrieved.)"
        )

        gen_parts: List[str] = []
        for g in generated_items:
            gen_parts.append(f"- {g.provenance_tag} ({g.kind}): {g.content}")

        generated_block = (
            "=== GENERATED INTERMEDIATE CONTEXT (UNVERIFIED — NEVER CITE AS [1]..[N]) ===\n"
            + "\n".join(gen_parts)
            if gen_parts
            else ""
        )

        full_context = verified_block if not generated_block else f"{verified_block}\n\n{generated_block}"
        return ConstructedContext(
            verified_prompt_block=verified_block,
            generated_prompt_block=generated_block,
            full_prompt_context=full_context,
            citations=citations,
        )
