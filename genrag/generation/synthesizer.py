"""Evidence-based answer synthesizer with strict citation grounding, comparison mode, and abstention."""

from __future__ import annotations

from typing import List, Optional

from genrag.core.logging import UsageTracker, get_logger
from genrag.core.models import GeneratedContextItem, QueryAnalysis, QueryIntent, RetrievedChunk
from genrag.generation.context_builder import ConstructedContext, RetrievalAwareContextBuilder
from genrag.providers.llm import LLMProvider
from genrag.security.guardrails import sanitize_output

logger = get_logger(__name__)


class AnswerSynthesizer:
    """Generates final answers strictly anchored in verified citations or emits explicit abstention."""

    def __init__(self, llm: LLMProvider):
        self.llm = llm
        self.context_builder = RetrievalAwareContextBuilder()

    @staticmethod
    def build_abstention_answer(
        query: str,
        reason: str,
        retrieved_chunks: List[RetrievedChunk],
    ) -> str:
        if not retrieved_chunks:
            return (
                "### Insufficient Evidence in Study Materials\n\n"
                "I cannot answer this question reliably because no relevant evidence was found in the "
                f"uploaded study materials for this room.\n\n"
                f"**Reason:** {reason}\n\n"
                "Please upload notes covering this topic or rephrase your question with more specific terms."
            )

        sources_list = ", ".join(sorted({c.chunk.source for c in retrieved_chunks}))
        return (
            "### Insufficient Verified Evidence to Answer Completely\n\n"
            f"The retrieved excerpts from **{sources_list}** do not contain enough verified detail to "
            f"answer your question without speculating.\n\n"
            f"**Verification Detail:** {reason}\n\n"
            "Try asking specifically about the concepts covered in the cited snippets below, or upload "
            "additional reference material."
        )

    async def synthesize(
        self,
        *,
        query: str,
        analysis: QueryAnalysis,
        retrieved_chunks: List[RetrievedChunk],
        generated_context: List[GeneratedContextItem],
        comparison_mode: bool = False,
        allow_supplemental_note: bool = False,
        revision_feedback: Optional[str] = None,
        tracker: Optional[UsageTracker] = None,
    ) -> tuple[str, ConstructedContext]:
        constructed = self.context_builder.build(retrieved_chunks, generated_context)

        # Direct conversational chat (greetings/meta) bypasses citation requirements
        if analysis.intent == QueryIntent.DIRECT_CHAT and not retrieved_chunks:
            res = await self.llm.agenerate(
                [
                    {
                        "role": "system",
                        "content": (
                            "You are a helpful AI Study Assistant. Respond briefly and invite the student "
                            "to ask questions about their uploaded study materials."
                        ),
                    },
                    {"role": "user", "content": query},
                ],
                temperature=0.2,
                max_tokens=200,
                tracker=tracker,
                stage="generation",
            )
            return sanitize_output(res.text), constructed

        compare_block = ""
        if comparison_mode or analysis.intent == QueryIntent.MULTI_HOP_COMPARISON:
            compare_block = (
                "\nMULTI-DOCUMENT COMPARISON REQUIREMENTS:\n"
                "- Explicitly compare and contrast how different source documents address the topic.\n"
                "- Attribute each viewpoint to its document name and inline citation [i].\n"
                "- Highlight agreements, differences, or complementary details."
            )

        supplement_rule = (
            "- If verified sources leave a minor background gap and GENERATED INTERMEDIATE CONTEXT helps clarify, "
            "you may include a separate section titled '**Unverified Background Context (AI-Generated)**' "
            "clearly distinguishing it from cited facts."
            if allow_supplemental_note
            else "- Do NOT introduce facts outside the VERIFIED SOURCE DOCUMENTS. If something is missing, explicitly state what is not covered in the materials."
        )

        revision_block = (
            f"\n\nREVISION INSTRUCTION (Fix these verification issues):\n{revision_feedback}"
            if revision_feedback
            else ""
        )

        system_prompt = (
            "You are a rigorous, helpful Study Material AI Tutor.\n"
            "STRICT GROUNDING & CITATION RULES:\n"
            "1. Base every factual claim on VERIFIED SOURCE DOCUMENTS and cite inline immediately using [1], [2], etc.\n"
            "2. NEVER attach [1], [2], ... citations to GENERATED INTERMEDIATE CONTEXT.\n"
            f"3. {supplement_rule}\n"
            "4. Format clearly in Markdown with concise headings and bullet points."
            f"{compare_block}{revision_block}"
        )

        user_prompt = (
            f"{constructed.full_prompt_context}\n\n"
            f"Question: {query}\n\n"
            "Provide a clear, well-structured, strictly cited answer."
        )

        res = await self.llm.agenerate(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=1100,
            tracker=tracker,
            stage="generation",
        )
        return sanitize_output(res.text), constructed
