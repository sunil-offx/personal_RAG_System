"""Hypothetical Document Embeddings (HyDE) generator for dense retrieval probing."""

from __future__ import annotations

from typing import Optional

from genrag.core.logging import UsageTracker, get_logger
from genrag.providers.llm import LLMProvider

logger = get_logger(__name__)


class HyDEGenerator:
    """
    Generates a concise hypothetical passage answering the query to bridge lexical gaps
    in dense embedding retrieval. Never treated as verified evidence.
    """

    def __init__(self, llm: Optional[LLMProvider] = None):
        self.llm = llm

    async def generate_hypothetical_document(
        self,
        query: str,
        *,
        domain_hint: Optional[str] = None,
        tracker: Optional[UsageTracker] = None,
    ) -> Optional[str]:
        if not query or not query.strip():
            return None
        if self.llm is None:
            return (
                f"Study passage explaining {query.strip()}: core definitions, key mechanisms, "
                "and theoretical relationships relevant to this concept."
            )

        domain_line = f"Subject Context: {domain_hint}\n" if domain_hint else ""
        prompt = (
            "Write a concise, textbook-style passage (1 concise paragraph, ~90-130 words) that directly "
            "answers the following study question using precise technical terminology. "
            "Do not include meta-commentary.\n"
            f"{domain_line}"
            f"Question: {query.strip()}"
        )
        try:
            res = await self.llm.agenerate(
                [
                    {"role": "system", "content": "You write concise academic reference paragraphs."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=220,
                tracker=tracker,
                stage="hyde",
            )
            return res.text.strip() or None
        except Exception as exc:
            logger.warning(f"HyDE generation failed ({exc}); skipping HyDE probe.")
            return None
