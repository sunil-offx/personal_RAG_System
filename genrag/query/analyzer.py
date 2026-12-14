"""LLM-based query understanding, intent classification, complexity scoring, and filter extraction."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from genrag.core.logging import UsageTracker, get_logger
from genrag.core.models import QueryAnalysis, QueryComplexity, QueryIntent
from genrag.providers.llm import LLMProvider

logger = get_logger(__name__)

_GREETING_RE = re.compile(
    r"^\s*(hi|hello|hey|good\s+(morning|afternoon|evening)|thanks|thank\s+you|bye|how\s+are\s+you)[!?. ]*$",
    re.IGNORECASE,
)


def _heuristic_analyze(query: str, available_sources: Optional[List[str]] = None) -> QueryAnalysis:
    q = (query or "").strip()
    if _GREETING_RE.match(q):
        return QueryAnalysis(
            original_query=q,
            intent=QueryIntent.DIRECT_CHAT,
            complexity=QueryComplexity.SIMPLE,
            needs_retrieval=False,
            needs_decomposition=False,
            needs_hyde=False,
            rewritten_query=q,
            reasoning="Detected conversational greeting or acknowledgment.",
        )

    filters: Dict[str, Any] = {}
    page_match = re.search(r"\bpage\s+(\d+)\b", q, re.IGNORECASE)
    if page_match:
        filters["page"] = int(page_match.group(1))

    if available_sources:
        q_low = q.lower()
        matched_sources = [s for s in available_sources if s.lower() in q_low or s.rsplit(".", 1)[0].lower() in q_low]
        if matched_sources:
            filters["source"] = matched_sources[0] if len(matched_sources) == 1 else matched_sources

    is_compare = bool(re.search(r"\b(compare|contrast|difference|versus|vs\.?|both)\b", q, re.IGNORECASE))
    is_summary = bool(re.search(r"\b(summarize|summary|overview|key\s+points)\b", q, re.IGNORECASE))
    has_multi_part = (" and " in q.lower() and len(q.split()) > 10) or q.count("?") > 1

    if is_compare:
        intent = QueryIntent.MULTI_HOP_COMPARISON
        complexity = QueryComplexity.COMPLEX
    elif is_summary:
        intent = QueryIntent.SUMMARIZATION
        complexity = QueryComplexity.MODERATE
    elif has_multi_part or len(q.split()) > 18:
        intent = QueryIntent.ANALYTICAL_SYNTHESIS
        complexity = QueryComplexity.COMPLEX
    else:
        intent = QueryIntent.FACTUAL_LOOKUP
        complexity = QueryComplexity.SIMPLE

    return QueryAnalysis(
        original_query=q,
        intent=intent,
        complexity=complexity,
        needs_retrieval=True,
        needs_decomposition=(complexity == QueryComplexity.COMPLEX),
        needs_hyde=(intent in (QueryIntent.ANALYTICAL_SYNTHESIS, QueryIntent.MULTI_HOP_COMPARISON)),
        rewritten_query=q,
        metadata_filters=filters,
        reasoning="Heuristic query analysis fallback.",
    )


class QueryAnalyzer:
    """Analyzes user queries for intent, complexity, retrieval routing, and metadata filters."""

    def __init__(self, llm: Optional[LLMProvider] = None):
        self.llm = llm

    async def analyze(
        self,
        query: str,
        *,
        room_topics: Optional[List[str]] = None,
        available_sources: Optional[List[str]] = None,
        conversation_summary: Optional[str] = None,
        tracker: Optional[UsageTracker] = None,
    ) -> QueryAnalysis:
        baseline = _heuristic_analyze(query, available_sources=available_sources)
        if self.llm is None or baseline.intent == QueryIntent.DIRECT_CHAT:
            return baseline

        sources_str = ", ".join(available_sources or []) or "N/A"
        topics_str = ", ".join(room_topics or []) or "N/A"
        conv_str = conversation_summary or "None"

        prompt = f"""Analyze the user's question for a study-material RAG system.

Available room sources: {sources_str}
Room topics: {topics_str}
Recent conversation context: {conv_str}
User question: {query}

Classify:
- intent: one of ["direct_chat", "factual_lookup", "analytical_synthesis", "multi_hop_comparison", "summarization", "out_of_scope"]
- complexity: one of ["simple", "moderate", "complex"]
- needs_retrieval: boolean (false only for greetings/chit-chat or purely meta questions)
- needs_decomposition: boolean (true if question has multiple distinct sub-questions or multi-hop comparison)
- needs_hyde: boolean (true if conceptual/abstract question benefits from hypothetical passage retrieval)
- rewritten_query: clarified standalone search query resolving pronouns
- metadata_filters: optional object with any detected filters from ["source", "page", "section_title"]
- reasoning: 1 short sentence explaining routing decision.

Respond ONLY with JSON."""

        try:
            data = await self.llm.agenerate_json(
                [
                    {"role": "system", "content": "You are a precise RAG query routing analyzer."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=320,
                tracker=tracker,
                stage="query_analysis",
            )
            if not isinstance(data, dict):
                return baseline

            intent_val = str(data.get("intent", baseline.intent.value))
            try:
                intent = QueryIntent(intent_val)
            except ValueError:
                intent = baseline.intent

            comp_val = str(data.get("complexity", baseline.complexity.value))
            try:
                complexity = QueryComplexity(comp_val)
            except ValueError:
                complexity = baseline.complexity

            raw_filters = data.get("metadata_filters")
            filters: Dict[str, Any] = dict(baseline.metadata_filters)
            if isinstance(raw_filters, dict):
                for key in ("source", "page", "section_title", "doc_type"):
                    val = raw_filters.get(key)
                    if val not in (None, "", []):
                        filters[key] = val

            rewritten = str(data.get("rewritten_query") or query).strip()
            return QueryAnalysis(
                original_query=query,
                intent=intent,
                complexity=complexity,
                needs_retrieval=bool(data.get("needs_retrieval", intent != QueryIntent.DIRECT_CHAT)),
                needs_decomposition=bool(data.get("needs_decomposition", complexity == QueryComplexity.COMPLEX)),
                needs_hyde=bool(data.get("needs_hyde", baseline.needs_hyde)),
                rewritten_query=rewritten,
                metadata_filters=filters,
                reasoning=str(data.get("reasoning", "")).strip(),
            )
        except Exception as exc:
            logger.warning(f"LLM QueryAnalyzer failed ({exc}); using heuristic analysis.")
            return baseline
