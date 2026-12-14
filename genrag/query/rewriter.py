"""Query rewriting, lexical expansion, multi-query generation, decomposition, and adaptive reformulation."""

from __future__ import annotations

import re
from typing import List, Optional

from genrag.core.logging import UsageTracker, get_logger
from genrag.core.models import QueryAnalysis
from genrag.providers.llm import LLMProvider

logger = get_logger(__name__)


class QueryRewriter:
    """Enhances queries with rewriting, synonym expansion, multi-query generation, and decomposition."""

    def __init__(self, llm: Optional[LLMProvider] = None):
        self.llm = llm

    @staticmethod
    def _heuristic_decompose(query: str) -> List[str]:
        parts = [p.strip(" ?.") for p in re.split(r"\?\s+|\band\s+how\b|\band\s+what\b|\bversus\b|\bvs\.?\b", query, flags=re.IGNORECASE) if p.strip()]
        if len(parts) > 1:
            return [p + "?" if not p.endswith("?") else p for p in parts[:4]]
        return [query]

    @staticmethod
    def _heuristic_multi_queries(query: str) -> List[str]:
        clean = query.strip().rstrip("?")
        return [
            query,
            f"definition and core principles of {clean}",
            f"detailed explanation and examples of {clean}",
        ]

    async def enrich_query(
        self,
        analysis: QueryAnalysis,
        *,
        num_multi_queries: int = 3,
        tracker: Optional[UsageTracker] = None,
    ) -> QueryAnalysis:
        base_query = analysis.rewritten_query or analysis.original_query
        if self.llm is None:
            sub_queries = (
                self._heuristic_decompose(base_query)
                if analysis.needs_decomposition
                else [base_query]
            )
            multi = self._heuristic_multi_queries(base_query)[:num_multi_queries]
            return analysis.model_copy(
                update={
                    "rewritten_query": base_query,
                    "sub_queries": sub_queries,
                    "multi_queries": multi,
                }
            )

        prompt = f"""Optimize this search query for hybrid dense + keyword retrieval over study materials.

Original Query: {analysis.original_query}
Initial Rewrite: {base_query}
Intent: {analysis.intent.value}
Needs Decomposition: {analysis.needs_decomposition}

Generate:
1. "rewritten_query": a crisp, unambiguous search query.
2. "expanded_terms": 3-6 key domain synonyms, acronyms, or related concepts.
3. "multi_queries": {num_multi_queries} diverse search formulations (lexical + conceptual perspectives).
4. "sub_queries": if Needs Decomposition is true, 2-4 atomic sub-questions needed to answer completely; otherwise [rewritten_query].

Respond ONLY with JSON."""

        try:
            data = await self.llm.agenerate_json(
                [
                    {"role": "system", "content": "You are an expert information retrieval query strategist."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=400,
                tracker=tracker,
                stage="query_generation",
            )
            if not isinstance(data, dict):
                raise ValueError("Non-dict JSON returned by query rewriter.")

            rewritten = str(data.get("rewritten_query") or base_query).strip()
            expanded = [str(t).strip() for t in (data.get("expanded_terms") or []) if str(t).strip()][:8]
            multi = [str(q).strip() for q in (data.get("multi_queries") or []) if str(q).strip()][:num_multi_queries]
            if rewritten not in multi:
                multi.insert(0, rewritten)
            multi = multi[:num_multi_queries]

            subs = [str(s).strip() for s in (data.get("sub_queries") or []) if str(s).strip()][:4]
            if not subs:
                subs = [rewritten]

            return analysis.model_copy(
                update={
                    "rewritten_query": rewritten,
                    "expanded_terms": expanded,
                    "multi_queries": multi,
                    "sub_queries": subs,
                }
            )
        except Exception as exc:
            logger.warning(f"LLM QueryRewriter failed ({exc}); using heuristic expansion.")
            return analysis.model_copy(
                update={
                    "rewritten_query": base_query,
                    "sub_queries": self._heuristic_decompose(base_query)
                    if analysis.needs_decomposition
                    else [base_query],
                    "multi_queries": self._heuristic_multi_queries(base_query)[:num_multi_queries],
                }
            )

    async def reformulate_for_gap(
        self,
        original_query: str,
        missing_aspects: str,
        previous_queries: List[str],
        tracker: Optional[UsageTracker] = None,
    ) -> List[str]:
        """Generates targeted reformulated queries when adaptive evaluation deems context insufficient."""
        if self.llm is None:
            return [f"{original_query} {missing_aspects}".strip()]

        prev_str = "; ".join(previous_queries[-5:])
        prompt = f"""Previous retrieval attempts did not gather enough evidence.
Original Question: {original_query}
Missing Evidence / Gap: {missing_aspects}
Previously Tried Queries: {prev_str}

Generate 2 new, distinct search queries targeting the missing concepts using alternative terminology.
Respond ONLY with JSON: {{"reformulated_queries": ["query 1", "query 2"]}}"""

        try:
            data = await self.llm.agenerate_json(
                [{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=200,
                tracker=tracker,
                stage="query_reformulation",
            )
            if isinstance(data, dict):
                out = [str(q).strip() for q in (data.get("reformulated_queries") or []) if str(q).strip()]
                if out:
                    return out[:3]
        except Exception as exc:
            logger.warning(f"Adaptive reformulation failed ({exc}); falling back.")

        return [f"{original_query} {missing_aspects}".strip()]
