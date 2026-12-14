"""Upgraded cited Quiz and Flashcard generators powered by GenRAG retrieval."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from genrag.core.logging import UsageTracker, get_logger
from genrag.core.models import QueryAnalysis, QueryIntent
from genrag.providers.llm import LLMProvider
from genrag.retrieval.engine import RetrievalEngine

logger = get_logger(__name__)


async def generate_study_quiz_async(
    *,
    room_code: str,
    retrieval_engine: RetrievalEngine,
    llm: LLMProvider,
    count: int = 5,
    tracker: Optional[UsageTracker] = None,
) -> List[Dict[str, Any]]:
    analysis = QueryAnalysis(
        original_query="fundamental principles concepts definitions mechanisms",
        rewritten_query="fundamental principles concepts definitions mechanisms",
        intent=QueryIntent.SUMMARIZATION,
    )
    chunks = await retrieval_engine.retrieve_and_rerank(
        room_code=room_code,
        analysis=analysis,
        retrieval_k=12,
        rerank_k=6,
        tracker=tracker,
    )
    if not chunks:
        return []

    context = "\n\n".join(
        f"[{i+1}] ({c.chunk.source}, page {c.chunk.page}): {c.chunk.text[:450]}"
        for i, c in enumerate(chunks)
    )
    prompt = f"""Based ONLY on these study excerpts, generate a {count}-question multiple-choice quiz.
Each item must have 4 options, 0-based correct_index, explanation citing [1]..[{len(chunks)}], and source filename.

Excerpts:
{context}

Respond ONLY with JSON object:
{{
  "questions": [
    {{
      "question": "...",
      "options": ["A", "B", "C", "D"],
      "correct_index": 0,
      "explanation": "Grounded explanation [1].",
      "source": "filename.pdf"
    }}
  ]
}}"""

    try:
        data = await llm.agenerate_json(
            [{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=1200,
            tracker=tracker,
            stage="study_quiz",
        )
        if isinstance(data, list):
            return data[:count]
        if isinstance(data, dict):
            items = data.get("questions") or data.get("quiz") or []
            return list(items)[:count]
    except Exception as exc:
        logger.warning(f"Quiz generation failed: {exc}")
    return []


async def generate_flashcards_async(
    *,
    room_code: str,
    retrieval_engine: RetrievalEngine,
    llm: LLMProvider,
    count: int = 6,
    tracker: Optional[UsageTracker] = None,
) -> List[Dict[str, str]]:
    analysis = QueryAnalysis(
        original_query="core terms definitions formulas theorems",
        rewritten_query="core terms definitions formulas theorems",
        intent=QueryIntent.SUMMARIZATION,
    )
    chunks = await retrieval_engine.retrieve_and_rerank(
        room_code=room_code,
        analysis=analysis,
        retrieval_k=12,
        rerank_k=6,
        tracker=tracker,
    )
    if not chunks:
        return []

    context = "\n\n".join(
        f"[{i+1}] ({c.chunk.source}, page {c.chunk.page}): {c.chunk.text[:450]}"
        for i, c in enumerate(chunks)
    )
    prompt = f"""Generate {count} concise spaced-repetition flashcards strictly grounded in these study excerpts.

Excerpts:
{context}

Respond ONLY with JSON object:
{{
  "flashcards": [
    {{
      "front": "Key Term or Question",
      "back": "Concise grounded definition [1]",
      "source": "filename.pdf"
    }}
  ]
}}"""

    try:
        data = await llm.agenerate_json(
            [{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=1000,
            tracker=tracker,
            stage="flashcards",
        )
        if isinstance(data, list):
            return data[:count]
        if isinstance(data, dict):
            items = data.get("flashcards") or data.get("cards") or []
            return list(items)[:count]
    except Exception as exc:
        logger.warning(f"Flashcard generation failed: {exc}")
    return []
