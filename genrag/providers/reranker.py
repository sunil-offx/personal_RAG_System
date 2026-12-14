"""Cross-encoder reranker with singleton model caching and graceful lexical fallback."""

from __future__ import annotations

import asyncio
import math
import re
import threading
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

from genrag.core.config import GenRAGSettings, get_settings
from genrag.core.logging import get_logger
from genrag.core.models import RetrievedChunk

logger = get_logger(__name__)

_RERANKER_LOCK = threading.Lock()
_CE_MODELS: Dict[str, object] = {}


class RerankerProvider(ABC):
    @abstractmethod
    def rerank(
        self, query: str, candidates: List[RetrievedChunk], top_k: int = 6
    ) -> List[RetrievedChunk]:
        raise NotImplementedError

    async def arerank(
        self, query: str, candidates: List[RetrievedChunk], top_k: int = 6
    ) -> List[RetrievedChunk]:
        return await asyncio.to_thread(self.rerank, query, candidates, top_k)


class LexicalFallbackReranker(RerankerProvider):
    """Lightweight deterministic fallback scorer combining exact term overlap and prior score."""

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return set(re.findall(r"\w+", text.lower()))

    def rerank(
        self, query: str, candidates: List[RetrievedChunk], top_k: int = 6
    ) -> List[RetrievedChunk]:
        if not candidates:
            return []
        q_tokens = self._tokens(query)
        scored: List[RetrievedChunk] = []
        for item in candidates:
            doc_text = item.parent_text or item.chunk.searchable_text
            d_tokens = self._tokens(doc_text)
            overlap = len(q_tokens & d_tokens) / max(len(q_tokens), 1)
            combined = 0.55 * overlap + 0.45 * min(max(item.final_score, 0.0), 1.0)
            scored.append(
                item.model_copy(
                    update={"rerank_score": round(float(combined), 4), "final_score": round(float(combined), 4)}
                )
            )
        scored.sort(key=lambda c: c.final_score, reverse=True)
        return scored[:top_k]


class CrossEncoderReranker(RerankerProvider):
    """Cross-encoder neural reranker cached as a thread-safe singleton."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._fallback = LexicalFallbackReranker()

    def _get_model(self):
        from sentence_transformers import CrossEncoder

        with _RERANKER_LOCK:
            if self.model_name not in _CE_MODELS:
                logger.info(f"Loading CrossEncoder singleton: {self.model_name}")
                try:
                    _CE_MODELS[self.model_name] = CrossEncoder(
                        self.model_name, local_files_only=True
                    )
                except Exception:
                    _CE_MODELS[self.model_name] = CrossEncoder(self.model_name)
            return _CE_MODELS[self.model_name]

    @staticmethod
    def _sigmoid(x: float) -> float:
        try:
            return 1.0 / (1.0 + math.exp(-max(min(x, 20.0), -20.0)))
        except OverflowError:
            return 0.0

    def rerank(
        self, query: str, candidates: List[RetrievedChunk], top_k: int = 6
    ) -> List[RetrievedChunk]:
        if not candidates:
            return []
        try:
            model = self._get_model()
            pairs = [(query, c.chunk.searchable_text[:1500]) for c in candidates]
            raw_scores = model.predict(pairs)
            updated: List[RetrievedChunk] = []
            for item, raw in zip(candidates, raw_scores):
                norm_score = self._sigmoid(float(raw))
                # Blend normalized cross-encoder score with retrieval prior so ties preserve rank stability
                final = 0.80 * norm_score + 0.20 * min(max(item.final_score, 0.0), 1.0)
                updated.append(
                    item.model_copy(
                        update={
                            "rerank_score": round(norm_score, 4),
                            "final_score": round(final, 4),
                        }
                    )
                )
            updated.sort(key=lambda c: c.final_score, reverse=True)
            return updated[:top_k]
        except Exception as exc:
            logger.warning(f"CrossEncoder unavailable ({exc}); using lexical fallback reranker.")
            return self._fallback.rerank(query, candidates, top_k=top_k)


def create_reranker(settings: Optional[GenRAGSettings] = None) -> RerankerProvider:
    cfg = settings or get_settings()
    if cfg.reranker_enabled:
        return CrossEncoderReranker(model_name=cfg.reranker_model)
    return LexicalFallbackReranker()
