"""
Document metadata extraction, document summarization, and LLM-assisted contextual enrichment.
"""

from __future__ import annotations

import asyncio
import re
from collections import Counter
from typing import List, Optional, Tuple

from genrag.core.logging import UsageTracker, get_logger
from genrag.core.models import ChunkLevel, ChunkNode, DocumentMetadata
from genrag.ingestion.parsers import ParsedDocument
from genrag.providers.llm import LLMProvider

logger = get_logger(__name__)

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have",
    "has", "had", "into", "about", "which", "when", "where", "what", "who", "how",
    "can", "will", "not", "but", "they", "their", "them", "these", "those", "also",
    "such", "more", "most", "other", "than", "then", "there", "here", "been", "being",
    "over", "under", "between", "through", "during", "each", "both", "all", "any",
    "one", "two", "three", "using", "used", "use", "based", "within", "only",
}


def extract_statistical_keywords(text: str, top_n: int = 8) -> List[str]:
    tokens = re.findall(r"\b[a-zA-Z][a-zA-Z0-9_-]{2,}\b", (text or "").lower())
    filtered = [t for t in tokens if t not in _STOPWORDS]
    counts = Counter(filtered)
    return [word for word, _ in counts.most_common(top_n)]


def heuristic_summary(text: str, max_sentences: int = 3) -> str:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", (text or "").strip()) if len(s.strip()) > 25]
    if not sentences:
        return (text or "").strip()[:320]
    return " ".join(sentences[:max_sentences])[:500]


class DocumentEnricher:
    """
    Extracts metadata & summaries at document level and produces contextual chunk representations
    (preserving raw `chunk.text` for faithful source citations while indexing `chunk.contextual_text`).
    """

    def __init__(
        self,
        llm: Optional[LLMProvider] = None,
        enable_llm_enrichment: bool = True,
        max_concurrency: int = 4,
    ):
        self.llm = llm
        self.enable_llm_enrichment = enable_llm_enrichment and (llm is not None)
        self.max_concurrency = max(max_concurrency, 1)

    async def enrich_document_metadata(
        self,
        parsed: ParsedDocument,
        doc_id: str,
        room_code: str,
        tracker: Optional[UsageTracker] = None,
    ) -> DocumentMetadata:
        full_text = parsed.full_text
        stat_keywords = extract_statistical_keywords(full_text, top_n=10)
        title = parsed.source.rsplit(".", 1)[0].replace("_", " ").replace("-", " ").title()
        summary = heuristic_summary(full_text)

        if self.enable_llm_enrichment and self.llm is not None:
            excerpt = full_text[:3500]
            prompt = (
                "Analyze this study document excerpt and extract structured metadata.\n"
                f"Filename: {parsed.source}\n\n"
                f"Excerpt:\n{excerpt}\n\n"
                'Respond ONLY with JSON: {"title": "...", "summary": "2-3 sentence summary", "keywords": ["kw1", "kw2", ...]}'
            )
            try:
                data = await self.llm.agenerate_json(
                    [{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=300,
                    tracker=tracker,
                    stage="ingestion",
                )
                if isinstance(data, dict):
                    title = str(data.get("title") or title)[:160]
                    summary = str(data.get("summary") or summary)[:600]
                    kws = data.get("keywords")
                    if isinstance(kws, list) and kws:
                        stat_keywords = [str(k).strip() for k in kws[:10] if str(k).strip()]
            except Exception as exc:
                logger.warning(f"LLM document summarization skipped for '{parsed.source}': {exc}")

        return DocumentMetadata(
            doc_id=doc_id,
            room_code=room_code,
            source=parsed.source,
            doc_type=parsed.doc_type,
            title=title,
            summary=summary,
            keywords=stat_keywords,
            page_count=max((p.page for p in parsed.pages if p.page is not None), default=None),
            content_hash=parsed.content_hash,
        )

    async def enrich_chunks(
        self,
        doc_meta: DocumentMetadata,
        chunks: List[ChunkNode],
        tracker: Optional[UsageTracker] = None,
    ) -> List[ChunkNode]:
        """Adds contextual prefixes and keywords to chunks; uses LLM enrichment when enabled."""
        sem = asyncio.Semaphore(self.max_concurrency)

        async def _enrich_one(chunk: ChunkNode) -> ChunkNode:
            kws = extract_statistical_keywords(chunk.text, top_n=6)
            header_parts = [f"Document: {doc_meta.title or chunk.source}"]
            if chunk.section_title:
                header_parts.append(f"Section: {chunk.section_title}")
            if chunk.page is not None:
                header_parts.append(f"Page: {chunk.page}")
            structural_prefix = "[" + " | ".join(header_parts) + "]"

            if (
                not self.enable_llm_enrichment
                or self.llm is None
                or chunk.level != ChunkLevel.CHILD
            ):
                return chunk.model_copy(
                    update={
                        "contextual_text": f"{structural_prefix} {chunk.text}",
                        "keywords": kws,
                    }
                )

            prompt = (
                "Provide a concise 1-sentence situational context explaining what this chunk covers "
                "within the document, and a 1-sentence atomic key takeaway.\n"
                f"Document Title: {doc_meta.title}\n"
                f"Document Summary: {doc_meta.summary}\n"
                f"Section: {chunk.section_title or 'N/A'}\n\n"
                f"Chunk:\n{chunk.text[:1200]}\n\n"
                'Respond ONLY with JSON: {"context": "...", "takeaway": "..."}'
            )
            async with sem:
                try:
                    res = await self.llm.agenerate_json(
                        [{"role": "user", "content": prompt}],
                        temperature=0.0,
                        max_tokens=160,
                        tracker=tracker,
                        stage="ingestion",
                    )
                    ctx = str(res.get("context", "")).strip() if isinstance(res, dict) else ""
                    takeaway = str(res.get("takeaway", "")).strip() if isinstance(res, dict) else ""
                    contextual_text = (
                        f"{structural_prefix} {ctx}\n{chunk.text}"
                        if ctx
                        else f"{structural_prefix} {chunk.text}"
                    )
                    return chunk.model_copy(
                        update={
                            "contextual_text": contextual_text,
                            "summary": takeaway or None,
                            "keywords": kws,
                        }
                    )
                except Exception as exc:
                    logger.debug(f"LLM chunk contextualization skipped ({exc}); using structural prefix.")
                    return chunk.model_copy(
                        update={
                            "contextual_text": f"{structural_prefix} {chunk.text}",
                            "keywords": kws,
                        }
                    )

        return list(await asyncio.gather(*[_enrich_one(c) for c in chunks]))
