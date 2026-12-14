"""
Self-Evaluation & Hallucination Control Engine:
- Pre-generation retrieval relevance & context sufficiency check (for adaptive loop routing)
- Post-generation claim-level faithfulness evaluation
- Citation index & claim-support validation
- Unsupported-claim detection
- Confidence estimation & abstention gate
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from genrag.core.logging import UsageTracker, get_logger
from genrag.core.models import (
    CitationCheck,
    QueryAnalysis,
    QueryIntent,
    RetrievedChunk,
    SelfEvalReport,
)
from genrag.providers.embeddings import EmbeddingProvider
from genrag.providers.llm import LLMProvider

logger = get_logger(__name__)

_CITATION_RE = re.compile(r"\[(\d+)\]")


@dataclass
class RetrievalAssessment:
    relevance_score: float
    sufficiency_score: float
    is_sufficient: bool
    kept_chunks: List[RetrievedChunk] = field(default_factory=list)
    missing_aspects: str = ""
    reasoning: str = ""


def _split_sentences(text: str) -> List[str]:
    clean = re.sub(r"\*\*Unverified Background Context.*$", "", text, flags=re.DOTALL | re.IGNORECASE)
    sents = re.split(r"(?<=[.!?])\s+|\n+", clean.strip())
    out: List[str] = []
    for s in sents:
        stripped = s.strip().lstrip("-*#> ").strip()
        if len(stripped) >= 15 and not stripped.startswith("###"):
            out.append(stripped)
    return out


class SelfEvaluator:
    """Evaluates retrieval sufficiency and post-generation faithfulness, citations, and abstention."""

    def __init__(
        self,
        *,
        llm: Optional[LLMProvider] = None,
        embedder: Optional[EmbeddingProvider] = None,
        min_sufficiency_score: float = 0.60,
        min_faithfulness_score: float = 0.65,
        strict_abstention: bool = True,
    ):
        self.llm = llm
        self.embedder = embedder
        self.min_sufficiency_score = min_sufficiency_score
        self.min_faithfulness_score = min_faithfulness_score
        self.strict_abstention = strict_abstention

    def _empirical_chunk_similarity(self, query: str, chunks: List[RetrievedChunk]) -> List[float]:
        if not chunks:
            return []
        if self.embedder is not None:
            q_vec = self.embedder.embed_query(query)
            c_vecs = self.embedder.embed_texts([c.chunk.text for c in chunks])
            sims = np.dot(c_vecs, q_vec)
            return [max(float(s), 0.0) for s in sims]
        q_words = set(re.findall(r"[a-z0-9]+", query.lower()))
        scores = []
        for c in chunks:
            d_words = set(re.findall(r"[a-z0-9]+", c.chunk.text.lower()))
            scores.append(len(q_words & d_words) / max(len(q_words), 1))
        return scores

    async def assess_retrieval_sufficiency(
        self,
        *,
        query: str,
        analysis: QueryAnalysis,
        chunks: List[RetrievedChunk],
        tracker: Optional[UsageTracker] = None,
    ) -> RetrievalAssessment:
        if not chunks:
            return RetrievalAssessment(
                relevance_score=0.0,
                sufficiency_score=0.0,
                is_sufficient=False,
                kept_chunks=[],
                missing_aspects="No candidate chunks retrieved for this query.",
                reasoning="Empty retrieval result.",
            )

        emp_sims = self._empirical_chunk_similarity(query, chunks)
        avg_top_score = float(np.mean(sorted([c.final_score for c in chunks], reverse=True)[:3]))
        avg_emp = float(np.mean(sorted(emp_sims, reverse=True)[:3])) if emp_sims else 0.0
        base_rel = min(max(0.55 * avg_top_score + 0.45 * avg_emp, 0.0), 1.0)

        if self.llm is None:
            kept = [c for c, s in zip(chunks, emp_sims) if s >= 0.12 or c.final_score >= 0.25] or chunks[:3]
            sufficient = base_rel >= self.min_sufficiency_score and len(kept) > 0
            return RetrievalAssessment(
                relevance_score=round(base_rel, 3),
                sufficiency_score=round(base_rel, 3),
                is_sufficient=sufficient,
                kept_chunks=kept,
                missing_aspects="" if sufficient else "Key terms or sub-questions lack strong overlap.",
                reasoning="Empirical embedding/reranker sufficiency check.",
            )

        excerpts = "\n\n".join(
            f"[{i+1}] ({c.chunk.source}, p.{c.chunk.page}): {c.chunk.text[:380]}"
            for i, c in enumerate(chunks[:8])
        )
        sub_qs = "; ".join(analysis.sub_queries) if analysis.sub_queries else query
        prompt = f"""Evaluate whether the retrieved study excerpts are relevant and sufficient to answer the question accurately.

Question: {query}
Sub-questions to cover: {sub_qs}

Retrieved Excerpts:
{excerpts}

Respond ONLY with JSON:
{{
  "relevant_indices": [1, 2],
  "relevance_score": 0.0,
  "sufficiency_score": 0.0,
  "is_sufficient": true,
  "missing_aspects": "what is missing if insufficient, else empty string",
  "reasoning": "brief justification"
}}"""

        try:
            data = await self.llm.agenerate_json(
                [
                    {"role": "system", "content": "You are a strict retrieval sufficiency judge."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=300,
                tracker=tracker,
                stage="evaluation",
            )
            if not isinstance(data, dict):
                raise ValueError("Invalid sufficiency JSON.")

            rel_idxs = [
                int(i)
                for i in (data.get("relevant_indices") or [])
                if isinstance(i, int) and 1 <= i <= len(chunks)
            ]
            kept = [chunks[i - 1] for i in rel_idxs] if rel_idxs else list(chunks)
            rel_score = min(max(float(data.get("relevance_score", base_rel)), 0.0), 1.0)
            suff_score = min(max(float(data.get("sufficiency_score", rel_score)), 0.0), 1.0)
            is_suff = bool(data.get("is_sufficient", suff_score >= self.min_sufficiency_score))
            if suff_score < self.min_sufficiency_score:
                is_suff = False

            return RetrievalAssessment(
                relevance_score=round(rel_score, 3),
                sufficiency_score=round(suff_score, 3),
                is_sufficient=is_suff,
                kept_chunks=kept,
                missing_aspects=str(data.get("missing_aspects") or "").strip(),
                reasoning=str(data.get("reasoning") or "").strip(),
            )
        except Exception as exc:
            logger.warning(f"LLM sufficiency check failed ({exc}); using empirical score.")
            sufficient = base_rel >= self.min_sufficiency_score
            return RetrievalAssessment(
                relevance_score=round(base_rel, 3),
                sufficiency_score=round(base_rel, 3),
                is_sufficient=sufficient,
                kept_chunks=chunks,
                missing_aspects="" if sufficient else "Retrieval similarity below sufficiency threshold.",
                reasoning=f"Fallback empirical sufficiency check ({exc}).",
            )

    def validate_citations(
        self, answer: str, chunks: List[RetrievedChunk]
    ) -> Tuple[List[CitationCheck], float, List[str]]:
        """
        Validates every [i] citation in `answer` against retrieved chunks.
        Returns (citation_checks, valid_citation_ratio, invalid_citation_notes).
        """
        sentences = _split_sentences(answer)
        cited_sentences: Dict[int, List[str]] = {}
        invalid_notes: List[str] = []

        for sent in sentences:
            indices = [int(m) for m in _CITATION_RE.findall(sent)]
            for idx in indices:
                if idx < 1 or idx > len(chunks):
                    invalid_notes.append(f"Out-of-range citation [{idx}] in: '{sent[:90]}'")
                else:
                    cited_sentences.setdefault(idx, []).append(sent)

        if not cited_sentences and not invalid_notes:
            return [], (1.0 if not chunks else 0.0), []

        checks: List[CitationCheck] = []
        supported_count = 0

        for idx, sents in sorted(cited_sentences.items()):
            chunk = chunks[idx - 1]
            support_text = f"{chunk.chunk.text}\n{chunk.parent_text or ''}"
            if self.embedder is not None:
                c_vec = self.embedder.embed_query(support_text)
                s_vecs = self.embedder.embed_texts(sents)
                sims = [float(np.dot(sv, c_vec)) for sv in s_vecs]
                avg_sim = float(np.mean(sims)) if sims else 0.0
                is_supported = avg_sim >= 0.30
            else:
                c_words = set(re.findall(r"[a-z0-9]+", support_text.lower()))
                overlaps = []
                for s in sents:
                    sw = set(re.findall(r"[a-z0-9]+", s.lower()))
                    overlaps.append(len(sw & c_words) / max(len(sw), 1))
                avg_sim = float(np.mean(overlaps)) if overlaps else 0.0
                is_supported = avg_sim >= 0.15

            if is_supported:
                supported_count += 1
            else:
                invalid_notes.append(
                    f"Citation [{idx}] ({chunk.chunk.source}) weakly aligned with claim (score={avg_sim:.2f})."
                )

            checks.append(
                CitationCheck(
                    citation_index=idx,
                    source=chunk.chunk.source,
                    page=chunk.chunk.page,
                    chunk_id=chunk.chunk.chunk_id,
                    cited_claims=sents,
                    supported=is_supported,
                    support_score=round(avg_sim, 3),
                    reason="Verified against chunk content." if is_supported else "Low semantic alignment with cited chunk.",
                )
            )

        total_refs = len(checks) + len([n for n in invalid_notes if n.startswith("Out-of-range")])
        valid_ratio = (supported_count / total_refs) if total_refs > 0 else 0.0
        return checks, round(valid_ratio, 3), invalid_notes

    async def evaluate_answer(
        self,
        *,
        query: str,
        analysis: QueryAnalysis,
        answer: str,
        chunks: List[RetrievedChunk],
        assessment: Optional[RetrievalAssessment] = None,
        tracker: Optional[UsageTracker] = None,
    ) -> SelfEvalReport:
        if analysis.intent == QueryIntent.DIRECT_CHAT and not chunks:
            return SelfEvalReport(
                retrieval_relevance_score=1.0,
                context_sufficiency_score=1.0,
                is_sufficient=True,
                faithfulness_score=1.0,
                answer_relevance_score=1.0,
                confidence_score=1.0,
                should_abstain=False,
                evaluation_notes="Direct conversational intent; retrieval skipped by router.",
            )

        if not chunks:
            return SelfEvalReport(
                retrieval_relevance_score=0.0,
                context_sufficiency_score=0.0,
                is_sufficient=False,
                faithfulness_score=0.0,
                answer_relevance_score=0.0,
                unsupported_claims=["No verified source documents retrieved."],
                confidence_score=0.0,
                should_abstain=self.strict_abstention,
                abstention_reason="No relevant study material excerpts were found.",
                evaluation_notes="Zero retrieved chunks.",
            )

        cit_checks, cit_ratio, cit_notes = self.validate_citations(answer, chunks)
        rel_score = assessment.relevance_score if assessment else 0.65
        suff_score = assessment.sufficiency_score if assessment else 0.65
        is_suff = assessment.is_sufficient if assessment else True

        # Empirical grounding signal via embeddings/lexical overlap (never hardcoded)
        sentences = _split_sentences(answer)
        emp_faith = 0.0
        emp_unsupported: List[str] = []
        if sentences:
            if self.embedder is not None:
                c_vecs = self.embedder.embed_texts([c.parent_text or c.chunk.text for c in chunks])
                s_vecs = self.embedder.embed_texts(sentences)
                sim_mat = np.dot(s_vecs, c_vecs.T)
                max_sims = np.max(sim_mat, axis=1)
                supported_flags = [float(ms) >= 0.35 for ms in max_sims]
                emp_faith = sum(1 for f in supported_flags if f) / len(sentences)
                emp_unsupported = [s for s, f in zip(sentences, supported_flags) if not f]
            else:
                ctx_words = set(re.findall(r"[a-z0-9]+", " ".join(c.chunk.text for c in chunks).lower()))
                supported_flags = []
                for s in sentences:
                    sw = [w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 3]
                    cov = sum(1 for w in sw if w in ctx_words) / max(len(sw), 1)
                    supported_flags.append(cov >= 0.35)
                emp_faith = sum(1 for f in supported_flags if f) / len(sentences)
                emp_unsupported = [s for s, f in zip(sentences, supported_flags) if not f]

        faith_score = emp_faith
        ans_rel_score = 1.0 if len(answer.strip()) > 10 else 0.0
        unsupported_claims = list(emp_unsupported)
        notes: List[str] = list(cit_notes)

        if self.llm is not None:
            context_text = "\n\n".join(
                f"[{i+1}] ({c.chunk.source}): {c.parent_text or c.chunk.text}"
                for i, c in enumerate(chunks[:6])
            )[:3500]
            prompt = f"""Verify factual faithfulness, unsupported claims, and answer relevance.

Question: {query}

Verified Sources:
{context_text}

Candidate Answer:
{answer[:2500]}

Respond ONLY with JSON:
{{
  "faithfulness_score": 0.0,
  "answer_relevance_score": 0.0,
  "unsupported_claims": ["list any factual claim in answer not supported by Verified Sources"],
  "notes": "short evaluation explanation"
}}"""
            try:
                data = await self.llm.agenerate_json(
                    [
                        {"role": "system", "content": "You are a strict hallucination & citation auditor."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.0,
                    max_tokens=360,
                    tracker=tracker,
                    stage="evaluation",
                )
                if isinstance(data, dict):
                    llm_faith = min(max(float(data.get("faithfulness_score", emp_faith)), 0.0), 1.0)
                    # Combine LLM judge with empirical overlap check for robustness
                    faith_score = round(0.75 * llm_faith + 0.25 * emp_faith, 3)
                    ans_rel_score = min(max(float(data.get("answer_relevance_score", 0.8)), 0.0), 1.0)
                    llm_unsup = [str(u).strip() for u in (data.get("unsupported_claims") or []) if str(u).strip()]
                    unsupported_claims = llm_unsup
                    if data.get("notes"):
                        notes.append(str(data["notes"]).strip())
            except Exception as exc:
                notes.append(f"LLM faithfulness audit fallback to empirical check ({exc}).")

        confidence = round(
            min(
                max(
                    0.35 * faith_score
                    + 0.25 * suff_score
                    + 0.20 * rel_score
                    + 0.20 * cit_ratio,
                    0.0,
                ),
                1.0,
            ),
            3,
        )

        abstention_reasons: List[str] = []
        if not is_suff and suff_score < (self.min_sufficiency_score * 0.75):
            abstention_reasons.append(
                f"Retrieved context sufficiency ({suff_score:.2f}) is too low to answer safely."
            )
        if faith_score < self.min_faithfulness_score and (unsupported_claims or len(cit_checks) == 0):
            abstention_reasons.append(
                f"Faithfulness score ({faith_score:.2f}) fell below threshold ({self.min_faithfulness_score:.2f})."
            )

        should_abstain = bool(self.strict_abstention and abstention_reasons)

        return SelfEvalReport(
            retrieval_relevance_score=round(rel_score, 3),
            context_sufficiency_score=round(suff_score, 3),
            is_sufficient=is_suff,
            faithfulness_score=round(faith_score, 3),
            answer_relevance_score=round(ans_rel_score, 3),
            unsupported_claims=unsupported_claims,
            citation_checks=cit_checks,
            confidence_score=confidence,
            should_abstain=should_abstain,
            abstention_reason="; ".join(abstention_reasons) if abstention_reasons else None,
            evaluation_notes=" | ".join(notes) if notes else "Verified.",
        )
