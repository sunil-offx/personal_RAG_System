"""Seven modular GenRAG agents orchestrated by LangGraph."""

from __future__ import annotations

import time
from typing import Dict, List, Optional

from genrag.agents.state import GenRAGState
from genrag.core.models import (
    AgentTraceStep,
    QueryAnalysis,
    QueryIntent,
    RetrievedChunk,
)
from genrag.evaluation.self_eval import SelfEvaluator
from genrag.generation.generative_context import GenerativeContextProcessor
from genrag.generation.synthesizer import AnswerSynthesizer
from genrag.query.analyzer import QueryAnalyzer
from genrag.query.hyde import HyDEGenerator
from genrag.query.rewriter import QueryRewriter
from genrag.retrieval.engine import RetrievalEngine


def _append_trace(state: GenRAGState, agent: str, t0: float, summary: str) -> List[AgentTraceStep]:
    trace = list(state.get("agent_trace") or [])
    trace.append(
        AgentTraceStep(
            agent=agent,
            status="completed",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            summary=summary,
        )
    )
    return trace


class QueryAnalysisAgent:
    def __init__(self, analyzer: QueryAnalyzer):
        self.analyzer = analyzer

    async def __call__(self, state: GenRAGState) -> Dict:
        t0 = time.perf_counter()
        analysis = await self.analyzer.analyze(
            state["query"],
            room_topics=state.get("room_topics"),
            available_sources=state.get("available_sources"),
            conversation_summary=state.get("conversation_summary"),
            tracker=state.get("tracker"),
        )
        summary = (
            f"intent={analysis.intent.value}, complexity={analysis.complexity.value}, "
            f"needs_retrieval={analysis.needs_retrieval}"
        )
        return {
            "analysis": analysis,
            "pending_queries": [analysis.rewritten_query or analysis.original_query],
            "tried_queries": [analysis.rewritten_query or analysis.original_query],
            "iteration": 0,
            "reformulate_mode": False,
            "revision_count": 0,
            "agent_trace": _append_trace(state, "QueryAnalysisAgent", t0, summary),
        }


class QueryGenerationAgent:
    def __init__(self, rewriter: QueryRewriter, hyde: HyDEGenerator):
        self.rewriter = rewriter
        self.hyde = hyde

    async def __call__(self, state: GenRAGState) -> Dict:
        t0 = time.perf_counter()
        analysis = state["analysis"]
        assert analysis is not None
        tracker = state.get("tracker")

        if state.get("reformulate_mode"):
            assessment = state.get("retrieval_assessment")
            missing = assessment.missing_aspects if assessment else "broader terminology"
            tried = list(state.get("tried_queries") or [])
            reforms = await self.rewriter.reformulate_for_gap(
                analysis.original_query,
                missing_aspects=missing,
                previous_queries=tried,
                tracker=tracker,
            )
            new_tried = list(dict.fromkeys(tried + reforms))
            return {
                "pending_queries": reforms,
                "tried_queries": new_tried,
                "reformulate_mode": False,
                "agent_trace": _append_trace(
                    state,
                    "QueryGenerationAgent",
                    t0,
                    f"Adaptive reformulation produced {len(reforms)} gap-targeting queries",
                ),
            }

        enriched = await self.rewriter.enrich_query(analysis, num_multi_queries=3, tracker=tracker)
        if enriched.needs_hyde and not enriched.hyde_document:
            domain_hint = ", ".join(state.get("room_topics") or []) or None
            hyde_doc = await self.hyde.generate_hypothetical_document(
                enriched.rewritten_query or enriched.original_query,
                domain_hint=domain_hint,
                tracker=tracker,
            )
            enriched = enriched.model_copy(update={"hyde_document": hyde_doc})

        all_q = list(
            dict.fromkeys(
                [enriched.rewritten_query] + enriched.multi_queries + enriched.sub_queries
            )
        )
        return {
            "analysis": enriched,
            "pending_queries": all_q,
            "tried_queries": list(dict.fromkeys((state.get("tried_queries") or []) + all_q)),
            "agent_trace": _append_trace(
                state,
                "QueryGenerationAgent",
                t0,
                f"multi_queries={len(enriched.multi_queries)}, sub_queries={len(enriched.sub_queries)}, hyde={bool(enriched.hyde_document)}",
            ),
        }


class RetrievalAgent:
    def __init__(self, retrieval_engine: RetrievalEngine):
        self.engine = retrieval_engine

    async def __call__(self, state: GenRAGState) -> Dict:
        t0 = time.perf_counter()
        analysis = state["analysis"]
        assert analysis is not None
        iteration = int(state.get("iteration", 0)) + 1
        extra_q = state.get("pending_queries") or []

        new_hits = await self.engine.retrieve_candidates(
            room_code=state.get("room_code", "default"),
            analysis=analysis,
            mode=state.get("retrieval_mode", "hybrid"),
            extra_queries=extra_q,
            tracker=state.get("tracker"),
        )

        # Merge with prior pool keeping best score per chunk_id across adaptive iterations
        merged: Dict[str, RetrievedChunk] = {
            c.chunk.chunk_id: c for c in (state.get("candidate_pool") or [])
        }
        for hit in new_hits:
            cid = hit.chunk.chunk_id
            if cid not in merged or hit.final_score > merged[cid].final_score:
                merged[cid] = hit

        pool = sorted(merged.values(), key=lambda r: r.final_score, reverse=True)
        tracker = state.get("tracker")
        if tracker is not None:
            tracker.adaptive_iterations = iteration

        return {
            "iteration": iteration,
            "candidate_pool": pool,
            "eval_stage": "pre_generation",
            "agent_trace": _append_trace(
                state,
                "RetrievalAgent",
                t0,
                f"iter={iteration}, fetched={len(new_hits)}, total_unique_pool={len(pool)}",
            ),
        }


class RerankingAgent:
    def __init__(self, retrieval_engine: RetrievalEngine):
        self.engine = retrieval_engine

    async def __call__(self, state: GenRAGState) -> Dict:
        t0 = time.perf_counter()
        analysis = state["analysis"]
        assert analysis is not None
        pool = state.get("candidate_pool") or []
        primary_q = analysis.rewritten_query or analysis.original_query
        reranked = await self.engine.rerank(
            query=primary_q,
            candidates=pool,
            tracker=state.get("tracker"),
        )
        return {
            "reranked_chunks": reranked,
            "eval_stage": "pre_generation",
            "agent_trace": _append_trace(
                state,
                "RerankingAgent",
                t0,
                f"reranked_top={len(reranked)} from {len(pool)} candidates",
            ),
        }


class ContextGenerationAgent:
    def __init__(self, processor: GenerativeContextProcessor):
        self.processor = processor

    async def __call__(self, state: GenRAGState) -> Dict:
        t0 = time.perf_counter()
        analysis = state["analysis"]
        assert analysis is not None
        items = await self.processor.build_generative_context(
            query=state["query"],
            analysis=analysis,
            retrieved_chunks=state.get("reranked_chunks") or [],
            enable_generative_context=bool(state.get("enable_generative_context", True)),
            tracker=state.get("tracker"),
        )
        return {
            "generated_context": items,
            "agent_trace": _append_trace(
                state,
                "ContextGenerationAgent",
                t0,
                f"generated_items={len(items)} (all tagged [GENERATED - UNVERIFIED])",
            ),
        }


class AnswerGenerationAgent:
    def __init__(self, synthesizer: AnswerSynthesizer):
        self.synthesizer = synthesizer

    async def __call__(self, state: GenRAGState) -> Dict:
        t0 = time.perf_counter()
        analysis = state.get("analysis") or QueryAnalysis(original_query=state["query"])
        chunks = state.get("reranked_chunks") or []

        if state.get("force_abstain"):
            reason = state.get("abstention_reason") or "Insufficient verified study material evidence."
            abst_answer = self.synthesizer.build_abstention_answer(state["query"], reason, chunks)
            constructed = self.synthesizer.context_builder.build(chunks, [])
            return {
                "answer": abst_answer,
                "verified_sources": constructed.citations,
                "eval_stage": "post_generation",
                "agent_trace": _append_trace(
                    state, "AnswerGenerationAgent", t0, "Emitted explicit abstention response"
                ),
            }

        answer, constructed = await self.synthesizer.synthesize(
            query=state["query"],
            analysis=analysis,
            retrieved_chunks=chunks,
            generated_context=state.get("generated_context") or [],
            comparison_mode=bool(state.get("comparison_mode", False)),
            allow_supplemental_note=bool(state.get("allow_supplemental_note", False)),
            revision_feedback=state.get("revision_feedback"),
            tracker=state.get("tracker"),
        )
        return {
            "answer": answer,
            "verified_sources": constructed.citations,
            "eval_stage": "post_generation",
            "revision_feedback": None,
            "agent_trace": _append_trace(
                state,
                "AnswerGenerationAgent",
                t0,
                f"Synthesized answer with {len(constructed.citations)} verified citations",
            ),
        }


class EvaluationAgent:
    def __init__(self, evaluator: SelfEvaluator, synthesizer: AnswerSynthesizer):
        self.evaluator = evaluator
        self.synthesizer = synthesizer

    async def __call__(self, state: GenRAGState) -> Dict:
        t0 = time.perf_counter()
        analysis = state.get("analysis") or QueryAnalysis(original_query=state["query"])
        stage = state.get("eval_stage", "pre_generation")

        if stage == "pre_generation":
            chunks = state.get("reranked_chunks") or []
            assess = await self.evaluator.assess_retrieval_sufficiency(
                query=state["query"],
                analysis=analysis,
                chunks=chunks,
                tracker=state.get("tracker"),
            )
            iteration = int(state.get("iteration", 1))
            max_iter = int(state.get("max_iterations", 3))
            strict_abs = bool(state.get("strict_abstention", True))

            updates: Dict = {
                "retrieval_assessment": assess,
                "reranked_chunks": assess.kept_chunks or chunks,
            }
            if not assess.is_sufficient and iteration < max_iter:
                updates["reformulate_mode"] = True
                summary = (
                    f"pre_gen insufficient (score={assess.sufficiency_score:.2f}); "
                    f"triggering adaptive reformulation ({iteration}/{max_iter})"
                )
            elif not assess.is_sufficient and strict_abs and (
                not assess.kept_chunks or assess.sufficiency_score < (self.evaluator.min_sufficiency_score * 0.75)
            ):
                updates["force_abstain"] = True
                updates["abstention_reason"] = (
                    assess.missing_aspects or "Retrieved materials lack sufficient evidence."
                )
                summary = (
                    f"pre_gen insufficient at max_iterations ({iteration}/{max_iter}); abstaining"
                )
            else:
                summary = f"pre_gen sufficient={assess.is_sufficient} (score={assess.sufficiency_score:.2f})"

            updates["agent_trace"] = _append_trace(state, "EvaluationAgent", t0, summary)
            return updates

        # Post-generation evaluation
        chunks = state.get("reranked_chunks") or []
        report = await self.evaluator.evaluate_answer(
            query=state["query"],
            analysis=analysis,
            answer=state.get("answer", ""),
            chunks=chunks,
            assessment=state.get("retrieval_assessment"),
            tracker=state.get("tracker"),
        )

        revision_count = int(state.get("revision_count", 0))
        updates = {"eval_report": report}

        if report.should_abstain and not state.get("force_abstain"):
            if chunks and revision_count < 1 and analysis.intent != QueryIntent.DIRECT_CHAT:
                feedback_parts = []
                if report.unsupported_claims:
                    feedback_parts.append(
                        "Remove or strictly ground unsupported claims: "
                        + "; ".join(report.unsupported_claims[:3])
                    )
                if report.abstention_reason:
                    feedback_parts.append(report.abstention_reason)
                updates["revision_count"] = revision_count + 1
                updates["revision_feedback"] = " ".join(feedback_parts)
                summary = f"post_gen faith={report.faithfulness_score:.2f}; requesting 1 grounded revision"
            else:
                abst_text = self.synthesizer.build_abstention_answer(
                    state["query"],
                    report.abstention_reason or "Answer did not meet faithfulness threshold.",
                    chunks,
                )
                updates["answer"] = abst_text
                updates["force_abstain"] = True
                summary = f"post_gen abstained (faith={report.faithfulness_score:.2f}, conf={report.confidence_score:.2f})"
        else:
            summary = (
                f"post_gen passed (faith={report.faithfulness_score:.2f}, "
                f"conf={report.confidence_score:.2f}, abstain={report.should_abstain})"
            )

        updates["agent_trace"] = _append_trace(state, "EvaluationAgent", t0, summary)
        return updates
