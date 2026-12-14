"""Compiled LangGraph StateGraph with conditional routing & GenRAGOrchestrator."""

from __future__ import annotations

from typing import List, Optional

from langgraph.graph import END, START, StateGraph

from genrag.agents.nodes import (
    AnswerGenerationAgent,
    ContextGenerationAgent,
    EvaluationAgent,
    QueryAnalysisAgent,
    QueryGenerationAgent,
    RerankingAgent,
    RetrievalAgent,
)
from genrag.agents.state import GenRAGState
from genrag.core.cache import CacheBackend, get_cache, make_cache_key
from genrag.core.config import GenRAGSettings, get_settings
from genrag.core.logging import UsageTracker, get_logger
from genrag.core.models import (
    GenRAGResponse,
    QueryAnalysis,
    QueryComplexity,
    QueryIntent,
    SelfEvalReport,
)
from genrag.evaluation.self_eval import SelfEvaluator
from genrag.generation.generative_context import GenerativeContextProcessor
from genrag.generation.synthesizer import AnswerSynthesizer
from genrag.providers.embeddings import EmbeddingProvider, create_embedding_provider
from genrag.providers.llm import LLMProvider, create_llm_provider
from genrag.providers.reranker import RerankerProvider, create_reranker
from genrag.query.analyzer import QueryAnalyzer
from genrag.query.hyde import HyDEGenerator
from genrag.query.rewriter import QueryRewriter
from genrag.retrieval.engine import RetrievalEngine
from genrag.security.guardrails import check_prompt_injection
from genrag.core.exceptions import SecurityGuardrailError
from genrag.storage.vector_store import VectorStore, create_vector_store

logger = get_logger(__name__)


def build_genrag_graph(
    *,
    query_analysis_agent: QueryAnalysisAgent,
    query_generation_agent: QueryGenerationAgent,
    retrieval_agent: RetrievalAgent,
    reranking_agent: RerankingAgent,
    context_generation_agent: ContextGenerationAgent,
    evaluation_agent: EvaluationAgent,
    answer_generation_agent: AnswerGenerationAgent,
):
    """Builds and compiles the conditional multi-agent GenRAG LangGraph workflow."""

    builder = StateGraph(GenRAGState)

    builder.add_node("query_analysis", query_analysis_agent)
    builder.add_node("query_generation", query_generation_agent)
    builder.add_node("retrieval", retrieval_agent)
    builder.add_node("reranking", reranking_agent)
    builder.add_node("context_generation", context_generation_agent)
    builder.add_node("evaluation", evaluation_agent)
    builder.add_node("answer_generation", answer_generation_agent)

    builder.add_edge(START, "query_analysis")

    def _route_after_analysis(state: GenRAGState) -> str:
        analysis = state.get("analysis")
        if analysis is None or not analysis.needs_retrieval:
            return "answer_generation"
        if (
            analysis.complexity == QueryComplexity.SIMPLE
            and not analysis.needs_decomposition
            and not analysis.needs_hyde
        ):
            return "retrieval"
        return "query_generation"

    builder.add_conditional_edges(
        "query_analysis",
        _route_after_analysis,
        {
            "answer_generation": "answer_generation",
            "retrieval": "retrieval",
            "query_generation": "query_generation",
        },
    )

    builder.add_edge("query_generation", "retrieval")
    builder.add_edge("retrieval", "reranking")
    builder.add_edge("reranking", "evaluation")

    def _route_after_evaluation(state: GenRAGState) -> str:
        stage = state.get("eval_stage", "pre_generation")
        if stage == "pre_generation":
            if state.get("reformulate_mode"):
                return "query_generation"
            if state.get("force_abstain"):
                return "answer_generation"
            if state.get("enable_generative_context", True):
                return "context_generation"
            return "answer_generation"

        # post_generation
        if state.get("revision_feedback"):
            return "answer_generation"
        return END

    builder.add_conditional_edges(
        "evaluation",
        _route_after_evaluation,
        {
            "query_generation": "query_generation",
            "context_generation": "context_generation",
            "answer_generation": "answer_generation",
            END: END,
        },
    )

    builder.add_edge("context_generation", "answer_generation")
    builder.add_edge("answer_generation", "evaluation")

    return builder.compile()


class GenRAGOrchestrator:
    """High-level entry point executing the compiled LangGraph pipeline with caching and guardrails."""

    def __init__(
        self,
        settings: Optional[GenRAGSettings] = None,
        *,
        llm: Optional[LLMProvider] = None,
        reasoning_llm: Optional[LLMProvider] = None,
        embedder: Optional[EmbeddingProvider] = None,
        reranker: Optional[RerankerProvider] = None,
        vector_store: Optional[VectorStore] = None,
        cache: Optional[CacheBackend] = None,
    ):
        self.settings = settings or get_settings()
        self.llm = llm or create_llm_provider(self.settings)
        self.reasoning_llm = reasoning_llm or create_llm_provider(self.settings, reasoning=True)
        self.embedder = embedder or create_embedding_provider(self.settings)
        self.reranker = reranker or create_reranker(self.settings)
        self.vector_store = vector_store or create_vector_store(self.settings)
        self.cache = cache or get_cache(self.settings)

        self.retrieval_engine = RetrievalEngine(
            settings=self.settings,
            vector_store=self.vector_store,
            embedder=self.embedder,
            reranker=self.reranker,
        )
        self.synthesizer = AnswerSynthesizer(self.llm)
        self.evaluator = SelfEvaluator(
            llm=self.reasoning_llm,
            embedder=self.embedder,
            min_sufficiency_score=self.settings.min_sufficiency_score,
            min_faithfulness_score=self.settings.min_faithfulness_score,
            strict_abstention=self.settings.strict_abstention,
        )

        self.graph = build_genrag_graph(
            query_analysis_agent=QueryAnalysisAgent(QueryAnalyzer(self.llm)),
            query_generation_agent=QueryGenerationAgent(
                QueryRewriter(self.llm), HyDEGenerator(self.llm)
            ),
            retrieval_agent=RetrievalAgent(self.retrieval_engine),
            reranking_agent=RerankingAgent(self.retrieval_engine),
            context_generation_agent=ContextGenerationAgent(
                GenerativeContextProcessor(self.llm)
            ),
            evaluation_agent=EvaluationAgent(self.evaluator, self.synthesizer),
            answer_generation_agent=AnswerGenerationAgent(self.synthesizer),
        )

    async def aquery(
        self,
        query: str,
        *,
        room_code: str = "default",
        retrieval_mode: str = "hybrid",
        comparison_mode: bool = False,
        allow_supplemental_note: bool = False,
        enable_generative_context: Optional[bool] = None,
        strict_abstention: Optional[bool] = None,
        max_iterations: Optional[int] = None,
        conversation_summary: Optional[str] = None,
        use_cache: bool = True,
    ) -> GenRAGResponse:
        injected, reason = check_prompt_injection(query)
        if injected:
            raise SecurityGuardrailError(reason)

        docs = self.vector_store.get_document_summaries(room_code)
        available_sources = [d.source for d in docs]
        room_topics = list({kw for d in docs for kw in d.keywords})[:15]
        doc_fingerprint = ",".join(sorted(f"{d.source}:{d.content_hash[:8]}" for d in docs))

        gen_ctx_enabled = (
            self.settings.enable_generative_context
            if enable_generative_context is None
            else enable_generative_context
        )
        strict_abs = (
            self.settings.strict_abstention if strict_abstention is None else strict_abstention
        )
        max_iter = max_iterations or self.settings.max_adaptive_iterations

        cache_key = make_cache_key(
            f"query:{room_code}",
            {
                "q": query.strip().lower(),
                "mode": retrieval_mode,
                "cmp": comparison_mode,
                "gen_ctx": gen_ctx_enabled,
                "strict": strict_abs,
                "sup": allow_supplemental_note,
                "docs": doc_fingerprint,
            },
        )
        if use_cache and not conversation_summary:
            cached = self.cache.get(cache_key)
            if cached is not None:
                resp = GenRAGResponse.model_validate(cached)
                resp.metrics.cache_hit = True
                return resp

        tracker = UsageTracker()
        init_state: GenRAGState = {
            "query": query,
            "room_code": room_code,
            "retrieval_mode": retrieval_mode,
            "comparison_mode": comparison_mode,
            "allow_supplemental_note": allow_supplemental_note,
            "enable_generative_context": gen_ctx_enabled,
            "strict_abstention": strict_abs,
            "max_iterations": max_iter,
            "available_sources": available_sources,
            "room_topics": room_topics,
            "conversation_summary": conversation_summary,
            "tracker": tracker,
            "agent_trace": [],
        }

        final_state = await self.graph.ainvoke(init_state)

        analysis: QueryAnalysis = final_state.get("analysis") or QueryAnalysis(original_query=query)
        eval_report: SelfEvalReport = final_state.get("eval_report") or SelfEvalReport()
        abstained = bool(final_state.get("force_abstain") or eval_report.should_abstain)

        response = GenRAGResponse(
            query=query,
            room_code=room_code,
            answer=final_state.get("answer", ""),
            abstained=abstained,
            intent=analysis.intent,
            query_analysis=analysis,
            verified_sources=final_state.get("verified_sources") or [],
            generated_context=final_state.get("generated_context") or [],
            evaluation=eval_report,
            metrics=tracker.to_metrics(),
            agent_trace=final_state.get("agent_trace") or [],
            iterations_used=int(final_state.get("iteration", 0)),
        )

        if use_cache and not conversation_summary:
            self.cache.set(cache_key, response.model_dump())

        return response
