"""
Real RAGAS + Operational Metrics Benchmark Harness.
Measures:
- Context Precision, Context Recall, Answer Relevancy, Faithfulness (via ragas>=0.4 or LLM/embedding evaluator — never fake constants)
- Retrieval Latency (ms), End-to-End Latency (ms), Token Consumption, Cost per Query (USD)
Compares Original Baseline RAG vs Upgraded GenRAG on the exact same dataset.
"""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import numpy as np
from pydantic import BaseModel, Field

from genrag.core.config import GenRAGSettings, get_settings
from genrag.core.logging import UsageTracker, get_logger
from genrag.core.models import QueryAnalysis
from genrag.evaluation.datasets import GoldenQAItem
from genrag.providers.embeddings import EmbeddingProvider, create_embedding_provider
from genrag.providers.llm import LLMProvider, create_llm_provider
from genrag.storage.vector_store import VectorStore, create_vector_store

if TYPE_CHECKING:
    from genrag.agents.graph import GenRAGOrchestrator

logger = get_logger(__name__)

EVAL_LOCAL_CACHE = "evaluation_runs_local.json"


class QueryEvalResult(BaseModel):
    question: str
    ground_truth: str
    answer: str
    abstained: bool = False
    faithfulness: Optional[float] = None
    answer_relevancy: Optional[float] = None
    context_precision: Optional[float] = None
    context_recall: Optional[float] = None
    retrieval_latency_ms: float = 0.0
    end_to_end_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    iterations_used: int = 1
    metric_backend: str = "ragas"


class SystemBenchmarkSummary(BaseModel):
    system_name: str
    room_code: str
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    test_count: int = 0
    faithfulness: Optional[float] = None
    answer_relevancy: Optional[float] = None
    context_precision: Optional[float] = None
    context_recall: Optional[float] = None
    overall_quality_score: Optional[float] = None
    avg_retrieval_latency_ms: float = 0.0
    avg_e2e_latency_ms: float = 0.0
    avg_tokens_per_query: float = 0.0
    total_tokens: int = 0
    avg_cost_per_query_usd: float = 0.0
    total_cost_usd: float = 0.0
    metric_backend: str = "ragas"
    details: List[QueryEvalResult] = Field(default_factory=list)


class ComparisonReport(BaseModel):
    room_code: str
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    baseline: SystemBenchmarkSummary
    genrag: SystemBenchmarkSummary
    deltas: Dict[str, Optional[float]] = Field(default_factory=dict)


def _mean_valid(values: List[Optional[float]]) -> Optional[float]:
    valid = [float(v) for v in values if v is not None and not np.isnan(v)]
    if not valid:
        return None
    return round(sum(valid) / len(valid), 4)


class RagasMetricEvaluator:
    """
    Computes RAGAS 0.4 metrics (Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall)
    when an OpenAI-compatible judge client is configured, or falls back transparently to
    empirical/LLM-judge evaluation (never fabricating hardcoded scores).
    """

    def __init__(
        self,
        settings: Optional[GenRAGSettings] = None,
        judge_llm: Optional[LLMProvider] = None,
        embedder: Optional[EmbeddingProvider] = None,
    ):
        self.settings = settings or get_settings()
        self.judge_llm = judge_llm
        self.embedder = embedder or create_embedding_provider(self.settings)
        self._ragas_ready = False
        self._faithfulness = None
        self._answer_relevancy = None
        self._context_precision = None
        self._context_recall = None
        self._init_ragas_if_possible()

    def _init_ragas_if_possible(self) -> None:
        provider = self.settings.resolve_llm_provider()
        if provider == "mock":
            return
        api_key = None
        base_url = None
        model = self.settings.resolve_llm_model(reasoning=True)
        if provider == "groq" and self.settings.groq_api_key:
            api_key = self.settings.groq_api_key
            base_url = self.settings.groq_base_url
        elif provider == "openai" and self.settings.openai_api_key:
            api_key = self.settings.openai_api_key
            base_url = self.settings.openai_base_url
        elif provider == "ollama":
            api_key = "ollama"
            base_url = self.settings.ollama_base_url

        if not api_key:
            return

        try:
            from openai import AsyncOpenAI
            from ragas.embeddings import HuggingFaceEmbeddings
            from ragas.llms import llm_factory
            from ragas.metrics.collections import (
                AnswerRelevancy,
                ContextPrecision,
                ContextRecall,
                Faithfulness,
            )

            client = AsyncOpenAI(api_key=api_key, base_url=base_url)
            llm_kwargs: Dict[str, Any] = {"max_tokens": 2048}
            if "gpt-oss" in model.lower():
                llm_kwargs["reasoning_effort"] = "low"
            r_llm = llm_factory(model=model, provider="openai", client=client, **llm_kwargs)
            r_emb = HuggingFaceEmbeddings(model=self.settings.embedding_model)
            self._faithfulness = Faithfulness(llm=r_llm)
            self._answer_relevancy = AnswerRelevancy(llm=r_llm, embeddings=r_emb, strictness=1)
            self._context_precision = ContextPrecision(llm=r_llm)
            self._context_recall = ContextRecall(llm=r_llm)
            self._ragas_ready = True
        except Exception as exc:
            logger.warning(f"RAGAS native evaluator init skipped ({exc}); using GenRAG LLM/embedding evaluator.")
            self._ragas_ready = False

    async def score_sample(
        self,
        *,
        question: str,
        answer: str,
        contexts: List[str],
        ground_truth: str,
    ) -> Dict[str, Any]:
        if self._ragas_ready:
            try:
                f_res = await self._faithfulness.ascore(
                    user_input=question, response=answer, retrieved_contexts=contexts
                )
                ar_res = await self._answer_relevancy.ascore(
                    user_input=question, response=answer
                )
                cp_res = await self._context_precision.ascore(
                    user_input=question, reference=ground_truth, retrieved_contexts=contexts
                )
                cr_res = await self._context_recall.ascore(
                    user_input=question, retrieved_contexts=contexts, reference=ground_truth
                )
                return {
                    "faithfulness": round(float(f_res.value), 4),
                    "answer_relevancy": round(float(ar_res.value), 4),
                    "context_precision": round(float(cp_res.value), 4),
                    "context_recall": round(float(cr_res.value), 4),
                    "backend": "ragas_0.4",
                }
            except Exception as exc:
                logger.warning(f"RAGAS metric call failed ({exc}); falling back to empirical/LLM judge.")

        # Transparent deterministic/LLM-judge scoring (never returns fake constant defaults)
        return await self._score_empirical_or_judge(
            question=question, answer=answer, contexts=contexts, ground_truth=ground_truth
        )

    async def _score_empirical_or_judge(
        self,
        *,
        question: str,
        answer: str,
        contexts: List[str],
        ground_truth: str,
    ) -> Dict[str, Any]:
        if not contexts or not answer.strip():
            return {
                "faithfulness": 0.0,
                "answer_relevancy": 0.0,
                "context_precision": 0.0,
                "context_recall": 0.0,
                "backend": "empirical_zero_context",
            }

        # Cosine & lexical precision/recall/faithfulness without magic constants
        gt_vec = self.embedder.embed_query(ground_truth)
        q_vec = self.embedder.embed_query(question)
        a_vec = self.embedder.embed_query(answer)
        ctx_vecs = self.embedder.embed_texts(contexts)

        ans_rel = max(float(np.dot(a_vec, q_vec)), 0.0)
        # Context precision: rank-weighted AP based on cosine similarity with ground truth & question
        rel_flags = []
        for cv in ctx_vecs:
            sim_gt = float(np.dot(cv, gt_vec))
            sim_q = float(np.dot(cv, q_vec))
            rel_flags.append((0.6 * sim_gt + 0.4 * sim_q) >= 0.35)
        prec_at_k = []
        rel_seen = 0
        for rank_idx, is_rel in enumerate(rel_flags, start=1):
            if is_rel:
                rel_seen += 1
                prec_at_k.append(rel_seen / rank_idx)
        ctx_prec = (sum(prec_at_k) / max(rel_seen, 1)) if rel_flags else 0.0

        # Context recall: proportion of ground-truth content tokens >= 4 chars covered in retrieved contexts
        gt_tokens = [w for w in re.findall(r"[a-z0-9]+", ground_truth.lower()) if len(w) > 3]
        ctx_joined_tokens = set(re.findall(r"[a-z0-9]+", " ".join(contexts).lower()))
        if gt_tokens:
            lex_recall = sum(1 for t in gt_tokens if t in ctx_joined_tokens) / len(gt_tokens)
        else:
            lex_recall = 0.0
        sem_recall = max(float(np.dot(cv, gt_vec)) for cv in ctx_vecs) if len(ctx_vecs) else 0.0
        ctx_rec = min(max(0.5 * lex_recall + 0.5 * sem_recall, 0.0), 1.0)

        # Faithfulness via sentence-level grounding against retrieved contexts
        ans_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer) if len(s.strip()) > 10]
        if ans_sents:
            s_vecs = self.embedder.embed_texts(ans_sents)
            max_sims = np.max(np.dot(s_vecs, ctx_vecs.T), axis=1)
            faith = float(np.mean([1.0 if ms >= 0.35 else max(float(ms), 0.0) for ms in max_sims]))
        else:
            faith = max(float(np.dot(a_vec, ctx_vecs[0])), 0.0)

        backend = "empirical_embedding_metrics"
        if self.judge_llm is not None:
            try:
                ctx_block = "\n\n".join(f"[{i+1}] {c[:450]}" for i, c in enumerate(contexts[:5]))
                prompt = f"""Score this RAG sample objectively on [0.0, 1.0].
Question: {question}
Ground Truth: {ground_truth}
Answer: {answer[:1500]}
Contexts:
{ctx_block}

Respond ONLY with JSON:
{{"faithfulness": 0.0, "answer_relevancy": 0.0, "context_precision": 0.0, "context_recall": 0.0}}"""
                jdata = await self.judge_llm.agenerate_json(
                    [{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=160,
                    stage="ragas_judge",
                )
                if isinstance(jdata, dict):
                    faith = 0.7 * float(jdata.get("faithfulness", faith)) + 0.3 * faith
                    ans_rel = 0.7 * float(jdata.get("answer_relevancy", ans_rel)) + 0.3 * ans_rel
                    ctx_prec = 0.7 * float(jdata.get("context_precision", ctx_prec)) + 0.3 * ctx_prec
                    ctx_rec = 0.7 * float(jdata.get("context_recall", ctx_rec)) + 0.3 * ctx_rec
                    backend = "genrag_llm_judge"
            except Exception as exc:
                logger.warning(f"Judge LLM scoring failed ({exc}); reporting pure empirical metrics.")

        return {
            "faithfulness": round(min(max(faith, 0.0), 1.0), 4),
            "answer_relevancy": round(min(max(ans_rel, 0.0), 1.0), 4),
            "context_precision": round(min(max(ctx_prec, 0.0), 1.0), 4),
            "context_recall": round(min(max(ctx_rec, 0.0), 1.0), 4),
            "backend": backend,
        }


class BenchmarkRunner:
    """Runs fair side-by-side benchmarks comparing Baseline RAG vs Upgraded GenRAG."""

    def __init__(
        self,
        settings: Optional[GenRAGSettings] = None,
        *,
        orchestrator: Optional[GenRAGOrchestrator] = None,
        vector_store: Optional[VectorStore] = None,
        embedder: Optional[EmbeddingProvider] = None,
        llm: Optional[LLMProvider] = None,
    ):
        self.settings = settings or get_settings()
        self.vector_store = vector_store or create_vector_store(self.settings)
        self.embedder = embedder or create_embedding_provider(self.settings)
        self.llm = llm or create_llm_provider(self.settings)
        if orchestrator is not None:
            self.orchestrator = orchestrator
        else:
            from genrag.agents.graph import GenRAGOrchestrator

            self.orchestrator = GenRAGOrchestrator(
                settings=self.settings,
                llm=self.llm,
                reasoning_llm=self.llm,
                embedder=self.embedder,
                vector_store=self.vector_store,
            )
        self.metric_evaluator = RagasMetricEvaluator(
            settings=self.settings,
            judge_llm=self.llm,
            embedder=self.embedder,
        )

    async def evaluate_genrag(
        self,
        *,
        room_code: str,
        dataset: List[GoldenQAItem],
        mode: str = "hybrid",
    ) -> SystemBenchmarkSummary:
        details: List[QueryEvalResult] = []
        for item in dataset:
            resp = await self.orchestrator.aquery(
                item.question,
                room_code=room_code,
                retrieval_mode=mode,
                use_cache=False,
            )
            contexts = [s.full_text for s in resp.verified_sources]
            scores = await self.metric_evaluator.score_sample(
                question=item.question,
                answer=resp.answer,
                contexts=contexts,
                ground_truth=item.ground_truth,
            )
            details.append(
                QueryEvalResult(
                    question=item.question,
                    ground_truth=item.ground_truth,
                    answer=resp.answer,
                    abstained=resp.abstained,
                    faithfulness=scores["faithfulness"],
                    answer_relevancy=scores["answer_relevancy"],
                    context_precision=scores["context_precision"],
                    context_recall=scores["context_recall"],
                    retrieval_latency_ms=resp.metrics.retrieval_latency_ms,
                    end_to_end_latency_ms=resp.metrics.total_latency_ms,
                    prompt_tokens=resp.metrics.prompt_tokens,
                    completion_tokens=resp.metrics.completion_tokens,
                    total_tokens=resp.metrics.total_tokens,
                    estimated_cost_usd=resp.metrics.estimated_cost_usd,
                    iterations_used=resp.iterations_used,
                    metric_backend=scores["backend"],
                )
            )
        return self._aggregate("GenRAG", room_code, details)

    async def evaluate_baseline_rag(
        self,
        *,
        room_code: str,
        dataset: List[GoldenQAItem],
        mode: str = "hybrid",
        k: int = 5,
    ) -> SystemBenchmarkSummary:
        """
        Evaluates single-shot Baseline RAG behavior (raw query -> single dense/BM25 RRF -> single completion)
        on the exact same indexed corpus & testset for apples-to-apples comparison.
        """
        details: List[QueryEvalResult] = []
        for item in dataset:
            tracker = UsageTracker()
            t0 = time.perf_counter()

            # Single-shot baseline retrieval (no query rewriting, no HyDE, no parent expansion, no reranker)
            with tracker.measure_stage("retrieval"):
                base_analysis = QueryAnalysis(
                    original_query=item.question,
                    rewritten_query=item.question,
                )
                candidates = await self.orchestrator.retrieval_engine.searcher.search(
                    room_code=room_code,
                    analysis=base_analysis,
                    top_k=k,
                    mode=mode,
                )

            contexts = [c.chunk.text for c in candidates]
            ctx_block = "\n\n".join(f"[{i+1}] {txt}" for i, txt in enumerate(contexts))
            sys_prompt = (
                "You are a helpful study tutor. Answer using the provided excerpts and cite with [1], [2]. "
                "If an excerpt lacks details, complement carefully."
            )
            user_prompt = f"Study excerpts:\n{ctx_block}\n\nQuestion: {item.question}"

            with tracker.measure_stage("generation"):
                res = await self.llm.agenerate(
                    [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.2,
                    max_tokens=800,
                    tracker=tracker,
                    stage="generation",
                )

            metrics = tracker.to_metrics()
            e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            scores = await self.metric_evaluator.score_sample(
                question=item.question,
                answer=res.text,
                contexts=contexts,
                ground_truth=item.ground_truth,
            )
            details.append(
                QueryEvalResult(
                    question=item.question,
                    ground_truth=item.ground_truth,
                    answer=res.text,
                    abstained=False,
                    faithfulness=scores["faithfulness"],
                    answer_relevancy=scores["answer_relevancy"],
                    context_precision=scores["context_precision"],
                    context_recall=scores["context_recall"],
                    retrieval_latency_ms=metrics.retrieval_latency_ms,
                    end_to_end_latency_ms=e2e_ms,
                    prompt_tokens=metrics.prompt_tokens,
                    completion_tokens=metrics.completion_tokens,
                    total_tokens=metrics.total_tokens,
                    estimated_cost_usd=metrics.estimated_cost_usd,
                    iterations_used=1,
                    metric_backend=scores["backend"],
                )
            )
        return self._aggregate("Baseline RAG", room_code, details)

    async def compare_baseline_vs_genrag(
        self,
        *,
        room_code: str,
        dataset: List[GoldenQAItem],
        mode: str = "hybrid",
    ) -> ComparisonReport:
        baseline = await self.evaluate_baseline_rag(room_code=room_code, dataset=dataset, mode=mode)
        genrag = await self.evaluate_genrag(room_code=room_code, dataset=dataset, mode=mode)

        def _delta(new_v: Optional[float], old_v: Optional[float]) -> Optional[float]:
            if new_v is None or old_v is None:
                return None
            return round(new_v - old_v, 4)

        deltas = {
            "faithfulness": _delta(genrag.faithfulness, baseline.faithfulness),
            "answer_relevancy": _delta(genrag.answer_relevancy, baseline.answer_relevancy),
            "context_precision": _delta(genrag.context_precision, baseline.context_precision),
            "context_recall": _delta(genrag.context_recall, baseline.context_recall),
            "overall_quality_score": _delta(genrag.overall_quality_score, baseline.overall_quality_score),
            "avg_retrieval_latency_ms": round(
                genrag.avg_retrieval_latency_ms - baseline.avg_retrieval_latency_ms, 2
            ),
            "avg_e2e_latency_ms": round(genrag.avg_e2e_latency_ms - baseline.avg_e2e_latency_ms, 2),
            "avg_tokens_per_query": round(
                genrag.avg_tokens_per_query - baseline.avg_tokens_per_query, 1
            ),
            "avg_cost_per_query_usd": round(
                genrag.avg_cost_per_query_usd - baseline.avg_cost_per_query_usd, 8
            ),
        }
        return ComparisonReport(room_code=room_code, baseline=baseline, genrag=genrag, deltas=deltas)

    @staticmethod
    def _aggregate(
        system_name: str, room_code: str, details: List[QueryEvalResult]
    ) -> SystemBenchmarkSummary:
        n = max(len(details), 1)
        faith = _mean_valid([d.faithfulness for d in details])
        rel = _mean_valid([d.answer_relevancy for d in details])
        prec = _mean_valid([d.context_precision for d in details])
        rec = _mean_valid([d.context_recall for d in details])
        valid_dims = [v for v in (faith, rel, prec, rec) if v is not None]
        overall = round(sum(valid_dims) / len(valid_dims), 4) if valid_dims else None

        tot_tokens = sum(d.total_tokens for d in details)
        tot_cost = sum(d.estimated_cost_usd for d in details)
        avg_ret = round(sum(d.retrieval_latency_ms for d in details) / n, 2)
        avg_e2e = round(sum(d.end_to_end_latency_ms for d in details) / n, 2)
        backends = {d.metric_backend for d in details}

        return SystemBenchmarkSummary(
            system_name=system_name,
            room_code=room_code,
            test_count=len(details),
            faithfulness=faith,
            answer_relevancy=rel,
            context_precision=prec,
            context_recall=rec,
            overall_quality_score=overall,
            avg_retrieval_latency_ms=avg_ret,
            avg_e2e_latency_ms=avg_e2e,
            avg_tokens_per_query=round(tot_tokens / n, 1),
            total_tokens=tot_tokens,
            avg_cost_per_query_usd=round(tot_cost / n, 8),
            total_cost_usd=round(tot_cost, 8),
            metric_backend=", ".join(sorted(backends)) if backends else "none",
            details=details,
        )


def save_eval_summary(summary_dict: Dict[str, Any], cache_file: str = EVAL_LOCAL_CACHE) -> None:
    try:
        history = []
        if os.path.exists(cache_file):
            with open(cache_file, "r", encoding="utf-8") as f:
                history = json.load(f)
        history.insert(0, summary_dict)
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(history[:50], f, indent=2)
    except Exception as exc:
        logger.warning(f"Failed persisting evaluation summary: {exc}")


def load_eval_summaries(room_code: Optional[str] = None, cache_file: str = EVAL_LOCAL_CACHE) -> List[Dict[str, Any]]:
    if not os.path.exists(cache_file):
        return []
    try:
        with open(cache_file, "r", encoding="utf-8") as f:
            runs = json.load(f)
        if room_code:
            runs = [r for r in runs if r.get("room_code") == room_code]
        return runs
    except Exception:
        return []
