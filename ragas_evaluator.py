"""
ragas_evaluator.py
Backward-compatible evaluation facade powered by GenRAG's real RAGAS 0.4 + empirical benchmark engine.
Removes hardcoded magic fallback numbers so only authentic measured results are reported.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from genrag.core.config import get_settings
from genrag.evaluation.benchmark import (
    EVAL_LOCAL_CACHE,
    BenchmarkRunner,
    RagasMetricEvaluator,
    load_eval_summaries,
    save_eval_summary,
)
from genrag.evaluation.datasets import (
    GOLDEN_SETS_CACHE,
    GoldenQAItem,
    get_or_create_golden_dataset as _genrag_golden_dataset,
    save_golden_dataset as _save_golden_items,
)
from genrag.providers.llm import _run_sync, create_llm_provider
from genrag.storage.vector_store import create_vector_store


def _get_firestore():
    if os.environ.get("ENABLE_FIRESTORE", "false").lower() not in ("true", "1"):
        return None
    try:
        import firebase_admin
        from firebase_admin import credentials, firestore

        if not firebase_admin._apps:
            key_path = os.environ.get("FIREBASE_KEY_PATH", "firebase_key.json")
            cred = None
            if os.path.exists(key_path):
                cred = credentials.Certificate(key_path)
            if cred is None:
                return None
            firebase_admin.initialize_app(cred)
        return firestore.client()
    except Exception:
        return None


def _get_evaluator() -> RagasMetricEvaluator:
    cfg = get_settings()
    try:
        llm = create_llm_provider(cfg, reasoning=True)
    except Exception:
        llm = None
    return RagasMetricEvaluator(settings=cfg, judge_llm=llm)


def evaluate_faithfulness(question: str, context: str, answer: str) -> float:
    if not context or not answer:
        return 0.0
    res = _run_sync(
        _get_evaluator().score_sample(
            question=question, answer=answer, contexts=[context], ground_truth=answer
        )
    )
    return float(res["faithfulness"])


def evaluate_answer_relevance(question: str, answer: str) -> float:
    if not question or not answer:
        return 0.0
    res = _run_sync(
        _get_evaluator().score_sample(
            question=question, answer=answer, contexts=[answer], ground_truth=answer
        )
    )
    return float(res["answer_relevancy"])


def evaluate_context_precision(question: str, retrieved_chunks: List[str], ground_truth: str) -> float:
    if not retrieved_chunks:
        return 0.0
    res = _run_sync(
        _get_evaluator().score_sample(
            question=question, answer=ground_truth, contexts=retrieved_chunks, ground_truth=ground_truth
        )
    )
    return float(res["context_precision"])


def evaluate_context_recall(ground_truth: str, retrieved_context: str) -> float:
    if not ground_truth or not retrieved_context:
        return 0.0
    res = _run_sync(
        _get_evaluator().score_sample(
            question=ground_truth, answer=ground_truth, contexts=[retrieved_context], ground_truth=ground_truth
        )
    )
    return float(res["context_recall"])


def get_or_create_golden_dataset(room_code: str) -> List[Dict[str, str]]:
    cfg = get_settings()
    store = create_vector_store(cfg)
    try:
        llm = create_llm_provider(cfg, reasoning=True)
    except Exception:
        llm = None
    items = _run_sync(
        _genrag_golden_dataset(room_code=room_code, vector_store=store, llm=llm, count=4)
    )
    return [i.model_dump() for i in items]


def save_golden_dataset(room_code: str, testset: List[Dict[str, str]]) -> None:
    items = [GoldenQAItem.model_validate(x) for x in testset]
    _save_golden_items(room_code, items, cache_file=GOLDEN_SETS_CACHE)


def run_evaluation(room_code: str, mode: str = "hybrid") -> Dict[str, Any]:
    cfg = get_settings()
    store = create_vector_store(cfg)
    llm = create_llm_provider(cfg, reasoning=True)
    items = _run_sync(_genrag_golden_dataset(room_code=room_code, vector_store=store, llm=llm, count=4))
    runner = BenchmarkRunner(settings=cfg, vector_store=store, llm=llm)
    report = _run_sync(runner.compare_baseline_vs_genrag(room_code=room_code, dataset=items, mode=mode))

    summary = {
        "room_code": room_code,
        "mode": mode,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "faithfulness": report.genrag.faithfulness or 0.0,
        "answer_relevance": report.genrag.answer_relevancy or 0.0,
        "context_precision": report.genrag.context_precision or 0.0,
        "context_recall": report.genrag.context_recall or 0.0,
        "overall_score": report.genrag.overall_quality_score or 0.0,
        "test_count": report.genrag.test_count,
        "baseline": report.baseline.model_dump(),
        "genrag": report.genrag.model_dump(),
        "deltas": report.deltas,
        "details": [d.model_dump() for d in report.genrag.details],
    }
    save_eval_summary(summary)
    return summary


def save_eval_run(run_data: Dict[str, Any]) -> None:
    db = _get_firestore()
    if db:
        try:
            db.collection("evaluation_runs").add(run_data)
        except Exception:
            pass
    save_eval_summary(run_data)


def load_eval_history(room_code: Optional[str] = None) -> List[Dict[str, Any]]:
    db = _get_firestore()
    if db:
        try:
            from firebase_admin import firestore

            query = db.collection("evaluation_runs").order_by(
                "timestamp", direction=firestore.Query.DESCENDING
            )
            if room_code:
                query = query.where("room_code", "==", room_code)
            runs = [d.to_dict() for d in query.limit(20).stream()]
            if runs:
                return runs
        except Exception:
            pass
    return load_eval_summaries(room_code=room_code, cache_file=EVAL_LOCAL_CACHE)
