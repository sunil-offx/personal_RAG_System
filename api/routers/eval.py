"""Evaluation and Baseline-vs-GenRAG benchmarking endpoints."""

from __future__ import annotations

from typing import List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from api.deps import ServiceContainer, get_container, verify_api_key
from genrag.evaluation.benchmark import (
    BenchmarkRunner,
    ComparisonReport,
    load_eval_summaries,
    save_eval_summary,
)
from genrag.evaluation.datasets import GoldenQAItem, get_or_create_golden_dataset

router = APIRouter(prefix="/api/v1/evaluate", tags=["Evaluation"], dependencies=[Depends(verify_api_key)])


class EvaluateCompareRequest(BaseModel):
    room_code: str = "default"
    mode: Literal["hybrid", "dense"] = "hybrid"
    dataset: Optional[List[GoldenQAItem]] = None
    sample_count: int = 5


@router.post("/compare", response_model=ComparisonReport)
async def compare_baseline_and_genrag(
    payload: EvaluateCompareRequest,
    container: ServiceContainer = Depends(get_container),
):
    orchestrator = container.get_orchestrator()
    dataset = payload.dataset
    if not dataset:
        try:
            dataset = await get_or_create_golden_dataset(
                room_code=payload.room_code,
                vector_store=container.vector_store,
                llm=orchestrator.reasoning_llm,
                count=payload.sample_count,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    runner = BenchmarkRunner(
        settings=container.settings,
        orchestrator=orchestrator,
        vector_store=container.vector_store,
        embedder=container.embedder,
        llm=orchestrator.llm,
    )
    report = await runner.compare_baseline_vs_genrag(
        room_code=payload.room_code,
        dataset=dataset,
        mode=payload.mode,
    )
    save_eval_summary(report.model_dump())
    return report


@router.get("/history")
async def evaluation_history(room_code: Optional[str] = None):
    return {"runs": load_eval_summaries(room_code=room_code)}
