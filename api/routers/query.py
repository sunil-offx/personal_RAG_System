"""Query, SSE streaming, and study practice (quiz/flashcards) endpoints."""

from __future__ import annotations

import json
from typing import Literal, Optional

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from api.deps import ServiceContainer, enforce_rate_limit, get_container, verify_api_key
from genrag.core.models import GenRAGResponse
from genrag.generation.study_tools import generate_flashcards_async, generate_study_quiz_async

router = APIRouter(prefix="/api/v1", tags=["Query"], dependencies=[Depends(verify_api_key)])


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    room_code: str = "default"
    retrieval_mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    comparison_mode: bool = False
    allow_supplemental_note: bool = False
    enable_generative_context: Optional[bool] = None
    strict_abstention: Optional[bool] = None
    max_iterations: Optional[int] = Field(default=None, ge=1, le=6)
    conversation_summary: Optional[str] = None
    use_cache: bool = True


class StudyToolRequest(BaseModel):
    room_code: str = "default"
    count: int = Field(default=5, ge=1, le=20)


@router.post("/query", response_model=GenRAGResponse, dependencies=[Depends(enforce_rate_limit)])
async def query_genrag(
    payload: QueryRequest,
    container: ServiceContainer = Depends(get_container),
):
    orchestrator = container.get_orchestrator()
    return await orchestrator.aquery(
        payload.query,
        room_code=payload.room_code,
        retrieval_mode=payload.retrieval_mode,
        comparison_mode=payload.comparison_mode,
        allow_supplemental_note=payload.allow_supplemental_note,
        enable_generative_context=payload.enable_generative_context,
        strict_abstention=payload.strict_abstention,
        max_iterations=payload.max_iterations,
        conversation_summary=payload.conversation_summary,
        use_cache=payload.use_cache,
    )


@router.post("/query/stream", dependencies=[Depends(enforce_rate_limit)])
async def stream_query_genrag(
    payload: QueryRequest,
    container: ServiceContainer = Depends(get_container),
):
    orchestrator = container.get_orchestrator()

    async def _event_stream():
        yield f"event: status\ndata: {json.dumps({'status': 'started', 'room_code': payload.room_code})}\n\n"
        resp = await orchestrator.aquery(
            payload.query,
            room_code=payload.room_code,
            retrieval_mode=payload.retrieval_mode,
            comparison_mode=payload.comparison_mode,
            allow_supplemental_note=payload.allow_supplemental_note,
            enable_generative_context=payload.enable_generative_context,
            strict_abstention=payload.strict_abstention,
            max_iterations=payload.max_iterations,
            conversation_summary=payload.conversation_summary,
            use_cache=payload.use_cache,
        )
        for step in resp.agent_trace:
            yield f"event: agent\ndata: {step.model_dump_json()}\n\n"
        yield f"event: result\ndata: {resp.model_dump_json()}\n\n"

    return StreamingResponse(_event_stream(), media_type="text/event-stream")


@router.post("/study/quiz", dependencies=[Depends(enforce_rate_limit)])
async def create_quiz(
    payload: StudyToolRequest,
    container: ServiceContainer = Depends(get_container),
):
    orchestrator = container.get_orchestrator()
    questions = await generate_study_quiz_async(
        room_code=payload.room_code,
        retrieval_engine=orchestrator.retrieval_engine,
        llm=orchestrator.llm,
        count=payload.count,
    )
    return {"room_code": payload.room_code, "questions": questions}


@router.post("/study/flashcards", dependencies=[Depends(enforce_rate_limit)])
async def create_flashcards(
    payload: StudyToolRequest,
    container: ServiceContainer = Depends(get_container),
):
    orchestrator = container.get_orchestrator()
    cards = await generate_flashcards_async(
        room_code=payload.room_code,
        retrieval_engine=orchestrator.retrieval_engine,
        llm=orchestrator.llm,
        count=payload.count,
    )
    return {"room_code": payload.room_code, "flashcards": cards}
