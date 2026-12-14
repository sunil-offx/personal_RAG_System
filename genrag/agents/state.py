"""Typed state definition for the LangGraph GenRAG workflow."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict

from genrag.core.logging import UsageTracker
from genrag.core.models import (
    AgentTraceStep,
    GeneratedContextItem,
    QueryAnalysis,
    RetrievedChunk,
    SelfEvalReport,
    SourceCitation,
)
from genrag.evaluation.self_eval import RetrievalAssessment


class GenRAGState(TypedDict, total=False):
    query: str
    room_code: str
    retrieval_mode: str
    comparison_mode: bool
    allow_supplemental_note: bool
    enable_generative_context: bool
    strict_abstention: bool
    max_iterations: int
    available_sources: List[str]
    room_topics: List[str]
    conversation_summary: Optional[str]

    # Routing & Adaptive Loop Control
    iteration: int
    reformulate_mode: bool
    eval_stage: str  # "pre_generation" | "post_generation"
    force_abstain: bool
    abstention_reason: str
    revision_count: int
    revision_feedback: Optional[str]

    # Agent Artifacts
    analysis: Optional[QueryAnalysis]
    tried_queries: List[str]
    pending_queries: List[str]
    candidate_pool: List[RetrievedChunk]
    reranked_chunks: List[RetrievedChunk]
    retrieval_assessment: Optional[RetrievalAssessment]
    generated_context: List[GeneratedContextItem]
    answer: str
    verified_sources: List[SourceCitation]
    eval_report: Optional[SelfEvalReport]

    # Observability
    tracker: UsageTracker
    agent_trace: List[AgentTraceStep]
