"""Typed Pydantic v2 domain models shared across ingestion, retrieval, agents, and API."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ChunkLevel(str, Enum):
    DOCUMENT = "document"
    PARENT = "parent"
    CHILD = "child"


class QueryIntent(str, Enum):
    DIRECT_CHAT = "direct_chat"
    FACTUAL_LOOKUP = "factual_lookup"
    ANALYTICAL_SYNTHESIS = "analytical_synthesis"
    MULTI_HOP_COMPARISON = "multi_hop_comparison"
    SUMMARIZATION = "summarization"
    OUT_OF_SCOPE = "out_of_scope"


class QueryComplexity(str, Enum):
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"


class DocumentMetadata(BaseModel):
    doc_id: str
    room_code: str = "default"
    source: str
    doc_type: str = "txt"
    title: Optional[str] = None
    summary: Optional[str] = None
    keywords: List[str] = Field(default_factory=list)
    page_count: Optional[int] = None
    content_hash: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    extra: Dict[str, Any] = Field(default_factory=dict)


class ChunkNode(BaseModel):
    chunk_id: str
    doc_id: str
    room_code: str = "default"
    text: str
    contextual_text: Optional[str] = None
    summary: Optional[str] = None
    parent_id: Optional[str] = None
    child_ids: List[str] = Field(default_factory=list)
    level: ChunkLevel = ChunkLevel.CHILD
    chunk_index: int = 0
    token_count: int = 0
    source: str
    page: Optional[int] = None
    section_title: Optional[str] = None
    keywords: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def searchable_text(self) -> str:
        return self.contextual_text if self.contextual_text else self.text


class RetrievedChunk(BaseModel):
    chunk: ChunkNode
    parent_text: Optional[str] = None
    dense_score: float = 0.0
    sparse_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: Optional[float] = None
    final_score: float = 0.0
    retrieval_method: str = "hybrid"
    matched_queries: List[str] = Field(default_factory=list)


class QueryAnalysis(BaseModel):
    original_query: str
    intent: QueryIntent = QueryIntent.FACTUAL_LOOKUP
    complexity: QueryComplexity = QueryComplexity.SIMPLE
    needs_retrieval: bool = True
    needs_decomposition: bool = False
    needs_hyde: bool = False
    rewritten_query: str = ""
    expanded_terms: List[str] = Field(default_factory=list)
    sub_queries: List[str] = Field(default_factory=list)
    multi_queries: List[str] = Field(default_factory=list)
    hyde_document: Optional[str] = None
    metadata_filters: Dict[str, Any] = Field(default_factory=dict)
    reasoning: str = ""


class GeneratedContextItem(BaseModel):
    kind: Literal[
        "query_to_doc",
        "hypothetical_context",
        "context_enrichment",
        "intermediate_knowledge",
    ]
    content: str
    provenance_tag: str = "[GENERATED - UNVERIFIED]"
    rationale: str = ""


class CitationCheck(BaseModel):
    citation_index: int
    source: str
    page: Optional[int] = None
    chunk_id: Optional[str] = None
    cited_claims: List[str] = Field(default_factory=list)
    supported: bool = True
    support_score: float = 1.0
    reason: str = ""


class SelfEvalReport(BaseModel):
    retrieval_relevance_score: float = 0.0
    context_sufficiency_score: float = 0.0
    is_sufficient: bool = False
    faithfulness_score: float = 0.0
    answer_relevance_score: float = 0.0
    unsupported_claims: List[str] = Field(default_factory=list)
    citation_checks: List[CitationCheck] = Field(default_factory=list)
    confidence_score: float = 0.0
    should_abstain: bool = False
    abstention_reason: Optional[str] = None
    evaluation_notes: str = ""


class UsageMetrics(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    retrieval_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    evaluation_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    cache_hit: bool = False
    adaptive_iterations: int = 0
    model_breakdown: Dict[str, Dict[str, int]] = Field(default_factory=dict)


class AgentTraceStep(BaseModel):
    agent: str
    status: str = "completed"
    latency_ms: float = 0.0
    summary: str = ""


class SourceCitation(BaseModel):
    index: int
    chunk_id: str
    source: str
    page: Optional[int] = None
    section_title: Optional[str] = None
    score: float = 0.0
    snippet: str
    full_text: str
    parent_text: Optional[str] = None
    provenance: str = "VERIFIED_SOURCE"


class GenRAGResponse(BaseModel):
    query: str
    room_code: str = "default"
    answer: str
    abstained: bool = False
    intent: QueryIntent = QueryIntent.FACTUAL_LOOKUP
    query_analysis: Optional[QueryAnalysis] = None
    verified_sources: List[SourceCitation] = Field(default_factory=list)
    generated_context: List[GeneratedContextItem] = Field(default_factory=list)
    evaluation: SelfEvalReport = Field(default_factory=SelfEvalReport)
    metrics: UsageMetrics = Field(default_factory=UsageMetrics)
    agent_trace: List[AgentTraceStep] = Field(default_factory=list)
    iterations_used: int = 1
