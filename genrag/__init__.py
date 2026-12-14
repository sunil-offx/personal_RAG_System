"""
genrag: Modular, production-ready Generative RAG (GenRAG) framework.
"""

__version__ = "2.0.0"

from genrag.core.config import GenRAGSettings, get_settings, reload_settings
from genrag.core.models import (
    ChunkNode,
    DocumentMetadata,
    GenRAGResponse,
    QueryAnalysis,
    RetrievedChunk,
    SelfEvalReport,
    UsageMetrics,
)

__all__ = [
    "__version__",
    "GenRAGSettings",
    "get_settings",
    "reload_settings",
    "ChunkNode",
    "DocumentMetadata",
    "GenRAGResponse",
    "QueryAnalysis",
    "RetrievedChunk",
    "SelfEvalReport",
    "UsageMetrics",
]
