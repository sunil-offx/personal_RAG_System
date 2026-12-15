"""Environment-based configuration using Pydantic Settings."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, Literal, Optional, Tuple

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv(override=True)

# Pricing per 1,000,000 tokens: (input_usd, output_usd)
# Published reference rates; configurable/overridable via settings if desired.
MODEL_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    "openai/gpt-oss-20b": (0.10, 0.50),
    "openai/gpt-oss-120b": (0.15, 0.75),
    "qwen/qwen3.8-27b": (0.20, 0.60),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama3-8b-8192": (0.05, 0.08),
    "llama3-70b-8192": (0.59, 0.79),
    "mixtral-8x7b-32768": (0.24, 0.24),
    "gemma2-9b-it": (0.20, 0.20),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.5-flash": (0.15, 0.60),
    "text-embedding-3-small": (0.02, 0.0),
    "text-embedding-3-large": (0.13, 0.0),
}


class GenRAGSettings(BaseSettings):
    """Unified, environment-driven settings for the GenRAG engine, API, and UI."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- LLM Configuration ---
    llm_provider: Literal["groq", "openai", "gemini", "anthropic", "ollama", "auto", "mock"] = Field(
        default="groq", alias="GENRAG_LLM_PROVIDER"
    )
    groq_api_key: Optional[str] = Field(default=None, alias="GROQ_API_KEY")
    groq_base_url: str = Field(default="https://api.groq.com/openai/v1", alias="GROQ_BASE_URL")
    llm_model: str = Field(default="openai/gpt-oss-20b", alias="GROQ_MODEL")
    reasoning_model: str = Field(default="openai/gpt-oss-120b", alias="GENRAG_REASONING_MODEL")
    llm_temperature: float = Field(default=0.1, alias="GENRAG_LLM_TEMPERATURE")
    llm_timeout_seconds: float = Field(default=60.0, alias="GENRAG_LLM_TIMEOUT_SECONDS")
    llm_max_retries: int = Field(default=3, alias="GENRAG_LLM_MAX_RETRIES")

    openai_api_key: Optional[str] = Field(default=None, alias="OPENAI_API_KEY")
    openai_base_url: Optional[str] = Field(default=None, alias="OPENAI_BASE_URL")
    gemini_api_key: Optional[str] = Field(default=None, alias="GEMINI_API_KEY")
    anthropic_api_key: Optional[str] = Field(default=None, alias="ANTHROPIC_API_KEY")
    ollama_base_url: str = Field(default="http://localhost:11434/v1", alias="OLLAMA_BASE_URL")

    # --- Embeddings & Cross-Encoder Reranker ---
    embedding_provider: Literal["sentence_transformers", "openai"] = Field(
        default="sentence_transformers", alias="GENRAG_EMBEDDING_PROVIDER"
    )
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2", alias="GENRAG_EMBEDDING_MODEL"
    )
    embedding_batch_size: int = Field(default=32, alias="GENRAG_EMBEDDING_BATCH_SIZE")
    embedding_device: str = Field(default="auto", alias="GENRAG_EMBEDDING_DEVICE")

    reranker_enabled: bool = Field(default=True, alias="GENRAG_RERANKER_ENABLED")
    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2", alias="GENRAG_RERANKER_MODEL"
    )

    # --- Ingestion & Chunking ---
    llama_cloud_api_key: Optional[str] = Field(default=None, alias="LLAMA_CLOUD_API_KEY")
    chunking_strategy: Literal["hierarchical", "semantic", "recursive", "context_aware"] = Field(
        default="hierarchical", alias="GENRAG_CHUNKING_STRATEGY"
    )
    chunk_size_tokens: int = Field(default=384, alias="GENRAG_CHUNK_SIZE_TOKENS")
    chunk_overlap_tokens: int = Field(default=64, alias="GENRAG_CHUNK_OVERLAP_TOKENS")
    parent_chunk_size_tokens: int = Field(default=1024, alias="GENRAG_PARENT_CHUNK_SIZE_TOKENS")
    parent_chunk_overlap_tokens: int = Field(default=128, alias="GENRAG_PARENT_CHUNK_OVERLAP_TOKENS")
    semantic_breakpoint_percentile: int = Field(
        default=85, alias="GENRAG_SEMANTIC_BREAKPOINT_PERCENTILE"
    )
    enable_llm_enrichment: bool = Field(default=True, alias="GENRAG_ENABLE_LLM_ENRICHMENT")

    # --- Storage & Databases ---
    vector_store_backend: Literal["auto", "local", "pgvector"] = Field(
        default="auto", alias="GENRAG_VECTOR_STORE_BACKEND"
    )
    data_dir: Path = Field(default=Path("./genrag_data"), alias="GENRAG_DATA_DIR")
    study_dir: Path = Field(default=Path("./study_materials"), alias="STUDY_DIR")
    supabase_url: Optional[str] = Field(default=None, alias="SUPABASE_URL")
    supabase_key: Optional[str] = Field(default=None, alias="SUPABASE_KEY")
    enable_firestore: bool = Field(default=False, alias="ENABLE_FIRESTORE")
    firebase_key_path: str = Field(default="firebase_key.json", alias="FIREBASE_KEY_PATH")

    # --- Retrieval & Adaptive Pipeline ---
    retrieval_top_k: int = Field(default=20, alias="GENRAG_RETRIEVAL_TOP_K")
    rerank_top_k: int = Field(default=6, alias="GENRAG_RERANK_TOP_K")
    rrf_k: int = Field(default=60, alias="GENRAG_RRF_K")
    dense_weight: float = Field(default=0.5, alias="GENRAG_DENSE_WEIGHT")
    sparse_weight: float = Field(default=0.5, alias="GENRAG_SPARSE_WEIGHT")
    max_adaptive_iterations: int = Field(default=3, alias="GENRAG_MAX_ADAPTIVE_ITERATIONS")
    min_sufficiency_score: float = Field(default=0.60, alias="GENRAG_MIN_SUFFICIENCY_SCORE")
    min_faithfulness_score: float = Field(default=0.65, alias="GENRAG_MIN_FAITHFULNESS_SCORE")
    strict_abstention: bool = Field(default=True, alias="GENRAG_STRICT_ABSTENTION")
    enable_generative_context: bool = Field(default=True, alias="GENRAG_ENABLE_GENERATIVE_CONTEXT")

    # --- Caching ---
    cache_backend: Literal["memory", "disk", "redis"] = Field(
        default="disk", alias="GENRAG_CACHE_BACKEND"
    )
    cache_dir: Path = Field(default=Path("./genrag_cache"), alias="GENRAG_CACHE_DIR")
    cache_ttl_seconds: int = Field(default=3600, alias="GENRAG_CACHE_TTL_SECONDS")
    redis_url: Optional[str] = Field(default=None, alias="REDIS_URL")

    # --- Security & API ---
    rate_limit_requests: int = Field(default=30, alias="GENRAG_RATE_LIMIT_REQUESTS")
    rate_limit_window_seconds: int = Field(default=60, alias="GENRAG_RATE_LIMIT_WINDOW_SECONDS")
    api_key: Optional[str] = Field(default=None, alias="GENRAG_API_KEY")
    auth_secret: str = Field(default="", alias="GENRAG_AUTH_SECRET")
    admin_email: Optional[str] = Field(default=None, alias="ADMIN_EMAIL")
    admin_password: Optional[str] = Field(default=None, alias="ADMIN_PASSWORD")
    api_url: str = Field(default="http://localhost:8000", alias="GENRAG_API_URL")

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.study_dir.mkdir(parents=True, exist_ok=True)

    def resolve_llm_provider(self) -> str:
        if self.llm_provider != "auto":
            return self.llm_provider
        if self.groq_api_key:
            return "groq"
        if self.openai_api_key:
            return "openai"
        if self.gemini_api_key:
            return "gemini"
        if self.anthropic_api_key:
            return "anthropic"
        return "groq"

    def resolve_llm_model(self, override: Optional[str] = None, reasoning: bool = False) -> str:
        if override:
            return override
        provider = self.resolve_llm_provider()
        if provider == "openai":
            return os.environ.get("GENRAG_REASONING_MODEL", "gpt-4o-mini") if reasoning else os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        if provider == "gemini":
            return os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
        if provider == "anthropic":
            return os.environ.get("ANTHROPIC_MODEL", "claude-3-5-haiku-latest")
        if reasoning:
            return os.environ.get("GENRAG_REASONING_MODEL", self.reasoning_model)
        return os.environ.get("GENRAG_LLM_MODEL", self.llm_model)

    def get_model_pricing(self, model_name: str) -> Tuple[float, float]:
        if model_name in MODEL_PRICING_PER_1M:
            return MODEL_PRICING_PER_1M[model_name]
        lowered = model_name.lower()
        for key, rate in MODEL_PRICING_PER_1M.items():
            if key in lowered:
                return rate
        return (0.10, 0.15)


@lru_cache(maxsize=1)
def get_settings() -> GenRAGSettings:
    settings = GenRAGSettings()
    settings.ensure_directories()
    return settings


def reload_settings() -> GenRAGSettings:
    get_settings.cache_clear()
    return get_settings()
