"""Cached singleton embedding providers (SentenceTransformers and OpenAI)."""

from __future__ import annotations

import asyncio
import threading
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import numpy as np

from genrag.core.config import GenRAGSettings, get_settings
from genrag.core.exceptions import ConfigurationError, ProviderError
from genrag.core.logging import get_logger

logger = get_logger(__name__)

_MODEL_LOCK = threading.Lock()
_ST_MODELS: Dict[str, object] = {}


class EmbeddingProvider(ABC):
    model_name: str

    @property
    @abstractmethod
    def dimension(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        raise NotImplementedError

    def embed_query(self, query: str) -> np.ndarray:
        vecs = self.embed_texts([query])
        return vecs[0] if len(vecs) else np.zeros(self.dimension, dtype=np.float32)

    async def aembed_texts(self, texts: List[str]) -> np.ndarray:
        return await asyncio.to_thread(self.embed_texts, texts)

    async def aembed_query(self, query: str) -> np.ndarray:
        return await asyncio.to_thread(self.embed_query, query)


class SentenceTransformerProvider(EmbeddingProvider):
    """Thread-safe singleton SentenceTransformer embedder returning L2-normalized float32 arrays."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 32,
        device: str = "auto",
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self._dim: Optional[int] = None

    def _get_model(self):
        from sentence_transformers import SentenceTransformer

        cache_key = f"{self.model_name}:{self.device}"
        with _MODEL_LOCK:
            if cache_key not in _ST_MODELS:
                kwargs = {}
                if self.device and self.device != "auto":
                    kwargs["device"] = self.device
                logger.info(f"Loading SentenceTransformer singleton: {self.model_name}")
                try:
                    _ST_MODELS[cache_key] = SentenceTransformer(
                        self.model_name, local_files_only=True, **kwargs
                    )
                except Exception:
                    _ST_MODELS[cache_key] = SentenceTransformer(self.model_name, **kwargs)
            return _ST_MODELS[cache_key]

    @property
    def dimension(self) -> int:
        if self._dim is None:
            model = self._get_model()
            dim = model.get_sentence_embedding_dimension()
            self._dim = int(dim or 384)
        return self._dim

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        model = self._get_model()
        vecs = model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        arr = np.asarray(vecs, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """OpenAI embedding API adapter returning L2-normalized float32 vectors."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "text-embedding-3-small",
        base_url: Optional[str] = None,
        dimension_hint: int = 1536,
    ):
        from openai import AsyncOpenAI, OpenAI

        self.model_name = model_name
        self._dim = dimension_hint
        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self._aclient = AsyncOpenAI(api_key=api_key, base_url=base_url)

    @property
    def dimension(self) -> int:
        return self._dim

    @staticmethod
    def _normalize(mat: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        return (mat / norms).astype(np.float32)

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        try:
            resp = self._client.embeddings.create(model=self.model_name, input=texts)
            arr = np.array([d.embedding for d in resp.data], dtype=np.float32)
            self._dim = arr.shape[1]
            return self._normalize(arr)
        except Exception as exc:
            raise ProviderError(f"OpenAI embeddings failed: {exc}") from exc

    async def aembed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        try:
            resp = await self._aclient.embeddings.create(model=self.model_name, input=texts)
            arr = np.array([d.embedding for d in resp.data], dtype=np.float32)
            self._dim = arr.shape[1]
            return self._normalize(arr)
        except Exception as exc:
            raise ProviderError(f"Async OpenAI embeddings failed: {exc}") from exc


def create_embedding_provider(settings: Optional[GenRAGSettings] = None) -> EmbeddingProvider:
    cfg = settings or get_settings()
    if cfg.embedding_provider == "sentence_transformers":
        return SentenceTransformerProvider(
            model_name=cfg.embedding_model,
            batch_size=cfg.embedding_batch_size,
            device=cfg.embedding_device,
        )
    if cfg.embedding_provider == "openai":
        if not cfg.openai_api_key:
            raise ConfigurationError("OPENAI_API_KEY is required for OpenAI embeddings.")
        return OpenAIEmbeddingProvider(
            api_key=cfg.openai_api_key,
            model_name=cfg.embedding_model if "text-embedding" in cfg.embedding_model else "text-embedding-3-small",
            base_url=cfg.openai_base_url,
        )
    raise ConfigurationError(f"Unsupported embedding provider: {cfg.embedding_provider}")
