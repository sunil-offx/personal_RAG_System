"""Shared pytest fixtures for GenRAG unit and integration tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from genrag.providers.embeddings import EmbeddingProvider
from genrag.providers.llm import MockLLMProvider


class DeterministicEmbeddingProvider(EmbeddingProvider):
    """Fast deterministic n-gram/bag-of-characters embedding provider for isolated unit tests."""

    model_name = "deterministic-test-embedder"

    def __init__(self, dim: int = 64):
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        vecs = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            words = text.lower().split()
            for w in words:
                h = abs(hash(w)) % self._dim
                vecs[row_idx, h] += 1.0
                for n in range(max(len(w) - 2, 0)):
                    tri = w[n : n + 3]
                    vecs[row_idx, abs(hash(tri)) % self._dim] += 0.5
            norm = np.linalg.norm(vecs[row_idx])
            if norm > 0:
                vecs[row_idx] /= norm
            else:
                vecs[row_idx, 0] = 1.0
        return vecs


@pytest.fixture
def det_embedder() -> DeterministicEmbeddingProvider:
    return DeterministicEmbeddingProvider(dim=64)


@pytest.fixture
def mock_llm_factory():
    def _make(mapping_fn):
        return MockLLMProvider(responder=mapping_fn, model_name="mock-groq-8b")

    return _make
