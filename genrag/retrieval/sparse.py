"""Cached per-room Okapi BM25 sparse index with metadata filtering support."""

from __future__ import annotations

import hashlib
import math
import re
import threading
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from genrag.core.models import ChunkLevel, ChunkNode
from genrag.storage.vector_store import VectorStore, matches_metadata_filters

_BM25_LOCK = threading.RLock()
_BM25_CACHE: Dict[str, Tuple[str, "CachedBM25Index"]] = {}


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


class CachedBM25Index:
    """
    Fast inverted-index Okapi BM25 over searchable (contextualized) chunk text.
    Uses non-negative smoothed IDF so small study rooms rank matches reliably.
    """

    def __init__(self, chunks: List[ChunkNode], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.corpus_size = len(chunks)
        self.doc_lens: List[int] = []
        self.term_freqs: List[Counter] = []
        self.postings: Dict[str, List[int]] = {}

        for idx, ch in enumerate(chunks):
            tokens = _tokenize(ch.searchable_text)
            self.doc_lens.append(len(tokens))
            tf = Counter(tokens)
            self.term_freqs.append(tf)
            for term in tf.keys():
                self.postings.setdefault(term, []).append(idx)

        self.avgdl = (sum(self.doc_lens) / max(self.corpus_size, 1)) if self.corpus_size else 1.0

    def search(
        self,
        query: str,
        top_k: int = 20,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[ChunkNode, float]]:
        q_tokens = _tokenize(query)
        if not q_tokens or self.corpus_size == 0:
            return []

        scores: Dict[int, float] = {}
        for term in q_tokens:
            doc_ids = self.postings.get(term)
            if not doc_ids:
                continue
            df = len(doc_ids)
            idf = math.log(((self.corpus_size - df + 0.5) / (df + 0.5)) + 1.0)
            for doc_idx in doc_ids:
                tf = self.term_freqs[doc_idx][term]
                dl = self.doc_lens[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(self.avgdl, 1e-6)))
                score = idf * ((tf * (self.k1 + 1.0)) / max(denom, 1e-6))
                scores[doc_idx] = scores.get(doc_idx, 0.0) + score

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        results: List[Tuple[ChunkNode, float]] = []
        for doc_idx, raw_score in ranked:
            chunk = self.chunks[doc_idx]
            if filters and not matches_metadata_filters(chunk, filters):
                continue
            results.append((chunk, float(raw_score)))
            if len(results) >= top_k:
                break
        return results


def _corpus_fingerprint(chunks: List[ChunkNode]) -> str:
    h = hashlib.sha1()
    for ch in chunks:
        h.update(ch.chunk_id.encode("utf-8"))
        h.update(str(len(ch.searchable_text)).encode("utf-8"))
    return h.hexdigest()


def get_room_bm25_index(vector_store: VectorStore, room_code: str) -> CachedBM25Index:
    chunks = vector_store.get_room_chunks(room_code, levels=[ChunkLevel.CHILD])
    if not chunks:
        # Fallback if store contains non-hierarchical chunks
        chunks = vector_store.get_room_chunks(room_code)
    fp = _corpus_fingerprint(chunks)
    with _BM25_LOCK:
        cached = _BM25_CACHE.get(room_code)
        if cached and cached[0] == fp:
            return cached[1]
        idx = CachedBM25Index(chunks)
        _BM25_CACHE[room_code] = (fp, idx)
        return idx


def invalidate_bm25_cache(room_code: Optional[str] = None) -> None:
    with _BM25_LOCK:
        if room_code is None:
            _BM25_CACHE.clear()
        else:
            _BM25_CACHE.pop(room_code, None)
