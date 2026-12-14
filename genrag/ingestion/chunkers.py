"""
Token-counted chunking strategies:
- RecursiveChunker
- SemanticChunker (embedding similarity breakpoints)
- ContextAwareChunker (section heading propagation & boundary preservation)
- HierarchicalChunker (Parent -> Child linked chunk trees)
"""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from typing import List, Optional, Tuple

import numpy as np

from genrag.core.models import ChunkLevel, ChunkNode
from genrag.ingestion.parsers import ParsedDocument, ParsedPage
from genrag.providers.embeddings import EmbeddingProvider


@lru_cache(maxsize=1)
def _get_tokenizer():
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def count_tokens(text: str) -> int:
    if not text:
        return 0
    enc = _get_tokenizer()
    if enc is not None:
        return len(enc.encode(text))
    return max(1, int(len(text.split()) * 1.3))


def _make_chunk_id(doc_id: str, level: ChunkLevel, index: int, text: str) -> str:
    digest = hashlib.sha1(f"{doc_id}:{level.value}:{index}:{text[:80]}".encode("utf-8")).hexdigest()[:12]
    return f"{doc_id}_{level.value}_{index}_{digest}"


def _split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p and p.strip()]


class RecursiveChunker:
    """Structure-aware recursive character/separator chunker constrained by token counts."""

    DEFAULT_SEPARATORS = ["\n# ", "\n## ", "\n### ", "\n\n", "\n", ". ", " "]

    def __init__(
        self,
        chunk_size_tokens: int = 384,
        chunk_overlap_tokens: int = 64,
        separators: Optional[List[str]] = None,
    ):
        self.chunk_size_tokens = max(chunk_size_tokens, 32)
        self.chunk_overlap_tokens = min(max(chunk_overlap_tokens, 0), self.chunk_size_tokens - 1)
        self.separators = separators or list(self.DEFAULT_SEPARATORS)

    def _split_recursive(self, text: str, separators: List[str]) -> List[str]:
        if count_tokens(text) <= self.chunk_size_tokens or not separators:
            return [text.strip()] if text.strip() else []

        sep = separators[0]
        remaining_seps = separators[1:]

        if sep in ("\n# ", "\n## ", "\n### "):
            pieces = re.split(f"(?={re.escape(sep.strip())})", text)
        else:
            pieces = text.split(sep)

        if len(pieces) == 1:
            return self._split_recursive(text, remaining_seps)

        merged: List[str] = []
        current = ""
        for piece in pieces:
            piece_clean = piece.strip()
            if not piece_clean:
                continue
            candidate = f"{current}{sep if sep.strip() == '' else ' '}{piece_clean}".strip() if current else piece_clean
            if count_tokens(candidate) <= self.chunk_size_tokens:
                current = candidate
            else:
                if current:
                    merged.append(current)
                if count_tokens(piece_clean) > self.chunk_size_tokens:
                    merged.extend(self._split_recursive(piece_clean, remaining_seps))
                    current = ""
                else:
                    current = piece_clean
        if current:
            merged.append(current)
        return merged

    def _hard_token_window(self, text: str) -> List[str]:
        words = text.split()
        if not words:
            return []
        approx_words = max(int(self.chunk_size_tokens * 0.75), 16)
        overlap_words = min(int(self.chunk_overlap_tokens * 0.75), approx_words - 1)
        step = max(approx_words - overlap_words, 1)
        out: List[str] = []
        for start in range(0, len(words), step):
            segment = " ".join(words[start : start + approx_words]).strip()
            if segment:
                out.append(segment)
        return out

    def split_text(self, text: str) -> List[str]:
        cleaned = (text or "").strip()
        if not cleaned:
            return []

        raw_chunks = self._split_recursive(cleaned, self.separators)
        final_chunks: List[str] = []
        for piece in raw_chunks:
            if count_tokens(piece) > self.chunk_size_tokens:
                final_chunks.extend(self._hard_token_window(piece))
            else:
                final_chunks.append(piece)

        if self.chunk_overlap_tokens <= 0 or len(final_chunks) <= 1:
            return final_chunks

        overlapped: List[str] = [final_chunks[0]]
        for idx in range(1, len(final_chunks)):
            prev_sentences = _split_sentences(final_chunks[idx - 1])
            tail_words: List[str] = []
            for sent in reversed(prev_sentences):
                candidate = " ".join([sent, *tail_words]).strip()
                if count_tokens(candidate) <= self.chunk_overlap_tokens:
                    tail_words.insert(0, sent)
                else:
                    break
            prefix = " ".join(tail_words).strip()
            combined = f"{prefix} {final_chunks[idx]}".strip() if prefix else final_chunks[idx]
            if count_tokens(combined) > int(self.chunk_size_tokens * 1.25):
                overlapped.append(final_chunks[idx])
            else:
                overlapped.append(combined)
        return overlapped


class SemanticChunker:
    """Groups adjacent sentences until embedding cosine similarity drops below a percentile breakpoint."""

    def __init__(
        self,
        embedder: EmbeddingProvider,
        max_tokens: int = 384,
        min_tokens: int = 64,
        breakpoint_percentile: int = 85,
    ):
        self.embedder = embedder
        self.max_tokens = max(max_tokens, 64)
        self.min_tokens = min(max(min_tokens, 16), self.max_tokens // 2)
        self.breakpoint_percentile = breakpoint_percentile
        self._fallback = RecursiveChunker(chunk_size_tokens=max_tokens, chunk_overlap_tokens=48)

    def split_text(self, text: str) -> List[str]:
        sentences = _split_sentences(text)
        if len(sentences) <= 2:
            return self._fallback.split_text(text)

        embs = self.embedder.embed_texts(sentences)
        if len(embs) != len(sentences):
            return self._fallback.split_text(text)

        # Cosine distance between adjacent normalized embeddings
        distances: List[float] = []
        for i in range(len(embs) - 1):
            sim = float(np.dot(embs[i], embs[i + 1]))
            distances.append(1.0 - max(min(sim, 1.0), -1.0))

        threshold = float(np.percentile(distances, self.breakpoint_percentile)) if distances else 1.0

        chunks: List[str] = []
        current: List[str] = [sentences[0]]
        current_tokens = count_tokens(sentences[0])

        for i in range(1, len(sentences)):
            sent = sentences[i]
            s_tok = count_tokens(sent)
            dist = distances[i - 1]
            should_break = (
                (dist >= threshold and current_tokens >= self.min_tokens)
                or (current_tokens + s_tok > self.max_tokens)
            )
            if should_break and current:
                chunks.append(" ".join(current))
                current = [sent]
                current_tokens = s_tok
            else:
                current.append(sent)
                current_tokens += s_tok

        if current:
            chunks.append(" ".join(current))

        # Split any oversized individual sentence using recursive fallback
        normalized: List[str] = []
        for ch in chunks:
            if count_tokens(ch) > int(self.max_tokens * 1.2):
                normalized.extend(self._fallback.split_text(ch))
            else:
                normalized.append(ch)
        return normalized


class ContextAwareChunker:
    """Preserves Markdown/section heading breadcrumbs and attaches section metadata to chunks."""

    HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$")

    def __init__(
        self,
        chunk_size_tokens: int = 384,
        chunk_overlap_tokens: int = 64,
    ):
        self.recursive = RecursiveChunker(
            chunk_size_tokens=chunk_size_tokens,
            chunk_overlap_tokens=chunk_overlap_tokens,
        )

    def split_pages_with_sections(
        self, pages: List[ParsedPage]
    ) -> List[Tuple[Optional[int], str, Optional[str]]]:
        """Returns list of (page, chunk_text, section_title)."""
        results: List[Tuple[Optional[int], str, Optional[str]]] = []
        heading_stack: List[str] = []

        for page_obj in pages:
            active_section = page_obj.section_hint or (" > ".join(heading_stack) if heading_stack else None)
            buffer_lines: List[str] = []

            def _flush(sec: Optional[str]) -> None:
                if not buffer_lines:
                    return
                block = "\n".join(buffer_lines).strip()
                buffer_lines.clear()
                if not block:
                    return
                for piece in self.recursive.split_text(block):
                    results.append((page_obj.page, piece, sec))

            for line in page_obj.text.splitlines():
                m = self.HEADING_RE.match(line.strip())
                if m:
                    _flush(active_section)
                    level = len(m.group(1))
                    title = m.group(2).strip()
                    heading_stack = heading_stack[: max(level - 1, 0)]
                    heading_stack.append(title)
                    active_section = " > ".join(heading_stack)
                    buffer_lines.append(line)
                else:
                    buffer_lines.append(line)

            _flush(active_section)

        return results


class HierarchicalChunker:
    """
    Produces Parent -> Child chunk hierarchies across parsed documents.
    Supports child splitting via 'semantic', 'recursive', or 'context_aware'.
    """

    def __init__(
        self,
        embedder: Optional[EmbeddingProvider] = None,
        strategy: str = "hierarchical",
        child_size_tokens: int = 384,
        child_overlap_tokens: int = 64,
        parent_size_tokens: int = 1024,
        parent_overlap_tokens: int = 128,
        semantic_percentile: int = 85,
    ):
        self.strategy = strategy
        self.parent_chunker = ContextAwareChunker(
            chunk_size_tokens=parent_size_tokens,
            chunk_overlap_tokens=parent_overlap_tokens,
        )
        self.recursive_child = RecursiveChunker(
            chunk_size_tokens=child_size_tokens,
            chunk_overlap_tokens=child_overlap_tokens,
        )
        self.semantic_child = (
            SemanticChunker(
                embedder=embedder,
                max_tokens=child_size_tokens,
                breakpoint_percentile=semantic_percentile,
            )
            if embedder is not None
            else None
        )

    def chunk_document(
        self,
        parsed: ParsedDocument,
        doc_id: str,
        room_code: str,
    ) -> List[ChunkNode]:
        parent_segments = self.parent_chunker.split_pages_with_sections(parsed.pages)
        if not parent_segments:
            return []

        nodes: List[ChunkNode] = []
        child_counter = 0

        for p_idx, (page, parent_text, section_title) in enumerate(parent_segments):
            parent_id = _make_chunk_id(doc_id, ChunkLevel.PARENT, p_idx, parent_text)
            if self.strategy == "semantic" and self.semantic_child is not None:
                child_texts = self.semantic_child.split_text(parent_text)
            elif self.strategy == "hierarchical" and self.semantic_child is not None and len(parent_text) > 300:
                child_texts = self.semantic_child.split_text(parent_text)
            else:
                child_texts = self.recursive_child.split_text(parent_text)

            if not child_texts:
                child_texts = [parent_text]

            child_ids: List[str] = []
            child_nodes: List[ChunkNode] = []
            for c_text in child_texts:
                cid = _make_chunk_id(doc_id, ChunkLevel.CHILD, child_counter, c_text)
                child_ids.append(cid)
                child_nodes.append(
                    ChunkNode(
                        chunk_id=cid,
                        doc_id=doc_id,
                        room_code=room_code,
                        text=c_text,
                        parent_id=parent_id,
                        level=ChunkLevel.CHILD,
                        chunk_index=child_counter,
                        token_count=count_tokens(c_text),
                        source=parsed.source,
                        page=page,
                        section_title=section_title,
                        metadata={"doc_type": parsed.doc_type, "chunk_strategy": self.strategy},
                    )
                )
                child_counter += 1

            parent_node = ChunkNode(
                chunk_id=parent_id,
                doc_id=doc_id,
                room_code=room_code,
                text=parent_text,
                child_ids=child_ids,
                level=ChunkLevel.PARENT,
                chunk_index=p_idx,
                token_count=count_tokens(parent_text),
                source=parsed.source,
                page=page,
                section_title=section_title,
                metadata={"doc_type": parsed.doc_type, "chunk_strategy": self.strategy},
            )
            nodes.append(parent_node)
            nodes.extend(child_nodes)

        return nodes
