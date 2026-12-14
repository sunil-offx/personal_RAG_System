"""Thread-safe local FAISS + SQLite vector & hierarchical chunk store (zero pickle)."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np

from genrag.core.exceptions import StorageError
from genrag.core.logging import get_logger
from genrag.core.models import ChunkLevel, ChunkNode, DocumentMetadata
from genrag.storage.vector_store import VectorStore, matches_metadata_filters

logger = get_logger(__name__)


class LocalFAISSStore(VectorStore):
    """
    Stores chunk text, metadata, document summaries, and parent-child hierarchies in SQLite,
    and per-room dense vector indices in FAISS (.faiss) without pickle deserialization.
    """

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.faiss_dir = self.data_dir / "faiss"
        self.faiss_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "genrag_store.db"
        self._lock = threading.RLock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    room_code TEXT NOT NULL,
                    source TEXT NOT NULL,
                    doc_type TEXT NOT NULL,
                    title TEXT,
                    summary TEXT,
                    keywords_json TEXT NOT NULL,
                    page_count INTEGER,
                    content_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    extra_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_docs_room_source ON documents(room_code, source);

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    room_code TEXT NOT NULL,
                    text TEXT NOT NULL,
                    contextual_text TEXT,
                    summary TEXT,
                    parent_id TEXT,
                    child_ids_json TEXT NOT NULL,
                    level TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    token_count INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    page INTEGER,
                    section_title TEXT,
                    keywords_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    faiss_row_id INTEGER
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_room_level ON chunks(room_code, level);
                CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_parent ON chunks(parent_id);
                """
            )

    def _room_faiss_path(self, room_code: str) -> Path:
        safe_room = "".join(ch for ch in (room_code or "default") if ch.isalnum() or ch in ("_", "-"))
        return self.faiss_dir / f"{safe_room or 'default'}.faiss"

    def _room_vecs_path(self, room_code: str) -> Path:
        safe_room = "".join(ch for ch in (room_code or "default") if ch.isalnum() or ch in ("_", "-"))
        return self.faiss_dir / f"{safe_room or 'default'}.npy"

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> ChunkNode:
        return ChunkNode(
            chunk_id=row["chunk_id"],
            doc_id=row["doc_id"],
            room_code=row["room_code"],
            text=row["text"],
            contextual_text=row["contextual_text"],
            summary=row["summary"],
            parent_id=row["parent_id"],
            child_ids=json.loads(row["child_ids_json"] or "[]"),
            level=ChunkLevel(row["level"]),
            chunk_index=row["chunk_index"],
            token_count=row["token_count"],
            source=row["source"],
            page=row["page"],
            section_title=row["section_title"],
            keywords=json.loads(row["keywords_json"] or "[]"),
            metadata=json.loads(row["metadata_json"] or "{}"),
        )

    @staticmethod
    def _normalize_vecs(vecs: np.ndarray) -> np.ndarray:
        arr = np.asarray(vecs, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        return (arr / norms).astype(np.float32)

    def _rebuild_room_faiss(self, conn: sqlite3.Connection, room_code: str) -> None:
        """Rebuilds room FAISS index & row mapping from stored vectors cleanly without drift."""
        rows = conn.execute(
            "SELECT chunk_id, faiss_row_id FROM chunks WHERE room_code = ? AND faiss_row_id IS NOT NULL ORDER BY faiss_row_id ASC",
            (room_code,),
        ).fetchall()
        vecs_path = self._room_vecs_path(room_code)
        faiss_path = self._room_faiss_path(room_code)

        if not rows or not vecs_path.exists():
            if faiss_path.exists():
                faiss_path.unlink()
            if vecs_path.exists():
                vecs_path.unlink()
            return

        all_vecs = np.load(str(vecs_path))
        kept_indices = [int(r["faiss_row_id"]) for r in rows if int(r["faiss_row_id"]) < len(all_vecs)]
        if not kept_indices:
            if faiss_path.exists():
                faiss_path.unlink()
            if vecs_path.exists():
                vecs_path.unlink()
            return

        compact_vecs = self._normalize_vecs(all_vecs[kept_indices])
        np.save(str(vecs_path), compact_vecs)
        index = faiss.IndexFlatIP(compact_vecs.shape[1])
        index.add(compact_vecs)
        faiss.write_index(index, str(faiss_path))

        for new_id, r in enumerate(rows[: len(compact_vecs)]):
            conn.execute(
                "UPDATE chunks SET faiss_row_id = ? WHERE chunk_id = ?",
                (new_id, r["chunk_id"]),
            )

    def upsert_document(
        self,
        document: DocumentMetadata,
        chunks: List[ChunkNode],
        embeddings: np.ndarray,
    ) -> None:
        if len(chunks) != len(embeddings):
            raise StorageError(
                f"Chunk count ({len(chunks)}) does not match embedding rows ({len(embeddings)})."
            )
        with self._lock, self._connect() as conn:
            # Remove prior copy of this document in the room if re-ingested
            conn.execute(
                "DELETE FROM chunks WHERE room_code = ? AND source = ?",
                (document.room_code, document.source),
            )
            conn.execute(
                "DELETE FROM documents WHERE room_code = ? AND source = ?",
                (document.room_code, document.source),
            )
            self._rebuild_room_faiss(conn, document.room_code)

            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, room_code, source, doc_type, title, summary,
                    keywords_json, page_count, content_hash, created_at, extra_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document.doc_id,
                    document.room_code,
                    document.source,
                    document.doc_type,
                    document.title,
                    document.summary,
                    json.dumps(document.keywords),
                    document.page_count,
                    document.content_hash,
                    document.created_at,
                    json.dumps(document.extra),
                ),
            )

            vecs_path = self._room_vecs_path(document.room_code)
            faiss_path = self._room_faiss_path(document.room_code)

            existing_vecs = np.load(str(vecs_path)) if vecs_path.exists() else None
            start_row_id = int(len(existing_vecs)) if existing_vecs is not None else 0

            norm_new_vecs = self._normalize_vecs(embeddings) if len(embeddings) > 0 else np.zeros((0, 1), dtype=np.float32)

            indexed_vecs: List[np.ndarray] = []
            next_row_id = start_row_id
            for chunk, vec in zip(chunks, norm_new_vecs):
                # Store vectors for child and standalone chunks; parent chunks can also be indexed if needed
                row_id: Optional[int] = None
                if chunk.level != ChunkLevel.DOCUMENT:
                    row_id = next_row_id
                    indexed_vecs.append(vec)
                    next_row_id += 1

                conn.execute(
                    """
                    INSERT INTO chunks (
                        chunk_id, doc_id, room_code, text, contextual_text, summary,
                        parent_id, child_ids_json, level, chunk_index, token_count,
                        source, page, section_title, keywords_json, metadata_json, faiss_row_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.chunk_id,
                        chunk.doc_id,
                        chunk.room_code,
                        chunk.text,
                        chunk.contextual_text,
                        chunk.summary,
                        chunk.parent_id,
                        json.dumps(chunk.child_ids),
                        chunk.level.value,
                        chunk.chunk_index,
                        chunk.token_count,
                        chunk.source,
                        chunk.page,
                        chunk.section_title,
                        json.dumps(chunk.keywords),
                        json.dumps(chunk.metadata),
                        row_id,
                    ),
                )

            if indexed_vecs:
                new_block = np.vstack(indexed_vecs).astype(np.float32)
                combined = (
                    np.vstack([existing_vecs, new_block]).astype(np.float32)
                    if existing_vecs is not None and len(existing_vecs) > 0
                    else new_block
                )
                np.save(str(vecs_path), combined)
                index = faiss.IndexFlatIP(combined.shape[1])
                index.add(combined)
                faiss.write_index(index, str(faiss_path))

    def search_dense(
        self,
        room_code: str,
        query_embedding: np.ndarray,
        top_k: int = 20,
        filters: Optional[Dict[str, Any]] = None,
        levels: Optional[List[ChunkLevel]] = None,
    ) -> List[Tuple[ChunkNode, float]]:
        with self._lock:
            faiss_path = self._room_faiss_path(room_code)
            if not faiss_path.exists():
                return []

            index = faiss.read_index(str(faiss_path))
            if index.ntotal == 0:
                return []

            q_vec = self._normalize_vecs(query_embedding)
            # Over-fetch when filters/levels are applied so top_k post-filter remains accurate
            fetch_k = min(index.ntotal, max(top_k * 5, top_k + 20))
            scores, row_ids = index.search(q_vec, fetch_k)

            valid_pairs = [
                (int(rid), float(sc))
                for rid, sc in zip(row_ids[0], scores[0])
                if rid >= 0
            ]
            if not valid_pairs:
                return []

            placeholders = ",".join("?" for _ in valid_pairs)
            with self._connect() as conn:
                rows = conn.execute(
                    f"SELECT * FROM chunks WHERE room_code = ? AND faiss_row_id IN ({placeholders})",
                    [room_code, *[rid for rid, _ in valid_pairs]],
                ).fetchall()

            by_row = {int(r["faiss_row_id"]): self._row_to_chunk(r) for r in rows}
            allowed_levels = set(levels) if levels else None

            results: List[Tuple[ChunkNode, float]] = []
            for rid, score in valid_pairs:
                chunk = by_row.get(rid)
                if chunk is None:
                    continue
                if allowed_levels and chunk.level not in allowed_levels:
                    continue
                if not matches_metadata_filters(chunk, filters):
                    continue
                results.append((chunk, max(score, 0.0)))
                if len(results) >= top_k:
                    break

            return results

    def get_room_chunks(
        self,
        room_code: str,
        levels: Optional[List[ChunkLevel]] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[ChunkNode]:
        with self._lock, self._connect() as conn:
            if levels:
                placeholders = ",".join("?" for _ in levels)
                rows = conn.execute(
                    f"SELECT * FROM chunks WHERE room_code = ? AND level IN ({placeholders}) ORDER BY source, chunk_index",
                    [room_code, *[lv.value for lv in levels]],
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM chunks WHERE room_code = ? ORDER BY source, chunk_index",
                    (room_code,),
                ).fetchall()

        chunks = [self._row_to_chunk(r) for r in rows]
        if filters:
            chunks = [c for c in chunks if matches_metadata_filters(c, filters)]
        return chunks

    def get_chunk(self, chunk_id: str) -> Optional[ChunkNode]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)).fetchone()
        return self._row_to_chunk(row) if row else None

    def get_chunks_by_ids(self, chunk_ids: List[str]) -> Dict[str, ChunkNode]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})", chunk_ids
            ).fetchall()
        return {r["chunk_id"]: self._row_to_chunk(r) for r in rows}

    def get_neighbor_chunks(self, chunk: ChunkNode, window: int = 1) -> List[ChunkNode]:
        if window <= 0:
            return [chunk]
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM chunks
                WHERE doc_id = ? AND level = ? AND chunk_index BETWEEN ? AND ?
                ORDER BY chunk_index ASC
                """,
                (
                    chunk.doc_id,
                    chunk.level.value,
                    chunk.chunk_index - window,
                    chunk.chunk_index + window,
                ),
            ).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def get_document_summaries(self, room_code: str) -> List[DocumentMetadata]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE room_code = ? ORDER BY created_at DESC",
                (room_code,),
            ).fetchall()
        return [
            DocumentMetadata(
                doc_id=r["doc_id"],
                room_code=r["room_code"],
                source=r["source"],
                doc_type=r["doc_type"],
                title=r["title"],
                summary=r["summary"],
                keywords=json.loads(r["keywords_json"] or "[]"),
                page_count=r["page_count"],
                content_hash=r["content_hash"],
                created_at=r["created_at"],
                extra=json.loads(r["extra_json"] or "{}"),
            )
            for r in rows
        ]

    def delete_document(self, room_code: str, source: str) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM chunks WHERE room_code = ? AND source = ?",
                (room_code, source),
            )
            conn.execute(
                "DELETE FROM documents WHERE room_code = ? AND source = ?",
                (room_code, source),
            )
            self._rebuild_room_faiss(conn, room_code)
            return int(cur.rowcount)

    def delete_room(self, room_code: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM chunks WHERE room_code = ?", (room_code,))
            conn.execute("DELETE FROM documents WHERE room_code = ?", (room_code,))
            faiss_path = self._room_faiss_path(room_code)
            vecs_path = self._room_vecs_path(room_code)
            if faiss_path.exists():
                faiss_path.unlink()
            if vecs_path.exists():
                vecs_path.unlink()
