"""Decoupled async document ingestion pipeline."""

from __future__ import annotations

import hashlib
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from genrag.core.config import GenRAGSettings, get_settings
from genrag.core.exceptions import IngestionError
from genrag.core.logging import UsageTracker, get_logger
from genrag.core.models import ChunkLevel, ChunkNode
from genrag.ingestion.chunkers import HierarchicalChunker
from genrag.ingestion.enrichers import DocumentEnricher
from genrag.ingestion.parsers import SUPPORTED_EXTENSIONS, parse_file
from genrag.providers.embeddings import EmbeddingProvider, create_embedding_provider
from genrag.providers.llm import LLMProvider, create_llm_provider
from genrag.security.guardrails import scan_document_for_injections
from genrag.storage.blob_store import BlobStore, create_blob_store
from genrag.storage.vector_store import VectorStore, create_vector_store

logger = get_logger(__name__)


@dataclass
class IngestionReport:
    room_code: str
    files_processed: int = 0
    files_skipped_unchanged: int = 0
    total_chunks: int = 0
    parent_chunks: int = 0
    child_chunks: int = 0
    security_warnings: Dict[str, List[str]] = field(default_factory=dict)
    document_summaries: Dict[str, str] = field(default_factory=dict)
    errors: Dict[str, str] = field(default_factory=dict)


class IngestionPipeline:
    """Async document ingestion pipeline supporting hierarchical/semantic/context-aware chunking."""

    def __init__(
        self,
        settings: Optional[GenRAGSettings] = None,
        vector_store: Optional[VectorStore] = None,
        embedder: Optional[EmbeddingProvider] = None,
        llm: Optional[LLMProvider] = None,
        blob_store: Optional[BlobStore] = None,
    ):
        self.settings = settings or get_settings()
        self.vector_store = vector_store or create_vector_store(self.settings)
        self.embedder = embedder or create_embedding_provider(self.settings)
        self.blob_store = blob_store or create_blob_store(self.settings)

        if llm is not None:
            self.llm: Optional[LLMProvider] = llm
        elif self.settings.enable_llm_enrichment:
            try:
                self.llm = create_llm_provider(self.settings)
            except Exception:
                self.llm = None
        else:
            self.llm = None

        self.enricher = DocumentEnricher(
            llm=self.llm,
            enable_llm_enrichment=self.settings.enable_llm_enrichment and (self.llm is not None),
        )
        self.chunker = HierarchicalChunker(
            embedder=self.embedder,
            strategy=self.settings.chunking_strategy,
            child_size_tokens=self.settings.chunk_size_tokens,
            child_overlap_tokens=self.settings.chunk_overlap_tokens,
            parent_size_tokens=self.settings.parent_chunk_size_tokens,
            parent_overlap_tokens=self.settings.parent_chunk_overlap_tokens,
            semantic_percentile=self.settings.semantic_breakpoint_percentile,
        )

    async def ingest_file(
        self,
        file_path: Path,
        room_code: str = "default",
        force: bool = False,
        tracker: Optional[UsageTracker] = None,
    ) -> TupleReportItem:
        parsed = parse_file(file_path, llama_cloud_api_key=self.settings.llama_cloud_api_key)

        existing_docs = {
            d.source: d for d in self.vector_store.get_document_summaries(room_code)
        }
        if not force and parsed.source in existing_docs:
            if existing_docs[parsed.source].content_hash == parsed.content_hash:
                return _SingleFileOutcome(
                    source=parsed.source,
                    skipped=True,
                    summary=existing_docs[parsed.source].summary or "",
                )

        has_warn, warns = scan_document_for_injections(parsed.full_text)
        doc_id = hashlib.sha1(f"{room_code}:{parsed.source}".encode("utf-8")).hexdigest()[:16]

        doc_meta = await self.enricher.enrich_document_metadata(
            parsed, doc_id=doc_id, room_code=room_code, tracker=tracker
        )
        raw_chunks = self.chunker.chunk_document(parsed, doc_id=doc_id, room_code=room_code)
        if not raw_chunks:
            raise IngestionError(f"Chunking produced zero chunks for '{parsed.source}'.")

        enriched_chunks = await self.enricher.enrich_chunks(doc_meta, raw_chunks, tracker=tracker)
        texts_to_embed = [c.searchable_text for c in enriched_chunks]
        embeddings = await self.embedder.aembed_texts(texts_to_embed)

        await self.vector_store.aupsert_document(doc_meta, enriched_chunks, embeddings)

        parent_count = sum(1 for c in enriched_chunks if c.level == ChunkLevel.PARENT)
        child_count = sum(1 for c in enriched_chunks if c.level == ChunkLevel.CHILD)

        return _SingleFileOutcome(
            source=parsed.source,
            skipped=False,
            total_chunks=len(enriched_chunks),
            parent_chunks=parent_count,
            child_chunks=child_count,
            summary=doc_meta.summary or "",
            warnings=warns if has_warn else [],
        )

    async def ingest_directory(
        self,
        study_dir: Path,
        room_code: str = "default",
        force: bool = False,
        tracker: Optional[UsageTracker] = None,
    ) -> IngestionReport:
        if not study_dir.exists():
            raise IngestionError(f"Study directory '{study_dir}' does not exist.")

        files = sorted(
            p for p in study_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not files:
            raise IngestionError(f"No supported study files found in '{study_dir}'.")

        report = IngestionReport(room_code=room_code)
        for path in files:
            try:
                outcome = await self.ingest_file(path, room_code=room_code, force=force, tracker=tracker)
                if outcome.skipped:
                    report.files_skipped_unchanged += 1
                else:
                    report.files_processed += 1
                    report.total_chunks += outcome.total_chunks
                    report.parent_chunks += outcome.parent_chunks
                    report.child_chunks += outcome.child_chunks
                if outcome.summary:
                    report.document_summaries[outcome.source] = outcome.summary
                if outcome.warnings:
                    report.security_warnings[outcome.source] = outcome.warnings
            except Exception as exc:
                logger.error(f"Failed ingesting '{path.name}': {exc}")
                report.errors[path.name] = str(exc)

        return report

    async def ingest_room_from_blob_store(
        self,
        room_code: str,
        force: bool = False,
        tracker: Optional[UsageTracker] = None,
    ) -> IngestionReport:
        with tempfile.TemporaryDirectory() as tmpdir:
            local_dir = Path(tmpdir)
            downloaded = self.blob_store.download_all_room_files(room_code, local_dir)
            if not downloaded:
                raise IngestionError(f"No files found in storage for room '{room_code}'.")
            return await self.ingest_directory(local_dir, room_code=room_code, force=force, tracker=tracker)


@dataclass
class _SingleFileOutcome:
    source: str
    skipped: bool
    total_chunks: int = 0
    parent_chunks: int = 0
    child_chunks: int = 0
    summary: str = ""
    warnings: List[str] = field(default_factory=list)


TupleReportItem = _SingleFileOutcome
