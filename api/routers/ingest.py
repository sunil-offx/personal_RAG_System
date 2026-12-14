"""Document upload, ingestion, and room index management endpoints."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel

from api.deps import ServiceContainer, get_container, verify_api_key
from genrag.core.exceptions import IngestionError
from genrag.retrieval.sparse import invalidate_bm25_cache
from genrag.security.audit_chain import record_audit_event

router = APIRouter(prefix="/api/v1", tags=["Ingestion"], dependencies=[Depends(verify_api_key)])


class IngestRequest(BaseModel):
    room_code: str = "default"
    study_dir: Optional[str] = None
    force: bool = False


class IngestResponse(BaseModel):
    room_code: str
    files_processed: int
    files_skipped_unchanged: int
    total_chunks: int
    parent_chunks: int
    child_chunks: int
    security_warnings: Dict[str, List[str]]
    document_summaries: Dict[str, str]
    errors: Dict[str, str]


@router.post("/ingest", response_model=IngestResponse)
async def ingest_room(
    payload: IngestRequest,
    container: ServiceContainer = Depends(get_container),
):
    pipeline = container.get_ingestion_pipeline()
    if payload.study_dir:
        report = await pipeline.ingest_directory(
            Path(payload.study_dir), room_code=payload.room_code, force=payload.force
        )
    else:
        report = await pipeline.ingest_room_from_blob_store(
            room_code=payload.room_code, force=payload.force
        )
    invalidate_bm25_cache(payload.room_code)
    return IngestResponse(**report.__dict__)


@router.post("/rooms/{room_code}/upload", response_model=IngestResponse)
async def upload_and_ingest_files(
    room_code: str,
    files: List[UploadFile] = File(...),
    force: bool = False,
    container: ServiceContainer = Depends(get_container),
):
    if not files:
        raise HTTPException(status_code=400, detail="At least one file must be uploaded.")

    pipeline = container.get_ingestion_pipeline()
    uploaded_names: List[str] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        for upload in files:
            fname = Path(upload.filename or "document.txt").name
            raw_bytes = await upload.read()
            container.blob_store.upload_room_file(room_code, fname, raw_bytes)
            (tmp_path / fname).write_bytes(raw_bytes)
            uploaded_names.append(fname)

        try:
            report = await pipeline.ingest_directory(tmp_path, room_code=room_code, force=force)
        except IngestionError as exc:
            raise HTTPException(status_code=400, detail=exc.message) from exc

    invalidate_bm25_cache(room_code)
    try:
        record_audit_event("API_UPLOAD", "UPLOAD_MATERIALS", {"room_code": room_code, "files": uploaded_names})
    except Exception:
        pass
    return IngestResponse(**report.__dict__)


@router.get("/rooms/{room_code}/documents")
async def list_room_documents(
    room_code: str,
    container: ServiceContainer = Depends(get_container),
):
    docs = container.vector_store.get_document_summaries(room_code)
    return {
        "room_code": room_code,
        "count": len(docs),
        "documents": [d.model_dump() for d in docs],
    }


@router.delete("/rooms/{room_code}/documents/{filename}")
async def delete_room_document(
    room_code: str,
    filename: str,
    container: ServiceContainer = Depends(get_container),
):
    safe_name = Path(filename).name
    container.blob_store.delete_room_file(room_code, safe_name)
    deleted_chunks = container.vector_store.delete_document(room_code, safe_name)
    invalidate_bm25_cache(room_code)
    try:
        record_audit_event("API_DELETE", "REMOVE_FILE", {"room_code": room_code, "filename": safe_name})
    except Exception:
        pass
    return {
        "room_code": room_code,
        "filename": safe_name,
        "deleted_chunks": deleted_chunks,
    }
