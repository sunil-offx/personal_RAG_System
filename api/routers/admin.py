"""Admin webhook (backward-compatible) and cryptographic audit verification endpoints."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Security
from pydantic import BaseModel

from api.deps import ServiceContainer, get_container, get_current_admin
from genrag.retrieval.sparse import invalidate_bm25_cache
from genrag.security.audit_chain import (
    get_audit_chain,
    record_audit_event,
    verify_chain_integrity,
)

router = APIRouter(tags=["Admin"])


class WebhookPayload(BaseModel):
    action: str
    email: Optional[str] = None
    data: Optional[Dict[str, Any]] = None


def _delete_user_everywhere(user_email: str) -> bool:
    clean_email = (user_email or "").strip().lower()
    deleted = False
    users_file = "users_local.json"
    if os.path.exists(users_file):
        try:
            with open(users_file, "r", encoding="utf-8") as f:
                users = json.load(f)
            if clean_email in users:
                del users[clean_email]
                with open(users_file, "w", encoding="utf-8") as f:
                    json.dump(users, f, indent=2)
                deleted = True
        except Exception:
            pass

    if os.environ.get("ENABLE_FIRESTORE", "false").lower() in ("true", "1"):
        try:
            import firebase_admin
            from firebase_admin import firestore

            if firebase_admin._apps:
                db = firestore.client()
                docs = db.collection("users").where("email", "==", clean_email).stream()
                for d in docs:
                    d.reference.delete()
                    deleted = True
        except Exception:
            pass
    return deleted


@router.post("/admin/webhook")
async def process_admin_webhook(
    payload: WebhookPayload,
    username: str = Security(get_current_admin),
    container: ServiceContainer = Depends(get_container),
):
    action = payload.action
    try:
        record_audit_event(username, f"WEBHOOK_{action.upper()}", payload.model_dump())
    except Exception:
        pass

    if action == "rebuild_index":
        room_code = "default"
        if payload.data and "room_code" in payload.data:
            room_code = str(payload.data["room_code"])
        try:
            pipeline = container.get_ingestion_pipeline()
            report = await pipeline.ingest_room_from_blob_store(room_code=room_code, force=True)
            invalidate_bm25_cache(room_code)
            return {
                "status": "success",
                "message": f"Index rebuilt successfully for room '{room_code}'",
                "files_processed": report.files_processed,
                "total_chunks": report.total_chunks,
            }
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to rebuild index: {exc}") from exc

    if action == "delete_user":
        if not payload.email:
            raise HTTPException(status_code=400, detail="Missing email for deletion")
        deleted = _delete_user_everywhere(payload.email)
        return {
            "status": "success" if deleted else "not_found",
            "message": f"User {payload.email} deleted" if deleted else f"User {payload.email} not found",
        }

    return {
        "status": "success",
        "message": "Webhook received, no specific action matched.",
        "payload_received": payload.model_dump(),
    }


@router.get("/api/v1/audit/verify")
async def verify_audit(username: str = Security(get_current_admin)):
    return verify_chain_integrity()


@router.get("/api/v1/audit/chain")
async def read_audit_chain(username: str = Security(get_current_admin)):
    chain = get_audit_chain()
    return {"total_blocks": len(chain), "blocks": chain}
