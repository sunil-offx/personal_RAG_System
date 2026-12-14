"""
UI-agnostic Supabase Storage compatibility layer backed by genrag.storage.blob_store.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

from supabase import Client, ClientOptions, create_client

from genrag.core.config import get_settings
from genrag.core.logging import get_logger
from genrag.storage.blob_store import LocalBlobStore, SupabaseBlobStore

logger = get_logger(__name__)
_BUCKET_CHECKED = False


def get_supabase() -> Client:
    global _BUCKET_CHECKED
    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_KEY")
    if not url or not key:
        raise ValueError("Missing Supabase credentials.")

    client = create_client(
        url,
        key,
        options=ClientOptions(storage_client_timeout=120, postgrest_client_timeout=120),
    )
    if not _BUCKET_CHECKED:
        try:
            buckets = client.storage.list_buckets()
            if not any(b.name == "study-materials" for b in buckets):
                client.storage.create_bucket("study-materials")
            _BUCKET_CHECKED = True
        except Exception:
            pass
    return client


def _get_blob_store():
    cfg = get_settings()
    local = LocalBlobStore(cfg.study_dir)
    if cfg.supabase_url and cfg.supabase_key:
        return SupabaseBlobStore(cfg.supabase_url, cfg.supabase_key, local_fallback=local)
    return local


def list_room_files(room_code: str) -> List[str]:
    return _get_blob_store().list_room_files(room_code)


def upload_room_file(room_code: str, filename: str, content: bytes):
    return _get_blob_store().upload_room_file(room_code, filename, content)


def download_room_file(room_code: str, filename: str, silent: bool = False) -> Optional[bytes]:
    return _get_blob_store().download_room_file(room_code, filename)


def delete_room_file(room_code: str, filename: str) -> None:
    _get_blob_store().delete_room_file(room_code, filename)


def download_all_room_files(room_code: str, local_dir: str) -> List[str]:
    paths = _get_blob_store().download_all_room_files(room_code, Path(local_dir))
    return [p.name for p in paths]


def delete_all_room_files(room_code: str) -> None:
    _get_blob_store().delete_all_room_files(room_code)


def list_user_files(username: str) -> List[str]:
    client = get_supabase()
    res = client.storage.from_("study-materials").list(path=f"{username}/")
    if not isinstance(res, list):
        return []
    return [i["name"] for i in res if i.get("name") and i["name"] != ".emptyFolderPlaceholder"]


def upload_file(username: str, filename: str, content: bytes) -> None:
    client = get_supabase()
    path = f"{username}/{filename}"
    try:
        client.storage.from_("study-materials").remove([path])
    except Exception:
        pass
    client.storage.from_("study-materials").upload(
        file=content, path=path, file_options={"content-type": "application/octet-stream"}
    )


def download_file(username: str, filename: str) -> Optional[bytes]:
    try:
        return get_supabase().storage.from_("study-materials").download(f"{username}/{filename}")
    except Exception as exc:
        logger.warning(f"Failed to download '{filename}': {exc}")
        return None


def delete_file(username: str, filename: str) -> None:
    get_supabase().storage.from_("study-materials").remove([f"{username}/{filename}"])


def download_all_user_files(username: str, local_dir: str) -> List[str]:
    os.makedirs(local_dir, exist_ok=True)
    downloaded: List[str] = []
    for fname in list_user_files(username):
        if fname.endswith(".pkl"):
            continue
        content = download_file(username, fname)
        if content:
            (Path(local_dir) / fname).write_bytes(content)
            downloaded.append(fname)
    return downloaded
