"""UI-agnostic blob storage abstraction (local filesystem & Supabase Storage)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional

from genrag.core.config import GenRAGSettings, get_settings
from genrag.core.exceptions import StorageError
from genrag.core.logging import get_logger

logger = get_logger(__name__)


class BlobStore(ABC):
    @abstractmethod
    def list_room_files(self, room_code: str) -> List[str]:
        raise NotImplementedError

    @abstractmethod
    def upload_room_file(self, room_code: str, filename: str, content: bytes) -> None:
        raise NotImplementedError

    @abstractmethod
    def download_room_file(self, room_code: str, filename: str) -> Optional[bytes]:
        raise NotImplementedError

    @abstractmethod
    def delete_room_file(self, room_code: str, filename: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def delete_all_room_files(self, room_code: str) -> None:
        raise NotImplementedError

    def download_all_room_files(self, room_code: str, target_dir: Path) -> List[Path]:
        target_dir.mkdir(parents=True, exist_ok=True)
        paths: List[Path] = []
        for fname in self.list_room_files(room_code):
            if fname.endswith(".pkl"):
                continue
            data = self.download_room_file(room_code, fname)
            if data is not None:
                dest = target_dir / fname
                dest.write_bytes(data)
                paths.append(dest)
        return paths


class LocalBlobStore(BlobStore):
    """Local disk room material storage under study_dir/<room_code>/."""

    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _room_dir(self, room_code: str) -> Path:
        safe = "".join(c for c in (room_code or "default") if c.isalnum() or c in ("_", "-"))
        return self.base_dir / (safe or "default")

    def list_room_files(self, room_code: str) -> List[str]:
        rdir = self._room_dir(room_code)
        if not rdir.exists():
            return []
        return sorted(p.name for p in rdir.iterdir() if p.is_file() and not p.name.endswith(".pkl"))

    def upload_room_file(self, room_code: str, filename: str, content: bytes) -> None:
        rdir = self._room_dir(room_code)
        rdir.mkdir(parents=True, exist_ok=True)
        safe_name = Path(filename).name
        (rdir / safe_name).write_bytes(content)

    def download_room_file(self, room_code: str, filename: str) -> Optional[bytes]:
        path = self._room_dir(room_code) / Path(filename).name
        if not path.exists():
            return None
        return path.read_bytes()

    def delete_room_file(self, room_code: str, filename: str) -> None:
        path = self._room_dir(room_code) / Path(filename).name
        if path.exists():
            path.unlink()

    def delete_all_room_files(self, room_code: str) -> None:
        rdir = self._room_dir(room_code)
        if not rdir.exists():
            return
        for p in rdir.iterdir():
            if p.is_file():
                p.unlink()
        try:
            rdir.rmdir()
        except OSError:
            pass


class SupabaseBlobStore(BlobStore):
    """Pure Python Supabase Storage adapter without any UI framework coupling."""

    BUCKET_NAME = "study-materials"

    def __init__(self, url: str, key: str, local_fallback: Optional[LocalBlobStore] = None):
        self.url = url
        self.key = key
        self.local_fallback = local_fallback
        self._bucket_checked = False

    def _client(self):
        from supabase import ClientOptions, create_client

        client = create_client(
            self.url,
            self.key,
            options=ClientOptions(storage_client_timeout=120, postgrest_client_timeout=120),
        )
        if not self._bucket_checked:
            try:
                buckets = client.storage.list_buckets()
                if not any(b.name == self.BUCKET_NAME for b in buckets):
                    client.storage.create_bucket(self.BUCKET_NAME)
                self._bucket_checked = True
            except Exception:
                pass
        return client

    def list_room_files(self, room_code: str) -> List[str]:
        try:
            res = self._client().storage.from_(self.BUCKET_NAME).list(path=f"rooms/{room_code}/")
            if isinstance(res, list):
                return [
                    item["name"]
                    for item in res
                    if item.get("name") and item["name"] != ".emptyFolderPlaceholder"
                ]
            return []
        except Exception as exc:
            logger.warning(f"Supabase list_room_files failed ({exc}).")
            if self.local_fallback:
                return self.local_fallback.list_room_files(room_code)
            raise StorageError(f"Failed to list room files: {exc}") from exc

    def upload_room_file(self, room_code: str, filename: str, content: bytes) -> None:
        safe_name = Path(filename).name
        if self.local_fallback:
            self.local_fallback.upload_room_file(room_code, safe_name, content)
        path = f"rooms/{room_code}/{safe_name}"
        try:
            client = self._client()
            try:
                client.storage.from_(self.BUCKET_NAME).remove([path])
            except Exception:
                pass
            client.storage.from_(self.BUCKET_NAME).upload(
                file=content,
                path=path,
                file_options={"content-type": "application/octet-stream"},
            )
        except Exception as exc:
            logger.warning(f"Supabase upload skipped/failed ({exc}); saved locally if fallback enabled.")
            if not self.local_fallback:
                raise StorageError(f"Failed to upload '{safe_name}': {exc}") from exc

    def download_room_file(self, room_code: str, filename: str) -> Optional[bytes]:
        safe_name = Path(filename).name
        try:
            return self._client().storage.from_(self.BUCKET_NAME).download(
                f"rooms/{room_code}/{safe_name}"
            )
        except Exception as exc:
            logger.warning(f"Supabase download failed for '{safe_name}' ({exc}).")
            if self.local_fallback:
                return self.local_fallback.download_room_file(room_code, safe_name)
            return None

    def delete_room_file(self, room_code: str, filename: str) -> None:
        safe_name = Path(filename).name
        if self.local_fallback:
            self.local_fallback.delete_room_file(room_code, safe_name)
        try:
            self._client().storage.from_(self.BUCKET_NAME).remove([f"rooms/{room_code}/{safe_name}"])
        except Exception as exc:
            logger.warning(f"Supabase delete failed for '{safe_name}': {exc}")

    def delete_all_room_files(self, room_code: str) -> None:
        if self.local_fallback:
            self.local_fallback.delete_all_room_files(room_code)
        try:
            files = self.list_room_files(room_code)
            if files:
                paths = [f"rooms/{room_code}/{f}" for f in files]
                self._client().storage.from_(self.BUCKET_NAME).remove(paths)
        except Exception as exc:
            logger.warning(f"Supabase delete_all_room_files failed: {exc}")


def create_blob_store(settings: Optional[GenRAGSettings] = None) -> BlobStore:
    cfg = settings or get_settings()
    local = LocalBlobStore(base_dir=cfg.study_dir)
    if cfg.supabase_url and cfg.supabase_key:
        return SupabaseBlobStore(cfg.supabase_url, cfg.supabase_key, local_fallback=local)
    return local
