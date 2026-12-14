"""Pluggable cache backends (in-memory, DiskCache, and optional Redis)."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from genrag.core.config import GenRAGSettings, get_settings
from genrag.core.logging import get_logger

logger = get_logger(__name__)


def make_cache_key(namespace: str, payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"{namespace}:{digest}"


class CacheBackend(ABC):
    @abstractmethod
    def get(self, key: str) -> Optional[Any]:
        raise NotImplementedError

    @abstractmethod
    def set(self, key: str, value: Any, ttl_seconds: Optional[int] = None) -> None:
        raise NotImplementedError

    @abstractmethod
    def delete(self, key: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def clear_prefix(self, prefix: str) -> int:
        raise NotImplementedError


class MemoryCache(CacheBackend):
    def __init__(self, default_ttl: int = 3600):
        self.default_ttl = default_ttl
        self._store: Dict[str, Tuple[Optional[float], Any]] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            item = self._store.get(key)
            if item is None:
                return None
            expires_at, val = item
            if expires_at is not None and time.time() > expires_at:
                del self._store[key]
                return None
            return val

    def set(self, key: str, value: Any, ttl_seconds: Optional[int] = None) -> None:
        ttl = self.default_ttl if ttl_seconds is None else ttl_seconds
        expires_at = (time.time() + ttl) if ttl and ttl > 0 else None
        with self._lock:
            self._store[key] = (expires_at, value)

    def delete(self, key: str) -> None:
        with self._lock:
            self._store.pop(key, None)

    def clear_prefix(self, prefix: str) -> int:
        with self._lock:
            keys = [k for k in self._store if k.startswith(prefix)]
            for k in keys:
                del self._store[k]
            return len(keys)


class DiskCacheBackend(CacheBackend):
    def __init__(self, cache_dir: Path, default_ttl: int = 3600):
        import diskcache

        cache_dir.mkdir(parents=True, exist_ok=True)
        self.default_ttl = default_ttl
        self._cache = diskcache.Cache(str(cache_dir))

    def get(self, key: str) -> Optional[Any]:
        return self._cache.get(key, default=None)

    def set(self, key: str, value: Any, ttl_seconds: Optional[int] = None) -> None:
        ttl = self.default_ttl if ttl_seconds is None else ttl_seconds
        self._cache.set(key, value, expire=ttl if ttl and ttl > 0 else None)

    def delete(self, key: str) -> None:
        self._cache.delete(key)

    def clear_prefix(self, prefix: str) -> int:
        removed = 0
        for key in list(self._cache.iterkeys()):
            if isinstance(key, str) and key.startswith(prefix):
                if self._cache.delete(key):
                    removed += 1
        return removed


class RedisCacheBackend(CacheBackend):
    def __init__(self, redis_url: str, default_ttl: int = 3600):
        import redis

        self.default_ttl = default_ttl
        self._client = redis.Redis.from_url(redis_url, decode_responses=True)
        self._client.ping()

    def get(self, key: str) -> Optional[Any]:
        raw = self._client.get(key)
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except Exception:
            return raw

    def set(self, key: str, value: Any, ttl_seconds: Optional[int] = None) -> None:
        ttl = self.default_ttl if ttl_seconds is None else ttl_seconds
        serialized = json.dumps(value, default=str)
        if ttl and ttl > 0:
            self._client.setex(key, ttl, serialized)
        else:
            self._client.set(key, serialized)

    def delete(self, key: str) -> None:
        self._client.delete(key)

    def clear_prefix(self, prefix: str) -> int:
        keys = list(self._client.scan_iter(match=f"{prefix}*"))
        if not keys:
            return 0
        return int(self._client.delete(*keys))


_GLOBAL_CACHE: Optional[CacheBackend] = None
_CACHE_LOCK = threading.Lock()


def get_cache(settings: Optional[GenRAGSettings] = None) -> CacheBackend:
    global _GLOBAL_CACHE
    with _CACHE_LOCK:
        if _GLOBAL_CACHE is not None:
            return _GLOBAL_CACHE
        cfg = settings or get_settings()
        if cfg.cache_backend == "redis" and cfg.redis_url:
            try:
                _GLOBAL_CACHE = RedisCacheBackend(cfg.redis_url, cfg.cache_ttl_seconds)
                return _GLOBAL_CACHE
            except Exception as exc:
                logger.warning(f"Redis cache unavailable ({exc}); falling back to DiskCache.")
        if cfg.cache_backend in ("disk", "redis"):
            try:
                _GLOBAL_CACHE = DiskCacheBackend(cfg.cache_dir, cfg.cache_ttl_seconds)
                return _GLOBAL_CACHE
            except Exception as exc:
                logger.warning(f"DiskCache unavailable ({exc}); falling back to MemoryCache.")
        _GLOBAL_CACHE = MemoryCache(cfg.cache_ttl_seconds)
        return _GLOBAL_CACHE


def reset_cache_singleton() -> None:
    global _GLOBAL_CACHE
    with _CACHE_LOCK:
        _GLOBAL_CACHE = None
