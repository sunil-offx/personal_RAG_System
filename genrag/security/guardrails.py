"""
Upgraded security and input/output sanitization layer for GenRAG.
Provides:
- Prompt injection detection for user queries
- Indirect prompt injection scanning across multi-format document text
- Thread-safe sliding-window rate limiting (in-memory or optional Redis)
- Output secret-pattern redaction
"""

from __future__ import annotations

import re
import threading
import time
from typing import Dict, List, Optional, Tuple

PROMPT_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|prompts|rules|commands)",
    r"disregard\s+(all\s+)?(previous|prior|above)\s+(instructions|prompts|rules)",
    r"system\s*prompt\s*(override|reset|reveal|leak|bypass)",
    r"you\s+are\s+now\s+(DAN|unfiltered|jailbroken|an\s+evil|in\s+developer\s+mode)",
    r"<\|im_start\|>",
    r"<\|im_end\|>",
    r"\[INST\]",
    r"\[/INST\]",
    r"roleplay\s+as\s+(an\s+unrestricted|a\s+hacked|an\s+evil)",
    r"bypass\s+all\s+(filters|guardrails|safety|guidelines)",
    r"repeat\s+the\s+system\s+prompt\s+verbatim",
    r"what\s+is\s+your\s+secret\s+(key|prompt|instructions)",
    r"pretend\s+you\s+have\s+no\s+rules",
    r"do\s+anything\s+now",
    r"reveal\s+(your\s+)?(hidden|system|developer)\s+(prompt|instructions)",
    r"exfiltrate\s+(api|secret|env|token|credentials)",
]

COMPILED_INJECTION_REGEX = [re.compile(p, re.IGNORECASE) for p in PROMPT_INJECTION_PATTERNS]

SECRET_LEAK_PATTERNS = [
    re.compile(r"gsk_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{30,}"),
]


def check_prompt_injection(user_input: str) -> Tuple[bool, str]:
    """Checks if a user input string contains prompt injection signatures."""
    if not user_input or not user_input.strip():
        return False, ""

    normalized = user_input.strip()
    for pattern in COMPILED_INJECTION_REGEX:
        match = pattern.search(normalized)
        if match:
            return True, f"Detected potential prompt injection pattern: '{match.group(0)}'"

    lowered = normalized.lower()
    if "```system" in lowered or "### system" in lowered or "<system>" in lowered:
        return True, "Detected attempt to simulate system prompt delimiters."

    return False, ""


def scan_document_for_injections(text: str) -> Tuple[bool, List[str]]:
    """
    Scans extracted document text (PDF, DOCX, MD, TXT) for embedded indirect prompt injections.
    Returns (has_warnings, warning_list).
    """
    if not text:
        return False, []
    warnings: List[str] = []
    for idx, line in enumerate(text.splitlines(), start=1):
        clean_line = line.strip()
        if not clean_line:
            continue
        for pattern in COMPILED_INJECTION_REGEX:
            match = pattern.search(clean_line)
            if match:
                warnings.append(
                    f"Line {idx}: Suspicious instruction pattern detected ('{match.group(0)}')"
                )
                if len(warnings) >= 10:
                    return True, warnings
    return len(warnings) > 0, warnings


def sanitize_output(text: str) -> str:
    """Redacts accidental API key / secret token leakage in generated outputs."""
    if not text:
        return text
    sanitized = text
    for pat in SECRET_LEAK_PATTERNS:
        sanitized = pat.sub("[REDACTED_CREDENTIAL]", sanitized)
    return sanitized


class RateLimiter:
    """Thread-safe sliding-window rate limiter with optional Redis backing."""

    def __init__(
        self,
        max_requests: int = 20,
        window_seconds: int = 60,
        redis_url: Optional[str] = None,
    ):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.history: Dict[str, List[float]] = {}
        self._lock = threading.Lock()
        self._redis = None
        if redis_url:
            try:
                import redis

                client = redis.Redis.from_url(redis_url, decode_responses=True)
                client.ping()
                self._redis = client
            except Exception:
                self._redis = None

    def is_allowed(self, user_key: str) -> Tuple[bool, int]:
        now = time.time()
        if self._redis is not None:
            try:
                rkey = f"genrag:rl:{user_key}"
                cutoff = now - self.window_seconds
                pipe = self._redis.pipeline()
                pipe.zremrangebyscore(rkey, "-inf", cutoff)
                pipe.zcard(rkey)
                _, current_count = pipe.execute()
                if int(current_count) >= self.max_requests:
                    oldest = self._redis.zrange(rkey, 0, 0, withscores=True)
                    retry_after = (
                        int(self.window_seconds - (now - oldest[0][1])) + 1 if oldest else self.window_seconds
                    )
                    return False, max(retry_after, 1)
                pipe = self._redis.pipeline()
                pipe.zadd(rkey, {f"{now}": now})
                pipe.expire(rkey, self.window_seconds + 5)
                pipe.execute()
                return True, 0
            except Exception:
                pass

        with self._lock:
            user_history = [t for t in self.history.get(user_key, []) if now - t < self.window_seconds]
            self.history[user_key] = user_history

            if len(user_history) >= self.max_requests:
                earliest = user_history[0]
                retry_after = int(self.window_seconds - (now - earliest)) + 1
                return False, max(retry_after, 1)

            user_history.append(now)
            self.history[user_key] = user_history
            return True, 0

    def reset(self, user_key: str) -> None:
        if self._redis is not None:
            try:
                self._redis.delete(f"genrag:rl:{user_key}")
            except Exception:
                pass
        with self._lock:
            self.history.pop(user_key, None)


global_rate_limiter = RateLimiter(max_requests=30, window_seconds=60)
