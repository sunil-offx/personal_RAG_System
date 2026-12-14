"""Backward-compatible re-export of GenRAG security guardrails."""

from genrag.security.guardrails import (
    COMPILED_INJECTION_REGEX,
    PROMPT_INJECTION_PATTERNS,
    RateLimiter,
    check_prompt_injection,
    global_rate_limiter,
    sanitize_output,
    scan_document_for_injections,
)

__all__ = [
    "PROMPT_INJECTION_PATTERNS",
    "COMPILED_INJECTION_REGEX",
    "RateLimiter",
    "check_prompt_injection",
    "scan_document_for_injections",
    "sanitize_output",
    "global_rate_limiter",
]
