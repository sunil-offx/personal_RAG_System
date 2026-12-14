"""Security guardrails, rate limiting, and tamper-evident SHA-256 audit chain."""

from genrag.security.audit_chain import (
    AUDIT_FALLBACK_FILE,
    GENESIS_HASH,
    compute_block_hash,
    get_audit_chain,
    record_audit_event,
    verify_chain_integrity,
)
from genrag.security.guardrails import (
    PROMPT_INJECTION_PATTERNS,
    RateLimiter,
    check_prompt_injection,
    global_rate_limiter,
    sanitize_output,
    scan_document_for_injections,
)

__all__ = [
    "PROMPT_INJECTION_PATTERNS",
    "RateLimiter",
    "check_prompt_injection",
    "scan_document_for_injections",
    "sanitize_output",
    "global_rate_limiter",
    "GENESIS_HASH",
    "AUDIT_FALLBACK_FILE",
    "compute_block_hash",
    "get_audit_chain",
    "record_audit_event",
    "verify_chain_integrity",
]
