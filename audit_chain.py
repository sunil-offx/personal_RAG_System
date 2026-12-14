"""Backward-compatible re-export of GenRAG tamper-evident audit chain."""

from genrag.security.audit_chain import (
    AUDIT_FALLBACK_FILE,
    GENESIS_HASH,
    compute_block_hash,
    get_audit_chain,
    record_audit_event,
    verify_chain_integrity,
)

__all__ = [
    "GENESIS_HASH",
    "AUDIT_FALLBACK_FILE",
    "compute_block_hash",
    "get_audit_chain",
    "record_audit_event",
    "verify_chain_integrity",
]
