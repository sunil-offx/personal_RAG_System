"""Domain exceptions for GenRAG."""


class GenRAGError(Exception):
    """Base exception for all GenRAG errors."""

    def __init__(self, message: str, code: str = "GENRAG_ERROR"):
        super().__init__(message)
        self.message = message
        self.code = code


class ConfigurationError(GenRAGError):
    def __init__(self, message: str):
        super().__init__(message, code="CONFIGURATION_ERROR")


class ProviderError(GenRAGError):
    def __init__(self, message: str):
        super().__init__(message, code="PROVIDER_ERROR")


class IngestionError(GenRAGError):
    def __init__(self, message: str):
        super().__init__(message, code="INGESTION_ERROR")


class RetrievalError(GenRAGError):
    def __init__(self, message: str):
        super().__init__(message, code="RETRIEVAL_ERROR")


class StorageError(GenRAGError):
    def __init__(self, message: str):
        super().__init__(message, code="STORAGE_ERROR")


class SecurityGuardrailError(GenRAGError):
    def __init__(self, message: str):
        super().__init__(message, code="SECURITY_GUARDRAIL_BLOCKED")


class RateLimitError(GenRAGError):
    def __init__(self, message: str, retry_after: int = 1):
        super().__init__(message, code="RATE_LIMIT_EXCEEDED")
        self.retry_after = retry_after


class EvaluationError(GenRAGError):
    def __init__(self, message: str):
        super().__init__(message, code="EVALUATION_ERROR")
