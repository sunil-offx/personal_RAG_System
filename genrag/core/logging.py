"""Structured logging and token/latency/cost telemetry tracker."""

from __future__ import annotations

import json
import logging
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, Iterator, Optional

from genrag.core.config import get_settings
from genrag.core.models import UsageMetrics


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": self.formatTime(record, datefmt="%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_data = getattr(record, "extra_data", None)
        if isinstance(extra_data, dict):
            payload["data"] = extra_data
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        use_json = os.environ.get("GENRAG_JSON_LOGS", "false").lower() in ("true", "1")
        if use_json:
            handler.setFormatter(_JsonFormatter())
        else:
            handler.setFormatter(
                logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s")
            )
        logger.addHandler(handler)
        level_name = os.environ.get("GENRAG_LOG_LEVEL", "INFO").upper()
        logger.setLevel(getattr(logging, level_name, logging.INFO))
        logger.propagate = False
    return logger


@dataclass
class UsageTracker:
    """Thread/async-safe request-scoped tracker for tokens, latency, and USD cost."""

    start_time: float = field(default_factory=time.perf_counter)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    retrieval_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    evaluation_latency_ms: float = 0.0
    cache_hit: bool = False
    adaptive_iterations: int = 0
    model_breakdown: Dict[str, Dict[str, int]] = field(default_factory=dict)

    def record_llm_call(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        stage: Optional[str] = None,
        latency_ms: float = 0.0,
    ) -> None:
        p_tok = max(int(prompt_tokens or 0), 0)
        c_tok = max(int(completion_tokens or 0), 0)
        self.prompt_tokens += p_tok
        self.completion_tokens += c_tok

        entry = self.model_breakdown.setdefault(model, {"prompt_tokens": 0, "completion_tokens": 0})
        entry["prompt_tokens"] += p_tok
        entry["completion_tokens"] += c_tok

        settings = get_settings()
        in_rate, out_rate = settings.get_model_pricing(model)
        self.estimated_cost_usd += (p_tok / 1_000_000.0) * in_rate + (c_tok / 1_000_000.0) * out_rate

        if stage == "retrieval":
            self.retrieval_latency_ms += latency_ms
        elif stage == "generation":
            self.generation_latency_ms += latency_ms
        elif stage == "evaluation":
            self.evaluation_latency_ms += latency_ms

    @contextmanager
    def measure_stage(self, stage: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if stage == "retrieval":
                self.retrieval_latency_ms += elapsed_ms
            elif stage == "generation":
                self.generation_latency_ms += elapsed_ms
            elif stage == "evaluation":
                self.evaluation_latency_ms += elapsed_ms

    def to_metrics(self) -> UsageMetrics:
        total_ms = (time.perf_counter() - self.start_time) * 1000.0
        return UsageMetrics(
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            total_tokens=self.prompt_tokens + self.completion_tokens,
            estimated_cost_usd=round(self.estimated_cost_usd, 8),
            retrieval_latency_ms=round(self.retrieval_latency_ms, 2),
            generation_latency_ms=round(self.generation_latency_ms, 2),
            evaluation_latency_ms=round(self.evaluation_latency_ms, 2),
            total_latency_ms=round(total_ms, 2),
            cache_hit=self.cache_hit,
            adaptive_iterations=self.adaptive_iterations,
            model_breakdown=self.model_breakdown,
        )
