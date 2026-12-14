"""Self-evaluation, hallucination control, and RAGAS benchmarking."""

from genrag.evaluation.benchmark import (
    BenchmarkRunner,
    ComparisonReport,
    QueryEvalResult,
    RagasMetricEvaluator,
    SystemBenchmarkSummary,
    load_eval_summaries,
    save_eval_summary,
)
from genrag.evaluation.datasets import GoldenQAItem, get_or_create_golden_dataset, load_dataset_file
from genrag.evaluation.self_eval import RetrievalAssessment, SelfEvaluator

__all__ = [
    "RetrievalAssessment",
    "SelfEvaluator",
    "GoldenQAItem",
    "get_or_create_golden_dataset",
    "load_dataset_file",
    "BenchmarkRunner",
    "ComparisonReport",
    "QueryEvalResult",
    "RagasMetricEvaluator",
    "SystemBenchmarkSummary",
    "load_eval_summaries",
    "save_eval_summary",
]
