"""RAGAS evaluation and metrics persistence."""

from evaluation.eval_dataset import EvalDataset, load_or_create_eval_dataset
from evaluation.metrics_store import MetricsStore

__all__ = [
    "EvalDataset",
    "load_or_create_eval_dataset",
    "MetricsStore",
    "RagasRunner",
]


def __getattr__(name: str):
    if name == "RagasRunner":
        from evaluation.ragas_runner import RagasRunner

        return RagasRunner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
