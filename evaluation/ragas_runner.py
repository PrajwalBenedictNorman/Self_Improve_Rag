"""RAGAS evaluation runner configured for Google Gemini."""

from __future__ import annotations

import logging
from typing import Any

from datasets import Dataset
from google import genai
from ragas import evaluate
from ragas.llms import llm_factory
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from config import MetricWeights, PipelineConfig, compute_composite_score, get_settings
from evaluation.eval_dataset import EvalDataset
from retrieval.retriever import RetrieverFactory

logger = logging.getLogger(__name__)

RAGAS_METRICS = [
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
]


class RagasRunner:
    """Run RAGAS metrics for a given pipeline configuration."""

    def __init__(self, retriever_factory: RetrieverFactory | None = None) -> None:
        self._settings = get_settings()
        self._retriever_factory = retriever_factory or RetrieverFactory()
        self._ragas_llm = self._build_ragas_llm()

    def _build_ragas_llm(self):
        client = genai.Client(api_key=self._settings.google_api_key)
        return llm_factory(
            self._settings.gemini_model,
            provider="google",
            client=client,
        )

    def evaluate_config(
        self,
        config: PipelineConfig,
        dataset: EvalDataset,
        metric_weights: MetricWeights | None = None,
    ) -> dict[str, Any]:
        rows = self._build_evaluation_rows(config, dataset)
        if not rows:
            raise ValueError("Eval dataset produced no rows")

        eval_dataset = Dataset.from_list(rows)
        logger.info(
            "Running RAGAS for config [%s] on %d examples",
            config.label(),
            len(rows),
        )

        result = evaluate(
            dataset=eval_dataset,
            metrics=RAGAS_METRICS,
            llm=self._ragas_llm,
        )
        result_df = result.to_pandas()
        metrics = {
            "faithfulness": _safe_mean(result_df, "faithfulness"),
            "answer_relevancy": _safe_mean(result_df, "answer_relevancy"),
            "context_precision": _safe_mean(result_df, "context_precision"),
            "context_recall": _safe_mean(result_df, "context_recall"),
        }
        composite = compute_composite_score(metrics, metric_weights)
        return {
            "metrics": metrics,
            "composite_score": composite,
            "per_example": result_df.to_dict(orient="records"),
            "api_calls_estimate": self._estimate_api_calls(config, len(rows)),
        }

    def _build_evaluation_rows(
        self,
        config: PipelineConfig,
        dataset: EvalDataset,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for example in dataset.examples:
            generated = self._retriever_factory.generate_answer(config, example.question)
            rows.append(
                {
                    "question": example.question,
                    "answer": generated["answer"],
                    "contexts": generated["contexts"],
                    "ground_truth": example.ground_truth,
                }
            )
        return rows

    @staticmethod
    def _estimate_api_calls(config: PipelineConfig, num_examples: int) -> int:
        rewrite_calls = {
            "passthrough": 0,
            "single_expansion": 1,
            "multi_query": 1,
        }[config.rewrite.value]
        # retrieval + generation per example, plus RAGAS judge calls (~4 metrics)
        per_example = 1 + rewrite_calls + 1 + 4
        return per_example * num_examples


def _safe_mean(df, column: str) -> float | None:
    if column not in df.columns:
        return None
    series = df[column].dropna()
    if series.empty:
        return None
    return float(series.mean())
