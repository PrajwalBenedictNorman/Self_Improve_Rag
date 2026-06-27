"""Self-optimization feedback loop over pipeline configurations."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from config import (
    BEST_CONFIG_PATH,
    DEFAULT_OPTIMIZATION,
    INGESTION_MANIFEST_PATH,
    OptimizationSettings,
    PipelineConfig,
    compute_composite_score,
    ensure_state_dirs,
    iter_pipeline_configs,
    load_best_config,
    save_best_config,
)
from evaluation.eval_dataset import EvalDataset, load_or_create_eval_dataset
from evaluation.metrics_store import MetricsStore

if TYPE_CHECKING:
    from evaluation.ragas_runner import RagasRunner

logger = logging.getLogger(__name__)


@dataclass
class OptimizationReport:
    run_id: int
    results: list[dict[str, Any]] = field(default_factory=list)
    best_config: PipelineConfig | None = None
    best_score: float = 0.0
    total_api_calls_estimate: int = 0

    def to_table(self) -> str:
        if not self.results:
            return "No results."
        headers = [
            "Config",
            "Faith",
            "AnsRel",
            "CtxPrec",
            "CtxRec",
            "Composite",
            "Best",
        ]
        lines = [" | ".join(headers), "-" * 110]
        for row in sorted(self.results, key=lambda r: r["composite_score"], reverse=True):
            metrics = row["metrics"]
            lines.append(
                " | ".join(
                    [
                        row["config_label"][:45],
                        _fmt(metrics.get("faithfulness")),
                        _fmt(metrics.get("answer_relevancy")),
                        _fmt(metrics.get("context_precision")),
                        _fmt(metrics.get("context_recall")),
                        _fmt(row["composite_score"]),
                        "Y" if row.get("selected_best") else "N",
                    ]
                )
            )
        lines.append("")
        lines.append(f"Estimated API calls this run: {self.total_api_calls_estimate}")
        if self.best_config:
            lines.append(f"Selected best config: {self.best_config.label()}")
            lines.append(f"Best composite score: {self.best_score:.3f}")
        return "\n".join(lines)


class SelfOptimizer:
    """Closed-loop optimizer: grid search → rank → persist best config."""

    def __init__(
        self,
        settings: OptimizationSettings | None = None,
        metrics_store: MetricsStore | None = None,
        ragas_runner: RagasRunner | None = None,
    ) -> None:
        self._settings = settings or DEFAULT_OPTIMIZATION
        self._metrics_store = metrics_store or MetricsStore()
        self._ragas_runner = ragas_runner

    @property
    def ragas_runner(self) -> RagasRunner:
        if self._ragas_runner is None:
            from evaluation.ragas_runner import RagasRunner

            self._ragas_runner = RagasRunner()
        return self._ragas_runner

    def should_reoptimize(self, force: bool = False) -> tuple[bool, str]:
        if force:
            return True, "Manual --force flag set"

        manifest = _load_manifest()
        last_run_at = manifest.get("last_optimization_at")
        new_docs_since = int(manifest.get("new_docs_since_optimization", 0))

        if new_docs_since >= self._settings.reoptimize_after_new_docs:
            return (
                True,
                f"{new_docs_since} new document(s) ingested since last optimization",
            )

        if last_run_at:
            last_dt = datetime.fromisoformat(last_run_at)
            age = datetime.now(timezone.utc) - last_dt
            if age >= timedelta(days=self._settings.reoptimize_after_days):
                return True, f"Last optimization was {age.days} day(s) ago"

        if not BEST_CONFIG_PATH.exists():
            return True, "No persisted best config found"

        return False, "Reoptimization thresholds not met"

    def optimize(
        self,
        sample_size: int | None = None,
        configs: list[PipelineConfig] | None = None,
        force: bool = False,
        regenerate_eval: bool = False,
    ) -> OptimizationReport:
        should_run, reason = self.should_reoptimize(force=force)
        if not should_run:
            logger.info("Skipping optimization: %s", reason)
            best = load_best_config()
            return OptimizationReport(run_id=-1, best_config=best)

        logger.info("Starting optimization: %s", reason)
        all_configs = configs or iter_pipeline_configs()
        eval_dataset = load_or_create_eval_dataset(force_regenerate=regenerate_eval)
        effective_sample = sample_size or self._settings.default_sample_size
        eval_subset = eval_dataset.sample(effective_sample)

        run_id = self._metrics_store.start_run(
            sample_size=effective_sample,
            total_configs=len(all_configs),
        )

        report = OptimizationReport(run_id=run_id)
        for config in all_configs:
            logger.info("Evaluating config: %s", config.label())
            try:
                result = self.ragas_runner.evaluate_config(
                    config=config,
                    dataset=eval_subset,
                    metric_weights=self._settings.metric_weights,
                )
            except Exception as exc:
                logger.exception("Config failed [%s]: %s", config.label(), exc)
                continue

            row = {
                "config": config,
                "config_label": config.label(),
                "metrics": result["metrics"],
                "composite_score": result["composite_score"],
                "api_calls_estimate": result["api_calls_estimate"],
                "selected_best": False,
            }
            report.results.append(row)
            report.total_api_calls_estimate += result["api_calls_estimate"]

            self._metrics_store.save_config_result(
                run_id=run_id,
                config=config,
                metrics=result["metrics"],
                composite_score=result["composite_score"],
                api_calls_estimate=result["api_calls_estimate"],
            )

        if not report.results:
            self._metrics_store.finish_run(run_id)
            raise RuntimeError("All configurations failed during optimization")

        best_row = max(report.results, key=lambda r: r["composite_score"])
        best_row["selected_best"] = True
        report.best_config = best_row["config"]
        report.best_score = best_row["composite_score"]

        save_best_config(report.best_config)
        self._metrics_store.mark_best_config(run_id, report.best_config.config_hash())
        self._metrics_store.finish_run(run_id)
        _update_manifest_after_optimization()

        logger.info(
            "Optimization complete. Best config: %s (score=%.3f)",
            report.best_config.label(),
            report.best_score,
        )
        logger.info("\n%s", report.to_table())
        return report

    def compare_configs(
        self,
        config_a: PipelineConfig,
        config_b: PipelineConfig,
        sample_size: int | None = 3,
    ) -> str:
        """Run a small before/after comparison between two configs."""
        dataset = load_or_create_eval_dataset().sample(sample_size)
        results = []
        for config in (config_a, config_b):
            outcome = self.ragas_runner.evaluate_config(
                config=config,
                dataset=dataset,
                metric_weights=self._settings.metric_weights,
            )
            results.append((config, outcome))

        lines = ["Before/After Config Comparison", "-" * 60]
        for config, outcome in results:
            lines.append(config.label())
            for metric, value in outcome["metrics"].items():
                lines.append(f"  {metric}: {_fmt(value)}")
            lines.append(f"  composite: {outcome['composite_score']:.3f}")
            lines.append("")
        delta = results[1][1]["composite_score"] - results[0][1]["composite_score"]
        lines.append(f"Composite delta (B - A): {delta:+.3f}")
        return "\n".join(lines)


def _load_manifest() -> dict[str, Any]:
    ensure_state_dirs()
    if not INGESTION_MANIFEST_PATH.exists():
        return {}
    return json.loads(INGESTION_MANIFEST_PATH.read_text(encoding="utf-8"))


def _save_manifest(manifest: dict[str, Any]) -> None:
    ensure_state_dirs()
    INGESTION_MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )


def _update_manifest_after_optimization() -> None:
    manifest = _load_manifest()
    manifest["last_optimization_at"] = datetime.now(timezone.utc).isoformat()
    manifest["new_docs_since_optimization"] = 0
    _save_manifest(manifest)


def record_new_documents(count: int) -> None:
    manifest = _load_manifest()
    manifest["new_docs_since_optimization"] = int(
        manifest.get("new_docs_since_optimization", 0)
    ) + count
    manifest["total_documents_ingested"] = int(
        manifest.get("total_documents_ingested", 0)
    ) + count
    _save_manifest(manifest)


def _fmt(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}"
