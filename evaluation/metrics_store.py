"""Persist optimization run results for comparison over time."""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from config import METRICS_DB_PATH, PipelineConfig, ensure_state_dirs

logger = logging.getLogger(__name__)


@dataclass
class OptimizationRunSummary:
    run_id: int
    started_at: str
    finished_at: str
    sample_size: int | None
    total_configs: int
    best_config_label: str
    best_composite_score: float


class MetricsStore:
    """SQLite-backed store for per-config RAGAS metric results."""

    def __init__(self, db_path=None) -> None:
        ensure_state_dirs()
        self._db_path = str(db_path or METRICS_DB_PATH)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS optimization_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    sample_size INTEGER,
                    total_configs INTEGER,
                    notes TEXT
                );

                CREATE TABLE IF NOT EXISTS config_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL,
                    config_json TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    config_label TEXT NOT NULL,
                    faithfulness REAL,
                    answer_relevancy REAL,
                    context_precision REAL,
                    context_recall REAL,
                    composite_score REAL NOT NULL,
                    selected_best INTEGER NOT NULL DEFAULT 0,
                    api_calls_estimate INTEGER,
                    FOREIGN KEY (run_id) REFERENCES optimization_runs(id)
                );
                """
            )

    def start_run(self, sample_size: int | None, total_configs: int) -> int:
        started_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO optimization_runs (started_at, sample_size, total_configs)
                VALUES (?, ?, ?)
                """,
                (started_at, sample_size, total_configs),
            )
            run_id = int(cursor.lastrowid)
        logger.info("Started optimization run %s", run_id)
        return run_id

    def mark_best_config(self, run_id: int, config_hash: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE config_results SET selected_best = 0 WHERE run_id = ?",
                (run_id,),
            )
            conn.execute(
                """
                UPDATE config_results SET selected_best = 1
                WHERE run_id = ? AND config_hash = ?
                """,
                (run_id, config_hash),
            )

    def finish_run(self, run_id: int) -> None:
        finished_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "UPDATE optimization_runs SET finished_at = ? WHERE id = ?",
                (finished_at, run_id),
            )

    def save_config_result(
        self,
        run_id: int,
        config: PipelineConfig,
        metrics: dict[str, float | None],
        composite_score: float,
        selected_best: bool = False,
        api_calls_estimate: int | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO config_results (
                    run_id, config_json, config_hash, config_label,
                    faithfulness, answer_relevancy, context_precision, context_recall,
                    composite_score, selected_best, api_calls_estimate
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    config.model_dump_json(),
                    config.config_hash(),
                    config.label(),
                    metrics.get("faithfulness"),
                    metrics.get("answer_relevancy"),
                    metrics.get("context_precision"),
                    metrics.get("context_recall"),
                    composite_score,
                    int(selected_best),
                    api_calls_estimate,
                ),
            )

    def get_latest_run_results(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            run_row = conn.execute(
                """
                SELECT id FROM optimization_runs
                WHERE finished_at IS NOT NULL
                ORDER BY id DESC LIMIT 1
                """
            ).fetchone()
            if run_row is None:
                return []

            rows = conn.execute(
                """
                SELECT * FROM config_results
                WHERE run_id = ?
                ORDER BY composite_score DESC
                """,
                (run_row["id"],),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_latest_run_summary(self) -> OptimizationRunSummary | None:
        with self._connect() as conn:
            run = conn.execute(
                """
                SELECT * FROM optimization_runs
                WHERE finished_at IS NOT NULL
                ORDER BY id DESC LIMIT 1
                """
            ).fetchone()
            if run is None:
                return None

            best = conn.execute(
                """
                SELECT config_label, composite_score FROM config_results
                WHERE run_id = ? AND selected_best = 1
                LIMIT 1
                """,
                (run["id"],),
            ).fetchone()
            if best is None:
                best = conn.execute(
                    """
                    SELECT config_label, composite_score FROM config_results
                    WHERE run_id = ?
                    ORDER BY composite_score DESC LIMIT 1
                    """,
                    (run["id"],),
                ).fetchone()

        if best is None:
            return None

        return OptimizationRunSummary(
            run_id=run["id"],
            started_at=run["started_at"],
            finished_at=run["finished_at"],
            sample_size=run["sample_size"],
            total_configs=run["total_configs"],
            best_config_label=best["config_label"],
            best_composite_score=best["composite_score"],
        )

    def format_report_table(self) -> str:
        rows = self.get_latest_run_results()
        if not rows:
            return "No optimization runs recorded yet."

        headers = [
            "Config",
            "Faith",
            "AnsRel",
            "CtxPrec",
            "CtxRec",
            "Composite",
            "Best",
        ]
        lines = [" | ".join(headers), "-" * 100]
        for row in rows:
            lines.append(
                " | ".join(
                    [
                        row["config_label"][:45],
                        _fmt(row["faithfulness"]),
                        _fmt(row["answer_relevancy"]),
                        _fmt(row["context_precision"]),
                        _fmt(row["context_recall"]),
                        _fmt(row["composite_score"]),
                        "Y" if row["selected_best"] else "N",
                    ]
                )
            )
        return "\n".join(lines)


def _fmt(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}"
