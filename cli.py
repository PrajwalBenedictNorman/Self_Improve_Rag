"""CLI entrypoint for the self-improving RAG pipeline."""

from __future__ import annotations

import argparse
import logging
import sys

from config import (
    ChunkingStrategy,
    EmbeddingConfigName,
    PipelineConfig,
    RewriteVariant,
    setup_logging,
)
from evaluation.metrics_store import MetricsStore
from pipeline import RAGPipeline

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Self-Improving RAG Pipeline — ingest, optimize, query, report",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        help="Logging level (DEBUG, INFO, WARNING, ERROR)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Ingest documents into Pinecone")
    ingest.add_argument("--path", default="data/sample_docs/", help="Docs file or directory")
    ingest.add_argument("--force", action="store_true", help="Re-ingest even if unchanged")

    optimize = sub.add_parser("optimize", help="Run config grid search and select best")
    optimize.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Evaluate on a random subset of the eval set (cost control)",
    )
    optimize.add_argument(
        "--force",
        action="store_true",
        help="Run even if reoptimization thresholds are not met",
    )
    optimize.add_argument(
        "--regenerate-eval",
        action="store_true",
        help="Regenerate eval QA pairs from sample docs",
    )

    query = sub.add_parser("query", help="Answer a question using the best config")
    query.add_argument("question", help="Natural language question")

    report = sub.add_parser("report", help="Print latest optimization comparison table")
    report.add_argument(
        "--export",
        default=None,
        help="Optional path to export the report as plain text",
    )

    compare = sub.add_parser("compare", help="Compare two specific configs (before/after)")
    compare.add_argument("--chunk-a", default="fixed_sliding")
    compare.add_argument("--embed-a", default="standard")
    compare.add_argument("--rewrite-a", default="passthrough")
    compare.add_argument("--chunk-b", default="semantic")
    compare.add_argument("--embed-b", default="standard")
    compare.add_argument("--rewrite-b", default="single_expansion")
    compare.add_argument("--sample-size", type=int, default=3)

    return parser


def _make_config(chunk: str, embed: str, rewrite: str) -> PipelineConfig:
    return PipelineConfig(
        chunking=ChunkingStrategy(chunk),
        embedding=EmbeddingConfigName(embed),
        rewrite=RewriteVariant(rewrite),
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(args.log_level)

    try:
        if args.command == "report":
            store = MetricsStore()
            table = store.format_report_table()
            print(table)
            if args.export:
                with open(args.export, "w", encoding="utf-8") as fh:
                    fh.write(table)
                logger.info("Report exported to %s", args.export)
            return 0

        pipeline = RAGPipeline()

        if args.command == "ingest":
            stats = pipeline.ingest(args.path, force=args.force)
            print(
                f"Ingestion complete: {stats['documents_loaded']} docs, "
                f"{stats['namespaces_updated']} namespaces updated, "
                f"{stats['skipped']} skipped"
            )
            should, reason = pipeline.should_reoptimize()
            if should:
                print(f"Hint: reoptimization recommended — {reason}")
            return 0

        if args.command == "optimize":
            report = pipeline.optimize(
                sample_size=args.sample_size,
                force=args.force,
                regenerate_eval=args.regenerate_eval,
            )
            if report.run_id == -1:
                print("Optimization skipped (thresholds not met). Use --force to run anyway.")
                return 0
            print(report.to_table())
            return 0

        if args.command == "query":
            result = pipeline.query(args.question)
            print(result["answer"])
            return 0

        if args.command == "compare":
            text = pipeline._optimizer.compare_configs(
                _make_config(args.chunk_a, args.embed_a, args.rewrite_a),
                _make_config(args.chunk_b, args.embed_b, args.rewrite_b),
                sample_size=args.sample_size,
            )
            print(text)
            return 0

    except EnvironmentError as exc:
        logger.error("%s", exc)
        return 1
    except Exception as exc:
        logger.exception("Command failed: %s", exc)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
