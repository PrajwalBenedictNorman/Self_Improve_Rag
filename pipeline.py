"""Main orchestrator: ingest → index → retrieve → generate → evaluate."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Iterable

from llama_index.core import Document, SimpleDirectoryReader

from config import (
    EmbeddingConfigName,
    INGESTION_MANIFEST_PATH,
    PipelineConfig,
    ensure_state_dirs,
    get_settings,
    iter_pipeline_configs,
    load_best_config,
    setup_logging,
    validate_api_keys,
)
from ingestion.chunkers import get_chunker
from ingestion.embedder import build_embed_model
from optimizer.self_optimizer import SelfOptimizer, record_new_documents
from retrieval.retriever import RetrieverFactory

logger = logging.getLogger(__name__)


class RAGPipeline:
    """End-to-end self-improving RAG pipeline."""

    def __init__(self) -> None:
        setup_logging()
        self._settings = validate_api_keys()
        self._retriever_factory = RetrieverFactory()
        self._optimizer = SelfOptimizer()
        self._active_config = load_best_config() or self._default_config()

    @staticmethod
    def _default_config() -> PipelineConfig:
        return PipelineConfig(
            chunking=iter_pipeline_configs()[0].chunking,
            embedding=EmbeddingConfigName.STANDARD,
            rewrite=iter_pipeline_configs()[0].rewrite,
            top_k=get_settings().similarity_top_k,
        )

    @property
    def active_config(self) -> PipelineConfig:
        return self._active_config

    def reload_best_config(self) -> PipelineConfig:
        self._active_config = load_best_config() or self._default_config()
        logger.info("Loaded active config: %s", self._active_config.label())
        return self._active_config

    def ingest(self, path: str | Path, force: bool = False) -> dict[str, int]:
        """Ingest documents into all chunking×embedding namespaces (idempotent)."""
        docs_path = Path(path)
        if not docs_path.exists():
            raise FileNotFoundError(f"Ingest path not found: {docs_path}")

        documents = self._load_documents(docs_path)
        if not documents:
            raise FileNotFoundError(f"No documents found under {docs_path}")

        manifest = _load_ingestion_manifest()
        stats = {"documents_loaded": len(documents), "namespaces_updated": 0, "skipped": 0}

        # Unique (chunking, embedding) pairs — rewrite does not affect the index
        seen_pairs: set[tuple] = set()
        target_configs = []
        for config in iter_pipeline_configs():
            key = (config.chunking, config.embedding)
            if key not in seen_pairs:
                seen_pairs.add(key)
                target_configs.append(config)

        for config in target_configs:
            namespace = config.namespace()
            new_docs = _filter_new_documents(documents, manifest, namespace, force=force)
            if not new_docs:
                logger.info("Skipping namespace %s — no new/changed documents", namespace)
                stats["skipped"] += 1
                continue

            embed_model = build_embed_model(config.embedding)
            chunker = get_chunker(config.chunking, embed_model=embed_model)
            nodes = chunker.chunk(new_docs)
            logger.info(
                "Indexing %d nodes into namespace '%s' (%s)",
                len(nodes),
                namespace,
                config.label(),
            )
            self._retriever_factory.get_index(config, nodes=nodes)
            _update_manifest(manifest, namespace, new_docs)
            _save_ingestion_manifest(manifest)
            stats["namespaces_updated"] += 1
            # Avoid Gemini embedding free-tier burst (100 req/min)
            time.sleep(20)

        _save_ingestion_manifest(manifest)
        if stats["namespaces_updated"] > 0:
            record_new_documents(stats["namespaces_updated"])
        return stats

    def query(self, question: str, config: PipelineConfig | None = None) -> dict:
        config = config or self.reload_best_config()
        logger.info("Querying with config: %s", config.label())
        return self._retriever_factory.generate_answer(config, question)

    def optimize(self, **kwargs):
        report = self._optimizer.optimize(**kwargs)
        if report.best_config:
            self._active_config = report.best_config
        return report

    def should_reoptimize(self, force: bool = False) -> tuple[bool, str]:
        return self._optimizer.should_reoptimize(force=force)

    @staticmethod
    def _load_documents(path: Path) -> list[Document]:
        if path.is_file():
            reader = SimpleDirectoryReader(input_files=[str(path)])
        else:
            reader = SimpleDirectoryReader(input_dir=str(path), recursive=True)
        return reader.load_data()


def _doc_fingerprint(doc: Document) -> str:
    file_name = doc.metadata.get("file_name", doc.doc_id or "unknown")
    content_hash = hashlib.sha256(doc.get_content().encode("utf-8")).hexdigest()
    return f"{file_name}:{content_hash}"


def _load_ingestion_manifest() -> dict:
    ensure_state_dirs()
    if not INGESTION_MANIFEST_PATH.exists():
        return {"namespaces": {}}
    return json.loads(INGESTION_MANIFEST_PATH.read_text(encoding="utf-8"))


def _save_ingestion_manifest(manifest: dict) -> None:
    ensure_state_dirs()
    INGESTION_MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )


def _filter_new_documents(
    documents: Iterable[Document],
    manifest: dict,
    namespace: str,
    force: bool = False,
) -> list[Document]:
    if force:
        return list(documents)

    known = set(manifest.get("namespaces", {}).get(namespace, []))
    new_docs: list[Document] = []
    for doc in documents:
        fp = _doc_fingerprint(doc)
        if fp not in known:
            new_docs.append(doc)
    return new_docs


def _update_manifest(manifest: dict, namespace: str, documents: Iterable[Document]) -> None:
    namespaces = manifest.setdefault("namespaces", {})
    existing = set(namespaces.get(namespace, []))
    for doc in documents:
        existing.add(_doc_fingerprint(doc))
    namespaces[namespace] = sorted(existing)
