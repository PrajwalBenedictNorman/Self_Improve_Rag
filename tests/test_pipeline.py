"""Unit tests for chunkers and composite scoring."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from llama_index.core import Document

from config import (
    ChunkingStrategy,
    MetricWeights,
    PipelineConfig,
    compute_composite_score,
)
from ingestion.chunkers import (
    FixedSlidingChunker,
    SentenceWindowChunker,
    get_chunker,
)
from retrieval.query_rewriter import (
    MultiQueryRewriter,
    PassthroughRewriter,
    SingleExpansionRewriter,
)


SAMPLE_TEXT = (
    "Retrieval-Augmented Generation combines search with language models. "
    "Chunking splits documents into nodes. "
    "Embeddings map text to vectors for similarity search. "
    "RAGAS evaluates faithfulness and relevancy. "
    "Self-optimization selects the best pipeline configuration."
)


@pytest.fixture
def sample_documents() -> list[Document]:
    return [Document(text=SAMPLE_TEXT, metadata={"file_name": "sample.txt"})]


def test_fixed_sliding_chunker_produces_nodes(sample_documents: list[Document]) -> None:
    chunker = FixedSlidingChunker()
    nodes = chunker.chunk(sample_documents)
    assert len(nodes) >= 1
    assert all(node.get_content() for node in nodes)


def test_sentence_window_chunker_adds_window_metadata(
    sample_documents: list[Document],
) -> None:
    chunker = SentenceWindowChunker()
    nodes = chunker.chunk(sample_documents)
    assert len(nodes) >= 1
    assert "window" in nodes[0].metadata
    assert "original_text" in nodes[0].metadata


def test_get_chunker_factory(sample_documents: list[Document]) -> None:
    chunker = get_chunker(ChunkingStrategy.FIXED_SLIDING)
    nodes = chunker.chunk(sample_documents)
    assert nodes
    assert chunker.strategy == ChunkingStrategy.FIXED_SLIDING

    window = get_chunker(ChunkingStrategy.SENTENCE_WINDOW)
    assert window.strategy == ChunkingStrategy.SENTENCE_WINDOW


def test_semantic_chunker_requires_embed_model() -> None:
    with pytest.raises(ValueError, match="requires an embed_model"):
        get_chunker(ChunkingStrategy.SEMANTIC)


def test_passthrough_rewriter() -> None:
    rewriter = PassthroughRewriter()
    assert rewriter.rewrite("  What is RAG?  ") == ["What is RAG?"]


def test_single_expansion_rewriter_uses_llm() -> None:
    llm = MagicMock()
    llm.complete.return_value = "expanded retrieval augmented generation query"
    rewriter = SingleExpansionRewriter(llm=llm)
    result = rewriter.rewrite("What is RAG?")
    assert result == ["expanded retrieval augmented generation query"]
    llm.complete.assert_called_once()


def test_multi_query_rewriter_parses_json() -> None:
    llm = MagicMock()
    llm.complete.return_value = '["What is chunking?", "How does RAG work?"]'
    rewriter = MultiQueryRewriter(llm=llm)
    result = rewriter.rewrite("Explain chunking and RAG")
    assert len(result) == 2


def test_compute_composite_score_weighted_average() -> None:
    metrics = {
        "faithfulness": 1.0,
        "answer_relevancy": 0.0,
        "context_precision": 0.0,
        "context_recall": 0.0,
    }
    weights = MetricWeights(
        faithfulness=1.0,
        answer_relevancy=0.0,
        context_precision=0.0,
        context_recall=0.0,
    )
    assert compute_composite_score(metrics, weights) == pytest.approx(1.0)


def test_compute_composite_score_default_weights() -> None:
    metrics = {
        "faithfulness": 0.8,
        "answer_relevancy": 0.6,
        "context_precision": 0.7,
        "context_recall": 0.5,
    }
    score = compute_composite_score(metrics)
    assert 0.0 <= score <= 1.0
    assert score == pytest.approx(0.66, rel=1e-3)


def test_pipeline_config_hash_is_stable() -> None:
    config = PipelineConfig(
        chunking=ChunkingStrategy.FIXED_SLIDING,
        embedding="standard",
        rewrite="passthrough",
    )
    assert config.config_hash() == config.config_hash()
    assert config.namespace() == "fixed_sliding__standard"


def test_pipeline_config_label() -> None:
    config = PipelineConfig(
        chunking=ChunkingStrategy.SEMANTIC,
        embedding="reduced_dim",
        rewrite="multi_query",
    )
    assert "semantic" in config.label()
    assert "reduced_dim" in config.label()
    assert "multi_query" in config.label()
