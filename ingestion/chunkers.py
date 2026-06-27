"""Interchangeable document chunking strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from llama_index.core import Document
from llama_index.core.node_parser import (
    SemanticSplitterNodeParser,
    SentenceSplitter,
    SentenceWindowNodeParser,
)
from llama_index.core.schema import BaseNode

from config import CHUNKING_CONFIGS, ChunkingConfigSpec, ChunkingStrategy


class BaseChunker(ABC):
    """Common interface for all chunking strategies."""

    strategy: ChunkingStrategy

    @abstractmethod
    def chunk(self, documents: Sequence[Document]) -> list[BaseNode]:
        """Split documents into retrieval-ready nodes."""


class FixedSlidingChunker(BaseChunker):
    strategy = ChunkingStrategy.FIXED_SLIDING

    def __init__(self, spec: ChunkingConfigSpec | None = None) -> None:
        spec = spec or CHUNKING_CONFIGS[ChunkingStrategy.FIXED_SLIDING]
        self._parser = SentenceSplitter(
            chunk_size=spec.chunk_size,
            chunk_overlap=spec.chunk_overlap,
        )

    def chunk(self, documents: Sequence[Document]) -> list[BaseNode]:
        return self._parser.get_nodes_from_documents(list(documents))


class SemanticChunker(BaseChunker):
    strategy = ChunkingStrategy.SEMANTIC

    def __init__(
        self,
        embed_model,
        spec: ChunkingConfigSpec | None = None,
    ) -> None:
        spec = spec or CHUNKING_CONFIGS[ChunkingStrategy.SEMANTIC]
        self._parser = SemanticSplitterNodeParser(
            embed_model=embed_model,
            breakpoint_percentile_threshold=spec.semantic_breakpoint_percentile,
        )

    def chunk(self, documents: Sequence[Document]) -> list[BaseNode]:
        return self._parser.get_nodes_from_documents(list(documents))


class SentenceWindowChunker(BaseChunker):
    strategy = ChunkingStrategy.SENTENCE_WINDOW

    def __init__(self, spec: ChunkingConfigSpec | None = None) -> None:
        spec = spec or CHUNKING_CONFIGS[ChunkingStrategy.SENTENCE_WINDOW]
        self._parser = SentenceWindowNodeParser.from_defaults(
            window_size=spec.sentence_window_size,
            window_metadata_key="window",
            original_text_metadata_key="original_text",
        )

    def chunk(self, documents: Sequence[Document]) -> list[BaseNode]:
        return self._parser.get_nodes_from_documents(list(documents))


def get_chunker(strategy: ChunkingStrategy, embed_model=None) -> BaseChunker:
    if strategy == ChunkingStrategy.FIXED_SLIDING:
        return FixedSlidingChunker()
    if strategy == ChunkingStrategy.SEMANTIC:
        if embed_model is None:
            raise ValueError("Semantic chunking requires an embed_model")
        return SemanticChunker(embed_model=embed_model)
    if strategy == ChunkingStrategy.SENTENCE_WINDOW:
        return SentenceWindowChunker()
    raise ValueError(f"Unsupported chunking strategy: {strategy}")
