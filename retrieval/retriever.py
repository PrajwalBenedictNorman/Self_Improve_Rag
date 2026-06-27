"""LlamaIndex retriever and query engine builders per pipeline config."""

from __future__ import annotations

import logging
from typing import Any

from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.core.postprocessor import MetadataReplacementPostProcessor
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.vector_stores.pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from config import (
    ChunkingStrategy,
    PipelineConfig,
    get_settings,
    validate_api_keys,
)
from ingestion.embedder import build_embed_model, get_embedding_dimension
from retrieval.query_rewriter import QueryRewriter, get_query_rewriter

logger = logging.getLogger(__name__)


class RewritingRetriever(BaseRetriever):
    """Retriever that applies query rewriting before vector search."""

    def __init__(
        self,
        index: VectorStoreIndex,
        rewriter: QueryRewriter,
        similarity_top_k: int,
        use_sentence_window: bool = False,
    ) -> None:
        super().__init__()
        self._index = index
        self._rewriter = rewriter
        self._similarity_top_k = similarity_top_k
        self._use_sentence_window = use_sentence_window
        self._base_retriever = index.as_retriever(similarity_top_k=similarity_top_k)

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        query = query_bundle.query_str
        queries = self._rewriter.rewrite(query)
        logger.debug("Rewritten queries (%s): %s", self._rewriter.variant.value, queries)

        seen: dict[str, NodeWithScore] = {}
        for rewritten in queries:
            nodes = self._base_retriever.retrieve(rewritten)
            for node in nodes:
                node_id = node.node.node_id
                existing = seen.get(node_id)
                if existing is None or (node.score or 0.0) > (existing.score or 0.0):
                    seen[node_id] = node

        ranked = sorted(seen.values(), key=lambda n: n.score or 0.0, reverse=True)
        return ranked[: self._similarity_top_k]


class RetrieverFactory:
    """Build Pinecone-backed indexes and retrievers for a pipeline config."""

    def __init__(self) -> None:
        self._settings = validate_api_keys()
        self._pc = Pinecone(api_key=self._settings.pinecone_api_key)
        self._llm = GoogleGenAI(
            model=self._settings.gemini_model,
            api_key=self._settings.google_api_key,
        )

    def _index_name(self, dimension: int) -> str:
        base = self._settings.pinecone_index_name
        return f"{base}-d{dimension}"

    def ensure_index(self, dimension: int) -> None:
        index_name = self._index_name(dimension)
        existing = {idx.name for idx in self._pc.list_indexes()}
        if index_name in existing:
            info = self._pc.describe_index(index_name)
            if info.dimension != dimension:
                raise ValueError(
                    f"Pinecone index '{index_name}' has dimension {info.dimension}, "
                    f"but config requires {dimension}."
                )
            return

        logger.info(
            "Creating Pinecone index '%s' (dim=%s, metric=cosine)",
            index_name,
            dimension,
        )
        self._pc.create_index(
            name=index_name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(
                cloud=self._settings.pinecone_cloud,
                region=self._settings.pinecone_region,
            ),
        )

    def get_vector_store(self, namespace: str, dimension: int) -> PineconeVectorStore:
        self.ensure_index(dimension)
        pinecone_index = self._pc.Index(self._index_name(dimension))
        return PineconeVectorStore(
            pinecone_index=pinecone_index,
            namespace=namespace,
        )

    def get_index(
        self,
        config: PipelineConfig,
        nodes: list | None = None,
    ) -> VectorStoreIndex:
        embed_model = build_embed_model(config.embedding)
        dimension = get_embedding_dimension(config.embedding)
        vector_store = self.get_vector_store(config.namespace(), dimension)

        Settings.embed_model = embed_model
        Settings.llm = self._llm

        if nodes:
            storage_context = StorageContext.from_defaults(vector_store=vector_store)
            return VectorStoreIndex(
                nodes,
                embed_model=embed_model,
                storage_context=storage_context,
                show_progress=True,
            )

        return VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            embed_model=embed_model,
        )

    def get_rewriting_retriever(self, config: PipelineConfig) -> RewritingRetriever:
        index = self.get_index(config)
        rewriter = get_query_rewriter(config.rewrite, self._llm)
        use_sentence_window = config.chunking == ChunkingStrategy.SENTENCE_WINDOW
        return RewritingRetriever(
            index=index,
            rewriter=rewriter,
            similarity_top_k=config.top_k,
            use_sentence_window=use_sentence_window,
        )

    def get_query_engine(self, config: PipelineConfig):
        retriever = self.get_rewriting_retriever(config)
        node_postprocessors: list[Any] = []
        if config.chunking == ChunkingStrategy.SENTENCE_WINDOW:
            node_postprocessors.append(
                MetadataReplacementPostProcessor(target_metadata_key="window")
            )

        from llama_index.core.query_engine import RetrieverQueryEngine

        return RetrieverQueryEngine.from_args(
            retriever=retriever,
            llm=self._llm,
            node_postprocessors=node_postprocessors,
        )

    def generate_answer(self, config: PipelineConfig, question: str) -> dict[str, Any]:
        engine = self.get_query_engine(config)
        response = engine.query(question)
        contexts = []
        for node in response.source_nodes:
            text = node.node.get_content()
            if text:
                contexts.append(text)
        return {
            "answer": str(response),
            "contexts": contexts,
            "source_nodes": response.source_nodes,
        }

    def retrieve_contexts(self, config: PipelineConfig, question: str) -> list[str]:
        retriever = self.get_rewriting_retriever(config)
        nodes = retriever.retrieve(question)
        if config.chunking == ChunkingStrategy.SENTENCE_WINDOW:
            contexts = []
            for node in nodes:
                window = node.node.metadata.get("window")
                contexts.append(window or node.node.get_content())
            return contexts
        return [node.node.get_content() for node in nodes]
