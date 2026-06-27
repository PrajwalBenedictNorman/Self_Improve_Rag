"""Google text-embedding-004 wrappers with configurable task types."""

from __future__ import annotations

import logging
from typing import Any

from google.genai.types import EmbedContentConfig
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding

from config import EMBEDDING_CONFIGS, EmbeddingConfigName, EmbeddingConfigSpec, get_settings

logger = logging.getLogger(__name__)


class ConfigurableGoogleEmbedding(GoogleGenAIEmbedding):
    """GoogleGenAIEmbedding with explicit document/query task types and optional dims."""

    def __init__(
        self,
        spec: EmbeddingConfigSpec,
        **kwargs: Any,
    ) -> None:
        embedding_config = None
        if spec.output_dimensionality is not None:
            embedding_config = EmbedContentConfig(
                task_type=spec.task_type,
                output_dimensionality=spec.output_dimensionality,
            )
        super().__init__(
            model_name=spec.model_name,
            embedding_config=embedding_config,
            **kwargs,
        )
        object.__setattr__(self, "_doc_task_type", spec.task_type)
        object.__setattr__(self, "_query_task_type", spec.query_task_type)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embed_texts([text], task_type=self._doc_task_type)[0]

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return self._embed_texts(texts, task_type=self._doc_task_type)

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._embed_texts([query], task_type=self._query_task_type)[0]

    async def _aget_query_embedding(self, query: str) -> list[float]:
        embeddings = await self._aembed_texts(
            [query],
            task_type=self._query_task_type,
        )
        return embeddings[0]


def build_embed_model(name: EmbeddingConfigName) -> ConfigurableGoogleEmbedding:
    settings = get_settings()
    spec = EMBEDDING_CONFIGS[name].model_copy(
        update={"model_name": settings.embedding_model},
    )
    logger.debug(
        "Building embed model %s (dims=%s, task=%s)",
        name.value,
        spec.vector_dimension,
        spec.task_type,
    )
    return ConfigurableGoogleEmbedding(
        spec=spec,
        api_key=settings.google_api_key,
        embed_batch_size=32,
    )


def get_embedding_dimension(name: EmbeddingConfigName) -> int:
    return EMBEDDING_CONFIGS[name].vector_dimension


def probe_embedding_dimension(name: EmbeddingConfigName | None = None) -> int:
    """Return live vector size from the API (useful when model output dims differ from defaults)."""
    model = build_embed_model(name or EmbeddingConfigName.STANDARD)
    return len(model.get_text_embedding("dimension probe"))
