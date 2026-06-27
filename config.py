"""Central configuration for the self-improving RAG pipeline."""

from __future__ import annotations

import hashlib
import json
import logging
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_DOCS_DIR = DATA_DIR / "sample_docs"
STATE_DIR = PROJECT_ROOT / ".state"
EVAL_DATASET_PATH = STATE_DIR / "eval_dataset.json"
BEST_CONFIG_PATH = STATE_DIR / "best_config.json"
INGESTION_MANIFEST_PATH = STATE_DIR / "ingestion_manifest.json"
METRICS_DB_PATH = STATE_DIR / "metrics.db"


class ChunkingStrategy(str, Enum):
    FIXED_SLIDING = "fixed_sliding"
    SEMANTIC = "semantic"
    SENTENCE_WINDOW = "sentence_window"


class EmbeddingConfigName(str, Enum):
    STANDARD = "standard"
    REDUCED_DIM = "reduced_dim"


class RewriteVariant(str, Enum):
    PASSTHROUGH = "passthrough"
    SINGLE_EXPANSION = "single_expansion"
    MULTI_QUERY = "multi_query"


class EmbeddingConfigSpec(BaseModel):
    name: EmbeddingConfigName
    model_name: str = "text-embedding-004"
    task_type: str = "RETRIEVAL_DOCUMENT"
    query_task_type: str = "RETRIEVAL_QUERY"
    output_dimensionality: int | None = None

    @property
    def vector_dimension(self) -> int:
        if self.output_dimensionality is not None:
            return self.output_dimensionality
        return get_default_embedding_dimension()


def get_default_embedding_dimension() -> int:
    """Full embedding size for the configured model (768 for text-embedding-004, 3072 for gemini-embedding-2)."""
    settings = get_settings()
    model = settings.embedding_model.lower()
    if "embedding-2" in model or "gemini-embedding-001" in model:
        return 3072
    return 768


class ChunkingConfigSpec(BaseModel):
    name: ChunkingStrategy
    chunk_size: int = 512
    chunk_overlap: int = 50
    semantic_breakpoint_percentile: float = 95.0
    sentence_window_size: int = 3


class RewriteConfigSpec(BaseModel):
    name: RewriteVariant
    max_sub_queries: int = 3


class MetricWeights(BaseModel):
    faithfulness: float = 0.30
    answer_relevancy: float = 0.30
    context_precision: float = 0.20
    context_recall: float = 0.20

    @field_validator("*", mode="before")
    @classmethod
    def non_negative(cls, value: float) -> float:
        if value < 0:
            raise ValueError("Metric weights must be non-negative")
        return value

    def normalized(self) -> dict[str, float]:
        total = (
            self.faithfulness
            + self.answer_relevancy
            + self.context_precision
            + self.context_recall
        )
        if total == 0:
            raise ValueError("At least one metric weight must be positive")
        return {
            "faithfulness": self.faithfulness / total,
            "answer_relevancy": self.answer_relevancy / total,
            "context_precision": self.context_precision / total,
            "context_recall": self.context_recall / total,
        }


class PipelineConfig(BaseModel):
    chunking: ChunkingStrategy
    embedding: EmbeddingConfigName
    rewrite: RewriteVariant
    top_k: int = 4

    def namespace(self) -> str:
        return f"{self.chunking.value}__{self.embedding.value}"

    def config_hash(self) -> str:
        payload = self.model_dump(mode="json")
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        return digest[:16]

    def label(self) -> str:
        return (
            f"chunk={self.chunking.value} | "
            f"embed={self.embedding.value} | "
            f"rewrite={self.rewrite.value}"
        )


class OptimizationSettings(BaseModel):
    metric_weights: MetricWeights = Field(default_factory=MetricWeights)
    reoptimize_after_days: int = 7
    reoptimize_after_new_docs: int = 1
    default_sample_size: int | None = None


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    google_api_key: str = Field(default="", alias="GOOGLE_API_KEY")
    pinecone_api_key: str = Field(default="", alias="PINECONE_API_KEY")
    pinecone_index_name: str = Field(
        default="self-improving-rag", alias="PINECONE_INDEX_NAME"
    )
    pinecone_cloud: str = Field(default="aws", alias="PINECONE_CLOUD")
    pinecone_region: str = Field(default="us-east-1", alias="PINECONE_REGION")
    gemini_model: str = Field(default="gemini-2.0-flash", alias="GEMINI_MODEL")
    embedding_model: str = Field(default="text-embedding-004", alias="EMBEDDING_MODEL")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    similarity_top_k: int = Field(default=4, alias="SIMILARITY_TOP_K")


EMBEDDING_CONFIGS: dict[EmbeddingConfigName, EmbeddingConfigSpec] = {
    EmbeddingConfigName.STANDARD: EmbeddingConfigSpec(
        name=EmbeddingConfigName.STANDARD,
        task_type="RETRIEVAL_DOCUMENT",
        query_task_type="RETRIEVAL_QUERY",
        output_dimensionality=None,
    ),
    EmbeddingConfigName.REDUCED_DIM: EmbeddingConfigSpec(
        name=EmbeddingConfigName.REDUCED_DIM,
        task_type="RETRIEVAL_DOCUMENT",
        query_task_type="RETRIEVAL_QUERY",
        output_dimensionality=256,
    ),
}

CHUNKING_CONFIGS: dict[ChunkingStrategy, ChunkingConfigSpec] = {
    ChunkingStrategy.FIXED_SLIDING: ChunkingConfigSpec(
        name=ChunkingStrategy.FIXED_SLIDING,
        chunk_size=512,
        chunk_overlap=50,
    ),
    ChunkingStrategy.SEMANTIC: ChunkingConfigSpec(
        name=ChunkingStrategy.SEMANTIC,
        semantic_breakpoint_percentile=95.0,
    ),
    ChunkingStrategy.SENTENCE_WINDOW: ChunkingConfigSpec(
        name=ChunkingStrategy.SENTENCE_WINDOW,
        sentence_window_size=3,
    ),
}

REWRITE_CONFIGS: dict[RewriteVariant, RewriteConfigSpec] = {
    RewriteVariant.PASSTHROUGH: RewriteConfigSpec(name=RewriteVariant.PASSTHROUGH),
    RewriteVariant.SINGLE_EXPANSION: RewriteConfigSpec(
        name=RewriteVariant.SINGLE_EXPANSION
    ),
    RewriteVariant.MULTI_QUERY: RewriteConfigSpec(
        name=RewriteVariant.MULTI_QUERY,
        max_sub_queries=3,
    ),
}

DEFAULT_OPTIMIZATION = OptimizationSettings()


def iter_pipeline_configs() -> list[PipelineConfig]:
    configs: list[PipelineConfig] = []
    for chunking in ChunkingStrategy:
        for embedding in EmbeddingConfigName:
            for rewrite in RewriteVariant:
                configs.append(
                    PipelineConfig(
                        chunking=chunking,
                        embedding=embedding,
                        rewrite=rewrite,
                    )
                )
    return configs


def compute_composite_score(
    metrics: dict[str, float | None],
    weights: MetricWeights | None = None,
) -> float:
    """Weighted composite score across RAGAS metrics (higher is better)."""
    normalized = (weights or DEFAULT_OPTIMIZATION.metric_weights).normalized()
    score = 0.0
    for metric_name, weight in normalized.items():
        value = metrics.get(metric_name)
        if value is None:
            continue
        score += weight * float(value)
    return score


def setup_logging(level: str | None = None) -> None:
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, (level or settings.log_level).upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def get_settings() -> AppSettings:
    return AppSettings()


def ensure_state_dirs() -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLE_DOCS_DIR.mkdir(parents=True, exist_ok=True)


def validate_api_keys(require_pinecone: bool = True) -> AppSettings:
    settings = get_settings()
    missing: list[str] = []
    if not settings.google_api_key:
        missing.append("GOOGLE_API_KEY")
    if require_pinecone and not settings.pinecone_api_key:
        missing.append("PINECONE_API_KEY")
    if missing:
        raise EnvironmentError(
            f"Missing required environment variables: {', '.join(missing)}. "
            "Copy .env.example to .env and fill in your keys."
        )
    return settings


def load_best_config(default: PipelineConfig | None = None) -> PipelineConfig | None:
    ensure_state_dirs()
    if not BEST_CONFIG_PATH.exists():
        return default
    data = json.loads(BEST_CONFIG_PATH.read_text(encoding="utf-8"))
    return PipelineConfig.model_validate(data)


def save_best_config(config: PipelineConfig) -> None:
    ensure_state_dirs()
    BEST_CONFIG_PATH.write_text(
        config.model_dump_json(indent=2),
        encoding="utf-8",
    )


def config_to_dict(config: PipelineConfig) -> dict[str, Any]:
    return config.model_dump(mode="json")
