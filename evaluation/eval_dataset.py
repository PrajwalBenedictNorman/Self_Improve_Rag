"""Evaluation QA dataset generation and loading."""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path

from llama_index.core import SimpleDirectoryReader
from llama_index.llms.google_genai import GoogleGenAI
from pydantic import BaseModel, Field

from config import EVAL_DATASET_PATH, SAMPLE_DOCS_DIR, ensure_state_dirs, get_settings

logger = logging.getLogger(__name__)


class EvalExample(BaseModel):
    question: str
    ground_truth: str
    source_doc: str | None = None


class EvalDataset(BaseModel):
    examples: list[EvalExample] = Field(default_factory=list)

    def sample(self, size: int | None) -> EvalDataset:
        if size is None or size >= len(self.examples):
            return self
        sampled = random.sample(self.examples, size)
        return EvalDataset(examples=sampled)

    def save(self, path: Path | None = None) -> None:
        ensure_state_dirs()
        target = path or EVAL_DATASET_PATH
        target.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | None = None) -> EvalDataset:
        target = path or EVAL_DATASET_PATH
        if not target.exists():
            return cls()
        return cls.model_validate_json(target.read_text(encoding="utf-8"))


def _generate_from_docs(docs_path: Path, num_questions: int = 8) -> EvalDataset:
    settings = get_settings()
    reader = SimpleDirectoryReader(input_dir=str(docs_path), recursive=True)
    documents = reader.load_data()
    if not documents:
        raise FileNotFoundError(f"No documents found in {docs_path}")

    llm = GoogleGenAI(model=settings.gemini_model, api_key=settings.google_api_key)
    corpus = "\n\n".join(
        f"--- Document: {doc.metadata.get('file_name', 'unknown')} ---\n{doc.text[:3000]}"
        for doc in documents[:5]
    )
    prompt = (
        "Create an evaluation dataset for a RAG system from the corpus below.\n"
        f"Return EXACTLY {num_questions} question/answer pairs as a JSON array.\n"
        "Each item must have keys: question, ground_truth, source_doc.\n"
        "Ground truth answers must be factual and directly supported by the corpus.\n"
        "Vary question difficulty (factual, comparative, multi-hop).\n\n"
        f"Corpus:\n{corpus}\n\n"
        "JSON array:"
    )
    response = str(llm.complete(prompt)).strip()
    cleaned = response
    if cleaned.startswith("```"):
        cleaned = cleaned.split("```", 2)[1]
        if cleaned.startswith("json"):
            cleaned = cleaned[4:]
        cleaned = cleaned.strip()

    raw_items = json.loads(cleaned)
    examples = [EvalExample.model_validate(item) for item in raw_items]
    return EvalDataset(examples=examples)


def load_or_create_eval_dataset(
    docs_path: Path | None = None,
    force_regenerate: bool = False,
    num_questions: int = 8,
) -> EvalDataset:
    docs_path = docs_path or SAMPLE_DOCS_DIR
    if EVAL_DATASET_PATH.exists() and not force_regenerate:
        dataset = EvalDataset.load()
        if dataset.examples:
            logger.info("Loaded %d eval examples from disk", len(dataset.examples))
            return dataset

    logger.info("Generating eval dataset from %s using Gemini", docs_path)
    dataset = _generate_from_docs(docs_path, num_questions=num_questions)
    dataset.save()
    logger.info("Saved %d eval examples to %s", len(dataset.examples), EVAL_DATASET_PATH)
    return dataset
