"""Query rewriting variants using Gemini Flash."""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod

from llama_index.core.llms import LLM

from config import RewriteVariant

logger = logging.getLogger(__name__)


class QueryRewriter(ABC):
    variant: RewriteVariant

    @abstractmethod
    def rewrite(self, query: str) -> list[str]:
        """Return one or more queries to retrieve against."""


class PassthroughRewriter(QueryRewriter):
    variant = RewriteVariant.PASSTHROUGH

    def rewrite(self, query: str) -> list[str]:
        return [query.strip()]


class SingleExpansionRewriter(QueryRewriter):
    """HyDE-style paraphrase / hypothetical answer expansion."""

    variant = RewriteVariant.SINGLE_EXPANSION

    def __init__(self, llm: LLM) -> None:
        self._llm = llm

    def rewrite(self, query: str) -> list[str]:
        prompt = (
            "You are a search query optimizer for a retrieval system.\n"
            "Given the user question, produce ONE improved search query that:\n"
            "1) preserves the original intent,\n"
            "2) adds useful synonyms or domain terms,\n"
            "3) optionally includes a short hypothetical answer phrase (HyDE-style).\n"
            "Return ONLY the rewritten query text, no quotes or explanation.\n\n"
            f"Question: {query.strip()}\n"
            "Rewritten query:"
        )
        response = self._llm.complete(prompt)
        rewritten = str(response).strip()
        if not rewritten:
            logger.warning("Empty rewrite; falling back to original query")
            return [query.strip()]
        return [rewritten]


class MultiQueryRewriter(QueryRewriter):
    """Decompose a complex question into 2-3 focused sub-queries."""

    variant = RewriteVariant.MULTI_QUERY

    def __init__(self, llm: LLM, max_sub_queries: int = 3) -> None:
        self._llm = llm
        self._max_sub_queries = max_sub_queries

    def rewrite(self, query: str) -> list[str]:
        prompt = (
            "Break the following complex question into 2-3 focused sub-questions "
            "that together cover all information needed to answer it.\n"
            "Return ONLY a JSON array of strings.\n\n"
            f"Question: {query.strip()}\n"
            "JSON:"
        )
        response = str(self._llm.complete(prompt)).strip()
        sub_queries = self._parse_sub_queries(response)
        if not sub_queries:
            logger.warning("Failed to parse sub-queries; using original query")
            return [query.strip()]
        return sub_queries[: self._max_sub_queries]

    def _parse_sub_queries(self, raw: str) -> list[str]:
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except json.JSONDecodeError:
            pass
        lines = [line.strip("-• \t") for line in cleaned.splitlines() if line.strip()]
        return [line for line in lines if line]


def get_query_rewriter(variant: RewriteVariant, llm: LLM) -> QueryRewriter:
    if variant == RewriteVariant.PASSTHROUGH:
        return PassthroughRewriter()
    if variant == RewriteVariant.SINGLE_EXPANSION:
        return SingleExpansionRewriter(llm=llm)
    if variant == RewriteVariant.MULTI_QUERY:
        return MultiQueryRewriter(llm=llm)
    raise ValueError(f"Unsupported rewrite variant: {variant}")
