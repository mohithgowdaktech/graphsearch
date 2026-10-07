"""Second-stage re-ranking of retrieval candidates.

First-stage retrieval (dense cosine + BM25 fused with RRF, see
``vectorstore.py``) scores the query and each chunk *independently* — fast,
but it never looks at a (query, chunk) pair jointly. A re-ranker takes the
top-N first-stage candidates and reorders them with a more accurate but more
expensive model, then returns the best ``top_k``.

Three implementations ship:

- ``NoopReranker`` — identity. The default: keeps the zero-dependency,
  offline-first stack intact (no extra model, no API call).
- ``LLMReranker`` — asks the configured generative LLM to rank the candidates.
  Works through any OpenAI/Anthropic backend (including a proxy). Degrades
  gracefully: any error or unparseable response falls back to the original
  first-stage order, so re-ranking can never break search.
- ``CrossEncoderReranker`` — a local sentence-transformers cross-encoder.
  Most accurate per-dollar and fully offline, but pulls in torch.

To add another backend, subclass ``Reranker`` and register it in
``create_reranker``.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from .config import Settings
from .llm import LLM
from .vectorstore import SearchHit

# Bound the tokens we send to an LLM re-ranker: long chunks are truncated to
# this many characters in the ranking prompt. The full text is still returned.
_MAX_PASSAGE_CHARS = 500


class Reranker(ABC):
    @abstractmethod
    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        """Reorder ``hits`` by relevance to ``query`` and return the best ``top_k``."""


class NoopReranker(Reranker):
    """Identity re-ranker: trust the first-stage order, just truncate to ``top_k``."""

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        return hits[:top_k]


class LLMReranker(Reranker):
    """Re-rank candidates with a generative LLM.

    The LLM reads the query and every candidate together and returns an
    ordering. This is far more accurate than independent vector scoring for
    nuanced relevance, at the cost of one extra LLM call per search.
    """

    def __init__(self, llm: LLM) -> None:
        self._llm = llm

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        if len(hits) <= 1:
            return hits[:top_k]

        prompt = self._build_prompt(query, hits)
        try:
            response = self._llm.complete(prompt)
        except Exception:
            # Never let a re-ranking failure break retrieval — fall back to
            # the first-stage order.
            return hits[:top_k]

        order = self._parse_order(response, len(hits))
        if not order:
            return hits[:top_k]

        ranked = [hits[i] for i in order]
        # Append any candidates the model omitted, preserving first-stage order.
        mentioned = set(order)
        ranked.extend(hit for i, hit in enumerate(hits) if i not in mentioned)

        # Assign descending synthetic scores so ``score`` reflects the final
        # ranking stage (the LLM gives an order, not calibrated scores).
        n = len(ranked)
        reranked = [
            SearchHit(
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                document_title=hit.document_title,
                text=hit.text,
                score=round((n - rank) / n, 6),
                idx=hit.idx,
            )
            for rank, hit in enumerate(ranked)
        ]
        return reranked[:top_k]

    @staticmethod
    def _build_prompt(query: str, hits: list[SearchHit]) -> str:
        passages = "\n".join(
            f"[{i + 1}] {hit.text[:_MAX_PASSAGE_CHARS]}" for i, hit in enumerate(hits)
        )
        return (
            "You are a search re-ranking engine. Given a query and numbered "
            "passages, order the passages from most to least relevant to the "
            "query.\n\n"
            f"Query: {query}\n\n"
            f"Passages:\n{passages}\n\n"
            "Respond with ONLY the passage numbers, most relevant first, "
            "comma-separated. Example: 3,1,4,2. Do not include any other text."
        )

    @staticmethod
    def _parse_order(response: str, n: int) -> list[int]:
        """Extract a 0-based, de-duplicated, in-range ordering from the response."""
        seen: set[int] = set()
        order: list[int] = []
        for match in re.findall(r"\d+", response):
            idx = int(match) - 1  # prompt is 1-indexed
            if 0 <= idx < n and idx not in seen:
                seen.add(idx)
                order.append(idx)
        return order


class CrossEncoderReranker(Reranker):
    """Local cross-encoder re-ranker via sentence-transformers.

    Scores each (query, chunk) pair jointly with a transformer and sorts by
    score. Fully offline and API-cost-free, but requires torch.
    """

    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "The 'sentence-transformers' package is required for "
                "GRAPHSEARCH_RERANK=cross_encoder. "
                "Install it with: pip install graphsearch-rag[local]"
            ) from exc
        self._model = CrossEncoder(model_name)

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        if len(hits) <= 1:
            return hits[:top_k]
        scores = self._model.predict([(query, hit.text) for hit in hits])
        ranked = sorted(zip(hits, scores, strict=True), key=lambda p: p[1], reverse=True)
        return [
            SearchHit(
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                document_title=hit.document_title,
                text=hit.text,
                score=float(score),
                idx=hit.idx,
            )
            for hit, score in ranked[:top_k]
        ]


def create_reranker(settings: Settings, *, llm: LLM) -> Reranker:
    strategy = settings.rerank.lower()
    if strategy == "none":
        return NoopReranker()
    if strategy == "llm":
        return LLMReranker(llm)
    if strategy == "cross_encoder":
        return CrossEncoderReranker(settings.cross_encoder_model)
    raise ValueError(f"Unknown rerank strategy: {settings.rerank!r}")
