"""Factory: name + settings → Chunker instance."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .base import Chunker
from .extras import ContextualChunker, NltkSentenceChunker, SemanticChunker, SpacySentenceChunker
from .strategies import (
    FixedChunker,
    HtmlChunker,
    LatexChunker,
    MarkdownChunker,
    ParagraphChunker,
    RecursiveChunker,
    SentenceChunker,
)
from .topic import LdaTopicChunker

if TYPE_CHECKING:
    from ..config import Settings
    from ..embeddings import Embedder
    from ..llm import LLM

CHUNKING_STRATEGIES = (
    "paragraph",
    "fixed",
    "sentence",
    "recursive",
    "markdown",
    "html",
    "latex",
    "semantic",
    "sentence_nltk",
    "sentence_spacy",
    "topic_lda",
    "contextual",
)


def create_chunker(
    settings: Settings,
    name: str | None = None,
    *,
    embedder: Embedder | None = None,
    llm: LLM | None = None,
) -> Chunker:
    strategy = (name or settings.chunking).lower()
    size = settings.chunk_size
    overlap = settings.chunk_overlap

    if strategy == "paragraph":
        return ParagraphChunker(size, overlap)
    if strategy == "fixed":
        return FixedChunker(size, overlap)
    if strategy == "sentence":
        return SentenceChunker(size, overlap)
    if strategy == "recursive":
        return RecursiveChunker(size, overlap)
    if strategy == "markdown":
        return MarkdownChunker(size, overlap)
    if strategy == "html":
        return HtmlChunker(size, overlap)
    if strategy == "latex":
        return LatexChunker(size, overlap)
    if strategy == "semantic":
        if embedder is None:
            raise ValueError("semantic chunking requires an embedder")
        return SemanticChunker(embedder, size, overlap, settings.semantic_breakpoint)
    if strategy == "sentence_nltk":
        return NltkSentenceChunker(size, overlap)
    if strategy == "sentence_spacy":
        return SpacySentenceChunker(size, overlap, settings.spacy_model)
    if strategy == "topic_lda":
        return LdaTopicChunker(size, overlap, settings.lda_topics, settings.lda_max_iter)
    if strategy == "contextual":
        if llm is None:
            raise ValueError("contextual chunking requires an LLM")
        base_name = settings.contextual_base.lower()
        if base_name == "contextual":
            raise ValueError("GRAPHSEARCH_CONTEXTUAL_BASE cannot be 'contextual'")
        base = create_chunker(settings, base_name, embedder=embedder, llm=llm)
        return ContextualChunker(base, llm)
    raise ValueError(f"Unknown chunking strategy: {strategy!r}")
