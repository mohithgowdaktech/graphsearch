"""Semantic, NLP-tokenizer, and contextual (LLM-prefix) chunkers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .base import Chunker
from .helpers import pack_units, split_sentences, validate_sizes
from .strategies import SentenceChunker

if TYPE_CHECKING:
    from ..embeddings import Embedder
    from ..llm import LLM


class SemanticChunker(Chunker):
    """Split where consecutive sentence embeddings drop in similarity."""

    def __init__(
        self,
        embedder: Embedder,
        chunk_size: int = 800,
        overlap: int = 100,
        breakpoint: float = 0.25,
    ) -> None:
        validate_sizes(chunk_size, overlap)
        self.embedder = embedder
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.breakpoint = breakpoint

    def chunk(self, text: str, *, source: str | None = None) -> list[str]:
        text = text.strip()
        if not text:
            return []
        sentences = split_sentences(text)
        if len(sentences) <= 1:
            return pack_units(sentences or [text], self.chunk_size, self.overlap, joiner=" ")

        embeddings = self.embedder.embed(sentences)
        groups: list[list[str]] = [[sentences[0]]]
        threshold = 1.0 - self.breakpoint
        for i in range(1, len(sentences)):
            similarity = float(embeddings[i] @ embeddings[i - 1])
            if similarity < threshold:
                groups.append([sentences[i]])
            else:
                groups[-1].append(sentences[i])

        chunks: list[str] = []
        for group in groups:
            chunks.extend(pack_units(group, self.chunk_size, self.overlap, joiner=" "))
        return chunks


class NltkSentenceChunker(SentenceChunker):
    def __init__(self, chunk_size: int = 800, overlap: int = 100) -> None:
        try:
            import nltk  # noqa: F401
            from nltk.tokenize import sent_tokenize
        except ImportError as exc:
            raise RuntimeError(
                "The 'nltk' package is required for GRAPHSEARCH_CHUNKING=sentence_nltk. "
                "Install it with: pip install graphsearch-rag[nltk]"
            ) from exc
        try:
            sent_tokenize("Ready.")
        except LookupError as exc:
            raise RuntimeError(
                "NLTK sentence tokenizer models are missing. "
                "Run: python -c \"import nltk; nltk.download('punkt'); nltk.download('punkt_tab')\""
            ) from exc
        super().__init__(chunk_size, overlap)
        self._sent_tokenize = sent_tokenize

    def chunk(self, text: str, *, source: str | None = None) -> list[str]:
        text = text.strip()
        if not text:
            return []
        sentences = [s.strip() for s in self._sent_tokenize(text) if s.strip()]
        return pack_units(sentences, self.chunk_size, self.overlap, joiner=" ")


class SpacySentenceChunker(SentenceChunker):
    def __init__(
        self,
        chunk_size: int = 800,
        overlap: int = 100,
        model: str = "en_core_web_sm",
    ) -> None:
        try:
            import spacy
        except ImportError as exc:
            raise RuntimeError(
                "The 'spacy' package is required for GRAPHSEARCH_CHUNKING=sentence_spacy. "
                "Install it with: pip install graphsearch-rag[spacy]"
            ) from exc
        try:
            self._nlp = spacy.load(model)
        except OSError as exc:
            raise RuntimeError(
                f"spaCy model {model!r} is not installed. "
                f"Download it with: python -m spacy download {model}"
            ) from exc
        super().__init__(chunk_size, overlap)

    def chunk(self, text: str, *, source: str | None = None) -> list[str]:
        text = text.strip()
        if not text:
            return []
        sentences = [s.text.strip() for s in self._nlp(text).sents if s.text.strip()]
        return pack_units(sentences, self.chunk_size, self.overlap, joiner=" ")


CONTEXTUAL_PROMPT = """\
<document>
{document}
</document>
Here is a chunk we want to situate within the whole document:
<chunk>
{chunk}
</chunk>
Give a short (one sentence) context that situates this chunk in the document, \
to improve search retrieval. Answer with only that context."""


class ContextualChunker(Chunker):
    """Prefix each base chunk with an LLM-written one-line situation."""

    def __init__(self, base: Chunker, llm: LLM) -> None:
        from ..llm import ExtractiveLLM

        if isinstance(llm, ExtractiveLLM):
            raise RuntimeError(
                "contextual chunking requires GRAPHSEARCH_LLM=openai or anthropic"
            )
        self.base = base
        self.llm = llm

    def chunk(self, text: str, *, source: str | None = None) -> list[str]:
        raw = self.base.chunk(text, source=source)
        if not raw:
            return []
        situated: list[str] = []
        for piece in raw:
            prompt = CONTEXTUAL_PROMPT.format(document=text, chunk=piece)
            context = self.llm.complete(prompt).strip()
            situated.append(f"{context}\n\n{piece}" if context else piece)
        return situated
