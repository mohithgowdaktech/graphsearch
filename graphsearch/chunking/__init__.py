"""Pluggable document chunkers."""

from .base import Chunker
from .factory import CHUNKING_STRATEGIES, create_chunker
from .helpers import pack_units, sliding_window, split_paragraphs, validate_sizes
from .strategies import ParagraphChunker


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    """Backward-compatible wrapper around the default paragraph chunker."""
    return ParagraphChunker(chunk_size, overlap).chunk(text)


__all__ = [
    "CHUNKING_STRATEGIES",
    "Chunker",
    "ParagraphChunker",
    "chunk_text",
    "create_chunker",
    "pack_units",
    "sliding_window",
    "split_paragraphs",
    "validate_sizes",
]
