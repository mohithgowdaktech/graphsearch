"""Shared split / pack helpers used by every chunker."""

from __future__ import annotations

import re

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def validate_sizes(chunk_size: int, overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")


def sliding_window(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Fixed-size windows with ``overlap`` characters of shared context."""
    if not text:
        return []
    step = chunk_size - overlap
    chunks: list[str] = []
    for start in range(0, len(text), step):
        piece = text[start : start + chunk_size]
        if len(piece) < overlap and chunks:
            break
        chunks.append(piece)
    return chunks


def pack_units(
    units: list[str],
    chunk_size: int,
    overlap: int,
    joiner: str = "\n\n",
) -> list[str]:
    """Greedily pack whole units, falling back to a sliding window on overflow."""
    chunks: list[str] = []
    current = ""
    for raw in units:
        unit = raw.strip()
        if not unit:
            continue
        candidate = f"{current}{joiner}{unit}" if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        if current:
            chunks.append(current)
        if len(unit) <= chunk_size:
            current = unit
        else:
            chunks.extend(sliding_window(unit, chunk_size, overlap))
            current = ""
    if current:
        chunks.append(current)
    return chunks


def split_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    return [part.strip() for part in SENTENCE_SPLIT.split(text) if part.strip()]


def split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in text.split("\n\n") if p.strip()]
