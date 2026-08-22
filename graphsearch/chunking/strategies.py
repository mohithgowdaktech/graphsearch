"""Stdlib chunkers: paragraph, fixed, sentence, recursive, markdown, html, latex."""

from __future__ import annotations

import re
from html.parser import HTMLParser

from .base import Chunker
from .helpers import pack_units, sliding_window, split_paragraphs, split_sentences, validate_sizes

RECURSIVE_SEPARATORS = ["\n\n", "\n", " ", ""]
_MARKDOWN_HEADING = re.compile(r"(?m)(?=^#{1,6}[ \t]+)")
_LATEX_SPLIT = re.compile(
    r"(?=\\(?:(?:sub)+section|section|chapter)\*?\{|\\begin\{)"
)


class _SizedChunker(Chunker):
    def __init__(self, chunk_size: int = 800, overlap: int = 100) -> None:
        validate_sizes(chunk_size, overlap)
        self.chunk_size = chunk_size
        self.overlap = overlap


class ParagraphChunker(_SizedChunker):
    """Pack whole paragraphs; sliding-window only when one paragraph is too long."""

    def chunk(self, text: str, *, source: str | None = None) -> list[str]:
        text = text.strip()
        if not text:
            return []
        return pack_units(split_paragraphs(text), self.chunk_size, self.overlap)


class FixedChunker(_SizedChunker):
    def chunk(self, text: str, *, source: str | None = None) -> list[str]:
        return sliding_window(text.strip(), self.chunk_size, self.overlap)


class SentenceChunker(_SizedChunker):
    def chunk(self, text: str, *, source: str | None = None) -> list[str]:
        text = text.strip()
        if not text:
            return []
        return pack_units(split_sentences(text), self.chunk_size, self.overlap, joiner=" ")


def _recursive_split(text: str, chunk_size: int, overlap: int, separators: list[str]) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]
    if not separators:
        return sliding_window(text, chunk_size, overlap)
    sep, rest = separators[0], separators[1:]
    if sep == "":
        return sliding_window(text, chunk_size, overlap)

    chunks: list[str] = []
    current = ""
    for piece in text.split(sep):
        candidate = f"{current}{sep}{piece}" if current else piece
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        if current.strip():
            chunks.extend(_recursive_split(current, chunk_size, overlap, rest))
        if len(piece) <= chunk_size:
            current = piece
        else:
            chunks.extend(_recursive_split(piece, chunk_size, overlap, rest))
            current = ""
    if current.strip():
        if len(current) <= chunk_size:
            chunks.append(current.strip())
        else:
            chunks.extend(_recursive_split(current, chunk_size, overlap, rest))
    return [c for c in chunks if c]


class RecursiveChunker(_SizedChunker):
    """Split on separators in order (paragraphs, lines, words, characters)."""

    def chunk(self, text: str, *, source: str | None = None) -> list[str]:
        return _recursive_split(text, self.chunk_size, self.overlap, RECURSIVE_SEPARATORS)


class MarkdownChunker(_SizedChunker):
    def chunk(self, text: str, *, source: str | None = None) -> list[str]:
        text = text.strip()
        if not text:
            return []
        sections = [s.strip() for s in _MARKDOWN_HEADING.split(text) if s.strip()]
        return pack_units(sections, self.chunk_size, self.overlap)


class _BlockHTMLParser(HTMLParser):
    _BLOCK = {
        "p",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "li",
        "pre",
        "div",
        "article",
        "section",
        "blockquote",
        "td",
        "th",
    }

    def __init__(self) -> None:
        super().__init__()
        self.blocks: list[str] = []
        self._buf: list[str] = []
        self._in_block = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._BLOCK:
            # Flush unconditionally: text sitting between blocks belongs to its own
            # unit, not to the block that happens to follow it.
            self._flush()
            self._in_block += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in self._BLOCK and self._in_block:
            self._flush()
            self._in_block = max(self._in_block - 1, 0)

    def handle_data(self, data: str) -> None:
        if data.strip():
            self._buf.append(data)

    def _flush(self) -> None:
        text = " ".join("".join(self._buf).split())
        self._buf = []
        if text:
            self.blocks.append(text)

    def close(self) -> None:
        self._flush()
        super().close()


class HtmlChunker(_SizedChunker):
    def chunk(self, text: str, *, source: str | None = None) -> list[str]:
        text = text.strip()
        if not text:
            return []
        parser = _BlockHTMLParser()
        parser.feed(text)
        parser.close()
        units = parser.blocks or split_paragraphs(text)
        return pack_units(units, self.chunk_size, self.overlap)


class LatexChunker(_SizedChunker):
    def chunk(self, text: str, *, source: str | None = None) -> list[str]:
        text = text.strip()
        if not text:
            return []
        sections = [s.strip() for s in _LATEX_SPLIT.split(text) if s.strip()]
        return pack_units(sections or [text], self.chunk_size, self.overlap)
