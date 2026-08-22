"""Chunker interface."""

from __future__ import annotations

from abc import ABC, abstractmethod


class Chunker(ABC):
    """Split a document into passages ready to embed."""

    @abstractmethod
    def chunk(self, text: str, *, source: str | None = None) -> list[str]:
        """Return chunks of ``text``. ``source`` is an optional filename or path."""
