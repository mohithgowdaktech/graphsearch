"""SQLite persistence for documents, chunks, and their embeddings.

A single SQLite file stores everything, which keeps the default deployment
zero-dependency. Embeddings are stored as float32 blobs on the ``chunks``
table and searched in memory with numpy (see ``vectorstore.py``).
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    title TEXT,
    source TEXT,
    content TEXT NOT NULL,
    content_hash TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    text TEXT NOT NULL,
    embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
"""

# FTS5 virtual table for BM25 keyword search.
# Kept separate from _SCHEMA so a missing FTS5 build degrades gracefully.
_FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    text,
    tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS chunks_fts_delete
BEFORE DELETE ON chunks
BEGIN
    DELETE FROM chunks_fts WHERE chunk_id = OLD.id;
END;
"""


def content_digest(content: str, title: str | None, source: str | None) -> str:
    """Stable SHA-256 over a document's identifying inputs.

    Two ingests with the same content, title, and source share a digest, which
    is what lets ingestion dedupe (and therefore be safely retried).
    """
    h = hashlib.sha256()
    for part in (content, title or "", source or ""):
        h.update(part.encode("utf-8"))
        h.update(b"\x00")  # separator so ("a","b") != ("ab","")
    return h.hexdigest()


@dataclass
class DocumentRecord:
    id: str
    title: str | None
    source: str | None
    content: str
    created_at: str
    chunk_count: int


@dataclass
class ChunkRecord:
    id: str
    document_id: str
    idx: int
    text: str
    document_title: str | None = None


class Database:
    """Thread-safe wrapper around a SQLite connection."""

    def __init__(self, path: str) -> None:
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._lock = threading.Lock()
        self._conn.executescript(_SCHEMA)
        self._migrate()
        self._fts_enabled = self._setup_fts()

    def _migrate(self) -> None:
        """Add the content_hash column + unique index to pre-existing databases."""
        cols = {row[1] for row in self._conn.execute("PRAGMA table_info(documents)")}
        if "content_hash" not in cols:
            with self._lock, self._conn:
                self._conn.execute("ALTER TABLE documents ADD COLUMN content_hash TEXT")
            self._backfill_hashes()
        with self._lock, self._conn:
            self._conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_documents_content_hash"
                " ON documents(content_hash)"
            )

    def _backfill_hashes(self) -> None:
        """Compute hashes for rows that pre-date this column.

        If the legacy data already holds duplicate content, only the first row
        of each group gets a hash; the rest keep NULL so the UNIQUE index (which
        permits multiple NULLs in SQLite) can still be created without conflict.
        """
        rows = self._conn.execute(
            "SELECT id, content, title, source FROM documents"
            " WHERE content_hash IS NULL ORDER BY created_at"
        ).fetchall()
        seen: set[str] = set()
        updates: list[tuple[str, str]] = []
        for doc_id, content, title, source in rows:
            digest = content_digest(content, title, source)
            if digest in seen:
                continue
            seen.add(digest)
            updates.append((digest, doc_id))
        if updates:
            with self._lock, self._conn:
                self._conn.executemany(
                    "UPDATE documents SET content_hash = ? WHERE id = ?", updates
                )

    def _setup_fts(self) -> bool:
        """Create FTS5 table and trigger. Returns False if FTS5 is unavailable."""
        try:
            self._conn.executescript(_FTS_SCHEMA)
            self._backfill_fts()
            return True
        except sqlite3.OperationalError:
            return False

    def _backfill_fts(self) -> None:
        """Populate FTS for chunks that pre-date this feature."""
        count = self._conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
        if count > 0:
            return
        chunk_count = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        if chunk_count == 0:
            return
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO chunks_fts(chunk_id, text) SELECT id, text FROM chunks"
            )

    def close(self) -> None:
        self._conn.close()

    # -- documents ---------------------------------------------------------

    def insert_document(
        self,
        content: str,
        title: str | None,
        source: str | None,
        chunks: list[str],
        embeddings: np.ndarray,
        content_hash: str | None = None,
    ) -> DocumentRecord:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        if content_hash is None:
            content_hash = content_digest(content, title, source)
        doc_id = uuid.uuid4().hex
        created_at = datetime.now(timezone.utc).isoformat()
        chunk_rows = [
            (
                uuid.uuid4().hex,
                doc_id,
                i,
                chunk,
                np.asarray(emb, dtype=np.float32).tobytes(),
            )
            for i, (chunk, emb) in enumerate(zip(chunks, embeddings, strict=True))
        ]
        try:
            with self._lock, self._conn:
                self._conn.execute(
                    "INSERT INTO documents (id, title, source, content, content_hash, created_at)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (doc_id, title, source, content, content_hash, created_at),
                )
                self._conn.executemany(
                    "INSERT INTO chunks (id, document_id, idx, text, embedding)"
                    " VALUES (?, ?, ?, ?, ?)",
                    chunk_rows,
                )
                if self._fts_enabled:
                    self._conn.executemany(
                        "INSERT INTO chunks_fts(chunk_id, text) VALUES (?, ?)",
                        [(row[0], row[3]) for row in chunk_rows],
                    )
        except sqlite3.IntegrityError:
            # A concurrent ingest of identical content won the race; return its row.
            existing = self.get_document_by_hash(content_hash)
            if existing is not None:
                return existing
            raise
        return DocumentRecord(doc_id, title, source, content, created_at, len(chunks))

    def get_document_by_hash(self, content_hash: str) -> DocumentRecord | None:
        row = self._conn.execute(
            "SELECT d.id, d.title, d.source, d.content, d.created_at,"
            " (SELECT COUNT(*) FROM chunks c WHERE c.document_id = d.id)"
            " FROM documents d WHERE d.content_hash = ?",
            (content_hash,),
        ).fetchone()
        return DocumentRecord(*row) if row else None

    def get_document(self, doc_id: str) -> DocumentRecord | None:
        row = self._conn.execute(
            "SELECT d.id, d.title, d.source, d.content, d.created_at,"
            " (SELECT COUNT(*) FROM chunks c WHERE c.document_id = d.id)"
            " FROM documents d WHERE d.id = ?",
            (doc_id,),
        ).fetchone()
        return DocumentRecord(*row) if row else None

    def list_documents(self, limit: int = 20, offset: int = 0) -> list[DocumentRecord]:
        rows = self._conn.execute(
            "SELECT d.id, d.title, d.source, d.content, d.created_at,"
            " (SELECT COUNT(*) FROM chunks c WHERE c.document_id = d.id)"
            " FROM documents d ORDER BY d.created_at DESC LIMIT ? OFFSET ?",
            (limit, offset),
        ).fetchall()
        return [DocumentRecord(*row) for row in rows]

    def delete_document(self, doc_id: str) -> bool:
        with self._lock, self._conn:
            cursor = self._conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        return cursor.rowcount > 0

    # -- chunks / embeddings -------------------------------------------------

    def all_embeddings(self) -> tuple[list[ChunkRecord], np.ndarray]:
        """Return every chunk with its embedding matrix (rows align with chunks)."""
        rows = self._conn.execute(
            "SELECT c.id, c.document_id, c.idx, c.text, d.title, c.embedding"
            " FROM chunks c JOIN documents d ON d.id = c.document_id"
        ).fetchall()
        if not rows:
            return [], np.empty((0, 0), dtype=np.float32)
        records = [ChunkRecord(r[0], r[1], r[2], r[3], r[4]) for r in rows]
        matrix = np.vstack([np.frombuffer(r[5], dtype=np.float32) for r in rows])
        return records, matrix

    def get_chunk_neighbors(self, document_id: str, idx: int, window: int) -> list[ChunkRecord]:
        """Chunks in ``[idx - window, idx + window]`` for one document, ordered by idx."""
        if window <= 0:
            return []
        rows = self._conn.execute(
            "SELECT c.id, c.document_id, c.idx, c.text, d.title"
            " FROM chunks c JOIN documents d ON d.id = c.document_id"
            " WHERE c.document_id = ? AND c.idx BETWEEN ? AND ?"
            " ORDER BY c.idx",
            (document_id, idx - window, idx + window),
        ).fetchall()
        return [ChunkRecord(*row) for row in rows]

    def bm25_search(self, query: str, limit: int) -> list[tuple[str, float]]:
        """Keyword search via SQLite FTS5 BM25. Returns (chunk_id, score) pairs, higher = better."""
        if not self._fts_enabled:
            return []
        terms = re.findall(r"\w+", query)
        if not terms:
            return []
        try:
            rows = self._conn.execute(
                "SELECT chunk_id, rank FROM chunks_fts WHERE text MATCH ? ORDER BY rank LIMIT ?",
                (" ".join(terms), limit),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        # FTS5 rank is negative (more negative = better match); negate for "higher = better"
        return [(chunk_id, -rank) for chunk_id, rank in rows]

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[ChunkRecord]:
        """Fetch full chunk records for a list of chunk IDs."""
        if not chunk_ids:
            return []
        placeholders = ",".join("?" * len(chunk_ids))
        rows = self._conn.execute(
            f"SELECT c.id, c.document_id, c.idx, c.text, d.title"
            f" FROM chunks c JOIN documents d ON d.id = c.document_id"
            f" WHERE c.id IN ({placeholders})",
            chunk_ids,
        ).fetchall()
        return [ChunkRecord(*row) for row in rows]
