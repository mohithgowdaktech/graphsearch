"""Vector search over stored chunk embeddings.

The default store keeps an in-memory copy of the embedding matrix (loaded
from SQLite on first search, refreshed after writes), which is plenty for
tens of thousands of chunks with zero extra infrastructure. The
``VectorStore`` interface exists so alternative backends (Qdrant, Weaviate,
Redis, pgvector, FAISS) can be added — see the "good first issue" list in
the README.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .db import ChunkRecord, Database

if TYPE_CHECKING:
    from .config import Settings

_RRF_K = 60  # smoothing constant for Reciprocal Rank Fusion


@dataclass
class SearchHit:
    chunk_id: str
    document_id: str
    document_title: str | None
    text: str
    score: float
    idx: int = 0


class VectorStore(ABC):
    @abstractmethod
    def search(
        self, query_vector: np.ndarray, top_k: int, *, query_text: str = ""
    ) -> list[SearchHit]:
        """Return the ``top_k`` most similar chunks.

        Pass ``query_text`` to enable hybrid BM25 + dense search with RRF fusion.
        When ``query_text`` is empty the store falls back to dense-only search.
        """

    def invalidate(self) -> None:  # noqa: B027 — intentional no-op default
        """Called after documents are added or removed. Override if the store caches."""


class SqliteVectorStore(VectorStore):
    """Cosine search over embeddings stored in the SQLite database.

    The chunk list and embedding matrix are cached in memory so queries are a
    single numpy matrix-vector product; ``invalidate()`` (called by
    ``RagService`` after ingest/delete) forces a reload on the next search.
    Embeddings are L2-normalized at write time, so cosine similarity reduces
    to a dot product.

    This does a full O(N) matrix scan per query, which is fine up to ~100K
    chunks. For larger corpora use ``FaissHnswVectorStore`` (approximate
    nearest-neighbour), which trades a little recall for sub-linear search.
    """

    def __init__(self, db: Database) -> None:
        self._db = db
        self._lock = threading.Lock()
        self._chunks: list[ChunkRecord] | None = None
        self._matrix: np.ndarray | None = None

    def invalidate(self) -> None:
        with self._lock:
            self._chunks = None
            self._matrix = None

    def _load(self) -> tuple[list[ChunkRecord], np.ndarray]:
        with self._lock:
            if self._chunks is None or self._matrix is None:
                self._chunks, self._matrix = self._db.all_embeddings()
            return self._chunks, self._matrix

    def search(
        self, query_vector: np.ndarray, top_k: int, *, query_text: str = ""
    ) -> list[SearchHit]:
        chunks, matrix = self._load()
        if not chunks:
            return []
        query = np.asarray(query_vector, dtype=np.float32).reshape(-1)

        # Retrieve a wider candidate pool so RRF has material to work with.
        pool_k = min(top_k * 4, len(chunks))
        scores = matrix @ query
        top_indices = np.argsort(scores)[::-1][:pool_k]
        dense_hits = [
            SearchHit(
                chunk_id=chunks[i].id,
                document_id=chunks[i].document_id,
                document_title=chunks[i].document_title,
                text=chunks[i].text,
                score=float(scores[i]),
                idx=chunks[i].idx,
            )
            for i in top_indices
        ]
        return _fuse(self._db, dense_hits, query_text, pool_k, top_k)


class FaissHnswVectorStore(VectorStore):
    """Approximate nearest-neighbour dense search via a FAISS HNSW index.

    Dense retrieval becomes sub-linear instead of a full matrix scan, so this
    scales to millions of chunks. The BM25 + RRF hybrid layer is identical to
    ``SqliteVectorStore`` — only the dense leg changes.

    The index is built lazily from the database on first search and rebuilt
    after ``invalidate()`` (ingest/delete), matching the cache semantics of the
    SQLite store. Embeddings are L2-normalized at write time, so an
    inner-product index is exact cosine similarity.
    """

    def __init__(
        self,
        db: Database,
        *,
        m: int = 16,
        ef_construction: int = 200,
        ef_search: int = 64,
    ) -> None:
        try:
            import faiss  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "The 'faiss-cpu' package is required for GRAPHSEARCH_VECTOR_STORE=hnsw. "
                "Install it with: pip install graphsearch-rag[faiss]"
            ) from exc
        self._db = db
        self._m = m
        self._ef_construction = ef_construction
        self._ef_search = ef_search
        self._lock = threading.Lock()
        self._chunks: list[ChunkRecord] | None = None
        self._index = None  # faiss.IndexHNSWFlat | None

    def invalidate(self) -> None:
        with self._lock:
            self._chunks = None
            self._index = None

    def _load(self) -> list[ChunkRecord]:
        import faiss

        with self._lock:
            if self._chunks is None or self._index is None:
                chunks, matrix = self._db.all_embeddings()
                self._chunks = chunks
                if chunks:
                    dim = matrix.shape[1]
                    index = faiss.IndexHNSWFlat(dim, self._m, faiss.METRIC_INNER_PRODUCT)
                    index.hnsw.efConstruction = self._ef_construction
                    index.add(np.ascontiguousarray(matrix, dtype=np.float32))
                    index.hnsw.efSearch = self._ef_search
                    self._index = index
                else:
                    self._index = None
            return self._chunks

    def search(
        self, query_vector: np.ndarray, top_k: int, *, query_text: str = ""
    ) -> list[SearchHit]:
        chunks = self._load()
        if not chunks or self._index is None:
            return []
        query = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)

        pool_k = min(top_k * 4, len(chunks))
        scores, labels = self._index.search(np.ascontiguousarray(query), pool_k)
        dense_hits = [
            SearchHit(
                chunk_id=chunks[label].id,
                document_id=chunks[label].document_id,
                document_title=chunks[label].document_title,
                text=chunks[label].text,
                score=float(score),
                idx=chunks[label].idx,
            )
            for score, label in zip(scores[0], labels[0], strict=True)
            if label != -1  # faiss returns -1 to pad when fewer than pool_k found
        ]
        return _fuse(self._db, dense_hits, query_text, pool_k, top_k)


def create_vector_store(settings: Settings, db: Database) -> VectorStore:
    backend = settings.vector_store.lower()
    if backend == "sqlite":
        return SqliteVectorStore(db)
    if backend == "hnsw":
        return FaissHnswVectorStore(
            db,
            m=settings.hnsw_m,
            ef_construction=settings.hnsw_ef_construction,
            ef_search=settings.hnsw_ef_search,
        )
    raise ValueError(f"Unknown vector store backend: {settings.vector_store!r}")


def _fuse(
    db: Database,
    dense_hits: list[SearchHit],
    query_text: str,
    pool_k: int,
    top_k: int,
) -> list[SearchHit]:
    """Fuse dense hits with a BM25 leg via RRF, or return dense-only if no query text."""
    if not query_text:
        return dense_hits[:top_k]
    bm25_pairs = db.bm25_search(query_text, pool_k)
    if not bm25_pairs:
        return dense_hits[:top_k]
    return _rrf(db, dense_hits, bm25_pairs, top_k)


def _rrf(
    db: Database,
    dense_hits: list[SearchHit],
    bm25_pairs: list[tuple[str, float]],
    top_k: int,
) -> list[SearchHit]:
    """Reciprocal Rank Fusion: merge dense and BM25 ranked lists by position."""
    dense_rank = {h.chunk_id: rank for rank, h in enumerate(dense_hits)}
    bm25_rank = {cid: rank for rank, (cid, _) in enumerate(bm25_pairs)}

    all_ids = set(dense_rank) | set(bm25_rank)
    n_dense, n_bm25 = len(dense_hits), len(bm25_pairs)

    rrf_scores = {
        cid: (
            1.0 / (_RRF_K + dense_rank.get(cid, n_dense))
            + 1.0 / (_RRF_K + bm25_rank.get(cid, n_bm25))
        )
        for cid in all_ids
    }

    top_ids = sorted(rrf_scores, key=rrf_scores.__getitem__, reverse=True)[:top_k]

    # Build a lookup from what we already have in memory.
    hit_map = {h.chunk_id: h for h in dense_hits}

    # Fetch any BM25-only hits that didn't make the dense candidate pool.
    missing = [cid for cid in top_ids if cid not in hit_map]
    if missing:
        for rec in db.get_chunks_by_ids(missing):
            hit_map[rec.id] = SearchHit(
                chunk_id=rec.id,
                document_id=rec.document_id,
                document_title=rec.document_title,
                text=rec.text,
                score=0.0,
                idx=rec.idx,
            )

    return [
        SearchHit(
            chunk_id=cid,
            document_id=hit_map[cid].document_id,
            document_title=hit_map[cid].document_title,
            text=hit_map[cid].text,
            score=rrf_scores[cid],
            idx=hit_map[cid].idx,
        )
        for cid in top_ids
        if cid in hit_map
    ]
