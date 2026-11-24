"""The RAG pipeline: ingest documents, retrieve relevant chunks, generate answers."""

from __future__ import annotations

from dataclasses import dataclass

from .chunking import Chunker, create_chunker
from .config import Settings
from .db import Database, DocumentRecord, content_digest
from .embeddings import Embedder, create_embedder
from .llm import LLM, create_llm
from .rerank import Reranker, create_reranker
from .vectorstore import SearchHit, VectorStore, create_vector_store


@dataclass
class AnswerResult:
    text: str
    sources: list[SearchHit]


class RagService:
    """Ties together the database, embedder, vector store, re-ranker, and LLM."""

    def __init__(
        self,
        settings: Settings,
        db: Database | None = None,
        embedder: Embedder | None = None,
        vector_store: VectorStore | None = None,
        llm: LLM | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.settings = settings
        self.db = db or Database(settings.database_path)
        self.embedder = embedder or create_embedder(settings)
        self.vector_store = vector_store or create_vector_store(settings, self.db)
        self.llm = llm or create_llm(settings)
        self.reranker = reranker or create_reranker(settings, llm=self.llm)
        self._chunkers: dict[str, Chunker] = {}

    def _chunker(self, name: str | None) -> Chunker:
        strategy = (name or self.settings.chunking).lower()
        cached = self._chunkers.get(strategy)
        if cached is None:
            cached = create_chunker(
                self.settings, strategy, embedder=self.embedder, llm=self.llm
            )
            self._chunkers[strategy] = cached
        return cached

    def ingest(
        self,
        content: str,
        title: str | None = None,
        source: str | None = None,
        chunking: str | None = None,
    ) -> DocumentRecord:
        """Chunk, embed, and store a document.

        Ingestion is idempotent: a document with identical content, title, and
        source is only stored once, so a retried upload returns the existing
        record instead of creating a duplicate (and skips re-embedding).
        """
        digest = content_digest(content, title, source)
        existing = self.db.get_document_by_hash(digest)
        if existing is not None:
            return existing
        chunks = self._chunker(chunking).chunk(content, source=source)
        if not chunks:
            raise ValueError("Document content is empty")
        embeddings = self.embedder.embed(chunks)
        record = self.db.insert_document(
            content, title, source, chunks, embeddings, digest
        )
        self.vector_store.invalidate()
        return record

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document and drop its chunks from the search index."""
        deleted = self.db.delete_document(doc_id)
        if deleted:
            self.vector_store.invalidate()
        return deleted

    def _expand(self, hits: list[SearchHit], expand: int | None) -> list[SearchHit]:
        window = self.settings.chunk_expand if expand is None else expand
        if window <= 0:
            return hits
        seen = {hit.chunk_id for hit in hits}
        extra: list[SearchHit] = []
        for hit in hits:
            for rec in self.db.get_chunk_neighbors(hit.document_id, hit.idx, window):
                if rec.id in seen:
                    continue
                seen.add(rec.id)
                extra.append(
                    SearchHit(
                        chunk_id=rec.id,
                        document_id=rec.document_id,
                        document_title=rec.document_title,
                        text=rec.text,
                        score=hit.score,
                        idx=rec.idx,
                    )
                )
        extra.sort(key=lambda item: (item.document_id, item.idx))
        return hits + extra

    def search(
        self, query: str, top_k: int | None = None, expand: int | None = None
    ) -> list[SearchHit]:
        """Embed the query, retrieve candidates, re-rank, and return the best chunks."""
        top_k = top_k or self.settings.default_top_k
        # When re-ranking is active, pull a wider candidate pool for it to reorder.
        if self.settings.rerank.lower() == "none":
            candidate_k = top_k
        else:
            candidate_k = max(top_k, self.settings.rerank_candidates)
        query_vector = self.embedder.embed([query])[0]
        hits = self.vector_store.search(query_vector, candidate_k, query_text=query)
        hits = self.reranker.rerank(query, hits, top_k)
        return self._expand(hits, expand)

    def answer(
        self, question: str, top_k: int | None = None, expand: int | None = None
    ) -> AnswerResult:
        """Retrieve relevant chunks and generate a grounded answer.

        Citation numbers in the answer text ([1], [2], …) refer to positions
        in ``sources`` (1-indexed).
        """
        hits = self.search(question, top_k, expand)
        text = self.llm.generate(question, hits)
        return AnswerResult(text=text, sources=hits)

    def close(self) -> None:
        self.db.close()
