"""Tests for the FAISS HNSW (approximate nearest-neighbour) vector store.

These are gated on faiss-cpu being installed; environments without it skip
automatically, mirroring the other optional-backend tests.
"""

from __future__ import annotations

import pytest

pytest.importorskip("faiss")

from graphsearch.config import Settings  # noqa: E402
from graphsearch.rag import RagService  # noqa: E402
from graphsearch.vectorstore import (  # noqa: E402
    FaissHnswVectorStore,
    SqliteVectorStore,
    create_vector_store,
)

CORPUS = [
    ("To reset your password, open account settings and click reset password.", "password"),
    ("Orders ship within three business days from our warehouse.", "shipping"),
    ("Returns are accepted within 30 days for a full refund.", "returns"),
    ("Contact support at help@example.com for assistance.", "support"),
    ("Gift cards never expire and are non-refundable.", "giftcards"),
]


@pytest.fixture()
def populated_service(tmp_path):
    settings = Settings(
        database_path=str(tmp_path / "hnsw.db"),
        embeddings="hash",
        llm="extractive",
    )
    svc = RagService(settings)
    for text, title in CORPUS:
        svc.ingest(text, title=title)
    yield svc
    svc.close()


def test_factory_returns_correct_types(tmp_path):
    settings = Settings(database_path=str(tmp_path / "a.db"))
    db = RagService(settings).db
    assert isinstance(create_vector_store(Settings(vector_store="sqlite"), db), SqliteVectorStore)
    assert isinstance(create_vector_store(Settings(vector_store="hnsw"), db), FaissHnswVectorStore)


def test_hnsw_empty_store_returns_nothing(tmp_path):
    settings = Settings(database_path=str(tmp_path / "empty.db"))
    svc = RagService(settings)
    try:
        store = FaissHnswVectorStore(svc.db)
        qv = svc.embedder.embed(["anything"])[0]
        assert store.search(qv, 3) == []
    finally:
        svc.close()


def test_hnsw_dense_only_matches_sqlite(populated_service):
    svc = populated_service
    query = "how do I reset my password"
    qv = svc.embedder.embed([query])[0]

    sqlite_hits = SqliteVectorStore(svc.db).search(qv, 3)
    hnsw_hits = FaissHnswVectorStore(svc.db).search(qv, 3)

    assert hnsw_hits, "hnsw returned no hits"
    # For a corpus smaller than efSearch, HNSW explores everything → exact.
    assert hnsw_hits[0].chunk_id == sqlite_hits[0].chunk_id
    assert {h.chunk_id for h in hnsw_hits} == {h.chunk_id for h in sqlite_hits}


def test_hnsw_hybrid_matches_sqlite_top_hit(populated_service):
    svc = populated_service
    query = "password reset"
    qv = svc.embedder.embed([query])[0]

    sqlite_hits = SqliteVectorStore(svc.db).search(qv, 3, query_text=query)
    hnsw_hits = FaissHnswVectorStore(svc.db).search(qv, 3, query_text=query)

    assert hnsw_hits
    assert hnsw_hits[0].chunk_id == sqlite_hits[0].chunk_id


def test_hnsw_finds_relevant_document(populated_service):
    svc = populated_service
    query = "reset password"
    qv = svc.embedder.embed([query])[0]
    hits = FaissHnswVectorStore(svc.db).search(qv, 1, query_text=query)
    assert hits
    assert hits[0].document_title == "password"


def test_hnsw_invalidate_rebuilds_on_next_search(populated_service):
    svc = populated_service
    store = FaissHnswVectorStore(svc.db)
    qv = svc.embedder.embed(["escalation ticket priority"])[0]
    before = len(store.search(qv, 10))

    svc.db.insert_document(
        "Priority escalation tickets are handled within one hour.",
        "escalation",
        None,
        ["Priority escalation tickets are handled within one hour."],
        svc.embedder.embed(["Priority escalation tickets are handled within one hour."]),
    )
    store.invalidate()
    after = len(store.search(qv, 10))
    assert after == before + 1


def test_rag_service_end_to_end_with_hnsw(tmp_path):
    settings = Settings(
        database_path=str(tmp_path / "e2e.db"),
        embeddings="hash",
        llm="extractive",
        vector_store="hnsw",
    )
    svc = RagService(settings)
    try:
        assert isinstance(svc.vector_store, FaissHnswVectorStore)
        for text, title in CORPUS:
            svc.ingest(text, title=title)
        hits = svc.search("how are refunds handled", top_k=2)
        assert hits
        assert any(h.document_title == "returns" for h in hits)
    finally:
        svc.close()
