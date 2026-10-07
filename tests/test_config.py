import pytest
from pydantic import ValidationError

from graphsearch.config import Settings


def test_defaults_are_valid():
    settings = Settings()
    assert settings.chunking == "paragraph"
    assert settings.chunk_overlap < settings.chunk_size


def test_overlap_not_smaller_than_size_fails_at_startup():
    with pytest.raises(ValidationError, match="must be smaller than"):
        Settings(chunk_size=60, chunk_overlap=100)


def test_non_positive_chunk_size_fails():
    with pytest.raises(ValidationError, match="must be positive"):
        Settings(chunk_size=0)


def test_negative_expand_fails():
    with pytest.raises(ValidationError, match="cannot be negative"):
        Settings(chunk_expand=-1)


def test_unknown_chunking_strategy_fails():
    with pytest.raises(ValidationError, match="not a known strategy"):
        Settings(chunking="nope")


def test_unknown_contextual_base_fails():
    with pytest.raises(ValidationError, match="not a known strategy"):
        Settings(contextual_base="nope")


def test_contextual_base_cannot_be_contextual():
    with pytest.raises(ValidationError, match="cannot be 'contextual'"):
        Settings(contextual_base="contextual")


def test_too_few_lda_topics_fails():
    with pytest.raises(ValidationError, match="LDA_TOPICS must be at least 2"):
        Settings(lda_topics=1)


def test_non_positive_lda_max_iter_fails():
    with pytest.raises(ValidationError, match="LDA_MAX_ITER must be at least 1"):
        Settings(lda_max_iter=0)


def test_env_vars_are_read(monkeypatch):
    monkeypatch.setenv("GRAPHSEARCH_CHUNKING", "recursive")
    monkeypatch.setenv("GRAPHSEARCH_CHUNK_SIZE", "300")
    settings = Settings()
    assert settings.chunking == "recursive"
    assert settings.chunk_size == 300


def test_unknown_rerank_strategy_fails():
    with pytest.raises(ValidationError, match="is not valid"):
        Settings(rerank="nope")


def test_rerank_candidates_must_be_positive():
    with pytest.raises(ValidationError, match="RERANK_CANDIDATES must be at least 1"):
        Settings(rerank="none", rerank_candidates=0)


def test_llm_rerank_requires_generative_llm():
    with pytest.raises(ValidationError, match="requires a generative LLM"):
        Settings(rerank="llm", llm="extractive")


def test_llm_rerank_allowed_with_openai():
    settings = Settings(rerank="llm", llm="openai", openai_api_key="x")
    assert settings.rerank == "llm"


def test_unknown_vector_store_fails():
    with pytest.raises(ValidationError, match="is not valid"):
        Settings(vector_store="nope")


def test_hnsw_m_must_be_at_least_two():
    with pytest.raises(ValidationError, match="HNSW_M must be at least 2"):
        Settings(hnsw_m=1)


def test_hnsw_ef_search_must_be_positive():
    with pytest.raises(ValidationError, match="HNSW_EF_SEARCH must be at least 1"):
        Settings(hnsw_ef_search=0)
