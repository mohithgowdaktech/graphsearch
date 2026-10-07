"""Application configuration, loaded from environment variables / .env file.

All GraphSearch-specific settings use the ``GRAPHSEARCH_`` prefix
(e.g. ``GRAPHSEARCH_LLM=openai``). Provider API keys use their
conventional names: ``OPENAI_API_KEY`` and ``ANTHROPIC_API_KEY``.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# base settings is a pydantic class that defines the settings for the application
# it defaults the configuration from environment variables and .env file
class Settings(BaseSettings):
    #settingsconfig helps to load the settings from the environment variables and .env file
    model_config = SettingsConfigDict(
        env_prefix="GRAPHSEARCH_", env_file=".env", extra="ignore"
    )
    #below are the defaulted settings for the application
    # Storage
    database_path: str = "graphsearch.db"

    # Chunking
    #   paragraph (default) | fixed | sentence | recursive | markdown | html |
    #   latex | semantic | sentence_nltk | sentence_spacy | topic_lda | contextual
    chunking: str = "paragraph"
    chunk_size: int = 800
    chunk_overlap: int = 100
    semantic_breakpoint: float = 0.25
    contextual_base: str = "paragraph"
    chunk_expand: int = 0
    spacy_model: str = "en_core_web_sm"
    lda_topics: int = 5
    lda_max_iter: int = 10

    # Retrieval
    default_top_k: int = 4

    # Vector store backend: "sqlite" (default, exact O(N) scan, zero deps) or
    #   "hnsw" (FAISS approximate nearest-neighbour, scales to millions of chunks).
    vector_store: str = "sqlite"
    hnsw_m: int = 16
    hnsw_ef_construction: int = 200
    hnsw_ef_search: int = 64

    # Re-ranking (second-stage): "none" (default, offline identity),
    #   "llm" (uses the configured generative LLM), or "cross_encoder"
    #   (local sentence-transformers model, needs torch).
    rerank: str = "none"
    # How many first-stage candidates to re-rank before cutting to top_k.
    rerank_candidates: int = 20
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Backends: which implementation to use for each pipeline stage.
    #   embeddings: "hash" (offline, no key needed), "local" (sentence-transformers), or "openai"
    #   llm: "extractive" (offline), "openai", or "anthropic"
    embeddings: str = "hash"
    llm: str = "extractive"

    # Model names (only used when the matching backend is selected)
    local_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    openai_embedding_model: str = "text-embedding-3-small"
    openai_model: str = "gpt-4o-mini"
    anthropic_model: str = "claude-sonnet-5"

    # Provider keys (no prefix — conventional env var names)
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")

    # Optional base URLs for proxies / gateways (empty = provider default)
    openai_base_url: str = Field(default="", alias="OPENAI_BASE_URL")
    anthropic_base_url: str = Field(default="", alias="ANTHROPIC_BASE_URL")

    # Server
    host: str = "0.0.0.0"
    port: int = 8000

    @model_validator(mode="after")
    def _check_chunking(self) -> Settings:
        """Reject bad chunking config at startup rather than on the first upload."""
        from .chunking import CHUNKING_STRATEGIES

        if self.chunk_size <= 0:
            raise ValueError("GRAPHSEARCH_CHUNK_SIZE must be positive")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"GRAPHSEARCH_CHUNK_OVERLAP ({self.chunk_overlap}) must be smaller than "
                f"GRAPHSEARCH_CHUNK_SIZE ({self.chunk_size})"
            )
        if self.chunk_expand < 0:
            raise ValueError("GRAPHSEARCH_CHUNK_EXPAND cannot be negative")
        if self.lda_topics < 2:
            raise ValueError("GRAPHSEARCH_LDA_TOPICS must be at least 2")
        if self.lda_max_iter < 1:
            raise ValueError("GRAPHSEARCH_LDA_MAX_ITER must be at least 1")
        for field, value in (
            ("GRAPHSEARCH_CHUNKING", self.chunking),
            ("GRAPHSEARCH_CONTEXTUAL_BASE", self.contextual_base),
        ):
            if value.lower() not in CHUNKING_STRATEGIES:
                raise ValueError(
                    f"{field}={value!r} is not a known strategy. "
                    f"Choose one of: {', '.join(CHUNKING_STRATEGIES)}"
                )
        if self.contextual_base.lower() == "contextual":
            raise ValueError("GRAPHSEARCH_CONTEXTUAL_BASE cannot be 'contextual'")
        return self

    @model_validator(mode="after")
    def _check_rerank(self) -> Settings:
        """Reject bad re-ranking config at startup."""
        valid = {"none", "llm", "cross_encoder"}
        if self.rerank.lower() not in valid:
            raise ValueError(
                f"GRAPHSEARCH_RERANK={self.rerank!r} is not valid. "
                f"Choose one of: {', '.join(sorted(valid))}"
            )
        if self.rerank_candidates < 1:
            raise ValueError("GRAPHSEARCH_RERANK_CANDIDATES must be at least 1")
        if self.rerank.lower() == "llm" and self.llm == "extractive":
            raise ValueError(
                "GRAPHSEARCH_RERANK=llm requires a generative LLM. "
                "Set GRAPHSEARCH_LLM=openai or anthropic."
            )
        return self

    @model_validator(mode="after")
    def _check_vector_store(self) -> Settings:
        """Reject bad vector-store config at startup."""
        valid = {"sqlite", "hnsw"}
        if self.vector_store.lower() not in valid:
            raise ValueError(
                f"GRAPHSEARCH_VECTOR_STORE={self.vector_store!r} is not valid. "
                f"Choose one of: {', '.join(sorted(valid))}"
            )
        if self.hnsw_m < 2:
            raise ValueError("GRAPHSEARCH_HNSW_M must be at least 2")
        if self.hnsw_ef_construction < 1:
            raise ValueError("GRAPHSEARCH_HNSW_EF_CONSTRUCTION must be at least 1")
        if self.hnsw_ef_search < 1:
            raise ValueError("GRAPHSEARCH_HNSW_EF_SEARCH must be at least 1")
        return self


@lru_cache   # this allows me not to read the env everytime I call get_settings
def get_settings() -> Settings:
    return Settings()
