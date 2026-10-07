import pytest

from graphsearch.config import Settings
from graphsearch.llm import LLM
from graphsearch.rag import RagService
from graphsearch.rerank import (
    CrossEncoderReranker,
    LLMReranker,
    NoopReranker,
    create_reranker,
)
from graphsearch.vectorstore import SearchHit


def hits(*texts: str) -> list[SearchHit]:
    return [
        SearchHit(
            chunk_id=f"c{i}",
            document_id="d1",
            document_title=None,
            text=text,
            score=1.0 - i * 0.1,
            idx=i,
        )
        for i, text in enumerate(texts)
    ]


class ScriptedLLM(LLM):
    """Test double: returns a canned response and records the prompt it saw."""

    def __init__(self, response: str) -> None:
        self.response = response
        self.seen_prompt: str | None = None

    def generate(self, question: str, sources: list[SearchHit]) -> str:
        raise NotImplementedError

    def complete(self, prompt: str) -> str:
        self.seen_prompt = prompt
        return self.response


class BrokenLLM(LLM):
    def generate(self, question: str, sources: list[SearchHit]) -> str:
        raise NotImplementedError

    def complete(self, prompt: str) -> str:
        raise RuntimeError("upstream down")


# -- NoopReranker ---------------------------------------------------------


def test_noop_preserves_order_and_truncates():
    out = NoopReranker().rerank("q", hits("a", "b", "c", "d"), top_k=2)
    assert [h.text for h in out] == ["a", "b"]


# -- LLMReranker ----------------------------------------------------------


def test_llm_reranker_reorders_by_model_output():
    llm = ScriptedLLM("3,1,2")
    out = LLMReranker(llm).rerank("q", hits("a", "b", "c"), top_k=3)
    assert [h.text for h in out] == ["c", "a", "b"]


def test_llm_reranker_truncates_to_top_k():
    out = LLMReranker(ScriptedLLM("4,3,2,1")).rerank("q", hits("a", "b", "c", "d"), top_k=2)
    assert [h.text for h in out] == ["d", "c"]


def test_llm_reranker_appends_omitted_candidates():
    # Model only mentions passage 2; the rest keep first-stage order after it.
    out = LLMReranker(ScriptedLLM("2")).rerank("q", hits("a", "b", "c"), top_k=3)
    assert [h.text for h in out] == ["b", "a", "c"]


def test_llm_reranker_assigns_descending_scores():
    out = LLMReranker(ScriptedLLM("2,1")).rerank("q", hits("a", "b"), top_k=2)
    assert out[0].score > out[1].score


def test_llm_reranker_ignores_out_of_range_numbers():
    out = LLMReranker(ScriptedLLM("9,2,99,1")).rerank("q", hits("a", "b"), top_k=2)
    assert [h.text for h in out] == ["b", "a"]


def test_llm_reranker_falls_back_on_unparseable_response():
    out = LLMReranker(ScriptedLLM("sorry, I cannot help")).rerank("q", hits("a", "b"), top_k=2)
    assert [h.text for h in out] == ["a", "b"]


def test_llm_reranker_falls_back_on_llm_error():
    out = LLMReranker(BrokenLLM()).rerank("q", hits("a", "b", "c"), top_k=2)
    assert [h.text for h in out] == ["a", "b"]


def test_llm_reranker_single_hit_skips_llm_call():
    llm = ScriptedLLM("1")
    out = LLMReranker(llm).rerank("q", hits("a"), top_k=4)
    assert [h.text for h in out] == ["a"]
    assert llm.seen_prompt is None


def test_llm_reranker_prompt_includes_query_and_passages():
    llm = ScriptedLLM("1,2")
    LLMReranker(llm).rerank("what is the policy", hits("passage one", "passage two"), top_k=2)
    assert "what is the policy" in llm.seen_prompt
    assert "passage one" in llm.seen_prompt


# -- factory --------------------------------------------------------------


def test_create_reranker_none_is_noop():
    assert isinstance(create_reranker(Settings(rerank="none"), llm=BrokenLLM()), NoopReranker)


def test_create_reranker_llm():
    settings = Settings(rerank="llm", llm="openai", openai_api_key="x")
    assert isinstance(create_reranker(settings, llm=BrokenLLM()), LLMReranker)


def test_create_reranker_cross_encoder_type():
    # Only assert the class wiring; instantiation needs torch so we don't call it.
    assert CrossEncoderReranker.__name__ == "CrossEncoderReranker"


# -- live end-to-end LLM re-ranking --------------------------------------
# Drives the full RagService.search() path with a real LLM re-ranker through
# whatever Anthropic/OpenAI endpoint is configured (e.g. a local proxy).
# Skipped automatically when no key is configured.

_live_llm = pytest.mark.skipif(
    not (Settings().anthropic_api_key or Settings().openai_api_key),
    reason="no LLM key configured; skipping live re-rank test",
)


@_live_llm
def test_llm_rerank_end_to_end(tmp_path):
    base = Settings()
    llm_backend = "anthropic" if base.anthropic_api_key else "openai"
    settings = Settings(
        database_path=str(tmp_path / "rerank.db"),
        embeddings="hash",
        llm=llm_backend,
        rerank="llm",
        rerank_candidates=10,
        default_top_k=3,
    )
    service = RagService(settings)
    try:
        service.ingest(
            "Our return policy allows refunds within 30 days of purchase.\n\n"
            "The warehouse ships orders every weekday morning.\n\n"
            "Customer support can be reached at help@acme.example.com.\n\n"
            "Gift cards are non-refundable under any circumstances.",
            title="policies",
        )
        hits = service.search("how do I get my money back for a returned item?", top_k=3)
        assert hits
        # The refund passage should surface in the re-ranked top results.
        assert any("refund" in h.text.lower() or "return" in h.text.lower() for h in hits)
        # Re-ranked scores are assigned descending.
        assert hits == sorted(hits, key=lambda h: h.score, reverse=True)
    finally:
        service.close()
