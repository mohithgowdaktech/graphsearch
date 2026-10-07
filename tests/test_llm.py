import pytest

from graphsearch.config import Settings
from graphsearch.llm import AnthropicLLM, ExtractiveLLM, OpenAILLM, build_prompt, create_llm
from graphsearch.vectorstore import SearchHit


def hit(text: str, title: str | None = None) -> SearchHit:
    return SearchHit(
        chunk_id="c1", document_id="d1", document_title=title, text=text, score=0.9
    )


def test_build_prompt_numbers_passages_with_titles():
    prompt = build_prompt(
        "What is the policy?",
        [hit("Returns within 30 days.", title="returns"), hit("Ship in 3 days.")],
    )
    assert "[1] (returns)\nReturns within 30 days." in prompt
    assert "[2]\nShip in 3 days." in prompt
    assert prompt.index("[1]") < prompt.index("[2]")
    assert "Cite the passages" in prompt


def test_build_prompt_handles_no_context():
    prompt = build_prompt("Anything?", [])
    assert "(no context found)" in prompt


def test_extractive_llm_returns_top_passages():
    answer = ExtractiveLLM().generate("q", [hit("The support email is help@example.com.")])
    assert "help@example.com" in answer


def test_extractive_llm_handles_no_sources():
    answer = ExtractiveLLM().generate("q", [])
    assert "No relevant documents" in answer


# -- live Anthropic tests -------------------------------------------------
# These hit a real Anthropic-compatible endpoint. They run only when an
# Anthropic API key is configured (via env or .env, e.g. pointing at a local
# proxy), so offline CI skips them automatically.

_anthropic = pytest.mark.skipif(
    not Settings().anthropic_api_key,
    reason="ANTHROPIC_API_KEY not configured; skipping live Anthropic tests",
)


@_anthropic
def test_anthropic_create_llm_from_settings():
    settings = Settings(llm="anthropic")
    llm = create_llm(settings)
    assert isinstance(llm, AnthropicLLM)


@_anthropic
def test_anthropic_generate_grounded_answer():
    settings = Settings(llm="anthropic")
    llm = create_llm(settings)
    sources = [
        hit("The support email is help@acme.example.com.", title="support"),
        hit("Refunds are processed within 5 business days.", title="refunds"),
    ]
    answer = llm.generate("What is the support email address?", sources)
    assert isinstance(answer, str)
    assert "help@acme.example.com" in answer


@_anthropic
def test_anthropic_complete_raw_prompt():
    settings = Settings(llm="anthropic")
    llm = create_llm(settings)
    answer = llm.complete("Reply with exactly the word: PONG")
    assert "PONG" in answer.upper()


# -- live OpenAI tests ----------------------------------------------------
# These hit a real OpenAI-compatible endpoint. They run only when an OpenAI
# API key is configured (via env or .env, e.g. pointing at a local proxy),
# so offline CI skips them automatically.

_openai = pytest.mark.skipif(
    not Settings().openai_api_key,
    reason="OPENAI_API_KEY not configured; skipping live OpenAI tests",
)


@_openai
def test_openai_create_llm_from_settings():
    settings = Settings(llm="openai")
    llm = create_llm(settings)
    assert isinstance(llm, OpenAILLM)


@_openai
def test_openai_generate_grounded_answer():
    settings = Settings(llm="openai")
    llm = create_llm(settings)
    sources = [
        hit("The support email is help@acme.example.com.", title="support"),
        hit("Refunds are processed within 5 business days.", title="refunds"),
    ]
    answer = llm.generate("What is the support email address?", sources)
    assert isinstance(answer, str)
    assert "help@acme.example.com" in answer


@_openai
def test_openai_complete_raw_prompt():
    settings = Settings(llm="openai")
    llm = create_llm(settings)
    answer = llm.complete("Reply with exactly the word: PONG")
    assert "PONG" in answer.upper()
