import pytest

from graphsearch.chunking import chunk_text, create_chunker
from graphsearch.chunking.extras import ContextualChunker, SemanticChunker
from graphsearch.chunking.factory import CHUNKING_STRATEGIES
from graphsearch.chunking.strategies import (
    FixedChunker,
    HtmlChunker,
    LatexChunker,
    MarkdownChunker,
    RecursiveChunker,
    SentenceChunker,
    _BlockHTMLParser,
)
from graphsearch.chunking.topic import smooth_labels
from graphsearch.config import Settings
from graphsearch.embeddings import HashEmbedder


def test_empty_text_gives_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   \n\n  ") == []


def test_short_text_is_single_chunk():
    assert chunk_text("hello world") == ["hello world"]


def test_paragraphs_are_grouped_within_chunk_size():
    text = "para one\n\npara two\n\npara three"
    chunks = chunk_text(text, chunk_size=50, overlap=10)
    assert all(len(c) <= 50 for c in chunks)
    joined = " ".join(chunks)
    for fragment in ("para one", "para two", "para three"):
        assert fragment in joined


def test_long_paragraph_is_windowed_with_overlap():
    text = "x" * 2000
    chunks = chunk_text(text, chunk_size=800, overlap=100)
    assert all(len(c) <= 800 for c in chunks)
    assert sum(len(c) for c in chunks) >= 2000  # overlap duplicates some content


def test_invalid_params_raise():
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=10, overlap=10)


def test_fixed_is_pure_sliding_window():
    text = "abcdefghijklmnopqrstuvwxyz"
    chunks = FixedChunker(chunk_size=10, overlap=2).chunk(text)
    assert chunks[0] == "abcdefghij"
    assert chunks[1].startswith("ij")
    assert all(len(c) <= 10 for c in chunks)


def test_sentence_packs_sentences():
    text = "First sentence. Second sentence. Third one!"
    chunks = SentenceChunker(chunk_size=40, overlap=5).chunk(text)
    assert any("First sentence." in c for c in chunks)
    assert all(len(c) <= 40 for c in chunks)


def test_recursive_splits_oversized_paragraphs():
    text = "alpha\n\n" + ("word " * 40)
    chunks = RecursiveChunker(chunk_size=30, overlap=5).chunk(text)
    assert chunks
    assert all(len(c) <= 30 for c in chunks)
    assert any("alpha" in c for c in chunks)


def test_markdown_splits_on_headings():
    text = "# Intro\nHello.\n\n# Policy\nReturns in 30 days."
    chunks = MarkdownChunker(chunk_size=80, overlap=10).chunk(text)
    joined = "\n".join(chunks)
    assert "Intro" in joined
    assert "Policy" in joined


def test_html_splits_on_block_tags():
    html = "<h1>Hours</h1><p>Open 9 to 5.</p><p>Closed Sunday.</p>"
    chunks = HtmlChunker(chunk_size=80, overlap=10).chunk(html)
    joined = " ".join(chunks)
    assert "Hours" in joined
    assert "Open 9 to 5." in joined


def _html_blocks(html: str) -> list[str]:
    parser = _BlockHTMLParser()
    parser.feed(html)
    parser.close()
    return parser.blocks


def test_html_text_between_blocks_is_its_own_unit():
    """Loose text between blocks must not be glued onto the following block."""
    blocks = _html_blocks("<p>Refund policy.</p>Loose stray text.<p>Shipping windows.</p>")
    assert blocks == ["Refund policy.", "Loose stray text.", "Shipping windows."]


def test_html_text_before_first_block_is_its_own_unit():
    blocks = _html_blocks("Leading text.<p>First block.</p>")
    assert blocks == ["Leading text.", "First block."]


def test_html_trailing_text_after_last_block_is_kept():
    blocks = _html_blocks("<p>Block.</p>Trailing text.")
    assert blocks == ["Block.", "Trailing text."]


def test_html_never_concatenates_words_across_units():
    """Regression: buffered text used to merge without a separator."""
    for block in _html_blocks("<h1>Title</h1>Intro outside.<p>Body.</p>"):
        assert "outside.Body" not in block
        assert "TitleIntro" not in block


def test_html_inline_markup_stays_in_one_block():
    assert _html_blocks("<p>Hello <b>bold</b> world.</p>") == ["Hello bold world."]


def test_html_nested_blocks_do_not_duplicate_text():
    assert _html_blocks("<div><p>Inner one.</p><p>Inner two.</p></div>") == [
        "Inner one.",
        "Inner two.",
    ]


def test_latex_splits_on_sections():
    tex = r"\section{Intro} Hello. \section{Rules} No refunds after 30 days."
    chunks = LatexChunker(chunk_size=80, overlap=10).chunk(tex)
    joined = " ".join(chunks)
    assert "Intro" in joined
    assert "Rules" in joined


def test_semantic_with_hash_embedder_returns_chunks():
    text = (
        "Cats sit on mats. Cats like fish. "
        "Quantum chromodynamics is unrelated. Lattice QCD is hard."
    )
    chunks = SemanticChunker(HashEmbedder(), chunk_size=80, overlap=10, breakpoint=0.25).chunk(
        text
    )
    assert chunks
    assert all(len(c) <= 80 for c in chunks)


def test_contextual_prefixes_llm_context():
    class FakeLLM:
        def complete(self, prompt: str) -> str:
            return "This chunk is about returns."

    base = SentenceChunker(chunk_size=200, overlap=10)
    chunks = ContextualChunker(base, FakeLLM()).chunk("Returns are allowed within 30 days.")
    assert chunks
    assert chunks[0].startswith("This chunk is about returns.")


def test_contextual_rejects_extractive_llm():
    from graphsearch.llm import ExtractiveLLM

    with pytest.raises(RuntimeError, match="openai or anthropic"):
        ContextualChunker(SentenceChunker(), ExtractiveLLM())


def test_create_chunker_unknown_raises():
    with pytest.raises(ValueError, match="Unknown chunking"):
        create_chunker(Settings(embeddings="hash", llm="extractive"), "nope")


def test_create_chunker_paragraph_default():
    chunker = create_chunker(Settings(embeddings="hash", llm="extractive"))
    assert chunker.chunk("hello") == ["hello"]


def test_nltk_chunker_skipped_without_extra():
    pytest.importorskip("nltk")
    from graphsearch.chunking.extras import NltkSentenceChunker

    try:
        chunks = NltkSentenceChunker(chunk_size=80, overlap=10).chunk("Hello there. How are you?")
    except RuntimeError:
        pytest.skip("NLTK punkt models not downloaded")
    assert chunks


def test_spacy_chunker_skipped_without_extra():
    pytest.importorskip("spacy")
    from graphsearch.chunking.extras import SpacySentenceChunker

    try:
        chunks = SpacySentenceChunker(chunk_size=80, overlap=10).chunk("Hello there. How are you?")
    except RuntimeError:
        pytest.skip("spaCy model not installed")
    assert chunks


def test_all_strategy_names_are_documented():
    assert "paragraph" in CHUNKING_STRATEGIES
    assert "contextual" in CHUNKING_STRATEGIES
    assert "topic_lda" in CHUNKING_STRATEGIES


def test_smooth_labels_drops_single_segment_flips():
    assert smooth_labels([0, 1, 0, 0]) == [0, 0, 0, 0]


def test_smooth_labels_keeps_real_boundaries():
    assert smooth_labels([0, 0, 1, 1]) == [0, 0, 1, 1]


def test_smooth_labels_ignores_too_short_sequences():
    assert smooth_labels([0, 1]) == [0, 1]


ENGINE_SENTENCES = [
    "The engine piston drives the crankshaft.",
    "A turbo raises engine torque sharply.",
    "Crankshaft bearings need engine oil.",
    "Piston rings seal the engine cylinder.",
]
MUSIC_SENTENCES = [
    "The soprano sang the opening sonata.",
    "A violin answered the soprano melody.",
    "Cello and violin carried the sonata.",
    "The orchestra closed the sonata quietly.",
]


def _topic_chunker(**kwargs):
    pytest.importorskip("sklearn")
    from graphsearch.chunking.topic import LdaTopicChunker

    return LdaTopicChunker(**{"chunk_size": 1000, "overlap": 100, "topics": 2, **kwargs})


def test_topic_lda_empty_text_gives_no_chunks():
    assert _topic_chunker().chunk("   \n ") == []


def test_topic_lda_falls_back_to_packing_on_short_text():
    chunks = _topic_chunker().chunk("Only one sentence here.")
    assert chunks == ["Only one sentence here."]


def test_topic_lda_separates_disjoint_topics():
    text = " ".join(ENGINE_SENTENCES + MUSIC_SENTENCES)
    chunks = _topic_chunker().chunk(text)
    assert len(chunks) >= 2
    for chunk in chunks:
        has_engine = any(word in chunk for word in ("engine", "piston", "crankshaft", "turbo"))
        has_music = any(word in chunk for word in ("soprano", "violin", "cello", "orchestra"))
        assert not (has_engine and has_music), f"chunk mixes both topics: {chunk!r}"


def test_topic_lda_preserves_every_sentence():
    sentences = ENGINE_SENTENCES + MUSIC_SENTENCES
    joined = " ".join(_topic_chunker().chunk(" ".join(sentences)))
    for sentence in sentences:
        assert sentence in joined


def test_topic_lda_respects_chunk_size():
    text = " ".join(ENGINE_SENTENCES + MUSIC_SENTENCES)
    chunks = _topic_chunker(chunk_size=60, overlap=10).chunk(text)
    assert chunks
    assert all(len(c) <= 60 for c in chunks)


def test_topic_lda_is_deterministic():
    text = " ".join(ENGINE_SENTENCES + MUSIC_SENTENCES)
    assert _topic_chunker().chunk(text) == _topic_chunker().chunk(text)


def test_topic_lda_handles_text_without_usable_vocabulary():
    text = "It is. And so. But then. Or not. As if. To be."
    chunks = _topic_chunker().chunk(text)
    assert " ".join(chunks).strip()


def test_topic_lda_rejects_fewer_than_two_topics():
    with pytest.raises(ValueError, match="at least 2"):
        _topic_chunker(topics=1)


def test_create_chunker_builds_topic_lda():
    pytest.importorskip("sklearn")
    from graphsearch.chunking.topic import LdaTopicChunker

    chunker = create_chunker(Settings(chunking="topic_lda"), "topic_lda")
    assert isinstance(chunker, LdaTopicChunker)
