"""Topic-based chunking with Latent Dirichlet Allocation."""

from __future__ import annotations

from .base import Chunker
from .helpers import pack_units, split_sentences, validate_sizes

# LDA is an unsupervised model with a random init, so the seed is pinned: the same
# document must always produce the same chunks, or re-ingesting it would silently
# change the index.
RANDOM_SEED = 0

# LDA is normally fit across a corpus of documents; here it is fit on a single
# document's own sentences, so below this count the topics carry no signal.
MIN_SEGMENTS = 6


def smooth_labels(labels: list[int]) -> list[int]:
    """Drop single-segment topic flips so a boundary needs two segments to agree.

    Per-sentence LDA labels are noisy, and an A-B-A flip would otherwise cut one
    passage into three chunks.
    """
    if len(labels) < 3:
        return labels
    smoothed = list(labels)
    for i in range(1, len(labels) - 1):
        if labels[i] != labels[i - 1] and labels[i - 1] == labels[i + 1]:
            smoothed[i] = labels[i - 1]
    return smoothed


class LdaTopicChunker(Chunker):
    """Group consecutive sentences that share a dominant LDA topic.

    Each sentence is treated as a mini-document, LDA is fit over the whole set,
    and a chunk boundary is placed wherever the dominant topic changes.
    """

    def __init__(
        self,
        chunk_size: int = 800,
        overlap: int = 100,
        topics: int = 5,
        max_iter: int = 10,
    ) -> None:
        validate_sizes(chunk_size, overlap)
        if topics < 2:
            raise ValueError("topics must be at least 2")
        try:
            from sklearn.decomposition import LatentDirichletAllocation
            from sklearn.feature_extraction.text import CountVectorizer
        except ImportError as exc:
            raise RuntimeError(
                "The 'scikit-learn' package is required for GRAPHSEARCH_CHUNKING=topic_lda. "
                "Install it with: pip install graphsearch-rag[lda]"
            ) from exc
        self._lda_class = LatentDirichletAllocation
        self._vectorizer_class = CountVectorizer
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.topics = topics
        self.max_iter = max_iter

    def chunk(self, text: str, *, source: str | None = None) -> list[str]:
        text = text.strip()
        if not text:
            return []
        sentences = split_sentences(text)
        if len(sentences) < MIN_SEGMENTS:
            return pack_units(sentences or [text], self.chunk_size, self.overlap, joiner=" ")

        labels = self._topic_labels(sentences)
        if labels is None:
            return pack_units(sentences, self.chunk_size, self.overlap, joiner=" ")

        groups: list[list[str]] = []
        previous: int | None = None
        for sentence, label in zip(sentences, labels, strict=True):
            if label == previous:
                groups[-1].append(sentence)
            else:
                groups.append([sentence])
            previous = label

        chunks: list[str] = []
        for group in groups:
            chunks.extend(pack_units(group, self.chunk_size, self.overlap, joiner=" "))
        return chunks

    def _topic_labels(self, sentences: list[str]) -> list[int] | None:
        """Dominant topic per sentence, or ``None`` when the text can't be modelled."""
        vectorizer = self._vectorizer_class(stop_words="english")
        try:
            counts = vectorizer.fit_transform(sentences)
        except ValueError:
            # Raised when the vocabulary is empty, e.g. text made only of stop words.
            return None
        if counts.shape[1] < 2 or counts.sum() == 0:
            return None

        # Asking for more topics than the text can support makes every sentence its
        # own topic, which defeats the grouping.
        topics = max(2, min(self.topics, len(sentences) // 2))
        lda = self._lda_class(
            n_components=topics,
            learning_method="batch",
            max_iter=self.max_iter,
            random_state=RANDOM_SEED,
        )
        distribution = lda.fit_transform(counts)
        return smooth_labels([int(row.argmax()) for row in distribution])
