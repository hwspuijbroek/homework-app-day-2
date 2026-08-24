"""
Tests for the sliding-window chunker in ingest_weather_embeddings.py.

Buienradar narrative_text is usually short (chunking is a no-op — see the
module docstring), so these edge cases matter more than the "happy path":
an untested chunker silently producing zero/duplicate/truncated chunks would
only surface as missing search results in production, exactly the kind of
issue this suite exists to catch before deploy.
"""

from ingest_weather_embeddings import chunk_text, CHUNK_SIZE, CHUNK_OVERLAP


def test_empty_text_returns_no_chunks():
    assert chunk_text("") == []


def test_whitespace_only_text_returns_no_chunks():
    assert chunk_text("   \n\t  ") == []


def test_none_text_returns_no_chunks():
    assert chunk_text(None) == []


def test_short_text_returns_single_chunk():
    text = "Actueel weer in Meetstation Volkel: onbewolkt, 22 graden."
    assert chunk_text(text) == [text]


def test_text_exactly_at_chunk_size_returns_single_chunk():
    text = "x" * CHUNK_SIZE
    assert chunk_text(text) == [text]


def test_long_text_is_split_into_overlapping_chunks():
    text = "x" * (CHUNK_SIZE * 3)
    chunks = chunk_text(text)

    assert len(chunks) > 1
    # every chunk stays within the configured size
    assert all(len(c) <= CHUNK_SIZE for c in chunks)
    # the tail of the text is covered by the last chunk (no gap at the end)
    assert text.endswith(chunks[-1])


def test_long_text_chunks_actually_overlap():
    # Word-shaped text, since chunks snap to word boundaries.
    text = " ".join(f"woord{i:04d}" for i in range(400))
    chunks = chunk_text(text, size=800, overlap=100)

    assert len(chunks) > 1
    # Consecutive chunks share content: the tail of one reappears in the next.
    # Exact character equality no longer holds — boundaries move to whitespace —
    # so assert on shared words instead.
    for first, second in zip(chunks, chunks[1:]):
        tail_words = set(first.split()[-5:])
        assert tail_words & set(second.split()), "chunks should overlap"


def test_chunks_never_start_or_end_mid_word():
    """
    Chunks are shown to the user as the answer passage, so a window cutting
    through a word surfaced as an answer starting with "ukgebied" (the tail of
    "lagedrukgebied").
    """
    words = [f"woord{i:04d}" for i in range(400)]
    text = " ".join(words)
    vocabulary = set(words)

    chunks = chunk_text(text, size=800, overlap=100)

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.split()[0] in vocabulary
        assert chunk.split()[-1] in vocabulary
