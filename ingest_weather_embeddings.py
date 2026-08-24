"""
Weather Embeddings Ingestion Script — Part 2 (Vectorize).

Chunks weather_documents.narrative_text and embeds each chunk with
sentence-transformers, writing the result into the weather_embeddings table
(see migrations/0001_weather_embeddings.sql).

This is a full, idempotent refresh: for every document it recomputes chunks
from the *current* narrative_text and replaces that document's rows in
weather_embeddings (delete-then-insert). This is intentional — /weather/sync
updates narrative_text in place (stable per-station/per-day ids), so an
"only embed rows that have no embedding yet" approach would silently leave
stale chunk_text behind after the first sync. Document counts here are small
(~45 after dedup: ~40 stations + 5 forecast days), so re-embedding everything
on each run is cheap.
"""

import os
import sys
from typing import Any

from psycopg2.extras import execute_values
from sentence_transformers import SentenceTransformer

# Run from anywhere — as a notebook on Databricks compute, or imported by app.py.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lakebase import get_connection, ensure_schema


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Sliding-window chunker matching the project's ticker_news_embeddings convention.

    Windows are snapped to word boundaries. A raw character window cuts words in
    half, and since chunks are shown to the user as the answer passage, that
    surfaced as answers starting mid-word ("ukgebied in onze buurt" — the tail of
    "lagedrukgebied"). Half-words are noise for the embedder too.

    In this corpus only the national weather report is long enough to be split;
    station and daily-forecast documents fit in a single chunk.
    """
    if not text or not text.strip():
        return []

    text = text.strip()
    if len(text) <= size:
        return [text]

    step = size - overlap
    chunks = []
    for start in range(0, len(text), step):
        end = start + size

        # Snap the start forward to a word boundary (except for the very first
        # chunk, which already begins at the start of the text).
        if start > 0:
            space = text.find(' ', start)
            chunk_start = space + 1 if space != -1 and space < end else start
        else:
            chunk_start = 0

        # Snap the end back to a word boundary, unless this is the final window.
        if end < len(text):
            space = text.rfind(' ', chunk_start, end)
            chunk_end = space if space > chunk_start else end
        else:
            chunk_end = len(text)

        chunk = text[chunk_start:chunk_end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break

    return chunks


def load_model() -> SentenceTransformer:
    print(f"Loading model: {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    print(f"✓ Model loaded (embedding dimension: {EMBEDDING_DIM})")
    return model


def fetch_documents() -> list[dict[str, Any]]:
    print("\nFetching weather_documents...")
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id, narrative_text FROM weather_documents ORDER BY synced_at DESC")
            documents = cur.fetchall()
    print(f"✓ Found {len(documents)} documents")
    return documents


def refresh_document_embeddings(document_id: str, chunks: list[str], embeddings: list[list[float]],
                                table: str = "weather_embeddings") -> None:
    """
    Replace all chunks for one document (delete-then-insert = safe to re-run).

    `table` lets the venue corpus reuse this without sharing an index with the
    weather corpus — see migrations/0002_poi.sql for why they stay apart. The
    name is not user input; it comes from a caller-side constant.
    """
    if table not in ("weather_embeddings", "poi_embeddings"):
        raise ValueError(f"unknown embeddings table: {table}")

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(f"DELETE FROM {table} WHERE document_id = %s", (document_id,))
            if chunks:
                rows = [
                    (document_id, idx, chunk, embedding, MODEL_NAME)
                    for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings))
                ]
                execute_values(
                    cur,
                    f"""
                    INSERT INTO {table}
                        (document_id, chunk_index, chunk_text, embedding, model_name)
                    VALUES %s
                    ON CONFLICT (document_id, chunk_index) DO UPDATE SET
                        chunk_text = EXCLUDED.chunk_text,
                        embedding = EXCLUDED.embedding,
                        model_name = EXCLUDED.model_name
                    """,
                    rows,
                    template="(%s, %s, %s, %s::vector, %s)",
                )
            conn.commit()


def refresh_embeddings(model=None, progress=None):
    """
    Re-chunk and re-embed every document. Returns the number of chunks written.

    Importable so `/weather/sync` can call it directly: a sync rewrites
    narrative_text in place, and without an immediate re-embed the vector index
    keeps describing the previous sync.

    `model` lets a caller pass an already-loaded SentenceTransformer (the Flask
    app has one) instead of paying the load cost again.
    """
    ensure_schema()
    if model is None:
        model = load_model()

    documents = fetch_documents()
    if not documents:
        return 0

    total_chunks = 0
    for i, doc in enumerate(documents, 1):
        doc_id = doc['id']
        chunks = chunk_text(doc['narrative_text'])

        if not chunks:
            refresh_document_embeddings(doc_id, [], [])
            continue

        embeddings = model.encode(chunks, convert_to_numpy=True).tolist()
        for embedding in embeddings:
            if len(embedding) != EMBEDDING_DIM:
                raise ValueError(f"Expected {EMBEDDING_DIM}-dim embedding, got {len(embedding)}")

        refresh_document_embeddings(doc_id, chunks, embeddings)
        total_chunks += len(chunks)

        if progress and (i % 10 == 0 or i == len(documents)):
            progress(f"  Progress: {i}/{len(documents)} documents embedded ({total_chunks} chunks so far)")

    return total_chunks


def main():
    print("=" * 70)
    print("Weather Embeddings Ingestion Pipeline (Part 2)")
    print("=" * 70)

    total_chunks = refresh_embeddings(progress=print)

    print("\n" + "=" * 70)
    if total_chunks:
        print(f"✓ Refreshed embeddings ({total_chunks} chunks total).")
    else:
        print("No weather_documents found — run /weather/sync first.")
    print("=" * 70)


if __name__ == "__main__":
    main()
