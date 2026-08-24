"""
Seed the venue corpus: run once (or whenever you want to widen coverage).

Deliberately a batch job rather than a read-through cache on the request path.
Fetching on demand would put two external services — one of which has already
returned a 504 — inside a page load, and "no venues stored near here" is
indistinguishable from "never fetched here", so an area genuinely without
museums would re-trigger the whole pipeline on every single request.

One query per venue type over the whole country, rather than a geographic grid.
The grid was the wrong shape for this job: slow (a Randstad tile took 153s and
dense ones timed out), and a failed tile left a permanent hole — which is how
the corpus ended up without the Van Gogh Museum. "Which Dutch museums exist"
needs no geo service at all, and gives complete coverage by construction. The
distance filtering happens in Postgres at request time, where it belongs.

    python ingest_poi.py
"""

import os
import sys
import time

# Import app for its seed list without paying for the model load twice.
os.environ.setdefault("SKIP_STARTUP_INIT", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import osm_client
import poi_client
from ingest_weather_embeddings import MODEL_NAME, chunk_text, load_model
from psycopg2.extras import execute_values

from lakebase import ensure_schema, get_connection

POI_EMBEDDINGS_TABLE = "poi_embeddings"

# The venue corpus uses a *multilingual* model, while the weather corpus keeps
# the `all-MiniLM-L6-v2` the assignment mandates. Both are 384-dimensional, so
# they share a schema, and they live in separate tables so the two are never
# compared against each other.
#
# The reason is measured, not assumed. On 120 real venues around Amersfoort and
# five Dutch questions, counting how many of each top-3 were of the right kind:
#
# 150 venues around Amersfoort, eight Dutch questions, counting how many of each
# top-3 were of the kind actually asked for (24 slots):
#
#   all-MiniLM-L6-v2                        ~4/24   ← English-trained, the mandated one
#   distiluse-base-multilingual-cased-v1     14/24   512-dim
#   multilingual-e5-base                     14/24   768-dim
#   paraphrase-multilingual-MiniLM-L12-v2    15/24   384-dim
#   paraphrase-multilingual-mpnet-base-v2    17/24   768-dim
#   multilingual-e5-small                    17/24   384-dim  ← this one
#
# e5-small matches the best model measured and is the only one of that pair that
# fits the existing 384-dimension column, so it costs no schema migration.
#
# Concretely: the English model answered "waar kunnen we zwemmen" with a soft
# play centre and a climbing hall; this one answers with two water parks. That
# is the difference between token overlap and meaning.
#
# E5 is trained with asymmetric prefixes and quietly loses accuracy without
# them, so `E5_DOC_PREFIX` / `E5_QUERY_PREFIX` are not decoration.
POI_MODEL_NAME = "intfloat/multilingual-e5-small"
E5_DOC_PREFIX = "passage: "
E5_QUERY_PREFIX = "query: "

_poi_model = None


def load_poi_model():
    """The venue corpus's own model, loaded once."""
    global _poi_model
    if _poi_model is None:
        from sentence_transformers import SentenceTransformer
        _poi_model = SentenceTransformer(POI_MODEL_NAME)
    return _poi_model


UPSERT_SQL = """
    INSERT INTO poi_documents (
        id, location, source_type, headline, narrative_text,
        issued_at, payload, synced_at, lat, lon
    )
    VALUES (
        %(id)s, %(location)s, %(source_type)s, %(headline)s, %(narrative_text)s,
        %(issued_at)s, %(payload)s, %(synced_at)s, %(lat)s, %(lon)s
    )
    ON CONFLICT (id) DO UPDATE SET
        location = EXCLUDED.location,
        source_type = EXCLUDED.source_type,
        headline = EXCLUDED.headline,
        narrative_text = EXCLUDED.narrative_text,
        payload = EXCLUDED.payload,
        synced_at = EXCLUDED.synced_at,
        lat = EXCLUDED.lat,
        lon = EXCLUDED.lon
"""


def upsert_documents(documents):
    """Store venues. Stable ids mean overlapping search areas dedupe themselves."""
    if not documents:
        return 0
    with get_connection() as conn:
        with conn.cursor() as cur:
            for document in documents:
                cur.execute(UPSERT_SQL, document)
            conn.commit()
    return len(documents)


def embed_missing(model, batch_size=200):
    """
    Embed venue documents that have no chunks yet.

    Batched, on one connection. The first version called
    `refresh_document_embeddings` per document, which opens its own connection
    each time: 1196 documents ran at about six a minute, so a full seed would
    have taken three hours. Encoding the whole batch in one `model.encode` call
    and writing it in one round trip turns that into minutes, for the same work.

    Incremental here, unlike the weather corpus: venue text is near-static, so
    re-embedding everything on each run would be pure waste. "Missing" covers
    three cases — never embedded, embedded by a different model, and embedded
    from text that has since changed.
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            # Two kinds of stale: never embedded, and embedded from text that
            # has since changed. Only checking the first meant a re-seed with an
            # edited Wikipedia article left the old vectors in place — the index
            # then described the previous version while the chunk returned to
            # the user came from the new one. Nothing surfaces that; it just
            # quietly retrieves the wrong things.
            #
            # The stored chunk text is the evidence, so no extra column or
            # timestamp is needed: if the document no longer starts with what
            # was embedded, it was edited.
            cur.execute("""
                SELECT d.id, d.narrative_text
                FROM poi_documents d
                LEFT JOIN poi_embeddings e
                       ON e.document_id = d.id AND e.chunk_index = 0
                WHERE e.id IS NULL
                   OR e.model_name IS DISTINCT FROM %s
                   OR left(d.narrative_text, 200) <> left(e.chunk_text, 200)
            """, (POI_MODEL_NAME,))
            pending = cur.fetchall()

    if not pending:
        return 0, 0

    total_chunks = 0
    with get_connection() as conn:
        for start in range(0, len(pending), batch_size):
            batch = pending[start:start + batch_size]

            # Flatten to chunks first, so the model sees one large batch rather
            # than hundreds of single-item calls.
            flat_chunks, owners = [], []
            for document in batch:
                for index, chunk in enumerate(chunk_text(document['narrative_text'])):
                    flat_chunks.append(chunk)
                    owners.append((document['id'], index))
            if not flat_chunks:
                continue

            vectors = model.encode([E5_DOC_PREFIX + c for c in flat_chunks],
                                   convert_to_numpy=True, normalize_embeddings=True,
                                   show_progress_bar=False).tolist()
            rows = [(doc_id, index, chunk, vector, POI_MODEL_NAME)
                    for (doc_id, index), chunk, vector
                    in zip(owners, flat_chunks, vectors)]

            with conn.cursor() as cur:
                # Delete first: a document whose text got shorter now has fewer
                # chunks, and an upsert alone would leave the old tail behind,
                # still searchable and describing text that no longer exists.
                cur.execute(
                    f"DELETE FROM {POI_EMBEDDINGS_TABLE} WHERE document_id = ANY(%s)",
                    ([d['id'] for d in batch],))
                execute_values(cur, f"""
                    INSERT INTO {POI_EMBEDDINGS_TABLE}
                        (document_id, chunk_index, chunk_text, embedding, model_name)
                    VALUES %s
                    ON CONFLICT (document_id, chunk_index) DO UPDATE SET
                        chunk_text = EXCLUDED.chunk_text,
                        embedding = EXCLUDED.embedding,
                        model_name = EXCLUDED.model_name
                """, rows)
                conn.commit()

            total_chunks += len(rows)
            print(f"    {min(start + batch_size, len(pending))}/{len(pending)} documenten "
                  f"-> {total_chunks} chunks", flush=True)

    return len(pending), total_chunks


def main():
    print("=" * 70)
    print(f"Venue corpus seeding — {len(poi_client.VENUE_TYPES)} types, heel Nederland")
    print("=" * 70)

    ensure_schema()

    stored = 0
    failed = []
    todo = list(poi_client.VENUE_TYPES.items())
    for index, (qid, (label, shelter)) in enumerate(todo, 1):
        try:
            venues = poi_client.fetch_all_dutch_venues(qid)
        except Exception as e:
            # Loud, and recorded. A silently dropped type is a blind spot that
            # nothing later repairs — the previous corpus had no Van Gogh Museum
            # because one tile failed and nobody noticed.
            print(f"  [{index}/{len(todo)}] {label:<18} MISLUKT — {e}", flush=True)
            failed.append((qid, label))
            continue

        extracts = poi_client.fetch_extracts([v["qid"] for v in venues])
        documents = poi_client.build_documents(venues, extracts)
        count = upsert_documents(documents)
        stored += count
        print(f"  [{index}/{len(todo)}] {label:<18} "
              f"{len(venues):>4} gevonden → {count:>4} met NL-artikel", flush=True)

    # One retry pass. Wikidata returns a 502 often enough that a single failure
    # is the common case, not the exception, and a failed type is an entire
    # category missing — parks alone were a quarter of the corpus.
    if failed:
        print(f"\n{len(failed)} typen opnieuw proberen…")
        retry, failed = failed, []
        for qid, label in retry:
            time.sleep(5)
            try:
                venues = poi_client.fetch_all_dutch_venues(qid)
            except Exception as e:
                print(f"  {label:<18} OPNIEUW MISLUKT — {e}", flush=True)
                failed.append((qid, label))
                continue
            extracts = poi_client.fetch_extracts([v["qid"] for v in venues])
            count = upsert_documents(poi_client.build_documents(venues, extracts))
            stored += count
            print(f"  {label:<18} {len(venues):>4} gevonden → {count:>4} met NL-artikel", flush=True)

    # ── Second source: OpenStreetMap ────────────────────────────────────────
    #
    # Wikidata is an encyclopaedia and does not know a single indoor playground,
    # because indoor playgrounds are not encyclopaedically notable. That gap sits
    # exactly where the app is asked the hardest question — rain, two children,
    # what now — so it is filled from OSM, which also brings the opening hours
    # Wikipedia has never had.
    try:
        osm_venues = osm_client.fetch_venues()
        osm_docs = osm_client.build_documents(osm_venues)
        print(f"\n  OSM               {len(osm_venues):>4} gevonden → "
              f"{upsert_documents(osm_docs):>4} weggeschreven", flush=True)
        stored += len(osm_docs)
    except osm_client.OsmUnavailable as e:
        print(f"\n  OSM MISLUKT — {e}", flush=True)
        failed.append((None, "OpenStreetMap"))

    # ── And the join between them ───────────────────────────────────────────
    #
    # The same museum is described by both sources from opposite sides: Wikipedia
    # says what it is, OSM says whether you can get in on a Tuesday. OSM records
    # the link itself in a `wikidata` tag, so no fuzzy name matching is needed.
    try:
        facts = osm_client.fetch_practical_facts()
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT id, location, source_type, headline, narrative_text,
                           issued_at, payload, synced_at, lat, lon
                    FROM poi_documents WHERE source_type LIKE 'poi_%'
                """)
                wikidata_docs = [dict(row) for row in cur.fetchall()]
        merged = osm_client.merge_practical_facts(wikidata_docs, facts)
        if merged:
            upsert_documents(wikidata_docs)
        print(f"  praktische info   {len(facts):>4} gevonden → {merged:>4} gekoppeld "
              f"aan een Wikipedia-locatie", flush=True)
    except osm_client.OsmUnavailable as e:
        print(f"  praktische info MISLUKT — {e}", flush=True)

    print("\nEmbedding…")
    model = load_poi_model()
    documents_embedded, chunks = embed_missing(model)

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""SELECT count(*) c FROM poi_documents
                           WHERE payload::jsonb ? 'opening_hours'""")
            with_hours = cur.fetchone()['c']

    print("\n" + "=" * 70)
    print(f"✓ {stored} venue-documenten weggeschreven")
    print(f"✓ {with_hours} met openingstijden uit OpenStreetMap")
    if with_hours < 300:
        # The Wikidata upsert rewrites each payload wholesale, so a run that
        # stops before the OSM step leaves the corpus with fewer facts than it
        # started with — quietly, because nothing else looks.
        print("✗ Dat is weinig: draai de OSM-stap opnieuw, de koppeling is kwijt.")
    print(f"✓ {documents_embedded} nieuwe documenten geëmbed → {chunks} chunks")
    if failed:
        print(f"✗ {len(failed)} typen MISLUKT: {', '.join(l for _, l in failed)} — draai opnieuw.")
    print("=" * 70)


if __name__ == "__main__":
    main()
