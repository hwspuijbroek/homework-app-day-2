"""
How good is the venue retrieval, measured properly.

Replaces the thirty-question probe that started this. Two things it does that
the earlier one could not, both because the earlier one got them wrong:

  * **Two tiers, never averaged.** Questions phrased the way the corpus is
    written scored 90%; the same wishes described in other words scored 50%.
    One number across both hides the only interesting property of the system.
  * **A label can be a pattern, not only a type.** "Een rondje langs de kunst"
    returned Lange Bretten, a park carrying `Beeldenroute Bretten` — a fair
    answer that a type-only label called a miss.

It also reports MRR and NDCG rather than hit-rate alone. Hit-rate cannot see the
difference between the right venue at position one and at position four, and
that ordering is precisely where this retriever was measured as weak: the top
ten sit within 0.014 cosine of each other while the whole field spans 0.955.

    python tests/retrieval_eval.py
    python tests/retrieval_eval.py --verbose       # show every result
    python tests/retrieval_eval.py --misses        # only what went wrong

Needs Lakebase and the venue model. Not part of `pytest`, which stays hermetic.
"""

import json
import math
import os
import re
import sys

os.environ.setdefault("SKIP_STARTUP_INIT", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from eval_cases import CASES, TIERS  # noqa: E402
from lakebase import get_connection  # noqa: E402

# Floors, not targets. Set well below what is measured today (gewoon 94% /
# omschreven 73%) so this fails on a real regression — a corpus re-seeded
# without the purpose sentences, a model bump, an embedding written by the wrong
# encoder — and not on the ordinary wobble of a hundred questions. Raise them
# when a change earns it, deliberately, in the same commit.
FLOOR = {"gewoon": 0.85, "omschreven": 0.60}

MODEL_NAME = "intfloat/multilingual-e5-small"
TOP_N = 4          # what the app actually shows
NEAR = (52.09, 5.12)   # Utrecht: central, so every venue type is within reach
RADIUS_KM = 60

DISTANCE_SQL = """
    6371 * acos(least(1, greatest(-1,
        cos(radians(%s)) * cos(radians(d.lat)) * cos(radians(d.lon) - radians(%s))
        + sin(radians(%s)) * sin(radians(d.lat)))))
"""


def retrieve(cur, model, question, limit=TOP_N):
    """
    The nearest venues by vector alone.

    No category map, no shelter filter, no forecast. Those layers make the app's
    answers good and would make this measurement meaningless: the question here
    is what the retrieval contributes on its own.
    """
    vector = model.encode("query: " + question).tolist()
    cur.execute(f"""
        SELECT d.location, d.payload, d.narrative_text,
               (1 - (e.embedding <=> %s::vector)) AS score
        FROM (
            SELECT DISTINCT ON (e.document_id) e.document_id, e.embedding
            FROM poi_embeddings e
            JOIN poi_documents d ON d.id = e.document_id
            WHERE e.model_name = %s AND {DISTANCE_SQL} <= %s
            ORDER BY e.document_id, e.embedding <=> %s::vector
        ) e
        JOIN poi_documents d ON d.id = e.document_id
        ORDER BY e.embedding <=> %s::vector
        LIMIT %s
    """, (vector, MODEL_NAME, NEAR[0], NEAR[1], NEAR[0], RADIUS_KM,
          vector, vector, limit))
    return cur.fetchall()


def is_fair(row, types, pattern):
    """
    Would a reasonable person accept this venue as an answer?

    `types is None` means the question was too open to have a wrong type — those
    cases only check that something comes back at all.
    """
    payload = (json.loads(row['payload'])
               if isinstance(row['payload'], str) else (row['payload'] or {}))
    if types is None:
        return True
    if payload.get('type_label') in types:
        return True
    return bool(pattern) and bool(re.search(pattern, row['narrative_text'] or '',
                                            re.IGNORECASE))


def scores(hits):
    """
    Reciprocal rank and NDCG over one result list of booleans.

    NDCG is computed against the best achievable ordering *of what was
    returned*, so a question with two fair answers in the top four is not
    penalised for not having four.
    """
    reciprocal = next((1 / (i + 1) for i, hit in enumerate(hits) if hit), 0.0)
    gain = sum(int(hit) / math.log2(i + 2) for i, hit in enumerate(hits))
    ideal = sum(1 / math.log2(i + 2) for i in range(sum(hits)))
    return reciprocal, (gain / ideal if ideal else 0.0)


def main():
    from sentence_transformers import SentenceTransformer

    verbose = "--verbose" in sys.argv
    misses_only = "--misses" in sys.argv
    model = SentenceTransformer(MODEL_NAME)

    per_tier = {tier: {"n": 0, "top1": 0, "top4": 0, "mrr": 0.0, "ndcg": 0.0}
                for tier in TIERS}
    spreads = []

    print(f"\nVectorzoeken alleen — geen trefwoorden, geen weerfilter.")
    print(f"Top {TOP_N}, binnen {RADIUS_KM} km van Utrecht, {len(CASES)} vragen.\n")

    with get_connection() as conn:
        with conn.cursor() as cur:
            for question, tier, types, pattern in CASES:
                rows = retrieve(cur, model, question)
                if not rows:
                    continue
                hits = [is_fair(r, types, pattern) for r in rows]
                reciprocal, ndcg = scores(hits)

                bucket = per_tier[tier]
                bucket["n"] += 1
                bucket["top1"] += hits[0]
                bucket["top4"] += any(hits)
                bucket["mrr"] += reciprocal
                bucket["ndcg"] += ndcg
                spreads.append(float(rows[0]['score']) - float(rows[-1]['score']))

                ok = any(hits)
                if misses_only and ok:
                    continue
                kinds = []
                for row, hit in zip(rows, hits):
                    payload = (json.loads(row['payload'])
                               if isinstance(row['payload'], str) else row['payload'])
                    kinds.append(("+" if hit else "-") + (payload.get('type_label') or "?"))
                print(f"  {'ok  ' if ok else 'MIS '}  [{tier[:4]}] {question[:44]:<46} {' '.join(kinds)}")
                if verbose or not ok:
                    for row, hit in zip(rows, hits):
                        payload = (json.loads(row['payload'])
                                   if isinstance(row['payload'], str) else row['payload'])
                        print(f"            {float(row['score']):.3f} {'+' if hit else ' '} "
                              f"{row['location'][:42]:<44} {payload.get('type_label')}")

    print()
    for tier in TIERS:
        b = per_tier[tier]
        if not b["n"]:
            continue
        print(f"  {tier:<12} {b['n']:>3} vragen   "
              f"top1 {100 * b['top1'] // b['n']:>3}%   "
              f"top4 {100 * b['top4'] // b['n']:>3}%   "
              f"MRR {b['mrr'] / b['n']:.3f}   NDCG {b['ndcg'] / b['n']:.3f}")

    total = sum(b["n"] for b in per_tier.values())
    spread = sum(spreads) / len(spreads) if spreads else 0
    print(f"\n  gemiddeld verschil tussen nr. 1 en nr. {TOP_N}: {spread:.3f}")
    print(f"  (de twee tiers zijn bewust niet gemiddeld — zie eval_cases.py)")

    # A number nobody acts on is decoration. These floors are what turn this
    # from a report into a check the gate can fail.
    below = [f"{tier} top4 {100 * per_tier[tier]['top4'] // per_tier[tier]['n']}% "
             f"< {int(100 * FLOOR[tier])}%"
             for tier in TIERS
             if per_tier[tier]["n"] and
             per_tier[tier]["top4"] / per_tier[tier]["n"] < FLOOR[tier]]
    for line in below:
        print(f"  ONDER DE ONDERGRENS: {line}")

    import track
    track.record("retrieval_eval",
                 params={"embedding_model": MODEL_NAME, "top_n": TOP_N,
                         "radius_km": RADIUS_KM, "cases": total},
                 metrics={f"{tier}_{metric}": (per_tier[tier][metric] / per_tier[tier]["n"]
                                               if per_tier[tier]["n"] else 0)
                          for tier in TIERS for metric in ("top1", "top4", "mrr", "ndcg")}
                 | {"mean_spread": spread})
    return len(below)


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
