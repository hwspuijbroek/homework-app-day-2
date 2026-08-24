"""
Is the corpus itself any good?

Everything else checks the machinery: routes, faithfulness, contrast, clicks.
Nothing checked the suggestions. So the app confidently offered a theme park
that shut in 2007, a private back garden, museums in Aachen described as being
in the Netherlands, and — after all of that was fixed — the Efteling plus two
attractions *inside* the Efteling as three separate days out.

Every one of those was found by a person looking at the screen. They are all
findable from the data.

    python tests/corpus_quality.py

Needs a live Lakebase connection. Not part of `pytest`, which stays hermetic.
"""

import json
import os
import re
import sys

os.environ.setdefault("SKIP_STARTUP_INIT", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lakebase import get_connection  # noqa: E402

problems = []


def check(condition, message, examples=()):
    print(f"  {'ok  ' if condition else 'FOUT'}  {message}")
    if not condition:
        problems.append(message)
        for example in list(examples)[:5]:
            print(f"          {example}")


# A venue describing itself in the past tense in its own opening sentence has
# closed. Deliberately narrow: an earlier, looser pattern also matched sentences
# about a building's history ("was van 1744 tot 1964 eigendom van") and deleted
# 348 venues, museums that are open among them.
CLOSED = re.compile(
    r'\bwas (een|de|het) (voormalig|voormalige)?\s*'
    r'(museum|dierentuin|pretpark|bioscoop|kasteel|park|attractie)'
    r'|\bis een voormalig'
    r'|\bwerd in \d{4} (gesloten|opgeheven)'
    r'|\bvan \d{4} tot \d{4} een (museum|dierentuin|pretpark|bioscoop)\b',
    re.IGNORECASE)

# "Kinepolis Utrecht City, voorheen Wolffbioscoop, was een bioscoop" is a
# *rename*, not a closure, and three of the first five reports were exactly
# that. Noise is not harmless in a list meant for a human eye: it is how the two
# genuine ones get skimmed past.
RENAMED = re.compile(r'\bvoorheen\b|\beerder bekend als\b|\bheette\b', re.IGNORECASE)

# "Een voormalig zwembad en tegenwoordig natuurgebied" is open; so is a church
# that is now a theatre. The past tense is about what the building *used* to be,
# and something you can still visit is not a closure.
REPURPOSED = re.compile(
    r'\btegenwoordig\b|\bnu een\b|\bnu het\b|\bthans\b|\bsindsdien\b|\bherbestemd\b',
    re.IGNORECASE)

NL_BOUNDS = (50.6, 53.8, 3.2, 7.3)


def main():
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT id, location, source_type, narrative_text, payload, lat, lon
                FROM poi_documents
            """)
            rows = [dict(r) for r in cur.fetchall()]
            cur.execute("SELECT count(DISTINCT document_id) c FROM poi_embeddings")
            embedded = cur.fetchone()['c']

    venues = []
    for row in rows:
        raw = row['payload']
        payload = json.loads(raw) if isinstance(raw, (str, bytes)) else (raw or {})
        venues.append({**row, 'payload': payload})

    print(f"\n{len(venues)} locaties in de corpus\n")

    check(embedded == len(venues),
          f"alles is geembed ({embedded}/{len(venues)})")

    print("\nBestaat het nog?")
    # Reported with the sentence that triggered it, never acted on automatically.
    # Twice now a pattern like this was used to delete in bulk and twice it took
    # open museums with it — Ons' Lieve Heer op Solder both times. A regex over
    # encyclopaedic prose is a hint about which entries deserve a human eye, not
    # a verdict.
    closed, alive = [], []
    for v in venues:
        opening = ' '.join((v['narrative_text'] or '').split('. ')[:2])
        match = CLOSED.search(opening)
        if not match or RENAMED.search(opening) or REPURPOSED.search(opening):
            continue
        line = f"{v['location']}: …{opening[max(0, match.start()-40):match.end()+40]}…"
        # A website or opening hours is a going concern: somebody maintains it.
        # This is what separates Ons' Lieve Heer op Solder — open since 1663,
        # flagged by every version of the pattern above — from Pathé De Kroon.
        (alive if v['payload'].get('website') or v['payload'].get('opening_hours')
         else closed).append(line)

    # Info, not a failure. The gate must not block a deploy on a list only a
    # person can settle, and settling 54 encyclopaedia entries is not a
    # precondition for shipping a weather app. What would be a failure is the
    # list growing without anyone noticing, so the count is printed every run.
    print(f"  info  {len(closed)} beschrijven zichzelf in de verleden tijd én tonen geen "
          f"teken van leven — NAKIJKEN, niet wissen")
    for example in closed[:5]:
        print(f"          {example}")
    if alive:
        print(f"  info  {len(alive)} ook in de verleden tijd, maar mét website of "
              f"openingstijden — vrijwel zeker gewoon open")

    print("\nLigt het in Nederland?")
    min_lat, max_lat, min_lon, max_lon = NL_BOUNDS
    outside = [f"{v['location']} ({v['lat']:.2f}, {v['lon']:.2f})" for v in venues
               if v['lat'] is not None
               and not (min_lat <= v['lat'] <= max_lat and min_lon <= v['lon'] <= max_lon)]
    check(not outside, f"alles ligt binnen Nederland ({len(outside)} erbuiten)", outside)

    # The text used to end "in Nederland" for every venue, including the 810 that
    # were in Belgium or Germany.
    # Only our own first sentence. The Wikipedia prose that follows says "in
    # Nederland" all the time and is quoted, not written by us.
    # No exception for an unknown town any more: the sentence now simply omits
    # the place. Two venues slipped through the older, narrower rule because
    # Wikidata gave their town as literally "Nederland", so the guard read the
    # country as a known town and waved them past.
    claims_nl = [v['location'] for v in venues
                 if ' in Nederland.' in (v['narrative_text'] or '').split('. ')[0] + '.']
    check(not claims_nl,
          f"geen enkele beschrijving zegt 'in Nederland' ({len(claims_nl)})",
          claims_nl)

    print("\nIs het een plek, en niet iets binnen een plek?")
    by_qid = {v['payload'].get('qid'): v for v in venues if v['payload'].get('qid')}
    nested = [f"{v['location']} zit in {by_qid[v['payload']['part_of']]['location']}"
              for v in venues
              if v['payload'].get('part_of') in by_qid]
    # These are allowed to exist — Micropia is inside Artis and is a real day out.
    # What must not happen is offering both in one answer, which is enforced in
    # handle_activity_query and tested there. Here it is reported, not failed.
    print(f"  info  {len(nested)} locaties zitten in een andere locatie uit de corpus")
    for example in nested[:5]:
        print(f"          {example}")

    print("\nLeest de tekst als tekst?")
    # 413 venues read "…in Drunen.. Je speelt hier…" — the seam left by a
    # migration that inserted a sentence after the first full stop without
    # noticing the text already ended in one. Invisible in the data, visible in
    # every answer built from it.
    dubbel = [v['location'] for v in venues
              if re.search(r'(?<!\.)\.\.(?!\.)', v['narrative_text'] or '')]
    check(not dubbel, f"geen dubbele punten in de beschrijving ({len(dubbel)})", dubbel)

    # The purpose line is written as a sentence for a reason: the first version
    # was a comma-separated keyword list and the model read it out verbatim —
    # "waar je naar toe gaat voor midgetgolf en minigolf spelen, buiten, gezin".
    lijstjes = [v['location'] for v in venues
                if 'Hier ga je heen voor:' in (v['narrative_text'] or '')]
    check(not lijstjes,
          f"geen enkele beschrijving draagt nog de oude trefwoordenlijst ({len(lijstjes)})",
          lijstjes)

    print("\nHeeft het een bruikbare naam?")
    qid_names = [v['location'] for v in venues if re.fullmatch(r'Q\d+', v['location'] or '')]
    check(not qid_names, f"geen enkele naam is een Wikidata-nummer ({len(qid_names)})", qid_names)

    quoted = [v['location'] for v in venues if (v['location'] or '').startswith('"')]
    check(not quoted, f"geen enkele naam begint met een aanhalingsteken ({len(quoted)})", quoted)

    print("\nWeten we wat het is?")
    typeless = [v['location'] for v in venues if not v['payload'].get('type_label')]
    check(not typeless, f"alles heeft een type ({len(typeless)} zonder)", typeless)

    shelters = {v['payload'].get('shelter') for v in venues}
    check(shelters <= {'binnen', 'buiten', 'gemengd'},
          f"elk schuiltype is geldig ({sorted(s for s in shelters if s)})")

    print("\nHoe ziet de dekking eruit?")
    from collections import Counter
    kinds = Counter(v['payload'].get('type_label') for v in venues)
    sources = Counter(v['payload'].get('bron', 'Wikipedia & Wikidata') for v in venues)
    for source, count in sources.most_common():
        print(f"  info  {source}: {count}")
    print(f"  info  {len(kinds)} verschillende typen; meest voorkomend: "
          f"{', '.join(f'{k} ({n})' for k, n in kinds.most_common(5))}")

    with_hours = sum(1 for v in venues if v['payload'].get('opening_hours'))
    print(f"  info  {with_hours} met openingstijden ({100 * with_hours // max(len(venues), 1)}%)")

    print(f"\n{len(problems)} problemen")
    import track
    track.record("corpus_quality",
                 params={"venues": len(venues), "types": len(kinds)},
                 metrics={"problems": len(problems), "embedded": embedded,
                          "with_opening_hours": with_hours})
    return len(problems)


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
