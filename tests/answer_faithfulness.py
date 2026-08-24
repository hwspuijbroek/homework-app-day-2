"""
Does the answer say only what the facts said?

The unit suite checks that the app picks the right facts: the right day, the
right verdict, the right venues, the right source. It stubs the model, so it
cannot see what the model then *does* with those facts. The golden-question run
checks that each question takes the right route, which says nothing about the
content either.

This is the missing third check. It asks the real app real questions, then
compares the generated sentence against the structured facts the app returned
alongside it. Every claim in the prose has to be traceable to those facts.

    python tests/answer_faithfulness.py
    APP_URL=https://… python tests/answer_faithfulness.py

It is deliberately not part of `pytest`: it needs a running app, a live database
and the Foundation Model endpoint, and it is slow. `pytest` stays hermetic.
"""

import json
import os
import re
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from golden_questions import CASES, BASE, ask, describe  # noqa: E402

# Words the model reaches for when it is filling gaps from its own knowledge
# rather than from the facts. Opening hours and prices are the ones it knows
# about these venues and the ones the sources most often lack.
INVENTION_WORDS = (
    'gratis toegang', 'kost €', 'kosten €', 'entreeprijs', 'ticketprijs',
    'gratis parkeren', 'reserveren verplicht',
)

# The sources the app is allowed to name without them being venues.
KNOWN_NAMES = {'nederland', 'openstreetmap', 'wikipedia', 'wikidata', 'buienradar'}

# Dutch sentences start with a capital, so a capitalised word proves nothing on
# its own. Maintaining a list of every possible opening word was the wrong fix —
# it flagged "Binnen 25 km", then "Controleer de openingstijden". The rule is
# positional: a capital right after a full stop, or at the very start, is
# orthography rather than a name.
SENTENCE_START = re.compile(r'(?:^|[.!?]\s+|\n\s*)$')

# A bare number in the prose should come from somewhere. These are the ones a
# weather answer legitimately carries.
NUMBER = re.compile(r'\d+(?:[.,]\d+)?')


def numbers_in(value):
    """Every number appearing anywhere in a nested structure, as strings."""
    found = set()
    if isinstance(value, dict):
        for item in value.values():
            found |= numbers_in(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            found |= numbers_in(item)
    elif value is not None:
        for match in NUMBER.findall(str(value)):
            found.add(match.replace(',', '.').rstrip('0').rstrip('.') or '0')
    return found


def answers_the_question(response):
    """
    Does the answer actually contain what the lookup found?

    Faithfulness alone is not enough, and that gap cost an evening: "ik weet niet
    waar het regent" says nothing the facts did not, so it passes every check
    above — while the four venues the app had just selected went unmentioned and
    the user's question went unanswered. A non-answer is faithful by definition,
    because it asserts nothing.

    The test is deliberately weak: the answer must mention *something* the route
    produced. That is enough to catch "I don't know" and "answering the previous
    question", and it does not try to judge prose.
    """
    answer = (response.get("ai_answer") or "").lower()
    route = response.get("route") or ""

    # Routes that legitimately answer with a refusal or a plain statement.
    if route in ("off_topic", "beyond_horizon", "unclassified",
                 "activity_clarify", "activity_none", "best_day_none"):
        return None

    venues = response.get("venues") or []
    if venues:
        named = [v.get("name", "") for v in venues if v.get("name")]
        if named and not any(name.lower() in answer for name in named):
            return f"noemt geen van de gekozen locaties ({named[:3]})"

    days = response.get("dagen") or []
    if days:
        labels = [d.get("label", "") for d in days] + [d.get("date", "") for d in days]
        if not any(label and label.lower() in answer for label in labels):
            return "noemt geen enkele dag, terwijl de vraag om een dag vroeg"

    # `results` holds measuring stations on the SQL routes and retrieved
    # documents on the RAG one, where `location` is "Nederland" for anything
    # national. Only the first kind is something an answer must name.
    if route in ("condition_sql", "location_sql"):
        stations = response.get("results") or []
        if stations and isinstance(stations[0], dict):
            names = [_plain(s.get("location", "")) for s in stations if s.get("location")]
            if names and not any(name and name.lower() in answer for name in names):
                return f"noemt geen van de gevonden meetstations ({names[:3]})"

    return None


def _plain(name):
    return (name or "").replace("Meetstation ", "").strip()


def facts_are_complete(response):
    """
    Could the app have known what it says it does not know?

    "Het regent bij Meetstation Maastricht, op onbekende afstand van jouw
    locatie" was faithful to a fact bundle that had no distance in it — while
    the app held both coordinates and could have worked it out. Faithfulness
    checks the answer against the facts; this checks the facts against what was
    available.
    """
    answer = (response.get("ai_answer") or "").lower()
    stations = response.get("results") or []

    if "onbekende afstand" in answer or "afstand onbekend" in answer:
        return "zegt dat de afstand onbekend is, terwijl beide coordinaten bekend zijn"
    if stations and isinstance(stations[0], dict):
        missing = [s.get("location") for s in stations
                   if s.get("distance_km") is None and s.get("lat") is not None]
        if missing:
            return f"stations zonder afstand terwijl hun coordinaten bekend zijn: {missing[:2]}"
    return None


def check(question, location, response):
    """Return a list of problems with this answer. Empty means it is faithful."""
    problems = []
    answer = response.get('ai_answer') or ''
    lower = answer.lower()
    venues = response.get('venues') or response.get('results') or []
    provenance = response.get('provenance') or {}

    if not answer.strip():
        # "leeg antwoord" and nothing else appeared once, under load, and could
        # not be reproduced — there was no way to tell an LLM timeout from an
        # error response from a route that returned no text. Say which.
        return [f"leeg antwoord — route={response.get('route')!r}, "
                f"sleutels={sorted(response)}, "
                f"fout={response.get('error') or response.get('message')!r}"]

    for problem in (answers_the_question(response), facts_are_complete(response)):
        if problem:
            problems.append(problem)

    # 1. Every venue named in the prose must be one the app actually chose.
    #    This is the invention that would matter most: a plausible-sounding day
    #    out that the corpus never contained.
    chosen = {v.get('name', '').lower() for v in venues if isinstance(v, dict)}
    # The town a venue sits in is handed to the model as a fact, so naming it is
    # grounded, not invention. Without this, "Monkey Town en You Jump in
    # Waalwijk" — every word of it true and every word of it supplied — was
    # reported as a fabrication, which is how a checker teaches you to ignore it.
    chosen |= {(v.get('town') or '').lower() for v in venues if isinstance(v, dict)}
    chosen.discard('')
    if chosen:
        # Only check capitalised multi-word names, to avoid flagging ordinary
        # Dutch sentences.
        for match in re.finditer(r'\b[A-Z][\wÀ-ÿ\'-]+(?: [A-Z][\wÀ-ÿ\'-]+){0,3}', answer):
            candidate = match.group()
            if candidate.lower() in KNOWN_NAMES | {location['name'].lower()}:
                continue
            if len(candidate) < 5:
                continue
            # A single capitalised word opening a sentence is just orthography.
            if ' ' not in candidate and SENTENCE_START.search(answer[:match.start()]):
                continue
            if any(candidate.lower() in name or name in candidate.lower() for name in chosen):
                continue
            if candidate.lower() in lower and candidate.lower() not in chosen:
                # Weekday names and month names are fine.
                problems.append(f"noemt '{candidate}' dat niet in de gekozen locaties staat")

    # 2. Nothing the app declared unknown may appear as a fact.
    unknown = {u.lower() for u in (response.get('onbekend') or [])}
    if 'openingstijden' in unknown:
        # "controleer de openingstijden zelf" is fine; stating them is not.
        if re.search(r'\b(open|geopend)\s+van\s+\d', lower) or re.search(r'\d{1,2}[:.]\d{2}\s*(-|tot)\s*\d', lower):
            problems.append("noemt openingstijden terwijl die als onbekend zijn opgegeven")
    for word in INVENTION_WORDS:
        if word in lower:
            problems.append(f"noemt '{word}' — staat in geen enkele bron")

    # 3. Every number in the prose must appear in the facts. This is the check
    #    that would have caught the injected "41.0 graden".
    #    Prefer the fact bundle the model was actually handed. Building the
    #    known set from the *whole* response makes the check far weaker on any
    #    route that returns raw documents: the retrieval path ships every
    #    retrieved `narrative_text`, so almost any number in the answer finds a
    #    match somewhere and the check passes without meaning much. Where the
    #    app reports its own facts, judge against those; fall back to the whole
    #    response only where it does not.
    if response.get('feiten'):
        facts = response['feiten']
    else:
        facts = {k: v for k, v in response.items() if k != 'ai_answer'}
    known = numbers_in(facts) | {str(n) for n in range(1, 13)}  # small ordinals
    for raw in NUMBER.findall(answer):
        value = raw.replace(',', '.').rstrip('0').rstrip('.') or '0'
        if value in known:
            continue
        # A rounded figure is legitimate: 20.8 °C may be written as 21.
        if any(abs(float(value) - float(k)) < 1 for k in known
               if _is_number(k)):
            continue
        problems.append(f"noemt getal {raw} dat nergens in de feiten staat")

    return problems


def _is_number(value):
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def main():
    print(f"Antwoorden toetsen aan hun eigen feiten — {len(CASES)} vragen")
    print(f"Tegen {BASE} — {describe()}\n")
    total_problems = 0

    for question, location, route, _ in CASES:
        try:
            response = ask(question, location)
        except Exception as e:
            print(f"FOUT  {question[:56]:<58} {e}")
            total_problems += 1
            continue

        problems = check(question, location, response)
        if problems:
            total_problems += len(problems)
            print(f"LET OP  [{location['name']}] {question}")
            print(f"        {response.get('ai_answer', '')[:220]}")
            for problem in problems:
                print(f"        → {problem}")
            print()
        else:
            print(f"ok      {question[:60]}")

    print(f"\n{total_problems} punten om na te kijken")
    return total_problems


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
