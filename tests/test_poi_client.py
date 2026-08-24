"""
Tests for the second data source: Wikidata venue selection + Wikipedia prose.

Every network call is stubbed. What matters here is the parsing and the
indoor/outdoor derivation, because those decide what the app tells a user to go
and do — and a venue that is wrongly labelled 'buiten' gets recommended in the
rain.
"""

import json
import re

import pytest

import poi_client


def _sparql_row(qid, label, type_qid, lon, lat):
    return {
        "item": {"value": f"http://www.wikidata.org/entity/{qid}"},
        "itemLabel": {"value": label},
        "type": {"value": f"http://www.wikidata.org/entity/{type_qid}"},
        "coord": {"value": f"Point({lon} {lat})"},
        "distance": {"value": "1.2"},
    }


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code
        self.headers = {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


# --- find_venues ------------------------------------------------------------

def _stub_post(monkeypatch, payload, capture=None):
    """Both SPARQL calls go through _post: the geo query and the annotation."""
    def fake_post(url, query, attempts=4):
        if capture is not None:
            capture.append(query)
        # The annotation pass asks by qid; give every item the sitelinks it needs
        # to clear the notability gate, so these tests stay about parsing.
        if "VALUES ?item" in query:
            qids = re.findall(r"wd:(Q\d+)", query)
            return FakeResponse({"results": {"bindings": [
                {"item": {"value": f"http://www.wikidata.org/entity/{q}"},
                 "links": {"value": "9"}} for q in qids]}})
        return FakeResponse(payload)

    monkeypatch.setattr(poi_client, "_post", fake_post)


def test_find_venues_parses_qid_label_and_coordinates(monkeypatch):
    payload = {"results": {"bindings": [
        _sparql_row("Q123", "Slot Loevestein", "Q23413", 5.02, 51.81),
    ]}}
    _stub_post(monkeypatch, payload)

    venues = poi_client.find_venues(51.8, 5.0)

    assert venues == [{
        "qid": "Q123",
        "name": "Slot Loevestein",
        "type_qid": "Q23413",
        "town": None,
        "lat": 51.81,
        "lon": 5.02,
    }]


def test_find_venues_keeps_one_entry_per_venue(monkeypatch):
    """A castle that is also a museum has two P31 rows but is one outing."""
    payload = {"results": {"bindings": [
        _sparql_row("Q123", "Kasteel Ammersoyen", "Q23413", 5.09, 51.77),
        _sparql_row("Q123", "Kasteel Ammersoyen", "Q33506", 5.09, 51.77),
    ]}}
    _stub_post(monkeypatch, payload)

    venues = poi_client.find_venues(51.8, 5.0)

    assert len(venues) == 1
    assert venues[0]["type_qid"] == "Q23413"  # first one wins


def test_find_venues_skips_rows_without_usable_coordinates(monkeypatch):
    row = _sparql_row("Q1", "Naamloos", "Q33506", 5.0, 51.8)
    row["coord"]["value"] = "niet-een-punt"
    _stub_post(monkeypatch, {"results": {"bindings": [row]}})

    assert poi_client.find_venues(51.8, 5.0) == []


def test_find_venues_orders_by_distance(monkeypatch):
    """
    Regression: without ORDER BY ?distance the LIMIT filled with museums (44
    within 25 km of Zaltbommel) and the result was 100% indoor, leaving nothing
    to suggest on a sunny day.
    """
    captured = []
    monkeypatch.setattr(poi_client, "_post",
                        lambda url, query, attempts=4: (captured.append(query),
                                                        FakeResponse({"results": {"bindings": []}}))[1])
    poi_client.find_venues(51.8, 5.0)
    joined = " ".join(captured)

    assert "ORDER BY ?distance" in joined
    # The transitive variant times out (observed HTTP 504); keep it out.
    assert "P31/P279*" not in joined


def test_find_venues_raises_poi_unavailable_on_network_error(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("connection reset")

    monkeypatch.setattr(poi_client, "_post", boom)

    with pytest.raises(poi_client.PoiUnavailable):
        poi_client.find_venues(51.8, 5.0)


def test_empty_result_is_not_an_error(monkeypatch):
    """Sea tiles in the national grid legitimately contain nothing."""
    _stub_post(monkeypatch, {"results": {"bindings": []}})
    assert poi_client.find_venues(53.5, 4.0) == []


# --- _parse_point -----------------------------------------------------------

@pytest.mark.parametrize("wkt,expected", [
    ("Point(5.245 51.812)", (51.812, 5.245)),
    ("Point(4.0 52.0)", (52.0, 4.0)),
    ("", None),
    (None, None),
    ("POINT(5 51)", None),         # WKT is case-sensitive in the response
    ("Point(alleen-tekst)", None),
])
def test_parse_point(wkt, expected):
    assert poi_client._parse_point(wkt) == expected


# --- fetch_extracts ---------------------------------------------------------

def test_fetch_extracts_resolves_qids_then_pulls_text(monkeypatch):
    calls = []

    def fake_get(url, params, timeout, accept=None, attempts=4):
        calls.append(params)
        if params.get("action") == "wbgetentities":
            return FakeResponse({"entities": {
                "Q123": {"sitelinks": {"nlwiki": {"title": "Slot Loevestein"}}},
                "Q999": {"sitelinks": {}},  # no Dutch article
            }})
        return FakeResponse({"query": {"pages": {
            "1": {"title": "Slot Loevestein", "extract": "Slot Loevestein is een kasteel."},
        }}})

    monkeypatch.setattr(poi_client, "_get", fake_get)

    extracts = poi_client.fetch_extracts(["Q123", "Q999"])

    assert extracts == {"Q123": {"title": "Slot Loevestein",
                                "extract": "Slot Loevestein is een kasteel."}}
    # Two round trips, not one per venue.
    assert len(calls) == 2
    assert calls[1]["exlimit"] == poi_client.EXTRACT_BATCH


def test_fetch_extracts_batches_at_the_api_limit(monkeypatch):
    """nl.wikipedia caps exlimit at 20; a 25-title request would silently truncate."""
    qids = [f"Q{i}" for i in range(25)]
    extract_calls = []

    def fake_get(url, params, timeout, accept=None, attempts=4):
        if params.get("action") == "wbgetentities":
            ids = params["ids"].split("|")
            return FakeResponse({"entities": {
                q: {"sitelinks": {"nlwiki": {"title": f"Artikel {q}"}}} for q in ids
            }})
        titles = params["titles"].split("|")
        extract_calls.append(len(titles))
        return FakeResponse({"query": {"pages": {
            str(i): {"title": t, "extract": "tekst"} for i, t in enumerate(titles)
        }}})

    monkeypatch.setattr(poi_client, "_get", fake_get)

    extracts = poi_client.fetch_extracts(qids)

    assert all(size <= poi_client.EXTRACT_BATCH for size in extract_calls)
    assert len(extracts) == 25


def test_fetch_extracts_of_nothing_makes_no_calls(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("should not call the network")

    monkeypatch.setattr(poi_client, "_get", boom)
    assert poi_client.fetch_extracts([]) == {}


def test_failed_extract_batch_does_not_lose_the_rest(monkeypatch):
    def fake_get(url, params, timeout, accept=None, attempts=4):
        if params.get("action") == "wbgetentities":
            return FakeResponse({"entities": {
                "Q1": {"sitelinks": {"nlwiki": {"title": "Een"}}},
            }})
        raise RuntimeError("wikipedia down")

    monkeypatch.setattr(poi_client, "_get", fake_get)

    assert poi_client.fetch_extracts(["Q1"]) == {}  # degraded, not crashed


# --- build_documents --------------------------------------------------------

def _venue(qid="Q123", type_qid="Q33506"):
    return {"qid": qid, "name": "Noordbrabants Museum",
            "type_qid": type_qid, "lat": 51.69, "lon": 5.30}


def _extract(qid="Q123"):
    return {qid: {"title": "Noordbrabants Museum", "extract": "Een museum in Den Bosch."}}


def test_build_documents_marks_museums_indoor():
    docs = poi_client.build_documents([_venue(type_qid="Q33506")], _extract())

    assert len(docs) == 1
    assert docs[0]["source_type"] == poi_client.INDOOR
    assert "(binnen)" in docs[0]["narrative_text"]
    assert json.loads(docs[0]["payload"])["shelter"] == "binnen"


def test_a_castle_is_neither_indoors_nor_outdoors():
    """
    Slot Loevestein is grounds *and* interior; a zoo has indoor houses. Forcing
    those into a binary excluded them from half the answers they belong in.
    """
    docs = poi_client.build_documents([_venue(type_qid="Q751876")], _extract())

    assert docs[0]["source_type"] == poi_client.MIXED
    assert "(gemengd)" in docs[0]["narrative_text"]


def test_the_town_replaces_the_hard_coded_country():
    """
    Every description used to end "in Nederland" — while a third of the corpus
    was Belgian or German. The town is what a reader needs and cannot be wrong
    in that way.
    """
    venue = dict(_venue(), town="Den Bosch")
    docs = poi_client.build_documents([venue], _extract())

    assert "in Den Bosch" in docs[0]["narrative_text"]
    assert json.loads(docs[0]["payload"])["town"] == "Den Bosch"


def test_a_qid_label_falls_back_to_the_article_title():
    """Users were told to go and visit "Q21000562"."""
    venue = dict(_venue(), name="Q21000562")
    docs = poi_client.build_documents([venue], _extract())

    assert docs[0]["location"] == "Noordbrabants Museum"
    assert "Q21000562" not in docs[0]["narrative_text"]


def test_the_country_filter_is_in_the_query(monkeypatch):
    """A third of the first corpus was Aachen, Antwerp and Brussels."""
    captured = []
    monkeypatch.setattr(poi_client, "_post",
                        lambda url, query, attempts=4: (captured.append(query),
                                                        FakeResponse({"results": {"bindings": []}}))[1])
    poi_client.find_venues(51.8, 5.0)
    joined = " ".join(captured)

    assert "wdt:P17 wd:Q55" in joined      # a third of the first corpus was foreign
    assert "wdt:P576" in joined            # dissolved/demolished
    assert "wdt:P1082" in joined           # has residents ⇒ a place, not a venue


def test_build_documents_marks_parks_outdoor():
    docs = poi_client.build_documents([_venue(type_qid="Q22698")], _extract())

    assert docs[0]["source_type"] == poi_client.OUTDOOR
    assert "(buiten)" in docs[0]["narrative_text"]


@pytest.mark.parametrize("qid,expected", [
    ("Q33506", "binnen"),      # museum
    ("Q41253", "binnen"),      # bioscoop
    ("Q2281788", "binnen"),    # aquarium — Sea Life is the perfect rainy-day answer
    ("Q22698", "buiten"),      # park
    ("Q459886", "buiten"),     # kinderboerderij
    ("Q751876", "gemengd"),    # kasteel: grounds and interior
    ("Q43501", "gemengd"),     # dierentuin: outdoors with indoor houses
    ("Q756102", "gemengd"),    # openluchtmuseum
])
def test_shelter_is_pinned_per_type(qid, expected):
    """
    Asserting only that the flag is a bool let a park be marked indoors. These
    classifications decide whether a place is offered in the rain, so pin them.
    """
    assert poi_client.VENUE_TYPES[qid][1] == expected


def test_types_that_are_not_outings_are_excluded():
    # Measured and deliberately left out: a cemetery is not a day out, and
    # Q1076486 turned out to be amateur pitches and private training grounds.
    for qid in ("Q39614", "Q1076486"):
        assert qid not in poi_client.VENUE_TYPES


def test_every_type_carries_a_valid_shelter():
    for qid, (label, shelter) in poi_client.VENUE_TYPES.items():
        assert isinstance(label, str) and label
        assert shelter in ("binnen", "buiten", "gemengd"), qid


def test_document_ids_are_stable_across_runs():
    """
    Overlapping grid points must dedupe themselves on upsert. Timestamped ids
    previously left 240 of 320 weather documents unembedded — same trap.
    """
    first = poi_client.build_documents([_venue()], _extract(), synced_at="2026-01-01T00:00:00Z")
    second = poi_client.build_documents([_venue()], _extract(), synced_at="2026-08-14T12:00:00Z")

    assert first[0]["id"] == second[0]["id"]


def test_venues_without_a_dutch_article_are_dropped():
    """No prose means nothing to embed and nothing to say."""
    assert poi_client.build_documents([_venue()], {}) == []


def test_document_carries_attribution_and_coordinates():
    docs = poi_client.build_documents([_venue()], _extract())
    payload = json.loads(docs[0]["payload"])

    assert payload["license"] == "CC BY-SA 4.0"
    assert payload["wikipedia_url"].startswith("https://nl.wikipedia.org/wiki/")
    assert docs[0]["lat"] == 51.69 and docs[0]["lon"] == 5.30


def test_narrative_leads_with_name_and_type():
    """
    The distinguishing words sit at the front of the embedded text; with
    all-MiniLM-L6-v2 on Dutch, burying them costs retrieval quality.
    """
    docs = poi_client.build_documents([_venue()], _extract())
    assert docs[0]["narrative_text"].startswith("Noordbrabants Museum is een museum")


def test_an_unknown_type_is_offered_in_every_verdict():
    """Guessing indoors or outdoors from nothing is worse than admitting both."""
    docs = poi_client.build_documents([_venue(type_qid="Q0")], _extract())

    assert docs[0]["source_type"] == poi_client.MIXED
    assert "bezienswaardigheid" in docs[0]["narrative_text"]


# --- rate limiting ----------------------------------------------------------

def test_get_retries_after_a_429(monkeypatch):
    """
    Seeding the country is hundreds of calls; a dropped batch is a permanent
    hole in the corpus, so 429 must back off rather than give up.
    """
    responses = [FakeResponse({}, status_code=429), FakeResponse({"ok": True})]
    responses[0].headers = {"Retry-After": "0"}
    slept = []

    monkeypatch.setattr(poi_client.requests, "get", lambda *a, **k: responses.pop(0))
    monkeypatch.setattr(poi_client.time, "sleep", lambda s: slept.append(s))

    result = poi_client._get("https://example.org/x", {}, 10)

    assert result.json() == {"ok": True}
    assert slept == [0]


def test_get_sends_an_identifying_user_agent(monkeypatch):
    """Wikimedia blocks the bare python-requests default."""
    captured = {}

    def fake_get(url, headers=None, params=None, timeout=None):
        captured.update(headers or {})
        return FakeResponse({})

    monkeypatch.setattr(poi_client.requests, "get", fake_get)
    poi_client._get("https://example.org/x", {}, 10)

    assert "WeatherRAGApp" in captured["User-Agent"]


@pytest.mark.parametrize("raw,expected", [
    ('"Vlijmens Ven, Moerputten & Bossche Broek"', "Vlijmens Ven, Moerputten & Bossche Broek"),
    ("“De Wieden”", "De Wieden"),
    ("Slot Loevestein", "Slot Loevestein"),
    ('  Kasteel Ammersoyen  ', "Kasteel Ammersoyen"),
    ("", ""),
    (None, ""),
])
def test_clean_label_strips_quotation_marks(raw, expected):
    """Five stored venues carried the quotes of their official name."""
    assert poi_client.clean_label(raw) == expected


def test_find_venues_cleans_the_label(monkeypatch):
    payload = {"results": {"bindings": [
        _sparql_row("Q1", '"Vlijmens Ven"', "Q473972", 5.2, 51.7),
    ]}}
    _stub_post(monkeypatch, payload)

    assert poi_client.find_venues(51.7, 5.2)[0]["name"] == "Vlijmens Ven"


def test_every_venue_type_has_its_own_icon():
    """
    The icon table lives in the template and the type tables in Python, so
    growing one does not grow the other. When the list went from 9 types to 28,
    twenty of them silently fell back to a generic pin — and two castles in the
    same list showed different icons depending on which Wikidata class they
    happened to carry.
    """
    import pathlib
    import re

    import osm_client

    html = pathlib.Path(__file__).parent.parent.joinpath("templates/index.html").read_text()
    block = re.search(
        r"const VENUE_EMOJI = Object\.assign\(Object\.create\(null\), \{(.*?)\n        \}\);",
        html, re.S)
    assert block, "VENUE_EMOJI niet gevonden in de template"

    labels = ({label for label, _ in poi_client.VENUE_TYPES.values()}
              | {label for label, _ in osm_client.VENUE_TAGS.values()}
              | {osm_client.CLIMBING_LABEL[0]})

    missing = [
        label for label in sorted(labels)
        if not (re.search(rf"(?<![\w']){re.escape(label)}:", block.group(1))
                or re.search(rf"'{re.escape(label)}':", block.group(1)))
    ]
    assert not missing, f"deze types krijgen de generieke pin: {missing}"
