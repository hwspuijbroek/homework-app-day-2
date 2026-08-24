"""
Tests for the third data source: commercial leisure from OpenStreetMap.

Every network call is stubbed. What matters here is what gets in and what does
not — the first probe of this source returned German swimming pools, the Curaçao
Sea Aquarium and 727 individual animal enclosures, and each of those would have
become a suggested day out.
"""

import json

import pytest

import osm_client


def _element(name, tags=None, lat=52.09, lon=5.12, kind="node", eid=1):
    element = {"type": kind, "id": eid, "tags": {"name": name, **(tags or {})}}
    if kind == "node":
        element["lat"], element["lon"] = lat, lon
    else:
        element["center"] = {"lat": lat, "lon": lon}
    return element


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def _stub(monkeypatch, elements, capture=None):
    def fake_post(url, data=None, headers=None, timeout=None):
        if capture is not None:
            capture.append(data["data"])
        return FakeResponse({"elements": elements})

    monkeypatch.setattr(osm_client.requests, "post", fake_post)


# --- what the source is for -------------------------------------------------

def test_the_categories_wikidata_cannot_supply_are_covered():
    """
    An indoor playground is not encyclopaedically notable, so Wikidata has none
    — and it is the right answer to "het regent en ik heb twee kinderen".
    """
    labels = {label for label, _ in osm_client.VENUE_TAGS.values()}
    assert {"speelparadijs", "trampolinepark", "bowlingbaan",
            "escaperoom", "waterpark"} <= labels


def test_individual_animal_enclosures_are_not_destinations():
    """
    `attraction=animal` returned 727 hits, and they are pens inside a zoo
    ("Humboldt pinguïns", "Het Wad"), not places you travel to.
    """
    assert ("attraction", "animal") not in osm_client.VENUE_TAGS


@pytest.mark.parametrize("tags,label,shelter", [
    ({"leisure": "indoor_play"}, "speelparadijs", "binnen"),
    ({"leisure": "trampoline_park"}, "trampolinepark", "binnen"),
    ({"leisure": "miniature_golf"}, "midgetgolf", "buiten"),
    ({"leisure": "water_park"}, "waterpark", "gemengd"),
    ({"leisure": "sports_centre", "sport": "climbing"}, "klimhal", "binnen"),
])
def test_shelter_is_pinned_per_kind(tags, label, shelter):
    assert osm_client._classify(tags) == (label, shelter)


def test_a_sports_centre_without_climbing_is_not_a_venue(monkeypatch):
    """Otherwise every municipal gym becomes a suggested outing."""
    assert osm_client._classify({"leisure": "sports_centre"}) == (None, None)


# --- what must not get in ---------------------------------------------------

def test_venues_outside_the_european_netherlands_are_dropped(monkeypatch):
    """
    `area["ISO3166-1"="NL"]` is the *kingdom*: the first probe returned the
    Curaçao Sea Aquarium as a Dutch day out.
    """
    _stub(monkeypatch, [
        _element("Sea Life Scheveningen", {"tourism": "aquarium"}, 52.10, 4.28),
        _element("Curaçao Sea Aquarium", {"tourism": "aquarium"}, 12.08, -68.90, eid=2),
    ])

    names = [v["name"] for v in osm_client.fetch_venues()]

    assert names == ["Sea Life Scheveningen"]


def test_an_unnamed_venue_is_dropped(monkeypatch):
    """"Ga naar het zwembad" is not an answer without knowing which one."""
    _stub(monkeypatch, [{"type": "node", "id": 1, "lat": 52.1, "lon": 5.1,
                         "tags": {"leisure": "indoor_play"}}])

    assert osm_client.fetch_venues() == []


def test_ways_and_relations_use_their_computed_centre(monkeypatch):
    _stub(monkeypatch, [_element("Klimhal X", {"leisure": "sports_centre",
                                               "sport": "climbing"}, kind="way")])

    venue = osm_client.fetch_venues()[0]

    assert (venue["lat"], venue["lon"]) == (52.09, 5.12)


def test_the_query_asks_for_the_netherlands(monkeypatch):
    captured = []
    _stub(monkeypatch, [], capture=captured)

    osm_client.fetch_venues()

    assert 'area["ISO3166-1"="NL"]' in captured[0]
    # One request for every tag: the public instance rate-limits per request,
    # and nine separate calls earned a 429 and two 504s.
    assert len(captured) == 1


def test_rate_limiting_is_waited_out(monkeypatch):
    """429 and 504 are normal on the public Overpass instance, not failures."""
    responses = [FakeResponse({}, 429), FakeResponse({"elements": []})]
    slept = []
    monkeypatch.setattr(osm_client.requests, "post",
                        lambda *a, **k: responses.pop(0))
    monkeypatch.setattr(osm_client.time, "sleep", slept.append)

    assert osm_client.fetch_venues() == []
    assert slept


def test_an_outage_raises_rather_than_returning_nothing(monkeypatch):
    """An empty list would look like "there is nothing in the Netherlands"."""
    monkeypatch.setattr(osm_client.requests, "post",
                        lambda *a, **k: FakeResponse({}, 500))
    monkeypatch.setattr(osm_client.time, "sleep", lambda s: None)

    with pytest.raises(osm_client.OsmUnavailable):
        osm_client.fetch_venues()


# --- the documents ----------------------------------------------------------

def _venue(**overrides):
    base = {"osm_id": "node/1", "name": "JumpXL", "label": "trampolinepark",
            "shelter": "binnen", "lat": 52.09, "lon": 5.12, "town": "Utrecht"}
    base.update(overrides)
    return base


def test_the_narrative_is_written_from_tags_not_quoted():
    """
    OSM has no prose, so the text is composed — which turns out to suit
    retrieval better than an encyclopaedia intro about 1873 architecture.
    """
    doc = osm_client.build_documents([_venue()])[0]

    assert doc["narrative_text"].startswith(
        "JumpXL is een trampolinepark (binnen) in Utrecht.")


def test_only_recorded_facts_are_stated():
    """An absent opening_hours means nobody entered it, not "always open"."""
    doc = osm_client.build_documents([_venue()])[0]
    assert "Openingstijden" not in doc["narrative_text"]

    doc = osm_client.build_documents([_venue(opening_hours="Mo-Su 10:00-18:00")])[0]
    assert "Mo-Su 10:00-18:00" in doc["narrative_text"]


def test_the_licence_is_odbl_not_cc_by_sa():
    """
    Crediting Wikipedia for OpenStreetMap's data is not a cosmetic slip: the two
    licences have different conditions and both require attribution.
    """
    payload = json.loads(osm_client.build_documents([_venue()])[0]["payload"])

    assert "ODbL" in payload["license"]
    assert "OpenStreetMap" in payload["bron"]
    assert "CC BY-SA" not in payload["license"]


def test_ids_are_stable_across_runs():
    first = osm_client.build_documents([_venue()], synced_at="2026-01-01T00:00:00Z")
    second = osm_client.build_documents([_venue()], synced_at="2026-08-16T00:00:00Z")

    assert first[0]["id"] == second[0]["id"]


def test_source_types_do_not_collide_with_the_wikidata_corpus():
    """
    Both corpora share a table, so a venue's origin has to survive the round
    trip — the attribution and the licence both depend on it.
    """
    import poi_client

    assert not (set(osm_client.SHELTER_SOURCE_TYPE.values())
                & set(poi_client.SHELTER_SOURCE_TYPE.values()))


# --- the join ---------------------------------------------------------------

def test_practical_facts_are_keyed_on_the_wikidata_tag(monkeypatch):
    """
    OSM records the link itself, so the join needs no fuzzy name matching:
    measured, 839 Dutch museums and castles carry the tag.
    """
    _stub(monkeypatch, [
        _element("Wereldmuseum", {"tourism": "museum", "wikidata": "Q1131589",
                                  "opening_hours": "Tu-Su 10:00-17:00"}),
        _element("Naamloos", {"tourism": "museum"}, eid=2),
    ])

    facts = osm_client.fetch_practical_facts()

    assert facts == {"Q1131589": {"opening_hours": "Tu-Su 10:00-17:00"}}


def test_merging_keeps_wikipedias_description(monkeypatch):
    """Each source supplies what it is good at: prose from one, hours from the other."""
    doc = {
        "narrative_text": "Slot Loevestein is een kasteel (gemengd) in Zaltbommel. Het slot…",
        "payload": json.dumps({"qid": "Q123", "license": "CC BY-SA 4.0"}),
    }

    merged = osm_client.merge_practical_facts(
        [doc], {"Q123": {"opening_hours": "Tu-Su 11:00-17:00", "wheelchair": "yes"}})

    payload = json.loads(doc["payload"])
    assert merged == 1
    assert "Het slot…" in doc["narrative_text"]              # description survives
    assert "Tu-Su 11:00-17:00" in doc["narrative_text"]      # hours added
    assert payload["opening_hours"] == "Tu-Su 11:00-17:00"
    # Both sources contributed, so both licences apply.
    assert "CC BY-SA 4.0" in payload["license"]
    assert "ODbL" in payload["license"]


@pytest.mark.parametrize("as_dict", [False, True])
def test_a_payload_from_the_database_is_handled_too(as_dict):
    """
    psycopg2 decodes a jsonb column to a dict, while a freshly built document
    carries the JSON string it will be written as. Both reach this function —
    the first live run crashed on exactly this, while the test above passed
    because it only ever used a string.
    """
    payload = {"qid": "Q123", "license": "CC BY-SA 4.0"}
    doc = {"narrative_text": "Iets.",
           "payload": payload if as_dict else json.dumps(payload)}

    assert osm_client.merge_practical_facts([doc], {"Q123": {"fee": "no"}}) == 1
    assert json.loads(doc["payload"])["fee"] == "no"


def test_a_venue_without_a_match_is_untouched():
    doc = {"narrative_text": "Iets", "payload": json.dumps({"qid": "Q999"})}

    assert osm_client.merge_practical_facts([doc], {"Q123": {"fee": "no"}}) == 0
    assert doc["narrative_text"] == "Iets"


def test_every_payload_comes_back_writable():
    """
    psycopg2 decodes jsonb to a dict and refuses to write one back ("can't adapt
    type 'dict'"). The unmatched documents pass straight through this function
    and are upserted with the rest, so they must be normalised too — leaving
    them as dicts broke the write of the whole batch.
    """
    matched = {"narrative_text": "A.", "payload": {"qid": "Q1"}}
    unmatched = {"narrative_text": "B.", "payload": {"qid": "Q2"}}

    osm_client.merge_practical_facts([matched, unmatched], {"Q1": {"fee": "no"}})

    for doc in (matched, unmatched):
        assert isinstance(doc["payload"], str)
        json.loads(doc["payload"])
