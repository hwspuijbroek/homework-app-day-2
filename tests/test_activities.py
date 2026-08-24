"""
Tests for the activity feature: the indoor/outdoor rule, the venue lookup,
GET /weather/activities, and the chat route that joins both sources.

The point of these is the join. Neither source answers "wat kan ik vandaag doen
in Zaltbommel?" alone: the forecast decides indoors or out, the venue corpus
supplies the options. If either half drifts, the app confidently sends someone
to an open-air museum in the rain.
"""

import json

import pytest

from tests.conftest import make_fake_get_connection


def _client(app_module):
    app_module.app.testing = True
    return app_module.app.test_client()


def _venue_row(name, source_type, lat, lon, type_label="museum"):
    return {
        "id": name.lower().replace(" ", "_"),
        "location": name,
        "source_type": source_type,
        "headline": f"{name} ({type_label})",
        "payload": json.dumps({
            "type_label": type_label,
            "is_indoor": source_type == "poi_indoor",
            "lat": lat, "lon": lon,
            "wikipedia_url": f"https://nl.wikipedia.org/wiki/{name.replace(' ', '_')}",
            "license": "CC BY-SA 4.0",
        }),
        "lat": lat,
        "lon": lon,
        # The query always selects this column: NULL on the distance-ranked
        # branch, a cosine score on the semantic one.
        "similarity": None,
    }


# --- the indoor/outdoor rule ------------------------------------------------

def test_heavy_rain_sends_you_indoors(app_module):
    verdict, reason = app_module.outdoor_verdict({"rain_chance": 76, "max_temperature": 18})
    assert verdict == "binnen"
    assert "76" in reason


def test_dry_and_mild_sends_you_outdoors(app_module):
    verdict, reason = app_module.outdoor_verdict({"rain_chance": 10, "max_temperature": 21})
    assert verdict == "buiten"
    assert "21" in reason


@pytest.mark.parametrize("day,expected", [
    ({"rain_chance": 59, "max_temperature": 18}, "gemengd"),   # just under the threshold
    ({"rain_chance": 60, "max_temperature": 18}, "binnen"),    # exactly on it
    ({"rain_chance": 20, "max_temperature": 12}, "buiten"),    # lower temperature bound
    ({"rain_chance": 20, "max_temperature": 28}, "buiten"),    # upper temperature bound
    ({"rain_chance": 21, "max_temperature": 20}, "gemengd"),   # just too wet to promise
    ({"rain_chance": 10, "max_temperature": 29}, "gemengd"),   # warm but not extreme
])
def test_thresholds_are_where_they_are_documented(app_module, day, expected):
    verdict, _ = app_module.outdoor_verdict(day)
    assert verdict == expected


def test_cold_sends_you_indoors(app_module):
    """
    The threshold sits at 4 °C, not 8: the Dutch mean winter daily maximum is
    6-7 °C, so an 8 °C floor sent people indoors for most of the season — a bright
    still 7 °C day in the dunes is a fine day out.
    """
    assert app_module.outdoor_verdict({"rain_chance": 0, "max_temperature": 2})[0] == "binnen"
    assert app_module.outdoor_verdict({"rain_chance": 0, "max_temperature": 7})[0] != "binnen"


def test_heat_sends_you_indoors(app_module):
    assert app_module.outdoor_verdict({"rain_chance": 0, "max_temperature": 33})[0] == "binnen"


def test_gale_sends_you_indoors(app_module):
    """Bft 6 is a normal day on the Dutch coast; the veto belongs at 7."""
    assert app_module.outdoor_verdict(
        {"rain_chance": 0, "max_temperature": 18, "windforce": 6})[0] != "binnen"
    verdict, reason = app_module.outdoor_verdict(
        {"rain_chance": 0, "max_temperature": 18, "windforce": 8})
    assert verdict == "binnen"
    assert "windkracht" in reason


def test_missing_forecast_never_asserts(app_module):
    """No data is 'gemengd' — showing both is honest, picking one is not."""
    assert app_module.outdoor_verdict(None)[0] == "gemengd"
    assert app_module.outdoor_verdict({})[0] == "gemengd"


def test_partial_fields_do_not_crash_the_rule(app_module):
    assert app_module.outdoor_verdict({"rain_chance": 10})[0] == "gemengd"
    assert app_module.outdoor_verdict({"max_temperature": 20})[0] == "gemengd"


def test_unreadable_values_fall_back_to_gemengd(app_module):
    verdict, reason = app_module.outdoor_verdict(
        {"rain_chance": "veel", "max_temperature": 18})
    assert verdict == "gemengd"
    assert "onleesbaar" in reason


# --- the venue lookup -------------------------------------------------------

def test_nearby_venues_splits_indoor_and_outdoor(app_module, monkeypatch):
    rows = [
        _venue_row("Luxor Bioscoop", "poi_indoor", 51.812, 5.246, "bioscoop"),
        _venue_row("Munnikenland", "poi_outdoor", 51.820, 5.230, "natuurgebied"),
    ]
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection([rows]))

    indoor, outdoor = app_module._nearby_venues(51.812, 5.245)

    assert [v["name"] for v in indoor] == ["Luxor Bioscoop"]
    assert [v["name"] for v in outdoor] == ["Munnikenland"]
    assert indoor[0]["type"] == "bioscoop"
    assert indoor[0]["url"].startswith("https://nl.wikipedia.org/wiki/")


def test_nearby_venues_sorts_by_distance(app_module, monkeypatch):
    rows = [
        _venue_row("Ver Museum", "poi_indoor", 51.95, 5.245),
        _venue_row("Dichtbij Museum", "poi_indoor", 51.813, 5.245),
    ]
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection([rows]))

    indoor, _ = app_module._nearby_venues(51.812, 5.245)

    assert [v["name"] for v in indoor] == ["Dichtbij Museum", "Ver Museum"]
    assert indoor[0]["distance_km"] < indoor[1]["distance_km"]


def test_nearby_venues_drops_rows_outside_the_radius(app_module, monkeypatch):
    """
    The bounding box is a square, so its corners reach ~1.4x the radius. Without
    the haversine check a venue 33 km away would be offered as 'in de buurt'.
    """
    rows = [
        _venue_row("Net Binnen", "poi_indoor", 51.90, 5.245),   # ~10 km
        _venue_row("Corner Case", "poi_indoor", 52.03, 5.60),   # inside box, >25 km away
    ]
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection([rows]))

    indoor, _ = app_module._nearby_venues(51.812, 5.245, radius_km=25)

    assert [v["name"] for v in indoor] == ["Net Binnen"]


def test_nearby_venues_skips_rows_without_coordinates(app_module, monkeypatch):
    row = _venue_row("Zonder Plek", "poi_indoor", None, None)
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection([[row]]))

    assert app_module._nearby_venues(51.812, 5.245) == ([], [])


def test_nearby_venues_returns_empty_for_unseeded_area(app_module, monkeypatch):
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection([[]]))
    assert app_module._nearby_venues(53.5, 4.0) == ([], [])


# --- GET /weather/activities ------------------------------------------------

def test_activities_requires_coordinates(app_module):
    client = _client(app_module)
    assert client.get("/weather/activities").status_code == 400
    assert client.get("/weather/activities?lat=abc&lon=5.2").status_code == 400


def test_activities_rejects_coordinates_outside_the_netherlands(app_module):
    client = _client(app_module)
    resp = client.get("/weather/activities?lat=48.85&lon=2.35")  # Paris
    assert resp.status_code == 400


def test_activities_returns_split_lists_with_attribution(app_module, monkeypatch):
    rows = [
        _venue_row("Stadskasteel Zaltbommel", "poi_indoor", 51.812, 5.246, "kasteel"),
        _venue_row("Munnikenland", "poi_outdoor", 51.820, 5.230, "natuurgebied"),
    ]
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection([rows]))
    monkeypatch.setattr(app_module, "_multi_day_forecast",
                        lambda coords=None: ([{"date": "2026-08-14", "rain_chance": 80,
                                               "max_temperature": 17}], "local"))

    resp = _client(app_module).get("/weather/activities?lat=51.812&lon=5.245")

    assert resp.status_code == 200
    body = resp.get_json()
    assert body["advies"] == "binnen"
    assert [v["name"] for v in body["binnen"]] == ["Stadskasteel Zaltbommel"]
    assert [v["name"] for v in body["buiten"]] == ["Munnikenland"]
    assert body["count"] == 2
    # CC BY-SA is a licence condition, not decoration.
    assert "CC BY-SA" in body["bron"]
    # Wikipedia has none of these; the response must say so rather than let a
    # caller assume the absence means "no restrictions".
    assert "openingstijden" in body["onbekend"]


def test_activities_in_an_unseeded_area_is_an_empty_200(app_module, monkeypatch):
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection([[]]))
    monkeypatch.setattr(app_module, "_multi_day_forecast", lambda coords=None: ([], "national"))

    resp = _client(app_module).get("/weather/activities?lat=53.4&lon=5.3")

    assert resp.status_code == 200
    body = resp.get_json()
    assert body["binnen"] == [] and body["buiten"] == [] and body["count"] == 0


def test_activities_radius_is_clamped(app_module, monkeypatch):
    captured = {}

    def fake_nearby(lat, lon, radius_km=25, limit=8):
        captured["radius"] = radius_km
        return [], []

    monkeypatch.setattr(app_module, "_nearby_venues", fake_nearby)
    monkeypatch.setattr(app_module, "_multi_day_forecast", lambda coords=None: ([], "national"))
    client = _client(app_module)

    client.get("/weather/activities?lat=51.8&lon=5.2&radius=500")
    assert captured["radius"] == 50
    client.get("/weather/activities?lat=51.8&lon=5.2&radius=0")
    assert captured["radius"] == 1
    client.get("/weather/activities?lat=51.8&lon=5.2&radius=onzin")
    assert captured["radius"] == 25


def test_activities_does_not_leak_internals_on_failure(app_module, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("could not connect to host instance-abc.database.azuredatabricks.net")

    monkeypatch.setattr(app_module, "_nearby_venues", boom)

    resp = _client(app_module).get("/weather/activities?lat=51.8&lon=5.2")

    assert resp.status_code == 500
    assert "database" not in resp.get_json()["error"].lower()


# --- the chat handler that joins both sources -------------------------------

def _stub_venues(app_module, monkeypatch, indoor, outdoor):
    monkeypatch.setattr(app_module, "_nearby_venues", lambda *a, **k: (indoor, outdoor))


def _today_iso(app_module):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("Europe/Amsterdam")).date().isoformat()


def _stub_today(app_module, monkeypatch, **fields):
    """A one-day forecast dated today, the way the real source returns it."""
    day = {"date": _today_iso(app_module), **fields}
    monkeypatch.setattr(app_module, "_multi_day_forecast", lambda coords=None: ([day], "local"))


_INDOOR = [{"name": "Luxor Bioscoop", "type": "bioscoop", "distance_km": 0.3,
            "lat": 51.812, "lon": 5.246, "is_indoor": True, "url": "https://nl.wikipedia.org/wiki/Luxor"}]
_OUTDOOR = [{"name": "Munnikenland", "type": "natuurgebied", "distance_km": 4.2,
             "lat": 51.82, "lon": 5.23, "is_indoor": False, "url": "https://nl.wikipedia.org/wiki/Munnikenland"}]


def test_activity_answer_picks_indoor_when_it_rains(app_module, monkeypatch):
    _stub_venues(app_module, monkeypatch, _INDOOR, _OUTDOOR)
    _stub_today(app_module, monkeypatch, rain_chance=85, max_temperature=15)

    result = app_module.handle_activity_query("Zaltbommel", (51.812, 5.245))

    assert [v["name"] for v in result["venues"]] == ["Luxor Bioscoop"]
    assert "binnen" in result["answer"]
    # The weather has to be the stated reason — that is the whole point of the join.
    assert "85" in result["answer"]


def test_activity_answer_picks_outdoor_on_a_fine_day(app_module, monkeypatch):
    _stub_venues(app_module, monkeypatch, _INDOOR, _OUTDOOR)
    _stub_today(app_module, monkeypatch, rain_chance=5, max_temperature=22)

    result = app_module.handle_activity_query("Zaltbommel", (51.812, 5.245))

    assert [v["name"] for v in result["venues"]] == ["Munnikenland"]


def test_activity_answer_offers_both_on_a_mixed_day(app_module, monkeypatch):
    _stub_venues(app_module, monkeypatch, _INDOOR, _OUTDOOR)
    _stub_today(app_module, monkeypatch, rain_chance=40, max_temperature=19)

    result = app_module.handle_activity_query("Zaltbommel", (51.812, 5.245))

    names = [v["name"] for v in result["venues"]]
    assert "Luxor Bioscoop" in names and "Munnikenland" in names


def test_activity_answer_falls_back_when_the_preferred_kind_is_absent(app_module, monkeypatch):
    """Rain, but only outdoor venues nearby — offer them rather than nothing."""
    _stub_venues(app_module, monkeypatch, [], _OUTDOOR)
    _stub_today(app_module, monkeypatch, rain_chance=90, max_temperature=14)

    result = app_module.handle_activity_query("Zaltbommel", (51.812, 5.245))

    assert [v["name"] for v in result["venues"]] == ["Munnikenland"]


def test_activity_answer_declares_what_it_does_not_know(app_module, monkeypatch):
    """
    Llama knows these venues by name and will volunteer opening hours and ticket
    prices unless told the data does not exist. Without this field the "it only
    phrases looked-up facts" guarantee is gone.
    """
    _stub_venues(app_module, monkeypatch, _INDOOR, _OUTDOOR)
    _stub_today(app_module, monkeypatch, rain_chance=85, max_temperature=15)

    result = app_module.handle_activity_query("Zaltbommel", (51.812, 5.245))

    assert "openingstijden" in result["onbekend"]
    assert "prijzen" in result["onbekend"]


def test_activity_answer_is_not_attributed_to_a_measuring_station(app_module, monkeypatch):
    """
    Regression on the earlier bug where a forecast was credited to the station
    that measured something else. A venue came from Wikipedia, not from a mast.
    """
    _stub_venues(app_module, monkeypatch, _INDOOR, _OUTDOOR)
    _stub_today(app_module, monkeypatch, rain_chance=85, max_temperature=15)

    result = app_module.handle_activity_query("Zaltbommel", (51.812, 5.245))

    assert result["provenance"]["station"] is None
    assert result["provenance"]["route"] == "activity"
    assert "CC BY-SA" in result["provenance"]["bron"]
    assert result["stations"] == []


def test_activity_query_without_coordinates_returns_none(app_module):
    assert app_module.handle_activity_query("Zaltbommel", None) is None


def test_activity_query_without_venues_returns_none(app_module, monkeypatch):
    """Better to say we don't know than to invent an outing."""
    _stub_venues(app_module, monkeypatch, [], [])
    assert app_module.handle_activity_query("Ergens", (53.5, 4.0)) is None


# --- routing ----------------------------------------------------------------

@pytest.mark.parametrize("question", [
    "wat kan ik doen in Zaltbommel?",
    "Wat kunnen we vandaag doen met de kinderen?",
    "leuke activiteit voor vandaag?",
    "heb je een uitje voor morgen?",
])
def test_activity_questions_route_to_the_activity_handler(app_module, question):
    assert app_module.route_query_intent(question) == "activity"


@pytest.mark.parametrize("question", [
    "wat is het weer in Zaltbommel?",
    "regent het morgen?",
    "waar is het het warmst?",
    "wat is de landelijke verwachting?",
])
def test_weather_questions_do_not_route_to_activities(app_module, question):
    assert app_module.route_query_intent(question) != "activity"


# --- wiring: the classifier's verdict has to reach the handler ---------------
#
# These exist because the unit tests above all passed while the feature was
# dead in production. `route_query_intent` returned 'activity' correctly, but
# `/weather/query` consults the LLM classifier first and only falls back to the
# keyword router when the model is unavailable — so with the LLM on, the
# activity branch was unreachable and every question fell through to a station
# reading. Testing the pieces separately could not see it; only the wiring can.

def _stub_classifier(app_module, monkeypatch, intent, place=None, day=None):
    monkeypatch.setattr(app_module.llm, "available", lambda: True)
    monkeypatch.setattr(app_module.llm, "classify",
                        lambda *a, **k: {"intent": intent, "place": place, "day": day})
    monkeypatch.setattr(app_module.llm, "compose", lambda *a, **k: None)


def test_activity_is_an_intent_the_classifier_may_return(app_module):
    """
    If 'activity' is not in VALID_INTENTS, classify() rejects the model's answer
    and returns None — silently disabling the whole feature.
    """
    import llm
    assert "activity" in llm.VALID_INTENTS


def test_classified_activity_reaches_the_activity_handler(app_module, monkeypatch):
    _stub_classifier(app_module, monkeypatch, "activity", place="Zaltbommel")
    _stub_venues(app_module, monkeypatch, _INDOOR, _OUTDOOR)
    _stub_today(app_module, monkeypatch, rain_chance=5, max_temperature=22)

    resp = _client(app_module).post("/weather/query", json={
        "query": "Wat kan ik vandaag doen in Zaltbommel?",
        "location": {"name": "Zaltbommel", "lat": 51.812, "lon": 5.245},
    })

    body = resp.get_json()
    assert body["route"] == "activity"
    assert "Munnikenland" in body["ai_answer"]


def test_activity_without_venues_says_so_instead_of_answering_with_weather(app_module, monkeypatch):
    _stub_classifier(app_module, monkeypatch, "activity")
    _stub_venues(app_module, monkeypatch, [], [])

    resp = _client(app_module).post("/weather/query", json={
        "query": "Wat kan ik hier doen?",
        "location": {"name": "Ergens", "lat": 53.5, "lon": 4.5},
    })

    assert resp.get_json()["route"] == "activity_none"


def test_off_topic_still_short_circuits_after_widening_the_classifier(app_module, monkeypatch):
    """
    The regression that matters most: 'activity' was added to VALID_INTENTS, and
    the off_topic gate is the only thing stopping this being a general chatbot.
    """
    _stub_classifier(app_module, monkeypatch, "off_topic")

    resp = _client(app_module).post("/weather/query", json={
        "query": "Wat kan ik doen om een Python-script te schrijven?",
        "location": {"name": "Zaltbommel", "lat": 51.812, "lon": 5.245},
    })

    body = resp.get_json()
    assert body["route"] == "off_topic"
    assert body["results"] == []


def test_activity_falls_back_to_the_keyword_router_without_an_llm(app_module, monkeypatch):
    """The feature must not depend on the model being up."""
    monkeypatch.setattr(app_module.llm, "available", lambda: False)
    _stub_venues(app_module, monkeypatch, _INDOOR, _OUTDOOR)
    _stub_today(app_module, monkeypatch, rain_chance=5, max_temperature=22)

    resp = _client(app_module).post("/weather/query", json={
        "query": "Wat kan ik doen?",
        "location": {"name": "Zaltbommel", "lat": 51.812, "lon": 5.245},
    })

    assert resp.get_json()["route"] == "activity"


# --- semantic ranking over the venue corpus ---------------------------------
#
# The venue vector index existed for a while without a single caller: 3339
# chunks with an HNSW index that `_nearby_venues` never touched, because it
# ranked purely by distance. These tests pin down when retrieval is used and
# what it is allowed to override.

def _venue_row_scored(name, source_type, lat, lon, similarity, type_label="museum"):
    row = _venue_row(name, source_type, lat, lon, type_label)
    row["similarity"] = similarity
    return row


def test_no_question_means_distance_ranking(app_module, monkeypatch):
    """The activity card asks "what is near me"; distance is the right order."""
    rows = [
        _venue_row("Ver", "poi_indoor", 51.95, 5.245),
        _venue_row("Dichtbij", "poi_indoor", 51.813, 5.245),
    ]
    fake = make_fake_get_connection([rows])
    monkeypatch.setattr(app_module, "get_connection", fake)

    indoor, _ = app_module._nearby_venues(51.812, 5.245)

    assert [v["name"] for v in indoor] == ["Dichtbij", "Ver"]
    sql, _params = fake.cursor.calls[0]
    assert "poi_embeddings" not in sql   # no need to pay for retrieval here


def test_a_question_switches_to_semantic_ranking(app_module, monkeypatch):
    rows = [
        _venue_row_scored("Oorlogsmuseum", "poi_indoor", 51.813, 5.245, 0.31),
        _venue_row_scored("Kinderboerderij", "poi_outdoor", 51.90, 5.245, 0.72, "park"),
    ]
    fake = make_fake_get_connection([rows])
    monkeypatch.setattr(app_module, "get_connection", fake)

    indoor, outdoor = app_module._nearby_venues(
        51.812, 5.245, query_text="iets met dieren voor de kinderen")

    sql, _params = fake.cursor.calls[0]
    assert "poi_embeddings" in sql
    assert "embedding <=>" in sql
    # The better match wins its list even though it is further away.
    assert outdoor[0]["name"] == "Kinderboerderij"
    assert outdoor[0]["similarity"] == 0.72


def test_distance_still_breaks_near_ties(app_module, monkeypatch):
    """A marginally better match 24 km away is a worse suggestion than one nearby."""
    rows = [
        _venue_row_scored("Verweg", "poi_indoor", 52.02, 5.245, 0.61),   # ~23 km
        _venue_row_scored("Vlakbij", "poi_indoor", 51.813, 5.245, 0.60),  # ~0.1 km
    ]
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection([rows]))

    indoor, _ = app_module._nearby_venues(51.812, 5.245, query_text="museum")

    assert indoor[0]["name"] == "Vlakbij"


def test_a_clearly_better_match_survives_the_distance_penalty(app_module, monkeypatch):
    """The penalty breaks ties; it must not override a genuinely better match."""
    rows = [
        _venue_row_scored("Precies wat je zoekt", "poi_indoor", 52.02, 5.245, 0.85),
        _venue_row_scored("Toevallig dichtbij", "poi_indoor", 51.813, 5.245, 0.40),
    ]
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection([rows]))

    indoor, _ = app_module._nearby_venues(51.812, 5.245, query_text="museum")

    assert indoor[0]["name"] == "Precies wat je zoekt"


def test_the_weather_may_not_veto_what_was_asked_for(app_module, monkeypatch):
    """
    Regression: on a sunny day the indoor list was discarded entirely, so "iets
    cultureels in Den Haag?" answered with three parks while the museums sat in
    the list that was thrown away. The weather nudges; the question leads.
    """
    indoor = [{"name": "Mauritshuis", "type": "museum", "distance_km": 1.0,
               "lat": 52.08, "lon": 4.31, "is_indoor": True, "similarity": 0.80,
               "url": "https://nl.wikipedia.org/wiki/Mauritshuis"}]
    outdoor = [{"name": "Zuiderpark", "type": "park", "distance_km": 1.0,
                "lat": 52.06, "lon": 4.29, "is_indoor": False, "similarity": 0.30,
                "url": "https://nl.wikipedia.org/wiki/Zuiderpark"}]
    monkeypatch.setattr(app_module, "_nearby_venues", lambda *a, **k: (indoor, outdoor))
    _stub_today(app_module, monkeypatch, rain_chance=0, max_temperature=24)

    result = app_module.handle_activity_query(
        "Den Haag", (52.078, 4.288), query_text="is er iets cultureels te doen?")

    assert result["provenance"]["advies"] == "buiten"      # the day is fine
    assert result["venues"][0]["name"] == "Mauritshuis"    # the question still wins


def test_the_weather_still_breaks_a_tie(app_module, monkeypatch):
    """Equally good matches: let the forecast pick."""
    indoor = [{"name": "Museum", "type": "museum", "distance_km": 1.0, "lat": 52.08,
               "lon": 4.31, "is_indoor": True, "similarity": 0.60, "url": None}]
    outdoor = [{"name": "Park", "type": "park", "distance_km": 1.0, "lat": 52.06,
                "lon": 4.29, "is_indoor": False, "similarity": 0.60, "url": None}]
    monkeypatch.setattr(app_module, "_nearby_venues", lambda *a, **k: (indoor, outdoor))
    _stub_today(app_module, monkeypatch, rain_chance=90, max_temperature=14)

    result = app_module.handle_activity_query(
        "Den Haag", (52.078, 4.288), query_text="iets leuks")

    assert result["venues"][0]["name"] == "Museum"


def test_an_embedding_failure_falls_back_to_distance(app_module, monkeypatch):
    """Retrieval is an improvement, not a dependency."""
    class Boom:
        def encode(self, *a, **k):
            raise RuntimeError("model gone")

    monkeypatch.setattr(app_module, "poi_embedding_model", Boom)
    rows = [
        _venue_row("Ver", "poi_indoor", 51.95, 5.245),
        _venue_row("Dichtbij", "poi_indoor", 51.813, 5.245),
    ]
    fake = make_fake_get_connection([rows])
    monkeypatch.setattr(app_module, "get_connection", fake)

    indoor, _ = app_module._nearby_venues(51.812, 5.245, query_text="museum")

    assert [v["name"] for v in indoor] == ["Dichtbij", "Ver"]
    assert "poi_embeddings" not in fake.cursor.calls[0][0]


def test_provenance_reports_the_ranking_that_actually_ran(app_module, monkeypatch):
    """
    Not "did we ask for retrieval" but "did retrieval happen". An embedding
    failure falls back to a distance sort, and claiming semantic ranking anyway
    is exactly the false provenance this design exists to prevent.
    """
    scored = [dict(v, similarity=0.6) for v in _INDOOR]
    monkeypatch.setattr(app_module, "_nearby_venues", lambda *a, **k: (scored, _OUTDOOR))
    _stub_today(app_module, monkeypatch, rain_chance=5, max_temperature=22)

    semantic = app_module.handle_activity_query("X", (52.0, 5.0), query_text="een bioscoop")
    assert semantic["provenance"]["ranking"] == "semantisch"

    # Same question, but retrieval produced no scores — say so.
    unscored = [dict(v) for v in _INDOOR]
    monkeypatch.setattr(app_module, "_nearby_venues", lambda *a, **k: (unscored, _OUTDOOR))
    degraded = app_module.handle_activity_query("X", (52.0, 5.0), query_text="een bioscoop")
    assert degraded["provenance"]["ranking"] == "afstand"

    plain = app_module.handle_activity_query("X", (52.0, 5.0))
    assert plain["provenance"]["ranking"] == "afstand"


# --- the day the question is about ------------------------------------------
#
# "wat kunnen we morgen met de kinderen doen?" is a question about tomorrow's
# weather. Judging it on today's forecast answers a question nobody asked, and
# does so confidently.

_TWO_DAYS = [
    {"date": "2026-08-16", "rain_chance": 0, "max_temperature": 24},   # today, fine
    {"date": "2026-08-17", "rain_chance": 90, "max_temperature": 15},  # tomorrow, wet
]


def _freeze_today(app_module, monkeypatch, iso="2026-08-16"):
    import datetime as _dt

    real = _dt.datetime

    class Frozen(real):
        @classmethod
        def now(cls, tz=None):
            return real.fromisoformat(iso + "T12:00:00").replace(tzinfo=tz)

    monkeypatch.setattr(app_module, "datetime", Frozen)


def test_tomorrow_is_judged_on_tomorrow(app_module, monkeypatch):
    _freeze_today(app_module, monkeypatch)
    _stub_venues(app_module, monkeypatch, _INDOOR, _OUTDOOR)
    monkeypatch.setattr(app_module, "_multi_day_forecast", lambda coords=None: (_TWO_DAYS, "local"))

    result = app_module.handle_activity_query(
        "Zaltbommel", (51.812, 5.245), query_text="wat kunnen we morgen doen?")

    assert result["provenance"]["geldt_voor"] == "2026-08-17"
    assert result["provenance"]["advies"] == "binnen"     # tomorrow is wet
    assert "Morgen" in result["answer"]


def test_today_stays_today(app_module, monkeypatch):
    _freeze_today(app_module, monkeypatch)
    _stub_venues(app_module, monkeypatch, _INDOOR, _OUTDOOR)
    monkeypatch.setattr(app_module, "_multi_day_forecast", lambda coords=None: (_TWO_DAYS, "local"))

    result = app_module.handle_activity_query(
        "Zaltbommel", (51.812, 5.245), query_text="wat kunnen we vandaag doen?")

    assert result["provenance"]["geldt_voor"] == "2026-08-16"
    assert result["provenance"]["advies"] == "buiten"


def test_the_classifiers_day_is_used_when_the_words_are_absent(app_module, monkeypatch):
    """A follow-up ("en dan?") carries no day word; the classifier supplies it."""
    _freeze_today(app_module, monkeypatch)
    _stub_venues(app_module, monkeypatch, _INDOOR, _OUTDOOR)
    monkeypatch.setattr(app_module, "_multi_day_forecast", lambda coords=None: (_TWO_DAYS, "local"))

    result = app_module.handle_activity_query(
        "Zaltbommel", (51.812, 5.245), query_text="en dan?", day_word="morgen")

    assert result["provenance"]["geldt_voor"] == "2026-08-17"


def test_a_day_beyond_the_horizon_is_declined_not_guessed(app_module, monkeypatch):
    _freeze_today(app_module, monkeypatch)
    _stub_venues(app_module, monkeypatch, _INDOOR, _OUTDOOR)
    monkeypatch.setattr(app_module, "_multi_day_forecast",
                        lambda coords=None: ([_TWO_DAYS[0]], "local"))

    result = app_module.handle_activity_query(
        "Zaltbommel", (51.812, 5.245), query_text="wat kunnen we overmorgen doen?")

    assert result["venues"] == []
    assert "geen verwachting" in result["answer"]


def test_a_named_day_does_not_rewrite_the_activity_intent(app_module, monkeypatch):
    """
    The bug this route shipped with: the future-day rule turned an activity
    question into a forecast question, so "wat kunnen we morgen met de kinderen
    doen?" came back as a weather report.
    """
    _stub_classifier(app_module, monkeypatch, "activity", day="morgen")
    _stub_venues(app_module, monkeypatch, _INDOOR, _OUTDOOR)
    _stub_today(app_module, monkeypatch, rain_chance=5, max_temperature=22)

    resp = _client(app_module).post("/weather/query", json={
        "query": "Wat kunnen we morgen doen in Den Haag?",
        "location": {"name": "Den Haag", "lat": 52.078, "lon": 4.288},
    })

    assert resp.get_json()["route"] == "activity"


# --- asking instead of guessing ---------------------------------------------
#
# "iets leuks voor mijn kinderen" is not one question. A kinderboerderij is
# right for a four-year-old and an insult to a fourteen-year-old, so a confident
# answer here answers a question the user did not ask.

def test_an_activity_for_children_without_an_age_asks_first(app_module, monkeypatch):
    _stub_classifier(app_module, monkeypatch, "activity")
    _stub_venues(app_module, monkeypatch, _INDOOR, _OUTDOOR)

    resp = _client(app_module).post("/weather/query", json={
        "query": "Ik wil iets leuks doen met mijn kinderen in Drunen",
        "location": {"name": "Drunen", "lat": 51.687, "lon": 5.145},
    })

    body = resp.get_json()
    assert body["route"] == "activity_clarify"
    assert "hoe oud" in body["ai_answer"].lower()


@pytest.mark.parametrize("question", [
    "Wat kunnen we doen met de kinderen van 4 en 7?",
    "Iets voor mijn zoon van 12 jaar?",
    "Wat kan ik doen met een peuter?",
    "Uitje voor mijn tiener?",
])
def test_an_age_already_given_is_not_asked_for_again(app_module, monkeypatch, question):
    _stub_classifier(app_module, monkeypatch, "activity")
    _stub_venues(app_module, monkeypatch, _INDOOR, _OUTDOOR)
    _stub_today(app_module, monkeypatch, rain_chance=5, max_temperature=22)

    resp = _client(app_module).post("/weather/query", json={
        "query": question,
        "location": {"name": "Drunen", "lat": 51.687, "lon": 5.145},
    })

    assert resp.get_json()["route"] == "activity"


def test_an_age_given_earlier_in_the_conversation_counts(app_module, monkeypatch):
    _stub_classifier(app_module, monkeypatch, "activity")
    _stub_venues(app_module, monkeypatch, _INDOOR, _OUTDOOR)
    _stub_today(app_module, monkeypatch, rain_chance=5, max_temperature=22)

    resp = _client(app_module).post("/weather/query", json={
        "query": "En morgen dan, met de kinderen?",
        "history": [{"role": "user", "content": "Ze zijn 5 en 8 jaar"}],
        "location": {"name": "Drunen", "lat": 51.687, "lon": 5.145},
    })

    assert resp.get_json()["route"] != "activity_clarify"


def test_the_question_is_never_asked_twice(app_module, monkeypatch):
    """A user who declines to answer must still get a suggestion, not a loop."""
    _stub_classifier(app_module, monkeypatch, "activity")
    _stub_venues(app_module, monkeypatch, _INDOOR, _OUTDOOR)
    _stub_today(app_module, monkeypatch, rain_chance=5, max_temperature=22)

    resp = _client(app_module).post("/weather/query", json={
        "query": "maakt niet uit, verras me met de kinderen",
        "history": [
            {"role": "user", "content": "iets doen met de kinderen"},
            {"role": "assistant", "content": "Hoe oud zijn de kinderen? Dan zoek ik iets passends."},
        ],
        "location": {"name": "Drunen", "lat": 51.687, "lon": 5.145},
    })

    assert resp.get_json()["route"] == "activity"


def test_an_activity_without_children_is_answered_straight_away(app_module, monkeypatch):
    _stub_classifier(app_module, monkeypatch, "activity")
    _stub_venues(app_module, monkeypatch, _INDOOR, _OUTDOOR)
    _stub_today(app_module, monkeypatch, rain_chance=5, max_temperature=22)

    resp = _client(app_module).post("/weather/query", json={
        "query": "Wat kan ik vandaag doen in Drunen?",
        "location": {"name": "Drunen", "lat": 51.687, "lon": 5.145},
    })

    assert resp.get_json()["route"] == "activity"


def test_the_stated_age_reaches_the_retrieval_query(app_module, monkeypatch):
    """
    The age biases retrieval rather than a hard-coded rule: venue descriptions
    are free text, so "kinderen van 4 en 7" can rank a kinderboerderij above a
    war museum without anyone encoding what a seven-year-old likes.
    """
    seen = {}

    def capture(lat, lon, radius_km=25, limit=8, query_text=None, categories=None):
        seen['query'] = query_text
        return _INDOOR, _OUTDOOR

    _stub_classifier(app_module, monkeypatch, "activity")
    monkeypatch.setattr(app_module, "_nearby_venues", capture)
    _stub_today(app_module, monkeypatch, rain_chance=5, max_temperature=22)

    _client(app_module).post("/weather/query", json={
        "query": "En wat kunnen we dan doen?",
        "history": [{"role": "user", "content": "we gaan met de kinderen van 4 en 7"}],
        "location": {"name": "Drunen", "lat": 51.687, "lon": 5.145},
    })

    assert "4 en 7" in seen['query']


# --- a distance named in the question ---------------------------------------

def test_a_radius_in_the_question_is_honoured(app_module):
    assert app_module.radius_from_query("iets binnen 15 km van Drunen") == (15, True)
    assert app_module.radius_from_query("in een straal van 8 rond Drunen") == (8, True)
    assert app_module.radius_from_query("wat kan ik doen in Drunen") == (25, False)


def test_a_radius_is_clamped(app_module):
    assert app_module.radius_from_query("alles binnen 500 km")[0] == 50
    assert app_module.radius_from_query("binnen 0 km")[0] == 1


def test_an_explicit_radius_is_not_narrowed(app_module, monkeypatch):
    """
    The tiering exists to avoid presenting 25 km as "in de buurt". When the user
    names a distance, narrowing it would hand back a different question's answer.
    """
    far = [dict(_OUTDOOR[0], name="Twaalf km verderop", distance_km=12.0)]
    monkeypatch.setattr(app_module, "_nearby_venues", lambda *a, **k: ([], far))
    _stub_today(app_module, monkeypatch, rain_chance=5, max_temperature=22)

    result = app_module.handle_activity_query(
        "Drunen", (51.687, 5.145), query_text="iets binnen 15 km",
        max_radius_km=15, radius_is_explicit=True)

    assert [v["name"] for v in result["venues"]] == ["Twaalf km verderop"]
    assert result["provenance"]["straal_km"] == 15
    assert "15 km die je vroeg" in result["answer"]


# --- better nothing than something arbitrary --------------------------------

def test_a_kind_that_is_not_around_here_is_declined(app_module, monkeypatch):
    """
    Asked for "iets met dieren" where the corpus holds only cinemas, offering
    the cinemas presents them as the answer to a question they do not answer.

    This replaces a similarity floor, which could not do the job: with e5 over
    this corpus a nonsense query scores 0.80 and a real one 0.81, so no
    threshold separates them. The venue *type* is a fact we control, so it can
    be checked exactly.
    """
    monkeypatch.setattr(app_module, "_nearby_venues", lambda *a, **k: (_INDOOR, []))
    _stub_today(app_module, monkeypatch, rain_chance=5, max_temperature=22)

    result = app_module.handle_activity_query(
        "Drunen", (51.687, 5.145), query_text="iets met dieren")

    assert result["venues"] == []
    assert "niets van dat soort" in result["answer"]
    assert result["provenance"]["reden_geen_resultaat"]


def test_a_venue_of_the_asked_kind_is_offered(app_module, monkeypatch):
    zoo = [dict(_INDOOR[0], name="Dierenpark", type="dierentuin", shelter="gemengd")]
    monkeypatch.setattr(app_module, "_nearby_venues", lambda *a, **k: (zoo, zoo))
    _stub_today(app_module, monkeypatch, rain_chance=5, max_temperature=22)

    result = app_module.handle_activity_query(
        "Drunen", (51.687, 5.145), query_text="iets met dieren")

    assert [v["name"] for v in result["venues"]] == ["Dierenpark"]


def test_a_question_that_names_no_kind_is_never_declined(app_module, monkeypatch):
    """
    "Wat kan ik doen?" asks for no particular kind, so there is nothing to be
    missing — declining there would empty the answer for no reason.
    """
    monkeypatch.setattr(app_module, "_nearby_venues", lambda *a, **k: (_INDOOR, _OUTDOOR))
    _stub_today(app_module, monkeypatch, rain_chance=5, max_temperature=22)

    result = app_module.handle_activity_query(
        "Drunen", (51.687, 5.145), query_text="wat kan ik doen")

    assert result["venues"]


# --- rain amount, not just rain probability ---------------------------------
#
# The field the app called "regenkans" was not a probability: Buienradar
# returned 26 for a day carrying 14.2 mm. Decisions now use the daytime
# millimetres, with the per-block chance as the secondary signal.

def test_a_soaking_sends_you_indoors_however_low_the_chance(app_module):
    verdict, reason = app_module.outdoor_verdict(
        {"rain_chance": 26, "daytime_precipitation_mm": 4.6, "max_temperature": 21})
    assert verdict == "binnen"
    assert "mm" in reason


def test_drizzle_does_not_veto_a_good_day(app_module):
    """A 70% chance of 0.2 mm is a fine afternoon; the old rule called it indoors."""
    verdict, _ = app_module.outdoor_verdict(
        {"rain_chance": 70, "daytime_precipitation_mm": 0.2, "max_temperature": 21})
    assert verdict == "buiten"


def test_moderate_rain_with_a_real_chance_is_indoors(app_module):
    verdict, _ = app_module.outdoor_verdict(
        {"rain_chance": 55, "daytime_precipitation_mm": 1.4, "max_temperature": 20})
    assert verdict == "binnen"


def test_night_rain_does_not_count(app_module):
    """
    9.6 of one day's 14.2 mm fell at 03:00. Nobody plans an outing around that,
    so only the daytime blocks feed the verdict.
    """
    verdict, _ = app_module.outdoor_verdict(
        {"rain_chance": 0, "daytime_precipitation_mm": 0.0,
         "precipitation_mm": 14.2, "max_temperature": 21})
    assert verdict == "buiten"


def test_thunderstorms_veto_favourable_numbers(app_module):
    """
    Convective rain carries a low daily figure precisely because it is local.
    "Kans op enkele pittige (onweers)buien" is not a day to be out in.
    """
    verdict, reason = app_module.outdoor_verdict({
        "rain_chance": 10, "daytime_precipitation_mm": 0.1, "max_temperature": 24,
        "description": "Bewolkt en kans op enkele pittige (onweers)buien",
    })
    assert verdict == "gemengd"
    assert "onweer" in reason


def test_the_chance_is_still_used_when_no_amount_is_known(app_module):
    """The national fallback has no per-block millimetres."""
    assert app_module.outdoor_verdict(
        {"rain_chance": 80, "max_temperature": 18})[0] == "binnen"


def test_the_reasoning_reaches_the_model(app_module, monkeypatch):
    """
    `waarom` was built and never sent, so the compose rule that the model MUST
    state its reasoning was unfulfillable and every answer came back as a bare
    list of four names — which reads as an arbitrary grab however good the
    choice was.
    """
    captured = {}
    _stub_classifier(app_module, monkeypatch, "activity")
    monkeypatch.setattr(app_module.llm, "compose",
                        lambda q, facts, history=None: captured.update(facts) or "ok")
    _stub_venues(app_module, monkeypatch, _INDOOR, _OUTDOOR)
    _stub_today(app_module, monkeypatch, rain_chance=5, max_temperature=22)

    _client(app_module).post("/weather/query", json={
        "query": "Wat kan ik vandaag doen?",
        "location": {"name": "Zaltbommel", "lat": 51.812, "lon": 5.245},
    })

    assert "waarom" in captured
    assert captured["waarom"]["gezocht_binnen_km"]
    assert captured["waarom"]["dus"]
    assert captured["waarom"]["weer"]


def test_an_unembedded_venue_is_still_visible(app_module, monkeypatch):
    """
    An inner join on poi_embeddings made the corpus differ per route: a venue
    whose vectors had not been written yet vanished from every question that
    carried text, while the distance-ranked card showed it happily. Seeding is
    not atomic, so that state is normal, not exceptional.
    """
    rows = [
        _venue_row_scored("Wel geëmbed", "poi_indoor", 51.813, 5.245, 0.55),
        _venue_row_scored("Nog niet geëmbed", "poi_indoor", 51.814, 5.245, None),
    ]
    fake = make_fake_get_connection([rows])
    monkeypatch.setattr(app_module, "get_connection", fake)

    indoor, _ = app_module._nearby_venues(51.812, 5.245, query_text="museum")

    sql, _ = fake.cursor.calls[0]
    assert "LEFT JOIN poi_embeddings" in sql
    # Present, but ranked below anything that actually scored.
    assert [v["name"] for v in indoor] == ["Wel geëmbed", "Nog niet geëmbed"]


def test_late_in_the_evening_it_rolls_on_to_the_next_day(app_module, monkeypatch):
    """
    Buienradar drops the current day entirely late in the evening — at 23:27 its
    forecast starts tomorrow. Refusing outright is honest but useless, because
    today is over anyway. Move on, and say that is what happened.
    """
    _freeze_today(app_module, monkeypatch, "2026-08-16")
    _stub_venues(app_module, monkeypatch, _INDOOR, _OUTDOOR)
    monkeypatch.setattr(app_module, "_multi_day_forecast", lambda coords=None: (
        [{"date": "2026-08-17", "rain_chance": 5, "max_temperature": 22}], "local"))

    result = app_module.handle_activity_query("Drunen", (51.687, 5.145))

    assert result["venues"]
    assert result["provenance"]["geldt_voor"] == "2026-08-17"
    assert "bijna voorbij" in result["answer"]
    assert "morgen" in result["answer"].lower()


def test_a_future_day_that_is_missing_is_still_declined(app_module, monkeypatch):
    """Rolling forward is only right for a day that has already passed."""
    _freeze_today(app_module, monkeypatch, "2026-08-16")
    _stub_venues(app_module, monkeypatch, _INDOOR, _OUTDOOR)
    monkeypatch.setattr(app_module, "_multi_day_forecast", lambda coords=None: (
        [{"date": "2026-08-16", "rain_chance": 5, "max_temperature": 22}], "local"))

    result = app_module.handle_activity_query(
        "Drunen", (51.687, 5.145), query_text="wat kunnen we overmorgen doen?")

    assert result["venues"] == []
    assert "geen verwachting" in result["answer"]


# --- what the app knows now that it has two venue sources -------------------

def test_opening_hours_stop_being_declared_unknown(app_module):
    """
    A fixed "openingstijden onbekend" was right when Wikipedia was the only
    source. Repeating it over a venue whose hours are in the same answer trains
    the reader to ignore the caveat everywhere else, including where it counts.
    """
    known = [{"name": "JumpXL", "openingstijden": "Mo-Su 10:00-18:00",
              "rolstoeltoegankelijk": True}]
    assert "openingstijden" not in app_module._unknown_for(known)
    assert "toegankelijkheid" not in app_module._unknown_for(known)
    # Prices are in neither source.
    assert "prijzen" in app_module._unknown_for(known)


def test_a_partly_known_set_still_warns(app_module):
    mixed = [{"name": "JumpXL", "openingstijden": "Mo-Su 10:00-18:00"},
             {"name": "Kasteel", "openingstijden": None}]
    assert "openingstijden" in app_module._unknown_for(mixed)


def test_each_source_is_credited_under_its_own_licence(app_module):
    """
    Wikipedia is CC BY-SA 4.0, OpenStreetMap is ODbL. Crediting one for the
    other's data is a licence breach, not a typo.
    """
    wiki = [{"name": "Slot Loevestein", "bron": "Wikipedia & Wikidata"}]
    osm = [{"name": "JumpXL", "bron": "OpenStreetMap"}]

    assert app_module.attribution_for(wiki) == "Wikipedia & Wikidata, CC BY-SA 4.0"
    assert app_module.attribution_for(osm) == "OpenStreetMap, ODbL"

    both = app_module.attribution_for(wiki + osm)
    assert "CC BY-SA 4.0" in both and "ODbL" in both


def test_osm_is_credited_when_it_only_supplied_the_hours(app_module):
    """
    A Wikipedia venue can carry OpenStreetMap's opening hours after the merge,
    so OSM contributed even though the venue's own origin says Wikipedia.
    """
    merged = [{"name": "Wereldmuseum", "bron": "Wikipedia & Wikidata",
               "openingstijden": "Tu-Su 10:00-17:00"}]

    attribution = app_module.attribution_for(merged)

    assert "CC BY-SA 4.0" in attribution
    assert "ODbL" in attribution


# --- the weather constrains the kind, the question picks the venue ----------

def _v(name, shelter, sim, km=2.0, kind=None):
    return {"name": name, "type": kind or name.lower(), "distance_km": km,
            "lat": 52.0, "lon": 5.0,
            "is_indoor": shelter == "binnen", "shelter": shelter,
            "similarity": sim, "url": None}


def test_an_outdoor_venue_is_not_offered_in_the_rain(app_module, monkeypatch):
    """
    As a 0.03 score nudge this failed: that is inside the noise band of the
    model's similarity spread, and "het regent, twee kinderen" was answered with
    a nature reserve. The forecast decides the kind; it is a filter.
    """
    indoor = [_v("Speelparadijs", "binnen", 0.40, kind="speelparadijs")]
    outdoor = [_v("Natuurgebied", "buiten", 0.44, kind="natuurgebied")]
    monkeypatch.setattr(app_module, "_nearby_venues", lambda *a, **k: (indoor, outdoor))
    _stub_today(app_module, monkeypatch, rain_chance=80,
                daytime_precipitation_mm=4.0, max_temperature=16)

    result = app_module.handle_activity_query(
        "Drunen", (51.687, 5.145), query_text="wat doen we met de kinderen?")

    assert [v["name"] for v in result["venues"]] == ["Speelparadijs"]


def test_a_clearly_better_match_still_overrules_the_weather(app_module, monkeypatch):
    """
    "Iets cultureels" means a museum whatever the sky is doing — but it has to
    be clearly better, not better by noise.
    """
    indoor = [_v("Museum", "binnen", 0.75, kind="museum")]
    outdoor = [_v("Park", "buiten", 0.30, kind="park")]
    monkeypatch.setattr(app_module, "_nearby_venues", lambda *a, **k: (indoor, outdoor))
    _stub_today(app_module, monkeypatch, rain_chance=5,
                daytime_precipitation_mm=0.0, max_temperature=24)

    result = app_module.handle_activity_query(
        "Den Haag", (52.078, 4.288), query_text="iets cultureels")

    assert result["provenance"]["advies"] == "buiten"     # the day is fine
    assert result["venues"][0]["name"] == "Museum"        # the question still wins


def test_a_venue_for_all_weathers_survives_every_verdict(app_module, monkeypatch):
    """A castle is grounds and interior; that is what 'gemengd' is for."""
    mixed = _v("Kasteel", "gemengd", 0.50, kind="kasteel")
    monkeypatch.setattr(app_module, "_nearby_venues", lambda *a, **k: ([mixed], [mixed]))
    _stub_today(app_module, monkeypatch, rain_chance=90,
                daytime_precipitation_mm=6.0, max_temperature=14)

    result = app_module.handle_activity_query(
        "Zaltbommel", (51.812, 5.245), query_text="iets leuks")

    assert result["provenance"]["advies"] == "binnen"
    assert [v["name"] for v in result["venues"]] == ["Kasteel"]


def test_the_reason_does_not_contradict_itself(app_module):
    """
    "Prima weer om eropuit te gaan met 51% kans op regen" reads as a
    contradiction because it is one: barely any rain is expected, but a shower
    is possible. Say that, rather than quoting a scary number cheerfully.
    """
    verdict, reason = app_module.outdoor_verdict(
        {"rain_chance": 51, "daytime_precipitation_mm": 0.1, "max_temperature": 20})

    assert verdict == "buiten"
    assert "vrijwel droog" in reason
    assert "kans op een bui" in reason


def test_the_kind_is_filtered_before_the_limit(app_module, monkeypatch):
    """
    Applying the category filter after `_nearby_venues` capped each list at 8
    threw away the very venues the question wanted: asked for something to do
    with small children in the rain near Drunen, the top eight by similarity
    held one kid-friendly venue, so the answer offered exactly one option while
    a soft play centre sat 6 km away, unranked and unseen.
    """
    rows = [_venue_row_scored(f"Museum {i}", "poi_indoor", 51.69 + i / 1000, 5.145, 0.6)
            for i in range(8)]
    rows.append(_venue_row_scored("Monkey Town", "osm_indoor", 51.74, 5.145, 0.2,
                                  type_label="speelparadijs"))
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection([rows]))

    indoor, _ = app_module._nearby_venues(
        51.687, 5.145, query_text="met de kinderen",
        categories={"speelparadijs", "dierentuin"})

    assert [v["name"] for v in indoor] == ["Monkey Town"]


def test_the_kind_is_ignored_when_nothing_matches(app_module, monkeypatch):
    """A place with no soft play centre should still get an answer."""
    rows = [_venue_row_scored("Museum", "poi_indoor", 51.69, 5.145, 0.6)]
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection([rows]))

    indoor, _ = app_module._nearby_venues(
        51.687, 5.145, query_text="met de kinderen", categories={"speelparadijs"})

    assert [v["name"] for v in indoor] == ["Museum"]


def test_only_vectors_from_the_right_model_are_compared(app_module, monkeypatch):
    """
    The two corpora use different embedding models — the weather one is mandated
    by the assignment, the venue one measured four times better on Dutch. Their
    vectors live in different spaces, so comparing them produces plausible
    numbers and meaningless rankings. The query names the model rather than
    trusting that nothing ever re-embedded half a table.
    """
    fake = make_fake_get_connection([[]])
    monkeypatch.setattr(app_module, "get_connection", fake)

    app_module._nearby_venues(51.812, 5.245, query_text="museum")

    sql, params = fake.cursor.calls[0]
    assert "e.model_name = %s" in sql
    assert app_module.POI_MODEL_NAME in params


def test_shelter_is_read_from_the_suffix_not_the_whole_source_type(app_module, monkeypatch):
    """
    Both corpora share the table and prefix their source_type differently —
    `poi_` for Wikidata, `osm_` for OpenStreetMap. Matching on the full value
    filed every OSM venue as 'gemengd', so a soft play centre counted as an
    outdoor option in the sun and a mini-golf course as shelter from the rain.
    """
    rows = [
        _venue_row("Monkey Town", "osm_indoor", 51.813, 5.245, "speelparadijs"),
        _venue_row("Minigolf", "osm_outdoor", 51.814, 5.245, "midgetgolf"),
        _venue_row("Kasteel", "poi_gemengd", 51.815, 5.245, "kasteel"),
    ]
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection([rows]))

    indoor, outdoor = app_module._nearby_venues(51.812, 5.245)

    assert [v["name"] for v in indoor] == ["Monkey Town", "Kasteel"]
    assert [v["name"] for v in outdoor] == ["Minigolf", "Kasteel"]


def test_the_practical_facts_survive_the_lookup(app_module, monkeypatch):
    """Opening hours are the whole reason the second source exists."""
    row = _venue_row("Monkey Town", "osm_indoor", 51.813, 5.245, "speelparadijs")
    row["payload"] = json.dumps({
        "type_label": "speelparadijs", "opening_hours": "Mo-Su 10:00-18:00",
        "website": "https://monkeytown.eu", "wheelchair": "yes",
        "bron": "OpenStreetMap", "license": "ODbL",
    })
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection([[row]]))

    indoor, _ = app_module._nearby_venues(51.812, 5.245)

    assert indoor[0]["openingstijden"] == "Mo-Su 10:00-18:00"
    assert indoor[0]["rolstoeltoegankelijk"] is True
    assert indoor[0]["bron"] == "OpenStreetMap"
    assert app_module.attribution_for(indoor) == "OpenStreetMap, ODbL"


def test_a_named_kind_beats_the_forecast(app_module, monkeypatch):
    """
    Asked for a cinema on a fine day, the weather filter threw out every indoor
    venue before the kind was considered and the app declined — while the cinema
    stood 300 metres away. Someone who names what they want has already decided
    that part.
    """
    cinema = _v("Luxor Bioscoop", "binnen", 0.5, km=0.3, kind="bioscoop")
    park = _v("Munnikenland", "buiten", 0.5, km=4.2, kind="natuurgebied")
    monkeypatch.setattr(app_module, "_nearby_venues", lambda *a, **k: ([cinema], [park]))
    _stub_today(app_module, monkeypatch, rain_chance=5,
                daytime_precipitation_mm=0.0, max_temperature=22)

    result = app_module.handle_activity_query(
        "Zaltbommel", (51.812, 5.245), query_text="is er een bioscoop in de buurt?")

    assert result["provenance"]["advies"] == "buiten"          # the day is fine
    assert [v["name"] for v in result["venues"]] == ["Luxor Bioscoop"]


def test_a_mixed_venue_is_not_listed_twice(app_module, monkeypatch):
    """A castle sits in both lists; naming its kind must not duplicate it."""
    castle = _v("Kasteel", "gemengd", 0.5, kind="kasteel")
    monkeypatch.setattr(app_module, "_nearby_venues", lambda *a, **k: ([castle], [castle]))
    _stub_today(app_module, monkeypatch, rain_chance=5, max_temperature=22)

    result = app_module.handle_activity_query(
        "Zaltbommel", (51.812, 5.245), query_text="een kasteel bekijken")

    assert [v["name"] for v in result["venues"]] == ["Kasteel"]


# --- stale embeddings -------------------------------------------------------

def test_embed_missing_notices_changed_and_wrong_model_documents(app_module, monkeypatch):
    """
    Only checking for documents with *no* chunks meant a re-seed with an edited
    Wikipedia article left the old vectors in place: the index described the
    previous version while the chunk shown to the user came from the new one.
    Nothing surfaces that — it just quietly retrieves the wrong things.
    """
    import ingest_poi

    fake = make_fake_get_connection([[]])
    monkeypatch.setattr(ingest_poi, "get_connection", fake)

    ingest_poi.embed_missing(object())

    sql, params = fake.cursor.calls[0]
    assert "e.id IS NULL" in sql                                    # never embedded
    assert "model_name IS DISTINCT FROM" in sql                     # embedded by another model
    assert "left(d.narrative_text, 200) <> left(e.chunk_text" in sql  # text has changed
    assert ingest_poi.POI_MODEL_NAME in params


def test_the_startup_warmup_runs_after_its_function_exists():
    """
    The venue model is warmed at import so a visitor does not pay for the
    download. Two earlier attempts placed that call above the function's
    definition, and the surrounding `except` turned the NameError into a log
    line: the app started cleanly and the warming silently never happened.

    Reading the source is the only way to catch an ordering bug that the runtime
    hides behind a broad except.
    """
    import pathlib

    source = pathlib.Path(__file__).parent.parent.joinpath("app.py").read_text()
    definition = source.index("def poi_embedding_model(")
    warmup = source.index("        poi_embedding_model()")

    assert warmup > definition, "de warming staat boven de functie die hij aanroept"


# --- "vandaag" late in the day ---------------------------------------------

def test_late_in_the_day_the_answer_says_which_part_is_left(app_module, monkeypatch):
    """
    Buienradar narrows the current day as it passes: by 20:00 the only block it
    still returns is the evening. "Vandaag is het prima weer om eropuit te gaan"
    is then true about the weather and useless as advice, because the castle it
    suggests shut at five.
    """
    _stub_venues(app_module, monkeypatch, _INDOOR, _OUTDOOR)
    _stub_today(app_module, monkeypatch, rain_chance=5, max_temperature=20,
                is_partial=True, day_parts=[{"part": "Evening"}])

    result = app_module.handle_activity_query("Kaatsheuvel", (51.654, 5.045))

    assert result["answer"].startswith("Vanavond")


def test_a_whole_day_ahead_is_still_called_vandaag(app_module, monkeypatch):
    _stub_venues(app_module, monkeypatch, _INDOOR, _OUTDOOR)
    _stub_today(app_module, monkeypatch, rain_chance=5, max_temperature=20,
                is_partial=False,
                day_parts=[{"part": p} for p in ("Morning", "Afternoon", "Evening")])

    result = app_module.handle_activity_query("Kaatsheuvel", (51.654, 5.045))

    assert result["answer"].startswith("Vandaag")


@pytest.mark.parametrize("parts,expected", [
    (["Evening"], "Vanavond"),
    (["Afternoon", "Evening"], "Vanaf vanmiddag"),
    (["Morning", "Afternoon", "Evening"], None),
])
def test_the_remaining_part_is_named_correctly(app_module, parts, expected):
    day = {"is_partial": len(parts) < 3, "day_parts": [{"part": p} for p in parts]}
    assert app_module._remaining_part_name(day) == expected


def test_a_venue_inside_another_is_not_a_separate_outing(app_module, monkeypatch):
    """
    "You Jump, Efteling Theater, Raveleijn" offered a theatre and a show inside
    the Efteling as separate days out. The child is dropped only when its parent
    is in the same list — Micropia sits inside Artis and is a real destination
    with its own entrance, so it must survive on its own.
    """
    park = _v("Efteling", "gemengd", 0.8, kind="themapark")
    park["qid"] = "Q200"
    theatre = _v("Efteling Theater", "binnen", 0.7, kind="theater")
    theatre.update(qid="Q201", part_of="Q200")
    other = _v("Monkey Town", "binnen", 0.6, kind="speelparadijs")
    other["qid"] = "Q300"

    monkeypatch.setattr(app_module, "_nearby_venues",
                        lambda *a, **k: ([theatre, other], [park]))
    _stub_today(app_module, monkeypatch, rain_chance=5, max_temperature=22)

    result = app_module.handle_activity_query(
        "Kaatsheuvel", (51.654, 5.045), query_text="iets leuks")

    names = [v["name"] for v in result["venues"]]
    assert "Efteling Theater" not in names
    assert "Efteling" in names


def test_a_child_survives_when_its_parent_is_not_shown(app_module, monkeypatch):
    """Micropia is inside Artis and is a day out in its own right."""
    micropia = _v("Micropia", "binnen", 0.8, kind="museum")
    micropia.update(qid="Q401", part_of="Q400")   # Artis, not in this list

    monkeypatch.setattr(app_module, "_nearby_venues", lambda *a, **k: ([micropia], []))
    _stub_today(app_module, monkeypatch, rain_chance=90,
                daytime_precipitation_mm=5.0, max_temperature=15)

    result = app_module.handle_activity_query(
        "Amsterdam", (52.37, 4.90), query_text="een museum")

    assert [v["name"] for v in result["venues"]] == ["Micropia"]


# --- the answer must show that it chose ------------------------------------

def test_the_answer_says_it_picked_four_out_of_more(app_module, monkeypatch):
    """
    Four names with nothing said about them read as "these are the options".
    They are a selection, and hiding that the app chose is the same failing as
    hiding why it chose.
    """
    many = [_v(f"Plek {i}", "buiten", 0.5, km=1 + i * 0.1, kind="park")
            for i in range(12)]
    monkeypatch.setattr(app_module, "_nearby_venues", lambda *a, **k: ([], many))
    _stub_today(app_module, monkeypatch, rain_chance=5,
                daytime_precipitation_mm=0.0, max_temperature=22)

    result = app_module.handle_activity_query("Drunen", (51.687, 5.145))

    assert result["waarom"]["aantal_getoond"] == 4
    assert result["waarom"]["aantal_beschikbaar"] == 12
    assert "van de 12" in result["answer"]


def test_it_does_not_claim_a_choice_it_did_not_make(app_module, monkeypatch):
    """With three venues nearby there is no selection to disclose."""
    few = [_v(f"Plek {i}", "buiten", 0.5, kind="park") for i in range(3)]
    monkeypatch.setattr(app_module, "_nearby_venues", lambda *a, **k: ([], few))
    _stub_today(app_module, monkeypatch, rain_chance=5,
                daytime_precipitation_mm=0.0, max_temperature=22)

    result = app_module.handle_activity_query("Drunen", (51.687, 5.145))

    assert result["waarom"]["aantal_beschikbaar"] == 3
    assert "van de" not in result["answer"]


def test_the_reasoning_names_how_the_four_were_ranked(app_module, monkeypatch):
    monkeypatch.setattr(app_module, "_nearby_venues", lambda *a, **k: (_INDOOR, _OUTDOOR))
    _stub_today(app_module, monkeypatch, rain_chance=5, max_temperature=22)

    plain = app_module.handle_activity_query("X", (52.0, 5.0))

    assert plain["waarom"]["waarom_deze"] == "de dichtstbijzijnde"
