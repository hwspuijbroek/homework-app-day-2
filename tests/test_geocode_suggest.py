"""
Tests for GET /weather/geocode/suggest — the autocomplete behind the location picker.

The province field is the point of this endpoint, not a nicety: "Veen" exists more
than once in the Netherlands, and an ambiguous match is exactly how a question about
Veen (Noord-Brabant) once got answered with Hoogeveen (Drenthe) data. These tests
pin down that the province is surfaced and that duplicates are collapsed.
"""

import app as app_module
from app import GeocodingUnavailable


def _client(app_module):
    app_module.app.testing = True
    return app_module.app.test_client()


def test_short_query_returns_400(app_module):
    client = _client(app_module)
    assert client.get("/weather/geocode/suggest?q=v").status_code == 400


def test_missing_query_returns_400(app_module):
    client = _client(app_module)
    assert client.get("/weather/geocode/suggest").status_code == 400


def test_suggestions_include_province(app_module, monkeypatch):
    monkeypatch.setattr(
        app_module, "_geocode_suggestions_nl",
        lambda q, **kw: [{"name": "Veen", "province": "Noord-Brabant", "lat": 51.71, "lon": 4.96}],
    )

    resp = _client(app_module).get("/weather/geocode/suggest?q=veen")

    assert resp.status_code == 200
    body = resp.get_json()
    assert body["count"] == 1
    assert body["suggestions"][0]["province"] == "Noord-Brabant"


def test_no_results_returns_empty_list_with_200(app_module, monkeypatch):
    monkeypatch.setattr(app_module, "_geocode_suggestions_nl", lambda q, **kw: [])

    resp = _client(app_module).get("/weather/geocode/suggest?q=zzzzzz")

    assert resp.status_code == 200
    assert resp.get_json() == {"query": "zzzzzz", "suggestions": [], "count": 0}


def test_geocoding_service_down_returns_503_not_500(app_module, monkeypatch):
    def _boom(q, **kw):
        raise GeocodingUnavailable("timeout")

    monkeypatch.setattr(app_module, "_geocode_suggestions_nl", _boom)

    resp = _client(app_module).get("/weather/geocode/suggest?q=veen")

    assert resp.status_code == 503


# --- the local seed list (Nominatim can't do prefix matching) ---

def test_seed_list_matches_a_prefix_without_calling_nominatim(app_module, monkeypatch):
    """
    Nominatim matches whole words, so "rotterd" returns nothing from it. The seed
    list is what makes typing feel like autocomplete instead of all-or-nothing.
    """
    monkeypatch.setattr(app_module, "_geocode_suggestions_nl", lambda q, **kw: [])

    body = _client(app_module).get("/weather/geocode/suggest?q=rotterd").get_json()

    assert [s["name"] for s in body["suggestions"]] == ["Rotterdam"]
    assert body["suggestions"][0]["province"] == "Zuid-Holland"


def test_seed_results_survive_when_nominatim_is_down(app_module, monkeypatch):
    """A dead geocoder degrades to the seed list rather than a 503."""
    def _boom(q, **kw):
        raise GeocodingUnavailable("timeout")

    monkeypatch.setattr(app_module, "_geocode_suggestions_nl", _boom)

    resp = _client(app_module).get("/weather/geocode/suggest?q=utrecht")

    assert resp.status_code == 200
    assert [s["name"] for s in resp.get_json()["suggestions"]] == ["Utrecht"]


def test_seed_and_nominatim_hits_for_the_same_place_are_merged(app_module, monkeypatch):
    """Amsterdam appears in both sources — the dropdown must show it once."""
    monkeypatch.setattr(app_module, "_geocode_suggestions_nl", lambda q, **kw: [
        {"name": "Amsterdam", "province": "Noord-Holland", "lat": 52.35, "lon": 4.92},
    ])

    body = _client(app_module).get("/weather/geocode/suggest?q=amsterdam").get_json()

    assert [s["name"] for s in body["suggestions"]] == ["Amsterdam"]


def test_dedupe_keys_on_name_and_province_not_coordinates(app_module):
    """
    Two OSM objects for one city sit hundreds of metres apart, so a coordinate-based
    key would let both through; distinct places sharing a name across provinces must
    still both survive.
    """
    merged = app_module._dedupe_suggestions([
        {"name": "Amsterdam", "province": "Noord-Holland", "lat": 52.3676, "lon": 4.9041},
        {"name": "amsterdam", "province": "Noord-Holland", "lat": 52.3500, "lon": 4.9200},
        {"name": "Veen", "province": "Noord-Brabant", "lat": 51.78, "lon": 5.11},
        {"name": "Veen", "province": "Gelderland", "lat": 52.00, "lon": 5.50},
    ])

    assert [(s["name"], s["province"]) for s in merged] == [
        ("Amsterdam", "Noord-Holland"),
        ("Veen", "Noord-Brabant"),
        ("Veen", "Gelderland"),
    ]


# --- the Nominatim response parser itself (no network) ---

def _fake_nominatim(monkeypatch, payload):
    """Stub urllib so _geocode_suggestions_nl parses `payload` without a network call."""
    import json
    import urllib.request

    class _FakeResponse:
        def read(self):
            return json.dumps(payload).encode()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: _FakeResponse())


def test_parser_prefers_specific_address_fields_over_display_name(app_module, monkeypatch):
    _fake_nominatim(monkeypatch, [{
        "lat": "51.71", "lon": "4.96",
        "display_name": "Veen, Altena, Noord-Brabant, Nederland",
        "address": {"village": "Veen", "state": "Noord-Brabant"},
    }])

    results = app_module._geocode_suggestions_nl("veen")

    # tuple, not list: the lru_cache must not hand out a mutable result.
    assert results == ({"name": "Veen", "province": "Noord-Brabant", "lat": 51.71, "lon": 4.96},)


def test_parser_dedupes_same_place_returned_twice(app_module, monkeypatch):
    # Nominatim commonly returns the same place as several OSM objects.
    _fake_nominatim(monkeypatch, [
        {"lat": "51.710", "lon": "4.960", "address": {"village": "Veen", "state": "Noord-Brabant"}},
        {"lat": "51.7101", "lon": "4.9602", "address": {"village": "Veen", "state": "Noord-Brabant"}},
        {"lat": "52.90", "lon": "6.47", "address": {"town": "Hoogeveen", "state": "Drenthe"}},
    ])

    results = app_module._geocode_suggestions_nl("veen")

    assert [r["name"] for r in results] == ["Veen", "Hoogeveen"]


def test_parser_falls_back_to_county_when_state_missing(app_module, monkeypatch):
    _fake_nominatim(monkeypatch, [
        {"lat": "51.71", "lon": "4.96", "address": {"village": "Veen", "county": "Altena"}},
    ])

    assert app_module._geocode_suggestions_nl("veen")[0]["province"] == "Altena"


def test_parser_raises_geocoding_unavailable_on_network_error(app_module, monkeypatch):
    import urllib.request

    def _boom(req, timeout=None):
        raise OSError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", _boom)

    try:
        app_module._geocode_suggestions_nl("veen")
    except GeocodingUnavailable:
        pass
    else:
        raise AssertionError("expected GeocodingUnavailable")
