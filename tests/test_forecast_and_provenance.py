"""
Tests for GET /weather/forecast, GET /weather/stations, and the `provenance`
object on /weather/query.

Provenance is the UI's defence against the "Veen answered with Hoogeveen data"
class of bug: the answer now carries which station it came from and how far away
that is, so a bad match is visible on screen instead of silently plausible.
`distance_km` must stay absent on a direct station hit — an invented distance
would be worse than none.
"""

from tests.conftest import amsterdam_today, make_fake_get_connection


def _client(app_module):
    app_module.app.testing = True
    return app_module.app.test_client()


def _forecast_row(day, **overrides):
    payload = {
        "day": day,
        "mintemperature": "18",
        "maxtemperature": "28",
        "rainChance": 40,
        "sunChance": 60,
        "weatherdescription": "Half bewolkt",
        "iconurl": "https://cdn.buienradar.nl/…/b.png",
    }
    payload.update(overrides)
    return {"payload": payload, "issued_at": day}


# --- GET /weather/forecast ---

def test_forecast_returns_five_days_with_weekday_names(app_module, monkeypatch):
    # Dates are relative to today: the endpoint filters out past days, so a
    # hardcoded date would quietly start failing the day after it was written.
    from datetime import date, timedelta

    today = amsterdam_today()
    rows = [_forecast_row((today + timedelta(days=i)).isoformat() + "T00:00:00") for i in range(5)]
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection(script=[rows]))

    resp = _client(app_module).get("/weather/forecast")

    assert resp.status_code == 200
    body = resp.get_json()
    assert body["count"] == 5
    first = body["days"][0]
    assert first["date"] == today.isoformat()
    assert first["weekday"] == app_module.WEEKDAYS_NL[today.weekday()]
    assert first["max_temperature"] == "28"
    assert first["rain_chance"] == 40


def test_forecast_empty_table_returns_empty_list_with_200(app_module, monkeypatch):
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection(script=[[]]))

    resp = _client(app_module).get("/weather/forecast")

    assert resp.status_code == 200
    assert resp.get_json() == {"days": [], "count": 0}


def test_forecast_drops_days_that_have_already_passed(app_module, monkeypatch):
    """
    Regression: forecast ids are keyed on the date, so yesterday's row is never
    overwritten by a sync and lingers in the table. If it survived into the list,
    index 0 would be yesterday and every offset would shift — "morgen" would
    answer with today's weather (which is exactly what happened in production).
    """
    from datetime import date, timedelta

    today = amsterdam_today()
    rows = [
        _forecast_row((today - timedelta(days=1)).isoformat() + "T00:00:00"),
        _forecast_row(today.isoformat() + "T00:00:00"),
        _forecast_row((today + timedelta(days=1)).isoformat() + "T00:00:00"),
    ]
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection(script=[rows]))

    body = _client(app_module).get("/weather/forecast").get_json()

    assert body["count"] == 2
    assert body["days"][0]["date"] == today.isoformat()


def test_tomorrow_query_uses_the_day_after_today(app_module, monkeypatch):
    """The chat's 'morgen' offset must land on tomorrow even with a stale row present."""
    from datetime import date, timedelta

    today = amsterdam_today()
    tomorrow = today + timedelta(days=1)
    rows = [
        _forecast_row((today - timedelta(days=1)).isoformat() + "T00:00:00", rainChance=10),
        _forecast_row(today.isoformat() + "T00:00:00", rainChance=20),
        _forecast_row(tomorrow.isoformat() + "T00:00:00", rainChance=90),
    ]
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection(script=[rows]))
    monkeypatch.setattr(app_module, "_geocode_city_nl", lambda city: None)

    result = app_module.handle_location_forecast_query("wat is het weer morgen in Drunen?", "Drunen")

    assert tomorrow.isoformat() in result["answer"]
    assert "90" in result["answer"]


def test_forecast_skips_rows_without_a_day_field(app_module, monkeypatch):
    # Relative, not a fixed date: past days are filtered out, so a hardcoded one
    # passes until the day it doesn't.
    from datetime import date

    today = amsterdam_today()
    rows = [
        {"payload": {"weatherdescription": "x"}, "issued_at": None},
        _forecast_row(today.isoformat() + "T00:00:00"),
    ]
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection(script=[rows]))

    body = _client(app_module).get("/weather/forecast").get_json()

    assert body["count"] == 1
    assert body["days"][0]["weekday"] == app_module.WEEKDAYS_NL[today.weekday()]


# --- GET /weather/stations ---

def test_stations_passes_through_rich_measurement_fields(app_module, monkeypatch):
    row = {
        "location": "Meetstation Gilze Rijen",
        "issued_at": "2026-08-15T14:20:00",
        "payload": {
            "lat": 51.57, "lon": 4.93,
            "temperature": 21.5, "feeltemperature": 20.1,
            "weatherdescription": "Half bewolkt",
            "windspeed": 3.0, "windgust": 5.5, "winddirection": "ZW", "windforce": 2,
            "humidity": 60, "visibility": 15000, "pressure": 1018.2,
            "barometer_name": "Stable", "groundtemperature": 19.0, "irradiance": 400,
        },
    }
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection(script=[[row]]))

    body = _client(app_module).get("/weather/stations").get_json()

    station = body["stations"][0]
    assert station["feeltemperature"] == 20.1
    assert station["visibility"] == 15000
    assert station["pressure"] == 1018.2
    assert station["groundtemperature"] == 19.0
    assert station["observed_at"] == "2026-08-15T14:20:00"


def test_stations_handles_offshore_platform_without_temperature(app_module, monkeypatch):
    """Regression: sea platforms report no air temperature — must not crash or be dropped."""
    row = {
        "location": "Meetstation Zeeplatform F-3",
        "issued_at": "2026-08-15T14:20:00",
        "payload": {"lat": 54.85, "lon": 4.7, "temperature": None, "windspeed": 9.0},
    }
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection(script=[[row]]))

    body = _client(app_module).get("/weather/stations").get_json()

    assert body["count"] == 1
    assert body["stations"][0]["temperature"] is None
    assert body["stations"][0]["windspeed"] == 9.0


def test_stations_excludes_rows_without_coordinates(app_module, monkeypatch):
    rows = [
        {"location": "Nederland", "issued_at": "2026-08-15T00:00:00", "payload": {"day": "2026-08-15T00:00:00"}},
        {"location": "Meetstation Volkel", "issued_at": "2026-08-15T14:20:00",
         "payload": {"lat": 51.65, "lon": 5.7, "temperature": 22.0}},
    ]
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection(script=[rows]))

    body = _client(app_module).get("/weather/stations").get_json()

    assert [s["location"] for s in body["stations"]] == ["Meetstation Volkel"]


# --- provenance on /weather/query ---

def test_coordinate_resolution_always_reports_a_distance(app_module, monkeypatch):
    """
    Resolving by coordinates means the distance is always known, so provenance can
    state it. (The name-match fallback, used only when geocoding is unreachable,
    reports None rather than inventing one — see test_location_handlers.py.)
    """
    monkeypatch.setattr(app_module, "_geocode_city_nl",
                        lambda city: {"lat": 51.57, "lon": 4.93, "display_name": "Gilze"})
    monkeypatch.setattr(app_module, "_nearest_station", lambda lat, lon: {
        "location": "Meetstation Gilze Rijen", "distance_km": 0.4,
        "observed_at": "2026-08-15T14:20:00", "temperature": 21.5,
        "condition": "Half bewolkt", "windspeed": 3.0, "humidity": 60,
    })

    result = app_module.handle_location_query("Gilze Rijen")

    assert result["provenance"]["station"] == "Meetstation Gilze Rijen"
    assert result["provenance"]["distance_km"] == 0.4
    assert result["provenance"]["observed_at"] == "2026-08-15T14:20:00"


def test_nearest_station_fallback_reports_distance(app_module, monkeypatch):
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection(script=[[]]))
    monkeypatch.setattr(app_module, "_geocode_city_nl",
                        lambda city: {"lat": 51.71, "lon": 4.96, "display_name": "Veen"})
    monkeypatch.setattr(app_module, "_nearest_station", lambda lat, lon: {
        "location": "Meetstation Herwijnen", "distance_km": 10.6,
        "observed_at": "2026-08-15T14:20:00", "temperature": 18.9,
        "condition": "Zwaar bewolkt", "windspeed": 2.5, "humidity": 88,
    })

    result = app_module.handle_location_query("Veen")

    assert result["provenance"]["station"] == "Meetstation Herwijnen"
    assert result["provenance"]["distance_km"] == 10.6


def test_query_endpoint_exposes_provenance(app_module, monkeypatch):
    monkeypatch.setattr(app_module, "handle_location_query", lambda name, coords=None: {
        "answer": "Het weer in Meetstation Herwijnen: Temperatuur: 18.9°C.",
        "route": "location_sql",
        "stations": [{"location": "Meetstation Herwijnen"}],
        "provenance": {"station": "Meetstation Herwijnen", "distance_km": 10.6,
                       "observed_at": "2026-08-15T14:20:00", "route": "location_sql"},
    })

    body = _client(app_module).post("/weather/query", json={"query": "wat is het weer in Veen?"}).get_json()

    assert body["provenance"]["station"] == "Meetstation Herwijnen"
    assert body["provenance"]["distance_km"] == 10.6


# --- similarity score moved out of the prose ---

def test_synthesized_answer_no_longer_contains_match_percentage(app_module):
    results = [{
        "location": "Meetstation Rotterdam",
        "narrative_text": "Zwaar bewolkt, 21 graden.",
        "similarity_score": 0.87,
    }]

    answer = app_module.synthesize_weather_answer("hoe is het weer?", results)

    assert "Match" not in answer
    assert "87" not in answer
    # …but the score is still available to the UI for the "Bronnen" list.
    assert results[0]["similarity_score"] == 0.87
