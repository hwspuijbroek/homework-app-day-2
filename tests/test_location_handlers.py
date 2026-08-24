"""
Tests for handle_location_query / handle_location_forecast_query in app.py,
using a scripted fake DB connection (see tests/conftest.py) instead of a live
Lakebase instance.

test_location_query_falls_back_to_nearest_station_when_no_direct_match and
test_location_query_returns_none_for_empty_row are direct regression tests
for the "Drunen" bug: a location that isn't itself a Buienradar station name
must resolve via geocode+nearest-station, and a matched row with no usable
fields must never produce the old bare "Het weer in X:" answer again.
"""

from tests.conftest import amsterdam_today, make_fake_get_connection


def test_station_in_the_place_itself_drops_the_nearby_hedge(app_module, monkeypatch):
    """
    A place is resolved to coordinates and then to the nearest station. When that
    station sits in the place itself, hedging with "in de buurt van … (0,4 km)"
    is noise.
    """
    monkeypatch.setattr(app_module, "_geocode_city_nl",
                        lambda city: {"lat": 51.57, "lon": 4.93, "display_name": "Gilze"})
    monkeypatch.setattr(app_module, "_nearest_station", lambda lat, lon: {
        "location": "Meetstation Gilze Rijen", "distance_km": 0.4,
        "observed_at": "2026-08-14T12:00:00", "temperature": 21.5,
        "condition": "Half bewolkt", "windspeed": 3.0, "humidity": 60,
    })

    result = app_module.handle_location_query("Gilze Rijen")

    assert result["route"] == "location_sql"
    assert result["answer"].startswith("Het weer in Meetstation Gilze Rijen")
    assert "in de buurt van" not in result["answer"].lower()
    assert "21.5" in result["answer"]


def test_distant_station_is_reported_as_nearby_with_its_distance(app_module, monkeypatch):
    monkeypatch.setattr(app_module, "_geocode_city_nl",
                        lambda city: {"lat": 51.75, "lon": 5.10, "display_name": "Wijk en Aalburg"})
    monkeypatch.setattr(app_module, "_nearest_station", lambda lat, lon: {
        "location": "Meetstation Herwijnen", "distance_km": 13.8,
        "observed_at": "2026-08-15T08:50:00", "temperature": 20.1,
        "condition": "Zwaar bewolkt", "windspeed": 2.6, "humidity": 77,
    })

    result = app_module.handle_location_query("Wijk en Aalburg")

    assert "In de buurt van Wijk en Aalburg" in result["answer"]
    assert "13.8 km" in result["answer"]


def test_name_matching_is_only_a_fallback_when_geocoding_is_unreachable(app_module, monkeypatch):
    """
    Coordinates are the primary resolution path; the station-name match survives
    only so the app still answers when the geocoder is down.
    """
    row = {
        "location": "Meetstation Gilze Rijen",
        "payload": {"temperature": 21.5, "weatherdescription": "Half bewolkt",
                    "windspeed": 3.0, "humidity": 60},
        "issued_at": "2026-08-14T12:00:00",
    }
    monkeypatch.setattr(app_module, "_geocode_city_nl", lambda city: None)
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection(script=[[row]]))

    result = app_module.handle_location_query("Gilze Rijen")

    assert result["answer"].startswith("Het weer in Meetstation Gilze Rijen")
    assert result["provenance"]["distance_km"] is None


def test_location_query_returns_none_for_empty_row(app_module, monkeypatch):
    """
    Regression test for the original bug: a matched row whose payload has none
    of the expected fields (e.g. a stale/incompatible schema) must fall back
    instead of answering with a bare "Het weer in X:" bubble.
    """
    row = {
        "location": "Drunen",
        "payload": {"current": {"temp": 303.27}},  # old OpenWeatherMap-shaped payload
        "issued_at": "2026-08-13T19:00:00",
    }
    # First call: the ILIKE match (returns the useless row). Second call: the
    # nearest-station fallback query (no stations available in this test).
    fake_get_connection = make_fake_get_connection(script=[[row], []])
    monkeypatch.setattr(app_module, "get_connection", fake_get_connection)
    monkeypatch.setattr(app_module, "_geocode_city_nl", lambda city: None)

    result = app_module.handle_location_query("Drunen")

    assert result is None


def test_location_query_falls_back_to_nearest_station_when_no_direct_match(app_module, monkeypatch):
    # First call: ILIKE match finds nothing at all.
    fake_get_connection = make_fake_get_connection(script=[[]])
    monkeypatch.setattr(app_module, "get_connection", fake_get_connection)
    monkeypatch.setattr(
        app_module, "_geocode_city_nl",
        lambda city: {"lat": 51.69, "lon": 5.13, "display_name": "Drunen, Noord-Brabant, Nederland"},
    )
    monkeypatch.setattr(
        app_module, "_nearest_station",
        lambda lat, lon: {
            "location": "Meetstation Gilze Rijen",
            "distance_km": 8.4,
            "temperature": 19.0,
            "condition": "Onbewolkt",
            "windspeed": 2.0,
            "humidity": 55,
        },
    )

    result = app_module.handle_location_query("Drunen")

    assert result is not None
    assert "Drunen" in result["answer"]
    assert "Meetstation Gilze Rijen" in result["answer"]
    assert "19.0" in result["answer"]


def test_location_query_does_not_match_substring_inside_unrelated_station(app_module, monkeypatch):
    """
    Regression test for "Veen" (a village in Noord-Brabant) matching "Meetstation
    Hoogeveen" (a real, unrelated station in Drenthe, ~280km away) via a plain
    substring ILIKE. "veen" is not a whole word inside "Hoogeveen", so the
    word-boundary match must reject it and fall back to geocode+nearest-station
    instead of confidently answering with Hoogeveen's real (but wrong) data.
    """
    hoogeveen_row = {
        "location": "Meetstation Hoogeveen",
        "payload": {
            "temperature": 16.8,
            "weatherdescription": "Zwaar bewolkt",
            "windspeed": 1.8,
            "humidity": 99.0,
        },
        "issued_at": "2026-08-15T12:00:00",
    }
    # First call: the station candidate list (only Hoogeveen exists). Second call:
    # the nearest-station fallback query.
    fake_get_connection = make_fake_get_connection(script=[[hoogeveen_row], []])
    monkeypatch.setattr(app_module, "get_connection", fake_get_connection)
    monkeypatch.setattr(
        app_module, "_geocode_city_nl",
        lambda city: {"lat": 51.71, "lon": 4.96, "display_name": "Veen, Noord-Brabant, Nederland"},
    )
    monkeypatch.setattr(
        app_module, "_nearest_station",
        lambda lat, lon: {
            "location": "Meetstation Gilze Rijen",
            "distance_km": 12.0,
            "temperature": 22.0,
            "condition": "Onbewolkt",
            "windspeed": 2.0,
            "humidity": 50,
        },
    )

    result = app_module.handle_location_query("Veen")

    assert result is not None
    assert "Hoogeveen" not in result["answer"]
    assert "Meetstation Gilze Rijen" in result["answer"]


def test_location_query_returns_none_when_geocode_fails(app_module, monkeypatch):
    fake_get_connection = make_fake_get_connection(script=[[]])
    monkeypatch.setattr(app_module, "get_connection", fake_get_connection)
    monkeypatch.setattr(app_module, "_geocode_city_nl", lambda city: None)

    assert app_module.handle_location_query("Onbestaanddorp") is None


def _forecast_day_row(day, **overrides):
    payload = {
        "day": day,
        "mintemperature": "18",
        "maxtemperature": "28",
        "rainChance": 40,
        "weatherdescription": "Half bewolkt",
    }
    payload.update(overrides)
    return {"payload": payload, "issued_at": day}


def test_location_forecast_query_picks_tomorrow(app_module, monkeypatch):
    # Relative dates: past forecast days are filtered out, so fixed dates would
    # rot into failures overnight.
    from datetime import date, timedelta

    today = amsterdam_today()
    tomorrow = today + timedelta(days=1)
    days = [
        _forecast_day_row(today.isoformat() + "T00:00:00"),
        _forecast_day_row(tomorrow.isoformat() + "T00:00:00", rainChance=90),
    ]
    # First call: the forecast_daily rows. Second call: nearest-station context lookup.
    fake_get_connection = make_fake_get_connection(script=[days, []])
    monkeypatch.setattr(app_module, "get_connection", fake_get_connection)
    monkeypatch.setattr(app_module, "_geocode_city_nl", lambda city: None)

    result = app_module.handle_location_forecast_query("wat is het weer in Drunen morgen?", "Drunen")

    assert result["route"] == "location_forecast"
    assert app_module.WEEKDAYS_NL[tomorrow.weekday()] in result["answer"]
    assert "90" in result["answer"]


def test_forecast_prefers_the_per_location_source_when_coordinates_are_known(app_module, monkeypatch):
    """
    Asking about a place should answer for that place. The national outlook is the
    fallback, not the default, now that a per-coordinate forecast exists.
    """
    from datetime import date, timedelta
    from weather_client import WeatherClient

    tomorrow = amsterdam_today() + timedelta(days=1)
    monkeypatch.setattr(WeatherClient, "fetch_local_forecast", lambda self, lat, lon, **kw: {
        "location": {"lat": lat, "lon": lon},
        "hours": [],
        "days": [{"date": tomorrow.isoformat(), "min_temperature": 16.8, "max_temperature": 24.2,
                  "rain_chance": 30, "description": "Half bewolkt", "is_partial": False}],
    })
    monkeypatch.setattr(app_module, "_nearest_station", lambda lat, lon: None)

    result = app_module.handle_location_forecast_query(
        "wat wordt het morgen?", "Wijk en Aalburg", coords=(51.75, 5.10), day="morgen")

    assert "Wijk en Aalburg" in result["answer"]
    assert "16.8" in result["answer"] and "24.2" in result["answer"]
    assert result["provenance"]["forecast_scope"] == "local"


def test_forecast_falls_back_to_the_national_outlook_when_the_local_source_fails(app_module, monkeypatch):
    from datetime import date, timedelta
    from weather_client import WeatherClient

    def _boom(self, lat, lon, **kw):
        raise RuntimeError("upstream gone")

    monkeypatch.setattr(WeatherClient, "fetch_local_forecast", _boom)

    today = amsterdam_today()
    days = [_forecast_day_row((today + timedelta(days=i)).isoformat() + "T00:00:00", rainChance=40)
            for i in range(3)]
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection(script=[days]))
    monkeypatch.setattr(app_module, "_nearest_station", lambda lat, lon: None)

    result = app_module.handle_location_forecast_query(
        "wat wordt het morgen?", "Wijk en Aalburg", coords=(51.75, 5.10), day="morgen")

    assert result["provenance"]["forecast_scope"] == "national"
    assert "Nederland" in result["answer"]


def test_forecast_resolves_by_date_not_list_position(app_module, monkeypatch):
    """
    Indexing assumed entry 0 is always today. If the source ever drops the current
    day, every answer would silently shift by 24 hours.
    """
    from datetime import date, timedelta
    from weather_client import WeatherClient

    tomorrow = amsterdam_today() + timedelta(days=1)
    # Deliberately omit today: the list starts at tomorrow.
    monkeypatch.setattr(WeatherClient, "fetch_local_forecast", lambda self, lat, lon, **kw: {
        "location": {}, "hours": [],
        "days": [
            {"date": tomorrow.isoformat(), "min_temperature": 16, "max_temperature": 24,
             "rain_chance": 30, "description": "Half bewolkt", "is_partial": False},
            {"date": (tomorrow + timedelta(days=1)).isoformat(), "min_temperature": 15,
             "max_temperature": 22, "rain_chance": 80, "description": "Regen", "is_partial": False},
        ],
    })
    monkeypatch.setattr(app_module, "_nearest_station", lambda lat, lon: None)

    result = app_module.handle_location_forecast_query(
        "wat wordt het morgen?", "Veen", coords=(51.75, 5.10), day="morgen")

    assert tomorrow.isoformat() in result["answer"]
    assert "Half bewolkt" in result["answer"]


def test_location_forecast_query_handles_no_synced_data(app_module, monkeypatch):
    fake_get_connection = make_fake_get_connection(script=[[]])
    monkeypatch.setattr(app_module, "get_connection", fake_get_connection)

    result = app_module.handle_location_forecast_query("wat is het weer in Drunen morgen?", "Drunen")

    assert result["route"] == "location_forecast"
    assert result["stations"] == []
    assert "nog geen" in result["answer"].lower() or "probeer" in result["answer"].lower()


def test_location_forecast_query_weekend_with_no_weekend_day_in_range(app_module, monkeypatch):
    # Anchor on the next Monday so the window is always Mon-Fri (no weekend in
    # range) *and* always in the future, whatever day the suite runs on.
    from datetime import date, timedelta

    today = amsterdam_today()
    next_monday = today + timedelta(days=(7 - today.weekday()) % 7 or 7)
    days = [_forecast_day_row((next_monday + timedelta(days=i)).isoformat() + "T00:00:00") for i in range(5)]
    fake_get_connection = make_fake_get_connection(script=[days])
    monkeypatch.setattr(app_module, "get_connection", fake_get_connection)

    result = app_module.handle_location_forecast_query("wat is het weer in Drunen dit weekend?", "Drunen")

    # Assert the behaviour — it declines rather than picking a nearby weekday —
    # not the exact wording, which is copy and will change.
    assert result["route"] == "location_forecast"
    assert result["stations"] == []
    assert not any(day in result["answer"].lower() for day in app_module.WEEKDAYS_NL)
