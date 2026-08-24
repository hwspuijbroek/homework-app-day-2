"""
Tests for GET /weather/local-forecast — the per-coordinate forecast.

This is the one place the app reads from an *undocumented* Buienradar endpoint,
so the contract that matters most is the failure path: it must degrade to a 503
that the UI can fall back from, never a 500 and never a stored side effect.
"""

import pytest

from weather_client import WeatherClient


def _client(app_module):
    app_module.app.testing = True
    return app_module.app.test_client()


# --- endpoint validation ---

def test_missing_coordinates_returns_400(app_module):
    assert _client(app_module).get("/weather/local-forecast").status_code == 400


def test_non_numeric_coordinates_return_400(app_module):
    assert _client(app_module).get("/weather/local-forecast?lat=hier&lon=daar").status_code == 400


@pytest.mark.parametrize("lat,lon", [(48.86, 2.35), (0, 0), (52.0, 12.0)])
def test_coordinates_outside_the_netherlands_are_rejected(app_module, lat, lon):
    """The source only covers the Low Countries; asking outside it is a client error."""
    resp = _client(app_module).get(f"/weather/local-forecast?lat={lat}&lon={lon}")
    assert resp.status_code == 400


def test_upstream_failure_degrades_to_503_not_500(app_module, monkeypatch):
    """
    The UI falls back to the national outlook on a non-200. A 500 would read as
    "our app is broken" when the real story is "an undocumented third-party
    endpoint moved".
    """
    def _boom(self, lat, lon, hours=24, days=5):
        raise RuntimeError("upstream gone")

    monkeypatch.setattr(WeatherClient, "fetch_local_forecast", _boom)

    resp = _client(app_module).get("/weather/local-forecast?lat=51.75&lon=5.10")

    assert resp.status_code == 503


def test_hours_and_days_are_clamped(app_module, monkeypatch):
    seen = {}

    def _fake(self, lat, lon, hours=24, days=5):
        seen.update(hours=hours, days=days)
        return {"location": {}, "hours": [], "days": []}

    monkeypatch.setattr(WeatherClient, "fetch_local_forecast", _fake)

    _client(app_module).get("/weather/local-forecast?lat=51.75&lon=5.10&hours=999&days=999")
    assert seen == {"hours": 48, "days": 14}

    _client(app_module).get("/weather/local-forecast?lat=51.75&lon=5.10&hours=0&days=0")
    assert seen == {"hours": 1, "days": 1}

    _client(app_module).get("/weather/local-forecast?lat=51.75&lon=5.10&hours=nogal&days=veel")
    assert seen == {"hours": 24, "days": 5}


def test_successful_response_is_passed_through(app_module, monkeypatch):
    payload = {
        "location": {"lat": 51.74, "lon": 5.09},
        "hours": [{"time": "2026-08-15T14:00:00", "temperature": 24.0}],
        "days": [{"date": "2026-08-15", "min_temperature": 19.6, "max_temperature": 24.4}],
    }
    monkeypatch.setattr(WeatherClient, "fetch_local_forecast", lambda self, lat, lon, **kw: payload)

    body = _client(app_module).get("/weather/local-forecast?lat=51.75&lon=5.10").get_json()

    assert body["location"]["lat"] == 51.74
    assert body["hours"][0]["temperature"] == 24.0


# --- the client's parsing of the upstream shape ---

def _stub_upstream(monkeypatch, payload):
    import requests

    class _FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return payload

    monkeypatch.setattr(requests, "get", lambda url, params=None, timeout=None: _FakeResponse())


def test_client_flattens_hours_across_day_boundaries(monkeypatch):
    """
    Hours are nested per day upstream. "The next 24 hours" has to cross midnight,
    so they are flattened rather than read from today only.
    """
    _stub_upstream(monkeypatch, {
        "location": {"lat": 51.74, "lon": 5.09},
        "days": [
            {"date": "2026-08-15T00:00:00", "mintemperature": 19, "maxtemperature": 24,
             "hours": [{"datetime": "2026-08-15T23:00:00", "temperature": 20.0, "iconcode": "c"}]},
            {"date": "2026-08-16T00:00:00", "mintemperature": 17, "maxtemperature": 25,
             "hours": [{"datetime": "2026-08-16T00:00:00", "temperature": 19.0, "iconcode": "cc"}]},
        ],
    })

    result = WeatherClient().fetch_local_forecast(51.75, 5.10, hours=5, days=2)

    assert [h["time"] for h in result["hours"]] == ["2026-08-15T23:00:00", "2026-08-16T00:00:00"]
    assert result["days"][1]["max_temperature"] == 25


def test_client_rebuilds_icon_urls_from_bare_condition_codes(monkeypatch):
    """
    The forecast endpoint returns a bare letter where the open feed returns a URL.
    The frontend derives its glyph from the filename, so give it the same shape.
    """
    _stub_upstream(monkeypatch, {
        "location": {},
        "days": [{"date": "2026-08-15T00:00:00", "iconcode": "f",
                  "hours": [{"datetime": "2026-08-15T14:00:00", "iconcode": "bb"}]}],
    })

    result = WeatherClient().fetch_local_forecast(51.75, 5.10)

    assert result["days"][0]["icon_url"].endswith("/f.png")
    assert result["hours"][0]["icon_url"].endswith("/bb.png")


def test_todays_partial_range_is_flagged(monkeypatch):
    """
    Late in the day the endpoint's day[0] min/max covers only the hours that are
    left — 20.7/21.2 at 19:30 where the full day was 19.6/24.4. Presenting that as
    "today's forecast" is wrong, so it is flagged for the UI to label.
    """
    _stub_upstream(monkeypatch, {
        "location": {},
        "days": [
            {"date": "2026-08-15T00:00:00", "mintemperature": 20.7, "maxtemperature": 21.2,
             "hours": [{"datetime": "2026-08-15T22:00:00"}, {"datetime": "2026-08-15T23:00:00"}]},
            {"date": "2026-08-16T00:00:00", "mintemperature": 16.8, "maxtemperature": 24.2,
             "hours": [{"datetime": f"2026-08-16T{h:02d}:00:00"} for h in range(24)]},
        ],
    })

    days = WeatherClient().fetch_local_forecast(51.75, 5.10, hours=48, days=2)["days"]

    assert days[0]["is_partial"] is True
    assert days[1]["is_partial"] is False


def test_a_full_first_day_is_not_flagged_as_partial(monkeypatch):
    _stub_upstream(monkeypatch, {
        "location": {},
        "days": [{"date": "2026-08-16T00:00:00", "mintemperature": 16, "maxtemperature": 24,
                  "hours": [{"datetime": f"2026-08-16T{h:02d}:00:00"} for h in range(24)]}],
    })

    assert WeatherClient().fetch_local_forecast(51.75, 5.10, hours=48)["days"][0]["is_partial"] is False


def test_description_is_derived_from_the_condition_code(monkeypatch):
    """
    The endpoint ships no text description, so the daily icon had an empty
    aria-label. Derive one from the code instead.
    """
    _stub_upstream(monkeypatch, {
        "location": {},
        "days": [{"date": "2026-08-15T00:00:00", "iconcode": "c", "hours": []}],
    })

    description = WeatherClient().fetch_local_forecast(51.75, 5.10)["days"][0]["description"]

    assert "bewolkt" in description.lower()


def test_night_code_still_yields_a_description(monkeypatch):
    _stub_upstream(monkeypatch, {
        "location": {},
        "days": [{"date": "2026-08-15T00:00:00", "iconcode": "cc", "hours": []}],
    })

    assert WeatherClient().fetch_local_forecast(51.75, 5.10)["days"][0]["description"] != ""


def test_client_handles_a_response_with_no_days(monkeypatch):
    _stub_upstream(monkeypatch, {"location": {}})

    result = WeatherClient().fetch_local_forecast(51.75, 5.10)

    assert result["hours"] == []
    assert result["days"] == []


def test_icon_url_from_code_is_empty_for_a_missing_code():
    assert WeatherClient._icon_url_from_code(None) == ""
    assert WeatherClient._icon_url_from_code("") == ""
