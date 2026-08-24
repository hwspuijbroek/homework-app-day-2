"""
Domain-level tests: the geospatial primitive, Buienradar's condition codes, and
the nationwide condition queries.

These had no coverage at all, despite `haversine_km` being the thing every
"nearest station" answer rests on and the condition codes being what the user
sees as a weather glyph.
"""

import json

import pytest

from app import haversine_km, handle_condition_query
from weather_client import CONDITION_CODES, WeatherClient
from tests.conftest import make_fake_get_connection


# --- haversine ---

def test_haversine_known_distance_de_bilt_to_schiphol():
    """De Bilt (52.10, 5.18) to Schiphol (52.30, 4.77) is roughly 35 km."""
    km = haversine_km(52.10, 5.18, 52.30, 4.77)
    assert 30 < km < 40


def test_haversine_is_zero_for_the_same_point():
    assert haversine_km(52.10, 5.18, 52.10, 5.18) == pytest.approx(0.0, abs=1e-9)


def test_haversine_is_symmetric():
    a = haversine_km(53.22, 6.57, 50.85, 5.69)   # Groningen → Maastricht
    b = haversine_km(50.85, 5.69, 53.22, 6.57)
    assert a == pytest.approx(b)


def test_haversine_spans_the_country_plausibly():
    """Groningen to Maastricht is about 265 km as the crow flies."""
    km = haversine_km(53.22, 6.57, 50.85, 5.69)
    assert 250 < km < 285


# --- Buienradar condition codes ---

def test_condition_code_maps_icon_filename_to_a_category():
    client = WeatherClient()
    category, detailed, description = client._get_condition_category(
        "https://cdn.buienradar.nl/resources/images/icons/weather/30x30/c.png"
    )
    assert category == "cloudy"
    assert "bewolkt" in description.lower()


def test_condition_code_handles_a_missing_icon_url():
    client = WeatherClient()
    assert client._get_condition_category("")[0] == "unknown"
    assert client._get_condition_category(None)[0] == "unknown"


def test_condition_code_unknown_letter_does_not_raise():
    client = WeatherClient()
    assert client._get_condition_category(".../30x30/zz.png")[0] == "unknown"


def test_every_condition_code_has_a_frontend_emoji():
    """
    The map and the forecast strip render a glyph derived from the same icon
    letter. A code present server-side but missing from the frontend map would
    silently fall back to a thermometer.
    """
    import re

    html = open("templates/index.html", encoding="utf-8").read()
    block = re.search(r"const CONDITION_EMOJI = \{(.*?)\};", html, re.S)
    assert block, "CONDITION_EMOJI block not found in index.html"

    mapped = set(re.findall(r"(\w+):\s*'", block.group(1)))
    missing = set(CONDITION_CODES) - mapped
    assert not missing, f"condition codes with no emoji: {sorted(missing)}"


def test_fog_codes_are_not_rendered_as_sunshine():
    """Regression: 'd' is a fog code but was mapped to a sun-behind-cloud glyph."""
    import re

    html = open("templates/index.html", encoding="utf-8").read()
    block = re.search(r"const CONDITION_EMOJI = \{(.*?)\};", html, re.S).group(1)

    for code in ("d", "n"):
        assert CONDITION_CODES[code][0] == "fog"
        emoji = re.search(rf"\b{code}:\s*'([^']+)'", block).group(1)
        assert emoji == "🌫️", f"code {code} is fog but renders as {emoji}"


# --- nationwide condition queries ---

def _station_row(location, description, temperature):
    return {
        "location": location,
        "issued_at": "2026-08-15T14:20:00",
        "payload": {"weatherdescription": description, "temperature": temperature},
    }


def test_rain_query_lists_the_stations_reporting_rain(app_module, monkeypatch):
    rows = [
        _station_row("Meetstation Berkhout", "Zwaar bewolkt en regen", 17.0),
        _station_row("Meetstation Lelystad", "Zwaar bewolkt en regen", 17.5),
    ]
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection(script=[rows]))

    result = handle_condition_query("waar regent het?")

    # The prose drops the "Meetstation " prefix — that belongs in the provenance
    # line, not in a sentence about where it is raining.
    assert "Berkhout" in result["answer"]
    assert "Meetstation Berkhout" not in result["answer"]
    assert result["route"] == "condition_sql"
    assert len(result["stations"]) == 2


def test_rain_query_says_so_when_it_is_dry_everywhere(app_module, monkeypatch):
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection(script=[[]]))

    result = handle_condition_query("waar regent het?")

    assert "nergens" in result["answer"].lower()
    assert result["stations"] == []


def test_warmest_query_picks_the_highest_temperature(app_module, monkeypatch):
    rows = [
        _station_row("Meetstation Maastricht", "Onbewolkt", 26.4),
        _station_row("Meetstation Groningen", "Bewolkt", 19.1),
    ]
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection(script=[rows]))

    result = handle_condition_query("waar is het het warmst?")

    assert "Maastricht" in result["answer"]
    assert "26.4" in result["answer"]


def test_warmest_query_includes_a_station_reading_exactly_zero(app_module, monkeypatch):
    """
    Regression: `if temp:` dropped a station reading 0.0 °C from the comparison,
    so on a freezing day the coldest station silently vanished from the set.
    """
    rows = [
        _station_row("Meetstation Nulgraden", "Sneeuw", 0.0),
        _station_row("Meetstation Warm", "Bewolkt", 1.5),
    ]
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection(script=[rows]))

    result = handle_condition_query("waar is het het warmst?")

    # Both stations must be in the comparison; the 1.5 °C one wins.
    assert "Meetstation Warm" in result["answer"]


def test_nearest_station_skips_one_that_measures_no_temperature(app_module, monkeypatch):
    """
    Five of the ~40 stations (a dike, a harbour, offshore platforms) report no air
    temperature. Picking one just because it is a kilometre closer hands the user
    a reading with no temperature in it while a complete station sits nearby.
    """
    rows = [
        {"location": "Meetstation Rotterdam Geulhaven", "issued_at": "2026-08-15T12:30:00",
         "payload": {"lat": 51.91, "lon": 4.40, "temperature": None, "windspeed": 6.0}},
        {"location": "Meetstation Rotterdam", "issued_at": "2026-08-15T12:30:00",
         "payload": {"lat": 51.95, "lon": 4.45, "temperature": 21.3,
                     "weatherdescription": "Bewolkt", "windspeed": 3.0}},
    ]
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection(script=[rows]))

    nearest = app_module._nearest_station(51.91, 4.40)

    assert nearest["location"] == "Meetstation Rotterdam"
    assert nearest["temperature"] == 21.3


def test_nearest_station_falls_back_when_nothing_reports_temperature(app_module, monkeypatch):
    """A partial reading still beats no answer at all."""
    rows = [
        {"location": "Meetstation Texelhors", "issued_at": "2026-08-15T12:30:00",
         "payload": {"lat": 53.01, "lon": 4.72, "temperature": None, "windspeed": 9.0}},
    ]
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection(script=[rows]))

    nearest = app_module._nearest_station(53.0, 4.7)

    assert nearest["location"] == "Meetstation Texelhors"
    assert nearest["temperature"] is None


@pytest.mark.parametrize("query", [
    "waar regent het?",
    "valt er ergens in het land neerslag?",
    "zijn er ergens buien?",
])
def test_rain_question_is_recognised_however_it_is_phrased(app_module, monkeypatch, query):
    """
    Regression: the handler re-checked for the word "regen" after the classifier
    had already decided this was a nationwide condition question, so a correctly
    classified "valt er ergens neerslag?" still fell through to vector search.
    """
    rows = [_station_row("Meetstation Berkhout", "Zwaar bewolkt en regen", 17.0)]
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection(script=[rows]))

    result = handle_condition_query(query)

    assert result is not None, f"not recognised as a rain question: {query}"
    assert "Berkhout" in result["answer"]


def test_coldest_query_picks_the_lowest_temperature(app_module, monkeypatch):
    """
    Only rain and warmth had SQL branches, so "waar is het het koudst?" fell
    through to vector search and answered with a multi-day outlook text.
    """
    rows = [
        _station_row("Meetstation Maastricht", "Onbewolkt", 22.1),
        _station_row("Meetstation Hoogeveen", "Bewolkt", 15.6),
    ]
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection(script=[rows]))

    result = handle_condition_query("waar is het het koudst?")

    assert result["route"] == "condition_sql"
    assert "Hoogeveen" in result["answer"]
    assert "15.6" in result["answer"]
    assert "koudst" in result["answer"]


def test_warmest_and_coldest_do_not_get_confused(app_module, monkeypatch):
    rows = [
        _station_row("Meetstation Maastricht", "Onbewolkt", 22.1),
        _station_row("Meetstation Hoogeveen", "Bewolkt", 15.6),
    ]
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection(script=[rows, rows]))

    warm = handle_condition_query("waar is het het warmst?")
    assert "Maastricht" in warm["answer"]


def test_unhandled_condition_falls_through_to_retrieval(app_module, monkeypatch):
    """Only rain and warmth have SQL handlers; the rest must return None."""
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection(script=[[]]))

    assert handle_condition_query("waar is de meeste zon?") is None


# --- day words that contain other day words ---------------------------------

def _days_from(app_module, start, count=6):
    from datetime import timedelta
    return [{"date": (start + timedelta(days=i)).isoformat()} for i in range(count)]


@pytest.mark.parametrize("phrase,offset", [
    ("wordt het vanmorgen droog?", 0),      # 'vanmorgen' contains 'morgen'
    ("vanochtend nog regen?", 0),
    ("wat wordt het morgen?", 1),
    ("en overmorgen?", 2),
    ("hoe is het vandaag?", 0),
])
def test_vanmorgen_is_today_not_tomorrow(app_module, phrase, offset):
    """
    Substring-matching 'morgen' first answered "wordt het vanmorgen droog?" with
    tomorrow's forecast — ordinary Dutch for *this morning*, silently swapped.
    """
    from datetime import date, timedelta
    today = date(2026, 8, 16)
    result = app_module.resolve_target_date(phrase, _days_from(app_module, today), today)
    assert result == today + timedelta(days=offset)


def test_goedemorgen_names_no_day_at_all(app_module):
    """
    "goedemorgen" contains "morgen" but carries no word boundary, so it is a
    greeting, not a day. 'unresolved' is right: the caller then uses today.
    """
    from datetime import date
    today = date(2026, 8, 16)
    assert app_module.resolve_target_date(
        "goedemorgen, wat wordt het weer?", _days_from(app_module, today), today) == 'unresolved'


def test_a_weekday_name_that_is_today_means_today():
    """
    "zondag" asked on a Sunday meant *next* Sunday, while "het weekend" on the
    same day correctly meant today — the same user, two answers a week apart.
    """
    import app
    from datetime import date
    sunday = date(2026, 8, 16)
    assert sunday.weekday() == 6
    assert app.resolve_target_date("kan ik zondag gaan?", [], sunday) == sunday


def test_a_later_weekday_resolves_forward():
    import app
    from datetime import date
    monday = date(2026, 8, 17)
    assert monday.weekday() == 0
    assert app.resolve_target_date("en woensdag?", [], monday) == date(2026, 8, 19)


def test_every_condition_code_has_the_same_shape():
    """
    `_description_from_code` returns `mapping[2]`, so an entry added as a bare
    string indexes into the *text* instead of the tuple: code 'r' described the
    weather as "a" — the third character of "Zwaar" — on every day it appeared,
    and nothing complained.
    """
    from weather_client import CONDITION_CODES

    for code, mapping in CONDITION_CODES.items():
        assert isinstance(mapping, (list, tuple)), f"{code} is geen lijst"
        assert len(mapping) == 3, f"{code} heeft {len(mapping)} elementen"
        assert all(isinstance(part, str) and part for part in mapping), code


def test_a_condition_code_yields_a_sentence_not_a_letter():
    from weather_client import WeatherClient

    for code in ("r", "rr", "b", "q"):
        text = WeatherClient._description_from_code(code)
        assert len(text) > 3, f"{code} gaf {text!r}"


def test_an_unknown_code_yields_nothing_rather_than_a_guess():
    from weather_client import WeatherClient

    assert WeatherClient._description_from_code("zz") == ""
    assert WeatherClient._description_from_code(None) == ""


def test_the_rain_answer_carries_distance_and_measurement_time(app_module, monkeypatch):
    """
    "Het regent bij Meetstation Maastricht, op onbekende afstand van jouw
    locatie" — the app had both coordinates and could have worked the distance
    out. And "het regent" is a claim about now, so the reading's time belongs
    with it: it can be half an hour old.
    """
    from tests.conftest import make_fake_get_connection

    rows = [{
        "location": "Meetstation Maastricht",
        "payload": json.dumps({"weatherdescription": "Regen", "temperature": 17.0,
                               "lat": 50.91, "lon": 5.77}),
        "issued_at": "2026-08-18T19:30:00",
    }]
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection([rows]))

    result = app_module.handle_condition_query("waar regent het?", coords=(51.69, 5.14))

    assert "Maastricht" in result["answer"]
    assert "km" in result["answer"], "de afstand ontbreekt"
    assert "19:30" in result["answer"], "het meettijdstip ontbreekt"
    assert "Meetstation" not in result["answer"]
    station = result["stations"][0]
    assert station["distance_km"] and station["observed_at"] == "19:30"


def test_the_nearest_rain_is_named_first(app_module, monkeypatch):
    """"Waar regent het" is really "regent het bij mij"."""
    from tests.conftest import make_fake_get_connection

    rows = [
        {"location": "Meetstation Ver", "issued_at": "2026-08-18T19:30:00",
         "payload": json.dumps({"weatherdescription": "Regen", "lat": 53.2, "lon": 6.5})},
        {"location": "Meetstation Dichtbij", "issued_at": "2026-08-18T19:30:00",
         "payload": json.dumps({"weatherdescription": "Regen", "lat": 51.7, "lon": 5.2})},
    ]
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection([rows]))

    result = app_module.handle_condition_query("waar regent het?", coords=(51.69, 5.14))

    assert [s["location"] for s in result["stations"]] == [
        "Meetstation Dichtbij", "Meetstation Ver"]


def test_without_a_location_the_answer_simply_omits_the_distance(app_module, monkeypatch):
    """Better a shorter sentence than an invented number."""
    from tests.conftest import make_fake_get_connection

    rows = [{"location": "Meetstation Maastricht", "issued_at": "2026-08-18T19:30:00",
             "payload": json.dumps({"weatherdescription": "Regen", "lat": 50.91, "lon": 5.77})}]
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection([rows]))

    result = app_module.handle_condition_query("waar regent het?")

    assert "km" not in result["answer"]
    assert result["stations"][0]["distance_km"] is None
