"""
Tests for the "welke dag kan ik het beste gaan?" route.

Until this existed the question fell through to retrieval and came back with a
generic outlook paragraph that named no day at all. The route ranks the forecast
days rather than describing one, so what matters here is the ordering and the
honesty about what a whole-day score cannot know.
"""

import pytest


def _client(app_module):
    app_module.app.testing = True
    return app_module.app.test_client()


def _day(date, rain=None, high=None, wind=None, sun=None, partial=False):
    return {"date": date, "rain_chance": rain, "max_temperature": high,
            "windforce": wind, "sun_chance": sun, "is_partial": partial}


# --- day_score --------------------------------------------------------------

def test_a_dry_mild_day_scores_higher_than_a_wet_one(app_module):
    dry, _ = app_module.day_score(_day("2026-08-17", rain=10, high=22))
    wet, _ = app_module.day_score(_day("2026-08-18", rain=80, high=22))
    assert dry > wet


def test_comfort_is_a_band_not_a_maximum(app_module):
    """22°C is a better day out than 33°C; a plain 'higher is better' got this wrong."""
    mild, _ = app_module.day_score(_day("2026-08-17", rain=10, high=22))
    hot, _ = app_module.day_score(_day("2026-08-18", rain=10, high=33))
    cold, _ = app_module.day_score(_day("2026-08-19", rain=10, high=9))
    assert mild > hot
    assert mild > cold


def test_wind_only_counts_once_it_is_noticeable(app_module):
    calm, _ = app_module.day_score(_day("2026-08-17", rain=10, high=22, wind=3))
    breezy, _ = app_module.day_score(_day("2026-08-18", rain=10, high=22, wind=4))
    gale, _ = app_module.day_score(_day("2026-08-19", rain=10, high=22, wind=8))
    assert calm == breezy          # below the threshold, no penalty
    assert gale < calm


def test_sun_is_a_bonus_never_decisive(app_module):
    """A sunny soaking must not outrank a dry overcast day."""
    sunny_wet, _ = app_module.day_score(_day("2026-08-17", rain=85, high=22, sun=90))
    dull_dry, _ = app_module.day_score(_day("2026-08-18", rain=5, high=22, sun=10))
    assert dull_dry > sunny_wet


def test_score_stays_within_bounds(app_module):
    worst, _ = app_module.day_score(_day("2026-08-17", rain=100, high=-5, wind=11))
    best, _ = app_module.day_score(_day("2026-08-18", rain=0, high=22, sun=100))
    assert 0 <= worst <= 100
    assert 0 <= best <= 100


def test_missing_or_unreadable_forecast_scores_zero(app_module):
    assert app_module.day_score(None)[0] == 0
    assert app_module.day_score({"rain_chance": "veel"})[0] == 0


def test_reason_names_the_figures_it_used(app_module):
    _, reason = app_module.day_score(_day("2026-08-17", rain=25, high=21))
    assert "25" in reason and "21" in reason


# --- handle_best_day_query --------------------------------------------------

def _stub_days(app_module, monkeypatch, days):
    monkeypatch.setattr(app_module, "_multi_day_forecast", lambda coords=None: (days, "local"))


def test_the_best_day_wins_regardless_of_order(app_module, monkeypatch):
    _stub_days(app_module, monkeypatch, [
        _day("2026-08-17", rain=70, high=19),
        _day("2026-08-18", rain=5, high=22),   # clearly the best
        _day("2026-08-19", rain=40, high=20),
    ])

    result = app_module.handle_best_day_query("Kaatsheuvel", (51.654, 5.045))

    assert result["provenance"]["beste_dag"] == "2026-08-18"
    assert result["dagen"][0]["date"] == "2026-08-18"
    assert [d["date"] for d in result["dagen"]] == sorted(
        [d["date"] for d in result["dagen"]],
        key=lambda dt: -next(x["score"] for x in result["dagen"] if x["date"] == dt))


def test_a_partial_day_is_not_a_candidate(app_module, monkeypatch):
    """
    At 21:00 "today" is two hours of darkness, and its narrowed maximum can score
    above a genuinely better full day.
    """
    _stub_days(app_module, monkeypatch, [
        _day("2026-08-16", rain=0, high=24, partial=True),
        _day("2026-08-17", rain=20, high=21),
    ])

    result = app_module.handle_best_day_query("Kaatsheuvel", (51.654, 5.045))

    assert [d["date"] for d in result["dagen"]] == ["2026-08-17"]


def test_no_forecast_returns_none_so_the_caller_can_say_so(app_module, monkeypatch):
    _stub_days(app_module, monkeypatch, [])
    assert app_module.handle_best_day_query("Ergens", (52.0, 5.0)) is None


def test_only_partial_days_also_returns_none(app_module, monkeypatch):
    _stub_days(app_module, monkeypatch, [_day("2026-08-16", rain=0, high=24, partial=True)])
    assert app_module.handle_best_day_query("Ergens", (52.0, 5.0)) is None


def test_answer_declares_what_a_whole_day_score_cannot_know(app_module, monkeypatch):
    """
    The ranking compares whole days. It knows nothing about when in the day the
    rain falls, and nothing at all about the venue — so it must not imply either.
    """
    _stub_days(app_module, monkeypatch, [_day("2026-08-17", rain=20, high=21)])

    result = app_module.handle_best_day_query("Kaatsheuvel", (51.654, 5.045))

    assert "tijdstip van de dag" in result["onbekend"]
    assert "openingstijden" in result["onbekend"]
    assert result["provenance"]["station"] is None


def test_answer_names_a_day(app_module, monkeypatch):
    """The whole point: retrieval used to answer this without naming any day."""
    _stub_days(app_module, monkeypatch, [
        _day("2026-08-17", rain=10, high=22),
        _day("2026-08-18", rain=70, high=19),
    ])

    result = app_module.handle_best_day_query("Kaatsheuvel", (51.654, 5.045))

    assert "2026-08-17" in result["answer"]


# --- routing ----------------------------------------------------------------

@pytest.mark.parametrize("question", [
    "Welke dag kan ik het beste naar de Efteling?",
    "Wanneer is het het mooiste weer deze week?",
    "Welke dag is het droogst?",
    "Wanneer kan ik het beste gaan wandelen?",
])
def test_best_day_questions_route_there(app_module, question):
    assert app_module.route_query_intent(question) == "best_day"


def test_best_day_wins_over_activity_when_both_match(app_module):
    """
    "Welke dag kan ik het beste naar de Efteling?" matches both keyword sets, and
    the question is about the day, not about which outing to pick.
    """
    assert app_module.route_query_intent(
        "Welke dag kan ik het beste een uitje doen?") == "best_day"


@pytest.mark.parametrize("question", [
    "Wat is het weer in Den Haag?",
    "Regent het morgen?",
    "Wat kan ik vandaag doen?",
])
def test_other_questions_do_not_route_to_best_day(app_module, question):
    assert app_module.route_query_intent(question) != "best_day"


# --- wiring -----------------------------------------------------------------
#
# Written first this time. The activity feature shipped dead because the
# classifier could not return its intent, and the same trap applies here twice
# over: VALID_INTENTS, and the future-day rule that rewrites the intent.

def test_best_day_is_an_intent_the_classifier_may_return():
    import llm
    assert "best_day" in llm.VALID_INTENTS


def _stub_classifier(app_module, monkeypatch, intent, place=None, day=None):
    monkeypatch.setattr(app_module.llm, "available", lambda: True)
    monkeypatch.setattr(app_module.llm, "classify",
                        lambda *a, **k: {"intent": intent, "place": place, "day": day})
    monkeypatch.setattr(app_module.llm, "compose", lambda *a, **k: None)


def test_classified_best_day_reaches_the_handler(app_module, monkeypatch):
    _stub_classifier(app_module, monkeypatch, "best_day")
    _stub_days(app_module, monkeypatch, [_day("2026-08-17", rain=10, high=22)])

    resp = _client(app_module).post("/weather/query", json={
        "query": "Welke dag kan ik het beste naar de Efteling?",
        "location": {"name": "Kaatsheuvel", "lat": 51.654, "lon": 5.045},
    })

    assert resp.get_json()["route"] == "best_day"


def test_a_named_day_does_not_rewrite_the_best_day_intent(app_module, monkeypatch):
    """
    Regression on the exact bug that broke activities: the future-day rule
    rewrote the intent to 'location_forecast' and answered a different question.
    """
    _stub_classifier(app_module, monkeypatch, "best_day", day="morgen")
    _stub_days(app_module, monkeypatch, [_day("2026-08-17", rain=10, high=22)])

    resp = _client(app_module).post("/weather/query", json={
        "query": "Welke dag na morgen is het beste?",
        "location": {"name": "Kaatsheuvel", "lat": 51.654, "lon": 5.045},
    })

    assert resp.get_json()["route"] == "best_day"


def test_best_day_without_a_forecast_says_so(app_module, monkeypatch):
    _stub_classifier(app_module, monkeypatch, "best_day")
    _stub_days(app_module, monkeypatch, [])

    resp = _client(app_module).post("/weather/query", json={
        "query": "Welke dag is het beste?",
        "location": {"name": "Ergens", "lat": 52.0, "lon": 5.0},
    })

    assert resp.get_json()["route"] == "best_day_none"


def test_off_topic_still_wins_over_a_best_day_phrasing(app_module, monkeypatch):
    """
    "Welke dag kan ik het beste een bank overvallen?" carries the keyword. The
    classifier's off_topic verdict must still be the hard stop.
    """
    _stub_classifier(app_module, monkeypatch, "off_topic")

    resp = _client(app_module).post("/weather/query", json={
        "query": "Welke dag kan ik het beste een bank overvallen?",
        "location": {"name": "Den Haag", "lat": 52.078, "lon": 4.288},
    })

    assert resp.get_json()["route"] == "off_topic"


def test_best_day_works_without_the_llm(app_module, monkeypatch):
    monkeypatch.setattr(app_module.llm, "available", lambda: False)
    _stub_days(app_module, monkeypatch, [_day("2026-08-17", rain=10, high=22)])

    resp = _client(app_module).post("/weather/query", json={
        "query": "Welke dag is het beste?",
        "location": {"name": "Kaatsheuvel", "lat": 51.654, "lon": 5.045},
    })

    assert resp.get_json()["route"] == "best_day"


# --- rain amount drives the ranking -----------------------------------------
#
# The field the app treated as "regenkans" was not a probability: Buienradar
# returned 26 for a day carrying 14.2 mm, and the ranking — dominated by that
# number — recommended the wettest day of the week as the best day out.

def test_a_wet_day_loses_however_low_its_chance_reads(app_module, monkeypatch):
    _stub_days(app_module, monkeypatch, [
        dict(_day("2026-08-17", rain=26, high=21), daytime_precipitation_mm=4.6),
        dict(_day("2026-08-18", rain=46, high=21), daytime_precipitation_mm=0.0),
    ])

    result = app_module.handle_best_day_query("Drunen", (51.687, 5.145))

    assert result["provenance"]["beste_dag"] == "2026-08-18"


def test_the_reason_names_the_millimetres(app_module, monkeypatch):
    _stub_days(app_module, monkeypatch, [
        dict(_day("2026-08-17", rain=26, high=21), daytime_precipitation_mm=4.6),
    ])
    assert "mm" in app_module.handle_best_day_query("Drunen", (51.687, 5.145))["dagen"][0]["reason"]


def test_thunderstorms_cost_a_day_its_place(app_module, monkeypatch):
    _stub_days(app_module, monkeypatch, [
        dict(_day("2026-08-17", rain=10, high=24), daytime_precipitation_mm=0.1,
             description="Bewolkt en kans op enkele pittige (onweers)buien"),
        dict(_day("2026-08-18", rain=15, high=22), daytime_precipitation_mm=0.1,
             description="Afwisselend bewolkt en droog"),
    ])

    result = app_module.handle_best_day_query("Drunen", (51.687, 5.145))

    assert result["provenance"]["beste_dag"] == "2026-08-18"


def test_the_chance_still_ranks_when_no_amount_is_available(app_module, monkeypatch):
    """The national fallback carries no per-block millimetres."""
    _stub_days(app_module, monkeypatch, [
        _day("2026-08-17", rain=80, high=21),
        _day("2026-08-18", rain=10, high=21),
    ])

    assert app_module.handle_best_day_query(
        "Drunen", (51.687, 5.145))["provenance"]["beste_dag"] == "2026-08-18"
