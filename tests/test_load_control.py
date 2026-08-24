"""
The limits that keep the app answering while more than one person is looking.

Not an abuse defence — the app sits behind the workspace login, so there is no
anonymous traffic. These exist because of something measured: one gunicorn
worker with eight threads, two LLM calls per question, and `/` taking 17.7
seconds because every thread was busy composing someone else's answer.
"""

import threading
import time

import pytest


@pytest.fixture(autouse=True)
def _clean_counters(app_module):
    """Each test starts with nobody in the queue and nobody rate-limited."""
    app_module._recent_questions.clear()
    app_module._llm_slots = threading.BoundedSemaphore(app_module._LLM_CONCURRENCY)
    yield
    app_module._recent_questions.clear()


def test_a_normal_conversation_is_never_rate_limited(app_module):
    """Thirty questions a minute is far more than anyone types."""
    for _ in range(app_module._RATE_LIMIT_PER_MINUTE):
        assert app_module._rate_limited("iemand") is False


def test_one_question_too_many_is_refused(app_module):
    for _ in range(app_module._RATE_LIMIT_PER_MINUTE):
        app_module._rate_limited("iemand")
    assert app_module._rate_limited("iemand") is True


def test_the_window_slides_so_the_refusal_is_temporary(app_module):
    """
    A limit you can never come back from is a ban. Sixty-one seconds later the
    same client is welcome again — checked by moving the clock, not by waiting.
    """
    start = time.monotonic()
    for _ in range(app_module._RATE_LIMIT_PER_MINUTE):
        app_module._rate_limited("iemand", now=start)
    assert app_module._rate_limited("iemand", now=start) is True
    assert app_module._rate_limited("iemand", now=start + 61) is False


def test_one_busy_client_does_not_lock_out_anybody_else(app_module):
    """The bucket is per client, which is the whole point of keying it."""
    for _ in range(app_module._RATE_LIMIT_PER_MINUTE + 5):
        app_module._rate_limited("de drukke")
    assert app_module._rate_limited("de drukke") is True
    assert app_module._rate_limited("iemand anders") is False


def test_seats_at_the_model_are_limited(app_module):
    """
    Three of eight threads, so a page load always has somewhere to run. This is
    the measured failure: with every thread composing, `/` — which only sends a
    static file — took 17.7 seconds.
    """
    app_module._llm_slots = threading.BoundedSemaphore(2)
    held = []
    with app_module._llm_slot() as first, app_module._llm_slot() as second:
        held += [first, second]
        assert all(held)
        # The third asks for a seat with no wait at all, so the test does not
        # sit here for the real twenty-second timeout.
        assert app_module._llm_slots.acquire(timeout=0) is False


def test_a_seat_is_returned_even_when_the_view_raises(app_module):
    """
    A leaked seat is worse than no limit: the app would get quieter and quieter
    until it answered nobody, and nothing in the logs would say why.
    """
    app_module._llm_slots = threading.BoundedSemaphore(1)
    with pytest.raises(RuntimeError):
        with app_module._llm_slot() as got:
            assert got
            raise RuntimeError("de view klapt eruit")
    with app_module._llm_slot() as got_again:
        assert got_again is True


def test_the_busy_answer_reads_like_an_answer(app_module):
    """
    `ai_answer` is filled in next to `error`, because the frontend renders the
    answer — an empty bubble is what the user would otherwise see.
    """
    with app_module.app.test_request_context():
        response, status = app_module._busy_reply(
            "Regent het?", "Het is nu te druk.", "too_busy", 503)
    body = response.get_json()
    assert status == 503
    assert body["ai_answer"] == "Het is nu te druk."
    assert body["route"] == "too_busy"
    assert body["query"] == "Regent het?"
    assert body["results"] == []


def test_the_signed_in_user_identifies_the_client(app_module):
    """
    The workspace proxy forwards who is asking; that is a better bucket than an
    address everyone in an office shares.
    """
    with app_module.app.test_request_context(headers={"X-Forwarded-Email": "iemand@example.com"}):
        assert app_module._client_key() == "iemand@example.com"


def test_without_a_forwarded_user_the_address_will_do(app_module):
    with app_module.app.test_request_context(environ_base={"REMOTE_ADDR": "10.0.0.7"}):
        assert app_module._client_key() == "10.0.0.7"


def test_only_the_chat_route_is_limited(app_module):
    """
    Ingestion must stay free. /weather/sync and the POI seeding script are
    things the maintainer runs, not traffic from visitors, and a limit that
    stops you loading your own data is an obstacle rather than a protection.
    Pinned here because decorating one more route is a one-line mistake.
    """
    import re

    source = open(app_module.__file__.replace(".pyc", ".py")).read()
    limited = {
        m.group(3) for m in
        re.finditer(r'@app\.route\((.*?)\)\n((?:@\w+\n)*)def (\w+)', source)
        if "under_load_control" in m.group(2)
    }
    assert limited == {"query_weather"}


def test_the_limit_leaves_room_for_the_deploy_gate(app_module):
    """
    The gate fires 31 routing questions and then 25 faithfulness ones from one
    client — measured at about 20 a minute. A limit at or near that number would
    have the gate failing on a limit the gate itself installed.
    """
    assert app_module._RATE_LIMIT_PER_MINUTE >= 50
