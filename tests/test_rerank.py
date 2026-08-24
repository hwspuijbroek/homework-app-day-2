"""
Reordering retrieved venues by what the question actually asks.

An embedding compares two texts that were vectorised separately, so it measures
how alike they are — not whether one answers the other. Measured on this corpus
the top ten candidates for a question sat within 0.014 of each other while the
whole field spanned 0.955, which is how a bowling alley came to outrank an art
centre by 0.0013 on "een rondje langs de kunst".

These tests are about the failure modes, not the quality: the model is asked for
a list of numbers and can return anything at all, and none of it may cost the
caller a venue.
"""

import pytest

import llm


@pytest.fixture
def venues():
    return [{"name": f"Plek {i}", "type": "museum", "shelter": "binnen",
             "distance_km": i} for i in range(1, 9)]


@pytest.fixture
def answered(monkeypatch):
    """Make the LLM available and put a given reply in its mouth."""
    def _set(reply):
        monkeypatch.setattr(llm, "_FORCED_OFF", False)
        monkeypatch.setattr(llm, "_failures", 0)
        monkeypatch.setattr(llm, "_ask", lambda *a, **k: reply)
    return _set


def test_without_an_llm_the_order_is_left_alone(venues):
    """The suite runs with LLM_DISABLED, which is exactly the degraded case."""
    assert llm.rerank_venues("iets met dieren", venues) == venues


def test_a_short_list_is_not_worth_a_call(venues, answered):
    """Two candidates cannot be meaningfully reordered; do not spend a call."""
    called = []
    answered("2,1")
    monkey = venues[:2]
    llm._ask = lambda *a, **k: called.append(1) or "2,1"
    assert llm.rerank_venues("iets", monkey) == monkey
    assert not called


def test_the_model_order_is_followed(venues, answered):
    answered("3, 1, 2")
    result = llm.rerank_venues("iets met dieren", venues)
    assert [v["name"] for v in result[:3]] == ["Plek 3", "Plek 1", "Plek 2"]


def test_nothing_it_skipped_is_thrown_away(venues, answered):
    """
    The indoor/outdoor split still has to fill two lists from this pool, so a
    model that names three candidates must not shrink it to three.
    """
    answered("5,6")
    result = llm.rerank_venues("iets", venues)
    assert len(result) == len(venues)
    assert {v["name"] for v in result} == {v["name"] for v in venues}
    assert [v["name"] for v in result[:2]] == ["Plek 5", "Plek 6"]


def test_a_reply_that_is_not_numbers_changes_nothing(venues, answered):
    """
    Not merely "prose is useless" — prose is dangerous. Picking the digits out
    of "Geen van deze 8 kandidaten past" would put candidate 8 first, which is
    the opposite of what the sentence says.
    """
    answered("Ik denk dat Plek 3 het leukst is!")
    assert llm.rerank_venues("iets", venues) == venues
    answered("Geen van deze 8 kandidaten past bij de vraag.")
    assert llm.rerank_venues("iets", venues) == venues


def test_an_empty_reply_changes_nothing(venues, answered):
    answered("")
    assert llm.rerank_venues("iets", venues) == venues


def test_numbers_it_was_never_offered_are_ignored(venues, answered):
    """
    A model that answers "42" is not pointing at anything, and 0 is not a
    position either. Indexing on them would raise or, worse, wrap around and
    silently promote the last candidate.
    """
    answered("42, 0, 2")
    result = llm.rerank_venues("iets", venues)
    assert result[0]["name"] == "Plek 2"
    assert len(result) == len(venues)


def test_a_minus_sign_makes_the_whole_reply_suspect(venues, answered):
    """
    "-3" is not candidate three. Rather than guess what a stray sign meant, the
    reply is discarded and the vector order stands — the same fallback as every
    other malformed answer.
    """
    answered("42, 0, -3, 2")
    assert llm.rerank_venues("iets", venues) == venues


def test_a_repeated_number_is_counted_once(venues, answered):
    answered("4,4,4,1")
    result = llm.rerank_venues("iets", venues)
    assert [v["name"] for v in result[:2]] == ["Plek 4", "Plek 1"]
    assert len(result) == len(venues)


def test_only_the_first_twenty_are_offered(answered):
    """
    The prompt shows twenty candidates, so positions beyond that cannot be
    referred to — but the venues behind them still have to come back.
    """
    many = [{"name": f"Plek {i}", "type": "museum", "shelter": "binnen",
             "distance_km": i} for i in range(1, 31)]
    answered("20,19")
    result = llm.rerank_venues("iets", many, keep=len(many))
    assert len(result) == 30
    assert [v["name"] for v in result[:2]] == ["Plek 20", "Plek 19"]


def test_an_empty_question_skips_the_call(venues, answered):
    answered("3,1")
    assert llm.rerank_venues("", venues) == venues
