"""
Shared test fixtures.

Sets SKIP_STARTUP_INIT before `app` is ever imported, so importing it here
doesn't try to reach a live Lakebase instance or download the embedding model
(see the `_SKIP_STARTUP_INIT` guard at the top of app.py). Individual tests
that need DB or embedding behavior monkeypatch fakes in explicitly.
"""

import os
import sys

os.environ["SKIP_STARTUP_INIT"] = "1"
# Without this the suite makes real Foundation Model calls on any machine that has
# workspace auth — 21s instead of 4s, and which code path runs depends on whether
# the developer happens to be logged in. Tests that want the LLM stub it explicitly.
os.environ["LLM_DISABLED"] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest


class FakeCursor:
    """
    Minimal psycopg2-cursor stand-in.

    `script` is a list of canned results (each a list of RealDictRow-like dicts),
    popped in order as `execute()` is called — one entry per expected round-trip.
    `calls` records (sql, params) for every execute(), so tests can assert on
    what was actually sent to the database (e.g. a clamped top_k, or the right
    WHERE-clause value).
    """

    def __init__(self, script):
        self._script = list(script)
        self.calls = []
        self._last_result = []

    def execute(self, sql, params=None):
        self.calls.append((sql, params))
        self._last_result = self._script.pop(0) if self._script else []

    def fetchone(self):
        return self._last_result[0] if self._last_result else None

    def fetchall(self):
        return list(self._last_result)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeConn:
    def __init__(self, cursor):
        self._cursor = cursor
        self.committed = False

    def cursor(self, cursor_factory=None):
        return self._cursor

    def commit(self):
        self.committed = True

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def make_fake_get_connection(script):
    """Build a get_connection()-shaped contextmanager backed by a scripted FakeCursor."""
    from contextlib import contextmanager

    cursor = FakeCursor(script)
    conn = FakeConn(cursor)

    @contextmanager
    def _fake_get_connection():
        yield conn

    _fake_get_connection.cursor = cursor  # expose for assertions
    return _fake_get_connection


class FakeEmbeddingModel:
    """Stand-in for SentenceTransformer — returns a fixed-size zero vector."""

    def __init__(self, dim=384):
        self.dim = dim

    def encode(self, text, convert_to_numpy=True):
        return _FakeVector([0.0] * self.dim)


class _FakeVector:
    def __init__(self, values):
        self._values = values

    def tolist(self):
        return self._values


def amsterdam_today():
    """
    The date the *app* means by "today".

    `date.today()` is the container's clock, which is UTC. The app resolves days
    in Europe/Amsterdam, so between 22:00 and midnight UTC the two disagree and
    every relative-date fixture silently describes yesterday. These tests passed
    all day and failed at 22:04 UTC for exactly that reason.
    """
    from datetime import datetime
    from zoneinfo import ZoneInfo

    return datetime.now(ZoneInfo("Europe/Amsterdam")).date()


@pytest.fixture(autouse=True)
def _clear_geocode_cache():
    """
    Geocoding suggestions are lru_cached to stay inside Nominatim's rate limit.
    Without clearing it between tests, one test's stubbed response would be
    served to the next — a silent cross-test dependency.
    """
    import app

    app._geocode_suggestions_nl.cache_clear()
    # Same reasoning for the per-coordinate forecast, which is cached for five
    # minutes so one question does not cost two Buienradar calls. Left standing,
    # it served an earlier test's forecast to a test that had stubbed the source
    # to fail — which is exactly the cross-test dependency this fixture exists
    # to prevent.
    app._LOCAL_FORECAST_CACHE.clear()
    yield
    app._geocode_suggestions_nl.cache_clear()
    app._LOCAL_FORECAST_CACHE.clear()


@pytest.fixture
def fake_embedding_model():
    return FakeEmbeddingModel()


@pytest.fixture
def app_module(monkeypatch, fake_embedding_model):
    """Import app.py (startup side effects skipped) with a fake embedding model wired in."""
    import app as app_module

    monkeypatch.setattr(app_module, "EMBEDDING_MODEL", fake_embedding_model)
    return app_module
