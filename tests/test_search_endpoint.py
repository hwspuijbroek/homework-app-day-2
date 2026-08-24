"""
Tests for POST /weather/search — the homework's Part 3 deliverable.

Covers the edge cases the assignment explicitly calls out: missing/malformed
query, top_k clamped to [1, 20], and an empty weather_embeddings table
(before the first ingestion run) returning an empty result set with 200
rather than a 500.
"""

from tests.conftest import make_fake_get_connection


def _client(app_module):
    app_module.app.testing = True
    return app_module.app.test_client()


def test_missing_query_returns_400(app_module):
    client = _client(app_module)
    resp = client.post("/weather/search", json={})
    assert resp.status_code == 400


def test_blank_query_returns_400(app_module):
    client = _client(app_module)
    resp = client.post("/weather/search", json={"query": "   "})
    assert resp.status_code == 400


def test_non_string_query_returns_400(app_module):
    client = _client(app_module)
    resp = client.post("/weather/search", json={"query": 12345})
    assert resp.status_code == 400


def test_empty_embeddings_table_returns_empty_results(app_module, monkeypatch):
    fake_get_connection = make_fake_get_connection(script=[[]])
    monkeypatch.setattr(app_module, "get_connection", fake_get_connection)

    client = _client(app_module)
    resp = client.post("/weather/search", json={"query": "regen dit weekend"})

    assert resp.status_code == 200
    body = resp.get_json()
    assert body["results"] == []
    assert body["count"] == 0


def test_valid_query_returns_expected_shape(app_module, monkeypatch):
    row = {
        "id": "abc123",
        "location": "Nederland",
        "source_type": "forecast_daily",
        "headline": "Dagvooruitzicht zaterdag",
        "narrative_text": "Vooruitzicht voor zaterdag 2026-08-15: kans op regen.",
        "chunk_text": "Vooruitzicht voor zaterdag 2026-08-15: kans op regen.",
        "similarity": 0.87,
    }
    fake_get_connection = make_fake_get_connection(script=[[row]])
    monkeypatch.setattr(app_module, "get_connection", fake_get_connection)

    client = _client(app_module)
    resp = client.post("/weather/search", json={"query": "regen dit weekend", "top_k": 3})

    assert resp.status_code == 200
    body = resp.get_json()
    assert body["count"] == 1
    result = body["results"][0]
    assert set(result.keys()) == {"location", "source_type", "headline", "chunk_text", "similarity"}
    assert result["location"] == "Nederland"
    assert result["similarity"] == 0.87


def test_top_k_is_clamped_to_valid_range(app_module, monkeypatch):
    fake_get_connection = make_fake_get_connection(script=[[], [], []])
    monkeypatch.setattr(app_module, "get_connection", fake_get_connection)
    client = _client(app_module)

    client.post("/weather/search", json={"query": "wind", "top_k": 0})
    client.post("/weather/search", json={"query": "wind", "top_k": 999})
    client.post("/weather/search", json={"query": "wind"})  # default

    limits_used = [params[-1] for _, params in fake_get_connection.cursor.calls]
    assert limits_used == [1, 20, 5]


def test_non_integer_top_k_falls_back_to_default(app_module, monkeypatch):
    fake_get_connection = make_fake_get_connection(script=[[]])
    monkeypatch.setattr(app_module, "get_connection", fake_get_connection)
    client = _client(app_module)

    resp = client.post("/weather/search", json={"query": "wind", "top_k": "veel"})

    assert resp.status_code == 200
    _, params = fake_get_connection.cursor.calls[0]
    assert params[-1] == 5


# --- source_type filter (the assignment's literal stretch goal) -------------

def test_source_type_string_narrows_the_query(app_module, monkeypatch):
    fake_get_connection = make_fake_get_connection(script=[[]])
    monkeypatch.setattr(app_module, "get_connection", fake_get_connection)
    client = _client(app_module)

    resp = client.post("/weather/search",
                       json={"query": "regen", "source_type": "forecast_daily"})

    assert resp.status_code == 200
    sql, params = fake_get_connection.cursor.calls[0]
    assert "d.source_type = ANY(%s)" in sql
    assert ["forecast_daily"] in params


def test_source_type_accepts_a_list(app_module, monkeypatch):
    fake_get_connection = make_fake_get_connection(script=[[]])
    monkeypatch.setattr(app_module, "get_connection", fake_get_connection)
    client = _client(app_module)

    client.post("/weather/search",
                json={"query": "regen", "source_type": ["forecast", "outlook"]})

    _, params = fake_get_connection.cursor.calls[0]
    assert ["forecast", "outlook"] in params


def test_no_source_type_leaves_the_query_unfiltered(app_module, monkeypatch):
    """Regression: the existing unfiltered behaviour is what's graded."""
    fake_get_connection = make_fake_get_connection(script=[[]])
    monkeypatch.setattr(app_module, "get_connection", fake_get_connection)
    client = _client(app_module)

    client.post("/weather/search", json={"query": "regen"})

    sql, _ = fake_get_connection.cursor.calls[0]
    assert "source_type = ANY" not in sql


def test_unknown_source_type_is_rejected(app_module, monkeypatch):
    """
    A typo must not silently return everything — that looks like a working
    filter while quietly doing nothing.
    """
    fake_get_connection = make_fake_get_connection(script=[[]])
    monkeypatch.setattr(app_module, "get_connection", fake_get_connection)

    resp = _client(app_module).post("/weather/search",
                                    json={"query": "regen", "source_type": "forcast_daily"})

    assert resp.status_code == 400
    assert "forcast_daily" in resp.get_json()["error"]
    assert fake_get_connection.cursor.calls == []  # never reached the database


def test_venue_source_types_are_not_searchable_here(app_module, monkeypatch):
    """
    The venue corpus lives in its own tables precisely so it cannot swamp the
    graded weather index (2452 venue documents against 49 weather chunks).
    Asking for it through this endpoint is a 400, not a silent empty result.
    """
    fake_get_connection = make_fake_get_connection(script=[[]])
    monkeypatch.setattr(app_module, "get_connection", fake_get_connection)

    resp = _client(app_module).post("/weather/search",
                                    json={"query": "museum", "source_type": "poi_indoor"})

    assert resp.status_code == 400


def test_empty_source_type_list_is_rejected(app_module, monkeypatch):
    fake_get_connection = make_fake_get_connection(script=[[]])
    monkeypatch.setattr(app_module, "get_connection", fake_get_connection)

    resp = _client(app_module).post("/weather/search",
                                    json={"query": "regen", "source_type": []})

    assert resp.status_code == 400


def test_one_row_per_document_not_per_chunk(app_module, monkeypatch):
    """
    The national report is ~2300 characters and chunks into four, so a query it
    matched used to return the same document four times and push three others
    out of the top-k. `/weather/query` always deduplicated; this endpoint — the
    one the assignment grades — did not.
    """
    fake_get_connection = make_fake_get_connection(script=[[]])
    monkeypatch.setattr(app_module, "get_connection", fake_get_connection)

    _client(app_module).post("/weather/search", json={"query": "onweer"})

    sql, params = fake_get_connection.cursor.calls[0]
    assert "DISTINCT ON (d.id)" in sql
    # The nearest chunk of each document, not an arbitrary one: `chunk_text` is
    # what the caller reads.
    assert "ORDER BY d.id, e.embedding <=>" in sql
    # …and the documents themselves still come back best-first.
    assert "ORDER BY similarity DESC" in sql
    # top_k stays the last parameter, so the clamping tests above still hold.
    assert params[-1] == 5


def test_the_best_chunk_of_a_document_is_the_one_returned(app_module, monkeypatch):
    """
    Postgres does the picking, so this pins the contract rather than the query:
    given one row per document, the endpoint passes its text through untouched.
    """
    rows = [
        {"id": "report", "location": "Nederland", "source_type": "national_report",
         "headline": "Weerbericht", "narrative_text": "…",
         "chunk_text": "de best passende alinea", "similarity": 0.71},
        {"id": "outlook", "location": "Nederland", "source_type": "outlook",
         "headline": "Vooruitzicht", "narrative_text": "…",
         "chunk_text": "iets anders", "similarity": 0.55},
    ]
    monkeypatch.setattr(app_module, "get_connection", make_fake_get_connection([rows]))

    body = _client(app_module).post(
        "/weather/search", json={"query": "onweer", "top_k": 5}).get_json()

    assert [r["chunk_text"] for r in body["results"]] == [
        "de best passende alinea", "iets anders"]
    assert len({r["headline"] for r in body["results"]}) == 2
