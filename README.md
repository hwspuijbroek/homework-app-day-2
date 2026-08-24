# Weather RAG Pipeline - Databricks App

A Flask-based Databricks App that fetches Dutch weather data from Buienradar, stores it in
PostgreSQL (Lakebase) with pgvector support, and serves both an interactive weather-map UI
with an AI chat assistant and a semantic search API over the ingested weather documents.

Two more sources answer "what should I do here today?" and "which day this week is best?".
**Wikidata + nl.wikipedia** supply places worth visiting and what they are; **OpenStreetMap**
supplies what you can actually do — indoor playgrounds, climbing halls, bowling — plus the
opening hours Wikipedia has never had. The forecast picks indoors or out, and semantic search
over the Dutch text tells "iets met dieren" from "iets cultureels".

See **[README_WEATHER.md](README_WEATHER.md)** for the homework-specific writeup (data
source justification, schema decisions, chunking, and how to run the sync → embed → search
pipeline end-to-end) — this file covers the app as a whole.

## Architecture

* **Backend API**: Flask REST API for weather data ingestion, hybrid chat, and vector search
* **Frontend UI**: Full-screen Leaflet map of ~40 Dutch weather stations with an AI chat panel
* **Data Sources**: [Buienradar](https://www.buienradar.nl/) public JSON feed for weather, and
  Wikidata + nl.wikipedia for activity venues (neither needs an API key)
* **Storage**: Databricks Lakebase (PostgreSQL with pgvector)

## Project Structure

```
homework-app-day-2/
├── app.py                          # Flask application entry point
├── weather_client.py               # Buienradar API client
├── poi_client.py                   # Second source: Wikidata venue selection + Wikipedia prose
├── osm_client.py                   # Third source: OpenStreetMap leisure venues + opening hours
├── lakebase.py                     # PostgreSQL connection helper + schema migrations
├── ingest_weather_embeddings.py    # Chunk + embed weather_documents into weather_embeddings
├── ingest_poi.py                   # One-off national seed of the venue corpus (both sources)
├── migrations/
│   ├── 0001_weather_embeddings.sql # DDL for weather_documents / weather_embeddings
│   └── 0002_poi.sql                # DDL for poi_documents / poi_embeddings (separate corpus)
├── templates/
│   └── index.html                  # Frontend UI (map + chat)
├── tests/                          # pytest suite (no live DB/model needed, see below)
├── requirements.txt                 # Runtime dependencies
├── requirements-dev.txt             # + pytest, for running tests
├── app.yaml                          # Databricks App configuration
├── README_WEATHER.md                 # Homework-specific writeup
└── README.md                         # This file
```

## Components

### 1. `weather_client.py`
Fetches the full Buienradar feed and normalizes it into two kinds of documents (see
`README_WEATHER.md` for the full schema): one per weather station (current conditions) and
one per day in Buienradar's national 5-day outlook.

### 2. `app.py`
Flask application with these routes:

* `GET /` — the map + chat UI
* `POST /weather/sync` — fetch Buienradar, upsert into `weather_documents` (also drops forecast days that have passed)
* `POST /weather/query` — hybrid chat endpoint (SQL-routed intents + RAG fallback), used by the UI; returns a `provenance` object naming the station the answer came from
* `POST /weather/search` — spec-compliant semantic search over `weather_embeddings`
* `GET /weather/geocode/suggest?q=` — location autocomplete (local seed list + Nominatim), returns name + province
* `GET /weather/forecast` — the national 5-day outlook, from today onward (documented feed)
* `GET /weather/local-forecast?lat=&lon=` — hourly + multi-day forecast for one coordinate.
  Reads live from an undocumented Buienradar endpoint, stores nothing, and returns 503 on
  failure so the UI falls back to the national outlook. See README_WEATHER.md.
* `GET /weather/stations` — all stations with their full measurement set
* `GET /weather/activities?lat=&lon=` — venues within 25 km, split into `binnen`/`buiten`,
  plus today's `advies` and the weather reason for it. Reads only `poi_documents` — no
  external call on the request path.

`POST /weather/query` routes to five kinds of answer: current conditions, a named day's
forecast, a nationwide condition question, **an activity suggestion** (forecast + venue
retrieval), and **which day is best** (`best_day`, which ranks the forecast days instead
of describing one). Anything else reaches retrieval; anything off-topic is refused before
any text is generated.

Nearest-station selection is done in the browser (the full station list is already
loaded for the map), so there is no server endpoint for it.

### The UI is location-first

You pick a place (e.g. "Veen · Noord-Brabant") and the app shows the weather *there*:
the map zooms in and draws a dashed line to the measuring station the readings actually
come from, the panel shows that station's full measurement set plus the national outlook,
and the chat is scoped to your location. The choice is remembered in `localStorage`.

Below the forecast strip sits an activity card: what the app decided ("Vandaag beter binnen
— 76% kans op regen") and up to four venues nearby, each clickable to pan the map. Opening
hours and prices are not shown because the source doesn't have them, and the card says so.

All ~40 station markers are hidden by default behind a "Toon alle meetstations" toggle —
showing them all at once is busy and rarely what you want. When shown, they are coloured
by temperature, and stations that measure no air temperature (offshore platforms) render
as hollow rings rather than looking broken.

### 3. `poi_client.py` + `ingest_poi.py`
The second source. Wikidata SPARQL selects *which* places are worth showing — filtering on
`P31` across 21 types, restricted to the Netherlands (`P17`), excluding anything dissolved,
ruined, or that nobody would visit; nl.wikipedia supplies the Dutch prose. `ingest_poi.py`
runs one query per type over the whole country (~5 minutes); nothing is fetched live.
Shelter (`binnen` / `buiten` / `gemengd`) comes from the Wikidata type, not from the article
text. Content is **CC BY-SA 4.0** and attributed wherever it is shown. See
`README_WEATHER.md` for the filters and what each of them was measured to remove.

### 4. `osm_client.py`
The third source, and the reason the app can answer a rainy Tuesday. Overpass supplies 624
Dutch leisure venues Wikidata structurally cannot have — an indoor playground is not
encyclopaedically notable — and joins onto the existing corpus through OSM's own `wikidata`
tag to add opening hours to 391 museums and castles. Licensed **ODbL**, attributed separately
from the CC BY-SA content; see `README_WEATHER.md`.

### 5. `lakebase.py`
Connection helper for Databricks Lakebase (PostgreSQL):

* Uses psycopg2 with a `get_connection()` context manager pattern
* Fetches the connection URL from a Databricks secret scope
* `ensure_schema()` applies `migrations/*.sql` idempotently at startup

### 6. `ingest_weather_embeddings.py`
Chunks `narrative_text` and embeds it into `weather_embeddings` — see
`README_WEATHER.md` for chunking parameters and why it's a full idempotent refresh
rather than an incremental "new rows only" job.

## Prerequisites

1. **Lakebase database**: a Databricks Lakebase (Postgres) instance with the `vector` extension available.
2. **Secret scope** with the Lakebase connection URL:
   ```bash
   databricks secrets create-scope database   # if it doesn't exist yet
   databricks secrets put-secret database lakebase-url
   # Enter: postgresql://user:password@host:5432/dbname?sslmode=require
   ```
   No other API key is required — Buienradar is public and unauthenticated.

## Running locally

```bash
pip install -r requirements-dev.txt   # runtime deps + pytest

export LAKEBASE_SECRET_SCOPE=database
export LAKEBASE_SECRET_KEY=lakebase-url
export FLASK_APP=app.py

python app.py   # http://localhost:8000
```

`app.py` applies schema migrations and loads the embedding model at startup; set
`SKIP_STARTUP_INIT=1` to skip both (used by the test suite so it doesn't need a live
Lakebase connection or a model download — see below).

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

396 tests, all hermetic: no live Lakebase connection, no model download, no Foundation
Model calls (`conftest.py` sets `SKIP_STARTUP_INIT=1` and `LLM_DISABLED=1`).

Unit tests look at pieces. **Every defect a user found in this app lived in the seam
between two individually correct pieces** — the keyword router returned `activity` and the
classifier could not; the vector index was built and never queried; the day was parsed and
then overwritten. The hermetic suite passed through all three.

So there are three more checks, and one command that runs everything:

```bash
./check.sh                          # against a locally running app
APP_URL=https://… ./check.sh        # against the deployed one
```

| Check | Asks |
|---|---|
| `tests/golden_questions.py` | do 21 real questions take the right route? |
| `tests/answer_faithfulness.py` | does the answer say **only** what the facts said? |
| `tests/readability.py` | does every element clear the WCAG AA contrast threshold? |

The faithfulness check compares each generated sentence against the structured facts the
API returned alongside it: every venue named must be one the app chose, every number must
appear in the facts, and nothing declared unknown may be stated. It is the check that
would have caught the injected "41,0 graden". The readability check exists because a
review found 56 elements below the contrast threshold in an app that had been called
finished twice — the screenshots showed it and I did not.

They need a running app, a live database and the model endpoint, so they stay out of
`pytest`, which remains hermetic and fast.

## Deployment (Databricks Apps)

```bash
./deploy.sh                 # checks, then upload, then deploy
./deploy.sh --skip-checks   # deploy anyway; say why in the commit
```

`deploy.sh` runs `check.sh` first and refuses to deploy if anything fails. That order is
the point: the checks existed on their own for a while, and running them was a separate
act of will, so they got skipped exactly when the pressure to ship was highest — which is
when the seams break.

It also waits for the app to become deployable rather than erroring out, because Free
Edition routinely reports a stopped compute or a deployment still settling, and an
operator who has to re-run a deploy by hand will eventually re-run it without the checks.

The underlying commands, if you need them:

```bash
databricks sync . /Workspace/Users/<you>/homework-app-day-2 --full
databricks apps deploy <app-name> --source-code-path /Workspace/Users/<you>/homework-app-day-2
```

## License

MIT
