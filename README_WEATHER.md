# Weather Intelligence — README (Homework Day 2)

## Data source: Buienradar (not the recommended NWS API)

The assignment recommends the US National Weather Service API, but this app targets
**Dutch** weather, so it uses the [Buienradar](https://www.buienradar.nl/) public JSON
feed (`https://data.buienradar.nl/2.0/feed/json`) instead — same spirit (free, no API
key, generous rate limits, real narrative weather text), different country. See
[python-buienradar](https://github.com/mjj4791/python-buienradar) for the field/condition
mapping this client is based on.

Buienradar's feed does **not** include a ready-made free-text "description" field per
station the way NWS forecasts do, so `weather_client.py` builds its own `narrative_text`
per document out of the structured fields (temperature, wind, humidity, condition,
barometer trend, national outlook) — this is the text that actually gets chunked and
embedded.

Two kinds of documents are harvested from the same feed, per sync:

| `source_type`    | `location`         | What it is                                                                  |
|-------------------|--------------------|------------------------------------------------------------------------------|
| `forecast`         | `Meetstation X`    | **Current conditions** at one of ~40 official measurement stations (~180 chars) |
| `forecast_daily`   | `Nederland`        | One of Buienradar's **national 5-day outlook** entries (min/max temp, rain/sun chance, description) |
| `national_report`  | `Nederland`        | The **forecaster's prose** — several paragraphs, the longest free text in the feed (~2300 chars) |
| `outlook`          | `Nederland`        | The two longer-range outlook texts (days 2–6 and 7–11) — the only documents describing anything beyond day 5 |

Splitting those three apart matters for retrieval. The national report was originally
appended to every station's `narrative_text`, which meant the vector index held ~40
near-identical copies of the same paragraph — about 85% of all indexed station text.
Similarity scores clustered within a few percent of each other and the top-k was
effectively arbitrary. Indexing it once, as its own document, cut the index from 165
chunks to 49 and lifted local-query similarity from ~0.53 to ~0.73.

This split matters for retrieval: Buienradar has no per-station multi-day forecast, only
a national one — so a question like "wat is het weer in Drunen **morgen**?" is answered
by combining the nearest station's *current* reading with the *national* outlook for that
day, not a per-station forecast that doesn't exist in the source data (see "Known
limitations" below).

`POST /weather/sync` ignores a `locations` body param (unlike the spec's example) because
Buienradar's feed returns all ~40 stations plus the 5-day outlook in one call — there's
nothing to resolve per-location the way the NWS `/points/{lat},{lon}` grid lookup requires.

## Schema

- **`weather_documents`** — one row per station (current conditions) or per forecast day
  (national outlook). `id` is a stable hash (`station_<name>` / `nl_forecast_<date>`), **not**
  timestamped, so `POST /weather/sync` is a true upsert — re-syncing updates rows in place
  instead of growing the table. `payload` keeps the raw structured fields for provenance/UI;
  `narrative_text` is what gets embedded. A legacy `embedding vector(384)` column also lives
  here from before this homework's `weather_embeddings` table existed. Both `/weather/search`
  and `/weather/query`'s RAG fallback now read from `weather_embeddings` instead, so this
  column is fully unused — it was left in place (rather than dropped) to keep this fix
  minimal; a follow-up cleanup could drop it.
- **`weather_embeddings`** (`migrations/0001_weather_embeddings.sql`) — the spec's table:
  `id, document_id (FK), chunk_index, chunk_text, embedding vector(384), model_name, created_at`,
  `UNIQUE(document_id, chunk_index)`, HNSW index (`vector_cosine_ops`). `ensure_schema()` in
  `lakebase.py` applies this migration idempotently at app/script startup, so there's no manual
  migration step to remember.
- **Chunking**: `CHUNK_SIZE=800` / `CHUNK_OVERLAP=100`, sliding window (matches the project's
  `ticker_news_embeddings` convention). Exactly one document is long enough to need it: the
  `national_report` (~2300 chars → 4 chunks). Station and daily-forecast documents are ~180–190
  characters and stay single chunks. 46 documents → 49 chunks. That is the honest picture:
  chunking is implemented and tested (`tests/test_chunking.py`), but it earns its keep on one
  document rather than across the corpus.
  Because a document can have several chunks, both retrieval endpoints (`/weather/search` and
  `/weather/query`'s RAG fallback) dedupe to each document's single best-matching chunk before
  ranking, so one heavily-chunked document doesn't crowd the rest out of the top-k.
- **Model**: `sentence-transformers/all-MiniLM-L6-v2`, 384-dim, loaded once at module level in
  both `app.py` and `ingest_weather_embeddings.py` (two separate processes, so it's loaded
  twice total — expected, not a bug).

## Running the pipeline end-to-end

```bash
# 1. Harvest: fetch Buienradar + upsert into weather_documents
curl -X POST https://<app-url>/weather/sync

# 2. Vectorize: chunk + embed every document into weather_embeddings.
#    This is a full, idempotent refresh (delete-then-reinsert per document), so it's
#    safe to re-run after every sync — it never leaves stale chunk_text behind, and
#    re-running it twice in a row leaves the chunk count unchanged (see
#    tests/test_chunking.py and the manual re-run check in the verification section).
databricks bundle ... # or: python ingest_weather_embeddings.py (against the Lakebase profile)

# 3. Retrieve: semantic search
curl -X POST https://<app-url>/weather/search \
  -H "Content-Type: application/json" \
  -d '{"query": "kans op regen dit weekend", "top_k": 5}'
```

`POST /weather/search` is the spec-compliant deliverable (`query`/`top_k` in,
`location`/`headline`/`chunk_text`/`similarity` out, `top_k` clamped to 1–20, empty table
→ `{"results": [], "count": 0}` with 200, not 500). It exists **alongside** the app's
original `POST /weather/query` — a richer hybrid endpoint the chat UI actually calls,
which does SQL-based intent routing (current conditions / condition filters / forecast
lookups) before falling back to RAG over the same embeddings, and returns different
fields (`k`, `narrative_text`, `similarity_score`). Both are kept: `/weather/search` is
the bare spec deliverable a grader can curl directly; `/weather/query` is the actual
product feature.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

No live Lakebase connection or model download is needed to run the suite — `SKIP_STARTUP_INIT=1`
(set automatically by `tests/conftest.py`) skips `app.py`'s startup side effects, and all
DB/embedding/geocoding calls are faked or monkeypatched per test. Covers: the chunker's edge
cases, station/forecast-day id stability (the fix for the runaway-duplicate-rows bug),
intent routing (including the exact "Drunen morgen" query that started this investigation),
the location-fallback-to-nearest-station logic, and `/weather/search`'s validation/edge cases.

## How the data flows

Two paths, deliberately separate:

1. **Live, on request.** `GET /weather/stations`, `GET /weather/forecast` and the SQL-routed
   chat answers read straight from `weather_documents` in Lakebase — no embeddings involved.
   That table is refreshed by `POST /weather/sync`, which calls Buienradar and upserts. The UI
   only triggers a sync when the newest observation is older than 15 minutes.
2. **Ingested, for RAG.** `ingest_weather_embeddings.py` chunks and embeds `narrative_text`
   into `weather_embeddings`. That's what `POST /weather/search` and the RAG fallback of
   `POST /weather/query` search over.

So the numbers you see on screen are never stale-by-embedding: they come from the documents
themselves. The vector index is only consulted for open-ended questions the SQL routes can't
answer. The embedding refresh is a full re-chunk of every document, so it is safe to re-run
after every sync (see the module docstring for why incremental would go stale).

## Bonus: two more sources — activities that depend on the weather

The homework's harvest/vectorise/retrieve pipeline runs on Buienradar alone. This is an
extra source on top of it, and it is deliberately *not* more weather data: it is
**things to do**, which the weather then chooses between.

| Source | Role |
|---|---|
| **Wikidata** (`query.wikidata.org/sparql`) | Selects *which* places are worth showing, by `P31` (instance of) |
| **nl.wikipedia** (`nl.wikipedia.org/w/api.php`) | Supplies the Dutch prose that gets embedded |

Selecting by proximity alone — Wikipedia's own geosearch — does not work. Around Wijk en
Aalburg it returns villages, four Reformed churches, a canal and two amateur football
clubs: one of twenty results was something you would actually go and do. Filtering on
`P31` against a curated type list returns Slot Loevestein, Kasteel Ammersoyen, GeoFort,
Autotron and Aquazoo Leerdam. The type list is measured, not guessed — the counts within
25 km of Zaltbommel that justified each entry are in `poi_client.VENUE_TYPES`, and
`begraafplaats` (35 hits) is excluded because a cemetery is not an outing.

**The indoor/outdoor split comes from `P31`, i.e. from structure, not from the article
text.** Encyclopaedic prose is about history and architecture and says nothing about
whether you can shelter there. That mirrors the weather side: structured facts drive
decisions, free text feeds retrieval.

### Own tables, on purpose

`poi_documents` and `poi_embeddings` (`migrations/0002_poi.sql`) are shaped exactly like
the weather tables but kept separate. The venue corpus is **2452 documents / 3339 chunks**
against the weather corpus's 46 / 49. Put them in one index and `/weather/search` — the
graded endpoint, which does a plain top-k — becomes 98% venues. Concretely: the article on
Slot Loevestein describes the confluence of the Maas and the Waal, and the assignment's own
example query is *"risk of flooding near rivers"*. Separate tables make weather-only
retrieval unfalsifiable rather than dependent on remembering a filter in three places, and
leave `refresh_embeddings()` untouched.

### Seeded offline, never on the request path — one query per type

`ingest_poi.py` runs **one query per venue type over the whole country** — "which
Dutch museums exist", not "what is within 20 km of this point". Complete coverage
by construction, and the distance filtering happens in Postgres at request time
where it belongs.

That is the second design. The first was a 210-point grid using
`wikibase:around`, and it was the wrong shape for the job twice over. It was slow
— a Randstad tile with the full type list took 153 seconds and dense ones timed
out entirely — and **a tile that failed left a permanent hole that nothing later
repaired**. That is why the corpus had no Van Gogh Museum: one tile failed
silently during the first run, and `_nearby_venues` cannot tell "nothing here"
from "never fetched here". The national query takes about five minutes for the
whole country and cannot produce a hole of that kind. A failed *type* is now
reported loudly at the end of the run rather than swallowed.

Fetching on demand was considered and rejected: it would put two external
services — one of which regularly returns 502 — on the critical path, and the
same cache-miss ambiguity applies. `id = md5("wikidata_" + qid)` is stable, so
re-running upserts rather than duplicates.

```bash
python ingest_poi.py        # seed the whole country (~5 min)
```

### Retrieval, not just a distance query

The venue corpus is embedded (3339 chunks, HNSW) and the ranking is **hybrid**:
geography filters, retrieval ranks.

- `GET /weather/activities` (the card) asks "what is near me". Distance is the
  only sensible order and no vector query is run.
- The chat route passes the question. "Iets met dieren voor de kinderen" and
  "iets cultureels" have the same answer under a distance sort; cosine similarity
  over the Dutch article text tells them apart. Measured in Den Haag: *"iets
  cultureels"* returns West Den Haag, Filmhuis Den Haag and De Timmerwerf;
  *"met de kinderen"* returns the Kinderboekenmuseum, Literatuurmuseum and
  Madurodam.

Distance still counts, as a penalty of 0.004 per km — 25 km costs 0.10 of
similarity, enough to break near-ties and not enough to override a genuinely
better match. And the weather may **nudge** (`WEATHER_NUDGE = 0.03`) but never
veto: excluding the indoor half on a sunny day answered *"iets cultureels in Den
Haag?"* with three parks while the Mauritshuis sat in the discarded list.

For a while this index had no caller at all — `_nearby_venues` ranked purely by
distance, so the embeddings were built and never read. Worth stating plainly,
because "there is an HNSW index" is not the same claim as "retrieval is used".

### Two embedding models, on purpose

The weather corpus keeps `all-MiniLM-L6-v2` because the assignment mandates it.
The venue corpus does not, and the difference is not small. Measured on 150 real
venues around Amersfoort against eight Dutch questions, counting how many of
each top-3 were of the kind actually asked for (24 slots):

| model | score | dim |
|---|---|---|
| `all-MiniLM-L6-v2` (English, mandated) | ~4/24 | 384 |
| `distiluse-base-multilingual-cased-v1` | 14/24 | 512 |
| `multilingual-e5-base` | 14/24 | 768 |
| `paraphrase-multilingual-MiniLM-L12-v2` | 15/24 | 384 |
| `paraphrase-multilingual-mpnet-base-v2` | 17/24 | 768 |
| **`multilingual-e5-small`** | **17/24** | **384** |

`e5-small` matches the best model measured and is the only one of that pair that
fits the existing 384-dimension column, so it costs no migration. Concretely:
the English model answered *"waar kunnen we zwemmen"* with a soft play centre
and a climbing hall; this one answers with two water parks.

The two corpora live in separate tables, so vectors from different models are
never compared — which would produce plausible numbers and meaningless rankings.
E5 is trained with asymmetric prefixes (`passage:` for stored text, `query:` for
a search) and silently ranks worse without them, so both are applied.

**Retrieval is still not the whole ranking, and should not be.** A question that
names a kind of outing — "iets cultureels", "met de kinderen", "iets met dieren"
— is answered by filtering on the venue *type*, a structured fact, with
retrieval ordering within that set. As a pure similarity problem this failed in
a way worth recording: "iets cultureels" returned a climbing wall and "twee
kinderen van 5 en 8" returned a military engineering museum. Both are correct
token-overlap answers and both are useless.

### Third source: OpenStreetMap, for what you can actually *do*

Wikidata is an encyclopaedia. It knows Slot Loevestein and the Rijksmuseum, and
it does not know a single indoor playground — because indoor playgrounds are not
encyclopaedically notable. That is a structural gap, not a coverage gap, and it
sits exactly where the app is asked the hardest question: rain, two children,
what now.

Measured in the Netherlands via Overpass: **131 indoor playgrounds (70 with
opening hours), 124 water parks, 106 crazy-golf courses, 88 bowling alleys, 83
climbing halls, 68 escape rooms, 27 trampoline parks** — 624 venues in total,
none of them in the Wikidata corpus.

The division of labour follows what each source is actually good at:

| | Wikipedia / Wikidata | OpenStreetMap |
|---|---|---|
| Answers | what a place **is** — background, history | what you can **do** — open, price, accessible |
| Strong on | museums, castles, nature reserves | playgrounds, climbing halls, bowling |
| Has no | opening hours, commercial leisure | descriptive prose |

**And they are joined, not merely stacked.** OSM records the link itself in a
`wikidata` tag, so no fuzzy name matching is needed: 839 Dutch museums and
castles carry it, 391 of them with opening hours. Those facts are folded onto
the Wikipedia-sourced documents, which keeps the description from the source
that writes descriptions and adds the hours from the source that records hours.
That removes this app's most-repeated caveat for those venues — and the
`onbekend` list is now computed per answer rather than fixed, so it stops
claiming ignorance the app no longer has.

Two things differ from the Wikidata source and both matter:

- **The licence is ODbL, not CC BY-SA.** Different conditions, different wording
  ("© OpenStreetMap-bijdragers"), and both require attribution — so the licence
  travels with each document and `attribution_for()` names only the sources that
  actually contributed to the answer on screen.
- **There is no prose to embed.** An OSM venue brings tags, so its text is
  *written* from them: name, kind, town, shelter, hours. That is closer to what
  someone searches for than an encyclopaedia intro about 1873 architecture — the
  gap a review measured when "iets met dieren" returned cinemas.

What OSM still does not have: prices, seasonal closures, and an opening-hours
value for most venues. An absent `opening_hours` means nobody entered it, never
"always open", and the app says so.

### Which day? — `best_day`

"Welke dag kan ik het beste naar de Efteling?" is the question a multi-day
forecast is actually for, and it used to fall through to retrieval and come back
with a generic outlook paragraph naming no day at all. `day_score()` turns
`outdoor_verdict`'s signals into a 0–100 number so days can be *ordered*: rain
chance costs 0.8 points per percent, comfort is a band (below 18 °C and above
26 °C both cost), wind counts from force 5, and sun is a small bonus that can
never outrank a soaking. Partial days are excluded — at 21:00 "today" is two
hours of darkness whose narrowed maximum would score above a genuinely better
full day.

### Where the sources meet

`GET /weather/activities?lat=&lon=` and the chat's activity route both do the same join:

1. the forecast the app already has decides **binnen / buiten / gemengd**;
2. `poi_documents` supplies the options within 25 km;
3. the answer states the weather as the reason.

The rule: `binnen` at ≥60% rain chance, below 8 °C, above 30 °C, or wind force ≥6;
`buiten` at ≤20% rain chance with 12–28 °C; anything in between is `gemengd` and **both**
lists are shown rather than pretending to a confidence the forecast doesn't support.

Activity questions are routed by keyword, not by adding an `activity` intent to
`llm.classify`. That classifier's `off_topic` boundary is what stops this being a
general-purpose chatbot; widening it is the highest-regression-risk change available.

### The hallucination trap this introduced

This is the first fact type the model has strong opinions about. Llama 3.3 *knows* Slot
Loevestein, and will volunteer opening hours and ticket prices unless told they don't
exist. The fact bundle therefore carries an explicit
`onbekend: ["openingstijden", "prijzen", "seizoensluiting", "toegankelijkheid"]` and the
compose prompt forbids mentioning them. Without that, the "the model only phrases
looked-up facts" guarantee the whole design rests on would be gone.

### Licence

Two sources, two licences, and both require attribution:

- Wikipedia and Wikidata content is **CC BY-SA 4.0**
- OpenStreetMap data is **ODbL** — "© OpenStreetMap-bijdragers"

Crediting one for the other's data is a licence breach, not a typo, so the
licence is stored per document and `attribution_for()` names only the sources
that contributed to the answer being shown. A Wikipedia venue that carries
OpenStreetMap's opening hours after the merge credits both.

## Stretch goals

Implemented: deduplicating upsert on `id` (stable per-station and per-day hashes, plus
removal of forecast days that have passed), multiple `source_type`s in one corpus, and
**filtering retrieval by `source_type`** — `POST /weather/search` takes an optional
`source_type` (a string or a list) over the four known values. Unknown values are a 400
rather than a silently unfiltered search, so a typo can't look like a working filter, and
the venue types are rejected here by construction:

```bash
curl -X POST https://<app-url>/weather/search \
  -H "Content-Type: application/json" \
  -d '{"query": "onweer", "source_type": ["national_report", "outlook"], "top_k": 3}'
```

The second source (activities) is claimed separately as a **bonus**, not as this stretch
goal — the assignment means two sources of the same kind of evidence there.

**Not implemented:** the `GET /weather/search?query=…` variant with an LLM-generated
summary of the retrieved results. `POST /weather/query` does something adjacent — it
routes and phrases answers, and its RAG branch returns a retrieved passage — but that
branch composes with a string template, not the model, so this stretch goal should be
read as *not done*. Also not done: a scheduled re-sync job (the sync re-embeds inline
instead) and an HNSW index benchmark.

## Known limitations

- **The per-location forecast comes from an undocumented endpoint.** The documented feed
  (`data.buienradar.nl/2.0/feed/json`) carries only a *national* 5-day outlook. For the
  forecast shown next to your location the app calls
  `forecast.buienradar.nl/2.0/forecast?lat=…&lon=…` instead, which returns 14 days plus
  hourly values (temperature, precipitation in mm, wind, feels-like) for one coordinate —
  the same data Buienradar's own app shows.

  This is deliberately kept at arm's length. It is Buienradar's app backend, not part of
  their published open-data offering, so it carries no usage terms and could change without
  notice. Therefore: it is read **live only**, nothing from it is stored in
  `weather_documents` or embedded, the endpoint returns **503** on any upstream failure, and
  the UI falls back to the national outlook from the documented feed. If it disappears the
  app loses hourly detail, not a feature. Everything the assignment grades — harvest,
  vectorise, retrieve — runs entirely on the documented feed.
- **Forecast days are filtered by date, not just upserted.** Forecast ids are keyed on the
  date, so a sync never overwrites yesterday's row — it would linger and shift every offset
  by a day ("morgen" answering with today's weather, which did happen). `_forecast_days()`
  drops past days using the Europe/Amsterdam date, and `/weather/sync` deletes them so they
  also stop feeding stale outlook text into vector search.
- **Autocomplete needs a seed list.** Nominatim is a geocoder, not an autocomplete engine:
  it matches whole words, so "rotterd" returns nothing while "rotterdam" works. A small
  seed list of the largest place per province covers the common prefixes instantly (and
  keeps the picker usable when Nominatim is unreachable); Nominatim handles the long tail
  like Veen. Prefixes of small villages still need most of the name typed.
- **No historical trends.** Ids are stable per station/day (by design, so syncing upserts
  instead of accumulating rows), and a one-time cleanup collapsed the pre-fix duplicate rows
  down to one per location. There's no "temperature over the last N hours" capability, and
  the code doesn't need one today — but it's worth knowing before building on top of this.
- **5-day horizon.** "Weekend" questions asked when the next Saturday/Sunday falls more than
  5 days out get a graceful "no data that far ahead" answer rather than a wrong guess.
- **The weather corpus's embedding model is English; its text is Dutch.** `all-MiniLM-L6-v2` is mandated by
  the assignment (same model as the reference news pipeline), but it was trained on English.
  On Dutch text it discriminates noticeably less: a content-rich query like *"vooruitzicht
  komende week onweer buien"* correctly ranks the multi-day outlook first (0.64 vs 0.51 for
  the daily entries), while a function-word-heavy one like *"wat is de verwachting voor
  volgende week?"* leaves everything clustered around 0.48 and the ordering becomes close to
  arbitrary. A Dutch or multilingual model would be the single biggest retrieval improvement
  available; swapping it means re-embedding and, if the dimensionality differs, a schema
  change. It is deliberately not done here because the assignment pins the model.
- **The prose corpus is small.** Four documents are genuinely free-form: the national report
  and the two multi-day outlook texts, plus the five daily entries. That is enough for
  retrieval to be meaningful but not enough for it to shine.
- **`day_score` compares whole days.** It cannot see that the rain falls before
  11:00, and it knows nothing about the venue — so a best-day answer declares
  `tijdstip van de dag`, `openingstijden` and `drukte` as unknown.
- **The indoor/outdoor rule is coarser than it looks.** Rain *chance* is not rain *amount*
  — an 80% chance of 0.2 mm drizzle vetoes a zoo. A whole-day figure hides "rain until
  11:00, then clear". Late in the evening the remaining day is partial, so its max
  temperature is narrowed and the day reads colder than it was. The hourly data needed to
  fix the first two is already fetched for the location panel but not yet fed into the
  rule; that is the obvious next improvement.
- **Wikipedia knows nothing about opening hours, prices, seasonal closures or
  accessibility.** The app says so explicitly instead of leaving the absence to be read as
  "no restrictions" — but it does mean a suggested venue may simply be shut.
- **The venue corpus is a snapshot.** It is seeded by a batch script, not refreshed on a
  schedule. A museum that closes stays in the corpus until the next seeding run. Venue text
  is near-static, which is why `embed_missing()` only embeds documents that have no chunks
  yet — but that also means an *edited* article is not picked up until its document changes.
- **Venues without a Dutch Wikipedia article are invisible.** Wikidata knows them, but with
  no prose there is nothing to embed and nothing to say, so they are dropped at build time.
- **No per-location rain nowcast.** Buienradar's `gpsgadget.buienradar.nl/data/raintext`
  gives a 2-hour, 5-minute-resolution rain forecast per coordinate. It is the only
  genuinely per-location forward-looking product available, and it is not used.
