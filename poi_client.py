"""
Second data source: activity venues near a coordinate.

Two public APIs, neither requiring a key:

  1. **Wikidata** (`query.wikidata.org/sparql`) selects *which* places are worth
     showing, by `P31` (instance of). This is the important half. Selecting by
     proximity alone — Wikipedia's own geosearch — returns villages, churches,
     canals and amateur football clubs: around Wijk en Aalburg, exactly one of
     twenty results was something you would actually go and do.
  2. **nl.wikipedia** (`nl.wikipedia.org/w/api.php`) supplies the Dutch prose,
     fetched in batches rather than one call per venue.

The indoor/outdoor split comes from `P31`, i.e. from *structure*, not from the
article text — encyclopaedic prose is about history and architecture and says
nothing about whether you can shelter there. That mirrors how the weather side
already works: structured facts drive decisions, free text feeds retrieval.

Content is CC BY-SA 4.0 and must be attributed with a link wherever it is shown.
Wikipedia knows nothing about opening hours, prices or seasons — the app must
never imply otherwise.
"""

import hashlib
import json
import logging
import re
import time
from datetime import datetime, timezone

import requests

from venue_purpose import purpose_sentence

logger = logging.getLogger(__name__)

WIKIDATA_SPARQL_URL = "https://query.wikidata.org/sparql"
WIKIPEDIA_API_URL = "https://nl.wikipedia.org/w/api.php"

# Wikimedia's usage policy requires an identifying User-Agent; a bare
# python-requests default is blocked.
USER_AGENT = "WeatherRAGApp/1.0 (Databricks workshop homework; weather + activities)"

SPARQL_TIMEOUT = 60
WIKIPEDIA_TIMEOUT = 20
EXTRACT_BATCH = 20  # nl.wikipedia caps exlimit at 20 per request
TYPE_BATCH = 5      # types per SPARQL call; see find_venues for why this is small  # nl.wikipedia caps exlimit at 20 per request

# Venue types, with the counts each returned within 25 km of Zaltbommel when this
# list was chosen — the shape of the corpus is measured, not guessed.
#
# Deliberately absent: begraafplaats (Q39614) yielded 35 hits and is not an
# outing; zwembad/kinderboerderij/kunstgalerie returned nothing in NL under the
# obvious Q-ids, so including them only adds query cost.
# Venue types, with nationwide counts (P17=Q55, has coordinates, not dissolved).
#
# The first version of this list was counted within 25 km of Zaltbommel, which
# skewed it badly: it picked the medieval-fortress class Q23413 (116 nationally,
# mostly ruins) and missed Q751876, the ordinary word for a castle — 731 Dutch
# castles carry that and not Q23413, which is why Muiderslot and Kasteel de Haar
# were absent. Q1076486 is gone entirely: it is amateur pitches and private
# training grounds, not outings, and all of them were flagged indoor.
#
# `shelter` is three-valued. A castle is grounds *and* interior; a zoo is mostly
# outdoors but has indoor houses; an open-air museum is both. Forcing those into
# a binary meant they were excluded from half the answers they belonged in.
VENUE_TYPES = {
    # qid: (dutch label, shelter)
    "Q33506": ("museum", "binnen"),
    "Q207694": ("kunstmuseum", "binnen"),          # Rijksmuseum has no Q33506
    "Q2087181": ("museumhuis", "binnen"),          # Anne Frank Huis
    "Q756102": ("openluchtmuseum", "gemengd"),
    "Q41253": ("bioscoop", "binnen"),
    "Q24354": ("theater", "binnen"),
    "Q2281788": ("aquarium", "binnen"),
    "Q1501": ("zwembad", "gemengd"),
    "Q751876": ("kasteel", "gemengd"),
    "Q23413": ("burcht", "gemengd"),
    "Q1785071": ("fort", "gemengd"),
    "Q194195": ("pretpark", "gemengd"),
    "Q2416723": ("themapark", "gemengd"),
    "Q43501": ("dierentuin", "gemengd"),
    "Q459886": ("kinderboerderij", "buiten"),
    "Q22698": ("park", "buiten"),
    "Q1107656": ("tuin", "buiten"),                # Keukenhof's only P31
    "Q167346": ("botanische tuin", "gemengd"),
    "Q1759852": ("beeldenpark", "buiten"),
    "Q473972": ("natuurgebied", "buiten"),
    "Q3220096": ("nationaal park", "buiten"),
}

# The subclass closures of "voormalig bouwwerk" (Q19860854) and "ruïne"
# (Q109607), computed once with `?t wdt:P279* wd:<root>`.
#
# Walking that tree inside every per-tile query is what turned seeding into a
# run of 502s — the same trap the P31 comment already warns about. Materialised
# here it is a cheap VALUES list, and it is what stops a roofless castle ruin
# being offered as somewhere to shelter from the rain.
# European Netherlands. `P17 = Q55` is the Kingdom, which also covers Bonaire,
# Saba and Sint Eustatius — and a coordinate filter is the only thing that keeps
# a fort in Papua out of a list of days out near Maastricht.
NL_BOUNDS = (50.6, 53.8, 3.2, 7.3)  # (min_lat, max_lat, min_lon, max_lon)


def in_european_netherlands(lat, lon):
    min_lat, max_lat, min_lon, max_lon = NL_BOUNDS
    return (lat is not None and lon is not None
            and min_lat <= lat <= max_lat and min_lon <= lon <= max_lon)


NOT_VISITABLE_TYPES = (
    "Q101068465", "Q1015644", "Q105649289", "Q108068044", "Q10857254", "Q10857255",
    "Q109607", "Q111340191", "Q111340366", "Q113410775", "Q11486287", "Q120312",
    "Q120483910", "Q12057303", "Q133444874", "Q134517571", "Q136351774", "Q137873704",
    "Q137884156", "Q1701174", "Q17485079", "Q17715832", "Q1797205", "Q1870700",
    "Q19860854", "Q21177212", "Q28807616", "Q3699034", "Q5397178", "Q57644089",
    "Q58271381", "Q6455119", "Q66361052", "Q74539696", "Q770005", "Q95440280",
    "Q96352513", "Q96353874", "Q96354572", "Q96377522", "Q96378286", "Q96382534",
    "Q96382832", "Q98543464",
)

INDOOR = "poi_indoor"
OUTDOOR = "poi_outdoor"
MIXED = "poi_gemengd"

SHELTER_SOURCE_TYPE = {"binnen": INDOOR, "buiten": OUTDOOR, "gemengd": MIXED}


class PoiUnavailable(Exception):
    """Wikidata or Wikipedia could not be reached."""


def _headers(accept=None):
    headers = {"User-Agent": USER_AGENT}
    if accept:
        headers["Accept"] = accept
    return headers


def _get(url, params, timeout, accept=None, attempts=4):
    """
    A GET that respects Wikimedia's rate limits.

    Seeding the whole country means hundreds of calls in a row, which earns a
    429 within a minute or two if you just hammer away. Back off and retry on
    429/503 rather than dropping the batch — a dropped batch is a hole in the
    corpus that nothing later fills in.
    """
    delay = 2
    for attempt in range(attempts):
        try:
            response = requests.get(url, headers=_headers(accept), params=params, timeout=timeout)
        except requests.exceptions.RequestException as e:
            # A read timeout is the normal response to a dense-city query, and
            # treating it as fatal left permanent holes in the corpus.
            if attempt == attempts - 1:
                raise
            logger.info(f"{type(e).__name__} from {url.split('/')[2]}, retrying in {delay}s")
            time.sleep(delay)
            delay = min(delay * 2, 30)
            continue

        if response.status_code in (429, 502, 503, 504):
            wait = int(response.headers.get("Retry-After") or delay)
            logger.info(f"{response.status_code} from {url.split('/')[2]}, waiting {wait}s")
            time.sleep(wait)
            delay = min(delay * 2, 30)
            continue

        response.raise_for_status()
        return response

    response.raise_for_status()
    return response


_SPARQL_COMMENT = re.compile(r'^\s*#.*$', re.MULTILINE)


def _post(url, query, attempts=4):
    """
    Run a SPARQL query over POST, with the explanatory comments stripped.

    GET puts the whole query — comments and a 44-item VALUES list included — in
    the URL, which is both fragile and slow. The comments matter in the source
    and are noise on the wire.
    """
    body = _SPARQL_COMMENT.sub('', query)
    delay = 2
    for attempt in range(attempts):
        try:
            response = requests.post(
                url, data={"query": body, "format": "json"},
                headers=_headers("application/sparql-results+json"),
                timeout=SPARQL_TIMEOUT)
        except requests.exceptions.RequestException:
            if attempt == attempts - 1:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 30)
            continue

        if response.status_code in (429, 502, 503, 504):
            wait = int(response.headers.get("Retry-After") or delay)
            logger.info(f"{response.status_code} from Wikidata, waiting {wait}s")
            time.sleep(wait)
            delay = min(delay * 2, 30)
            continue

        response.raise_for_status()
        return response

    response.raise_for_status()
    return response


def find_venues(lat: float, lon: float, radius_km: int = 20, limit: int = 60):
    """
    Venues of a known activity type within `radius_km` of a coordinate.

    Queried in small batches of types rather than all at once. `wikibase:around`
    over a dense 20 km radius is heavy, and going from 9 types to 21 pushed the
    Randstad tiles past Wikidata's 60-second limit — Amsterdam failed even with
    every filter removed. Batching keeps each query the size the service can
    actually answer; the cost is a few more round trips per tile, which a
    once-off seeding job can afford.

    Returns a list of dicts with qid, name, type_qid, town and coordinates.
    Raises PoiUnavailable when nothing at all could be fetched, so callers can
    carry on with whatever is already stored.
    """
    venues = {}
    failures = 0
    type_list = list(VENUE_TYPES)

    for batch in _batched(type_list, TYPE_BATCH):
        values = " ".join(f"wd:{qid}" for qid in batch)
        # Ruins and former buildings, plus a few things that are simply not
        # venues: streets, neighbourhoods (several "parks" in the first corpus
        # were residential districts) and cemeteries.
        excluded = " ".join(f"wd:{qid}" for qid in
                            NOT_VISITABLE_TYPES + ("Q79007", "Q123705", "Q39614"))

        # Ordered by distance, not by whatever order the store returns. Without
        # it the LIMIT filled up with museums (44 within 25 km of Zaltbommel) and
        # produced a set that was 100% indoor.
        #
        # Non-transitive P31 on purpose: the `P31/P279*` variant walks the whole
        # subclass tree and times out. The exclusion list above is that walk,
        # computed once (see NOT_VISITABLE_TYPES).
        query = f"""
        SELECT ?item ?itemLabel ?type ?coord ?distance WHERE {{
          SERVICE wikibase:around {{
            ?item wdt:P625 ?coord .
            bd:serviceParam wikibase:center "Point({lon} {lat})"^^geo:wktLiteral .
            bd:serviceParam wikibase:radius "{radius_km}" .
            bd:serviceParam wikibase:distance ?distance .
          }}
          ?item wdt:P31 ?type .
          VALUES ?type {{ {values} }}

          # The seeding grid walks a rectangle over the Netherlands, and that
          # rectangle also contains Flanders, Brussels, Wallonia and Nordrhein-
          # Westfalen. A third of the first corpus was foreign — Aachen, Antwerp
          # — while the generated text asserted "in Nederland".
          ?item wdt:P17 wd:Q55 .

          # Wikidata is an encyclopaedia, not a listings guide: it describes a
          # castle demolished in 1202 and a theme park that shut in 2007 with
          # the same P31 as one open today.
          FILTER NOT EXISTS {{ ?item wdt:P576 ?dissolved }}
          FILTER NOT EXISTS {{ ?item wdt:P3999 ?closed }}
          FILTER NOT EXISTS {{ ?item wdt:P31 ?excluded . VALUES ?excluded {{ {excluded} }} }}
          FILTER NOT EXISTS {{ ?item wdt:P1082 ?population }}

          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "nl,en". }}
        }}
        ORDER BY ?distance
        LIMIT {limit}
        """

        try:
            rows = _post(WIKIDATA_SPARQL_URL, query).json()["results"]["bindings"]
        except Exception as e:
            logger.warning(f"Wikidata batch failed at ({lat}, {lon}): {e}")
            failures += 1
            continue

        for row in rows:
            qid = row["item"]["value"].rsplit("/", 1)[-1]
            type_qid = row["type"]["value"].rsplit("/", 1)[-1]
            point = _parse_point(row.get("coord", {}).get("value"))
            if not point:
                continue

            # One venue can carry several matching types (a castle that is also
            # a museum). Keep the first; the label is what the user sees anyway.
            venues.setdefault(qid, {
                "qid": qid,
                "name": clean_label(row["itemLabel"]["value"]),
                "type_qid": type_qid,
                "town": None,
                "lat": point[0],
                "lon": point[1],
            })

    if failures and not venues:
        raise PoiUnavailable(f"all {failures} type batches failed at ({lat}, {lon})")

    return _annotate(list(venues.values()))


def fetch_all_dutch_venues(qid, label=None):
    """
    Every Dutch venue of one type, in a single query.

    Seeding used a 210-point grid with `wikibase:around` per tile, which was the
    wrong shape for the job twice over. It is slow — a Randstad tile with 21
    types took 153 seconds and dense ones timed out entirely — and a tile that
    fails leaves a permanent hole that nothing later repairs, which is how the
    corpus ended up without the Van Gogh Museum.

    But the question being asked is not "what is near this point"; it is "which
    Dutch venues of this type exist". That needs no geo service at all: type plus
    country plus coordinates, once per type. Complete coverage by construction,
    no grid, no holes, and the distance filtering happens in Postgres at request
    time where it belongs.
    """
    excluded = " ".join(f"wd:{q}" for q in
                        NOT_VISITABLE_TYPES + ("Q79007", "Q123705", "Q39614"))
    query = f"""
    SELECT ?item ?itemLabel ?coord ?townLabel ?website ?visitors ?operator ?links ?partOf WHERE {{
      ?item wdt:P31 wd:{qid} ;
            wdt:P17 wd:Q55 ;
            wdt:P625 ?coord .

      FILTER NOT EXISTS {{ ?item wdt:P576 ?dissolved }}
      FILTER NOT EXISTS {{ ?item wdt:P3999 ?closed }}
      FILTER NOT EXISTS {{ ?item wdt:P31 ?excluded . VALUES ?excluded {{ {excluded} }} }}
      FILTER NOT EXISTS {{ ?item wdt:P1082 ?population }}

      OPTIONAL {{ ?item wdt:P131 ?town }}
      OPTIONAL {{ ?item wdt:P856 ?website }}
      OPTIONAL {{ ?item wdt:P1174 ?visitors }}
      OPTIONAL {{ ?item wdt:P137 ?operator }}
      OPTIONAL {{ ?item wikibase:sitelinks ?links }}

      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "nl,en". }}
    }}
    """
    rows = _post(WIKIDATA_SPARQL_URL, query).json()["results"]["bindings"]

    venues = {}
    for row in rows:
        item_qid = row["item"]["value"].rsplit("/", 1)[-1]
        point = _parse_point(row.get("coord", {}).get("value"))
        if not point or not in_european_netherlands(*point):
            continue
        if not _row_is_notable(row):
            continue
        venues.setdefault(item_qid, {
            "qid": item_qid,
            "name": clean_label(row["itemLabel"]["value"]),
            "type_qid": qid,
            "town": as_town((row.get("townLabel") or {}).get("value")),
            "part_of": (row.get("partOf") or {}).get("value", "").rsplit("/", 1)[-1] or None,
            "lat": point[0],
            "lon": point[1],
        })
    return list(venues.values())


# P131 (located in) usually resolves to a municipality, but for a handful of
# venues the nearest recorded value is the country itself — which produced
# "Avonturenboerderij Molenwaard is een pretpark in Nederland", the exact
# uselessness naming the town was introduced to fix. No town beats a fake one.
NOT_A_TOWN = {"Nederland", "Netherlands", "Koninkrijk der Nederlanden"}


def as_town(value):
    """The town, or None when the answer is really just 'the country'."""
    value = (value or "").strip()
    return None if value in NOT_A_TOWN else (value or None)


def _row_is_notable(row, min_sitelinks=3):
    """
    Would anyone actually go here?

    Visitor numbers, a website or a named operator all indicate a going concern;
    three language versions indicate that anyone cared. Any one is enough — the
    gate exists to remove a private police-cap collection and a plantsoen the
    size of a traffic island, not to demand a marketing department of a small
    regional museum.
    """
    if any(field in row for field in ("website", "visitors", "operator")):
        return True
    try:
        return int((row.get("links") or {}).get("value", 0)) >= min_sitelinks
    except (TypeError, ValueError):
        return False


def _annotate(venues, min_sitelinks=3):
    """
    Add the town, and drop anything nobody would actually visit.

    A second query rather than OPTIONAL clauses in the first: five OPTIONALs
    multiply the rows the geo query has to carry, and dense tiles — Amsterdam,
    Kaatsheuvel — timed out at 60 seconds because of it. That timeout is exactly
    how a corpus ends up with no Van Gogh Museum in it.

    The gate itself: visitor numbers, a website or a named operator all indicate
    a going concern, and three language versions indicate that anyone cared. Any
    one is enough — it is meant to remove a private police-cap collection and a
    plantsoen the size of a traffic island, not to demand a marketing department
    of a small regional museum.
    """
    if not venues:
        return []

    by_qid = {v["qid"]: v for v in venues}
    keep = {}
    for batch in _batched(list(by_qid), 200):
        values = " ".join(f"wd:{qid}" for qid in batch)
        query = f"""
        SELECT ?item ?townLabel ?website ?visitors ?operator ?links WHERE {{
          VALUES ?item {{ {values} }}
          OPTIONAL {{ ?item wdt:P131 ?town }}
          OPTIONAL {{ ?item wdt:P856 ?website }}
          OPTIONAL {{ ?item wdt:P1174 ?visitors }}
          OPTIONAL {{ ?item wdt:P137 ?operator }}
          OPTIONAL {{ ?item wikibase:sitelinks ?links }}
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "nl,en". }}
        }}"""
        try:
            resp = _post(WIKIDATA_SPARQL_URL, query)
            rows = resp.json()["results"]["bindings"]
        except Exception as e:
            # Without the annotation we cannot tell a real venue from a verge, so
            # drop the batch rather than admit everything.
            logger.warning(f"Venue annotation failed for {len(batch)} items: {e}")
            continue

        for row in rows:
            qid = row["item"]["value"].rsplit("/", 1)[-1]
            venue = by_qid.get(qid)
            if not venue:
                continue
            if "townLabel" in row and not venue.get("town"):
                venue["town"] = as_town(row["townLabel"]["value"])
            notable = any(f in row for f in ("website", "visitors", "operator"))
            if not notable:
                try:
                    notable = int((row.get("links") or {}).get("value", 0)) >= min_sitelinks
                except (TypeError, ValueError):
                    notable = False
            if notable:
                keep[qid] = venue

    return list(keep.values())


def clean_label(name):
    """
    Some Wikidata labels carry the quotation marks of the official name, e.g.
    '"Vlijmens Ven, Moerputten & Bossche Broek"'. They read as a mistake in a
    list of places to visit, so strip them.
    """
    return (name or "").strip().strip('"\u201c\u201d').strip()


def _parse_point(wkt):
    """Turn 'Point(5.245 51.807)' into (lat, lon)."""
    if not wkt or not wkt.startswith("Point("):
        return None
    try:
        lon_str, lat_str = wkt[len("Point("):-1].split()
        return float(lat_str), float(lon_str)
    except (ValueError, IndexError):
        return None


def fetch_extracts(qids):
    """
    Dutch intro text per Wikidata id, as {qid: {"title": …, "extract": …}}.

    Wikipedia is queried by article, so this resolves qid → article first via
    `wbgetentities` sitelinks, then pulls extracts in batches of 20. Venues with
    no Dutch article simply don't come back.
    """
    if not qids:
        return {}

    titles_by_qid = {}
    for batch in _batched(list(qids), 50):
        try:
            resp = _get("https://www.wikidata.org/w/api.php", {
                "action": "wbgetentities",
                "ids": "|".join(batch),
                "props": "sitelinks",
                "sitefilter": "nlwiki",
                "format": "json",
            }, WIKIPEDIA_TIMEOUT)
            entities = resp.json().get("entities", {})
        except Exception as e:
            logger.warning(f"Wikidata sitelink lookup failed: {e}")
            continue

        for qid, entity in entities.items():
            title = (entity.get("sitelinks") or {}).get("nlwiki", {}).get("title")
            if title:
                titles_by_qid[qid] = title

    extracts = {}
    title_to_qid = {t: q for q, t in titles_by_qid.items()}

    for batch in _batched(list(titles_by_qid.values()), EXTRACT_BATCH):
        try:
            resp = _get(WIKIPEDIA_API_URL, {
                "action": "query",
                "titles": "|".join(batch),
                "prop": "extracts",
                "exintro": 1,
                "explaintext": 1,
                "exlimit": EXTRACT_BATCH,
                "redirects": 1,
                "format": "json",
            }, WIKIPEDIA_TIMEOUT)
            pages = resp.json().get("query", {}).get("pages", {})
        except Exception as e:
            logger.warning(f"Wikipedia extract batch failed: {e}")
            continue

        for page in pages.values():
            title = page.get("title")
            text = (page.get("extract") or "").strip()
            qid = title_to_qid.get(title)
            if qid and text:
                extracts[qid] = {"title": title, "extract": text}

    return extracts


def _batched(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def build_documents(venues, extracts, synced_at=None):
    """
    Turn venues + their article text into documents in the app's usual shape.

    Venues without a Dutch article are dropped: a document with no narrative
    text has nothing to embed and nothing to say.
    """
    synced_at = synced_at or datetime.now(timezone.utc).isoformat()
    documents = []

    for venue in venues:
        article = extracts.get(venue["qid"])
        if not article:
            continue

        label, shelter = VENUE_TYPES.get(venue["type_qid"], ("bezienswaardigheid", "gemengd"))

        # When Wikidata has no nl/en label, SPARQL hands back the Q-id itself,
        # and users were told to go and visit "Q21000562". The article title is
        # right there and is the actual name.
        name = venue["name"]
        if re.fullmatch(r"Q\d+", name or ""):
            name = article["title"]

        # The first corpus hard-coded "in Nederland" into every description, and
        # a third of it was Belgian or German. Say the town instead — it is what
        # the reader needs, and it cannot be wrong in the same way.
        # And when the town is genuinely unknown, say nothing rather than fall
        # back to "in Nederland": every venue in this corpus is in the
        # Netherlands, so the phrase carries no information and reads as a
        # mistake to anyone who already knows where they are.
        where = f" in {venue['town']}" if as_town(venue.get("town")) else ""

        # Lead with name, type and shelter so the words that distinguish one
        # venue from another sit at the front of the embedded text, then say
        # what someone would come here to do. Wikipedia says what a building is,
        # not what you would do there, and a question is about the second — see
        # venue_purpose.py for the measurement.
        narrative = " ".join(part for part in (
            f"{name} is een {label} ({shelter}){where}.",
            purpose_sentence(label),
            article["extract"],
        ) if part)

        documents.append({
            "id": hashlib.md5(f"wikidata_{venue['qid']}".encode()).hexdigest(),
            "location": name,
            "source_type": SHELTER_SOURCE_TYPE.get(shelter, MIXED),
            "headline": f"{name} ({label})",
            "narrative_text": narrative,
            "issued_at": synced_at,
            "payload": json.dumps({
                "qid": venue["qid"],
                "type_qid": venue["type_qid"],
                "type_label": label,
                "shelter": shelter,
                "town": venue.get("town"),
                "part_of": venue.get("part_of"),
                "lat": venue["lat"],
                "lon": venue["lon"],
                "wikipedia_url": f"https://nl.wikipedia.org/wiki/{article['title'].replace(' ', '_')}",
                "wikipedia_title": article["title"],
                "license": "CC BY-SA 4.0",
            }),
            "synced_at": synced_at,
            "lat": venue["lat"],
            "lon": venue["lon"],
        })

    return documents


def fetch_venue_documents(lat, lon, radius_km=20, limit=60):
    """Everything at once: find venues near a coordinate and describe them."""
    venues = find_venues(lat, lon, radius_km=radius_km, limit=limit)
    extracts = fetch_extracts([v["qid"] for v in venues])
    return build_documents(venues, extracts)
