"""
Third data source: commercial leisure venues from OpenStreetMap.

Wikidata is an encyclopaedia. It knows Slot Loevestein and the Rijksmuseum, and
it does not know a single indoor playground — because indoor playgrounds are not
encyclopaedically notable. That is a structural gap, not a coverage gap, and it
sits exactly where this app is asked the hardest question: rain, two children,
what now.

Measured in the Netherlands: 131 indoor playgrounds (70 with opening hours), 124
water parks, 88 bowling alleys, 83 climbing halls, 68 escape rooms, 27 trampoline
parks. None of these are in the Wikidata corpus, and all of them are the right
answer to "wat kunnen we doen, het regent".

Two things differ from `poi_client` and both matter:

  1. **Licence.** OSM is ODbL, not CC BY-SA. The attribution wording is different
     ("© OpenStreetMap-bijdragers") and it is a licence condition, so the two
     sources carry their licence per document rather than app-wide.
  2. **There is no prose.** A Wikidata venue brings a Wikipedia intro about 1873
     architecture; an OSM venue brings tags. The text embedded here is therefore
     *written* from those tags — name, kind, town, indoor or out — which is
     closer to what someone actually searches for than an architectural history.
"""

import hashlib
import json
import logging
import time
from datetime import datetime, timezone

import requests

from venue_purpose import purpose_sentence

logger = logging.getLogger(__name__)

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
USER_AGENT = "WeatherRAGApp/1.0 (Databricks workshop homework; weather + activities)"
OVERPASS_TIMEOUT = 240

# European Netherlands only. `area["ISO3166-1"="NL"]` is the *kingdom*, so it
# also covers Bonaire, Saba and Sint Eustatius — the first probe returned the
# Curaçao Sea Aquarium as a Dutch day out.
NL_BOUNDS = (50.6, 53.8, 3.2, 7.3)  # (min_lat, max_lat, min_lon, max_lon)

# tag → (dutch label, shelter). Everything here is a place you go *to*, which is
# why `attraction=animal` is absent: those 727 hits are individual enclosures
# inside a zoo ("Humboldt pinguïns", "Het Wad"), not destinations.
VENUE_TAGS = {
    ('leisure', 'indoor_play'): ('speelparadijs', 'binnen'),
    ('leisure', 'trampoline_park'): ('trampolinepark', 'binnen'),
    ('leisure', 'bowling_alley'): ('bowlingbaan', 'binnen'),
    ('leisure', 'escape_game'): ('escaperoom', 'binnen'),
    ('leisure', 'water_park'): ('waterpark', 'gemengd'),
    ('leisure', 'miniature_golf'): ('midgetgolf', 'buiten'),
    ('tourism', 'aquarium'): ('aquarium', 'binnen'),
}

# Climbing halls are tagged as a sports centre plus a sport, so they need their
# own clause rather than a plain tag match.
CLIMBING_LABEL = ('klimhal', 'binnen')

INDOOR = "osm_indoor"
OUTDOOR = "osm_outdoor"
MIXED = "osm_gemengd"
SHELTER_SOURCE_TYPE = {"binnen": INDOOR, "buiten": OUTDOOR, "gemengd": MIXED}

LICENSE = "ODbL — © OpenStreetMap-bijdragers"


class OsmUnavailable(Exception):
    """Overpass could not be reached."""


def _query_body():
    """One Overpass query for every tag we want.

    The public instance rate-limits per *request*, not per result, so asking for
    everything at once is both faster and politer than nine separate calls —
    which is how the first attempt earned a 429 and two 504s.
    """
    clauses = "\n".join(
        f'  nwr["{key}"="{value}"](area.nl);' for key, value in VENUE_TAGS
    )
    clauses += '\n  nwr["leisure"="sports_centre"]["sport"="climbing"](area.nl);'
    return (
        f'[out:json][timeout:{OVERPASS_TIMEOUT}];'
        f'area["ISO3166-1"="NL"][admin_level=2]->.nl;'
        f'({clauses}\n);out center tags;'
    )


def fetch_venues(attempts=5):
    """
    Every Dutch commercial-leisure venue we care about, in one call.

    Raises OsmUnavailable when Overpass cannot be reached, so a seeding run can
    keep whatever it already has rather than losing the corpus to an outage.
    """
    body = _query_body()
    delay = 15

    for attempt in range(attempts):
        try:
            response = requests.post(
                OVERPASS_URL, data={"data": body},
                headers={"User-Agent": USER_AGENT}, timeout=OVERPASS_TIMEOUT + 60)
        except requests.exceptions.RequestException as e:
            if attempt == attempts - 1:
                raise OsmUnavailable(str(e))
            logger.info(f"Overpass {type(e).__name__}, retry in {delay}s")
            time.sleep(delay)
            delay = min(delay * 2, 120)
            continue

        # 429 is "you are querying too fast", 504 is "the query took too long".
        # Both are normal on the public instance and both deserve a wait.
        if response.status_code in (429, 502, 503, 504):
            logger.info(f"Overpass {response.status_code}, retry in {delay}s")
            time.sleep(delay)
            delay = min(delay * 2, 120)
            continue

        try:
            response.raise_for_status()
            elements = response.json()["elements"]
        except Exception as e:
            raise OsmUnavailable(str(e))

        return [v for v in (_parse_element(e) for e in elements) if v]

    raise OsmUnavailable(f"Overpass unreachable after {attempts} attempts")


def _parse_element(element):
    """One Overpass element to a venue dict, or None if it is not usable."""
    tags = element.get("tags") or {}
    name = (tags.get("name") or "").strip()
    if not name:
        # An unnamed venue cannot be suggested — "ga naar het zwembad" is not an
        # answer without knowing which one.
        return None

    lat, lon = _coordinates(element)
    if lat is None or not _in_european_netherlands(lat, lon):
        return None

    label, shelter = _classify(tags)
    if not label:
        return None

    return {
        "osm_id": f"{element.get('type', 'node')}/{element.get('id')}",
        "name": name,
        "label": label,
        "shelter": shelter,
        "lat": lat,
        "lon": lon,
        "town": tags.get("addr:city"),
        # The fields Wikipedia does not have, and the reason this source exists.
        "opening_hours": tags.get("opening_hours"),
        "website": tags.get("website") or tags.get("contact:website"),
        "wheelchair": tags.get("wheelchair"),
        "fee": tags.get("fee"),
    }


def _coordinates(element):
    """Nodes carry lat/lon; ways and relations carry a computed centre."""
    if element.get("lat") is not None:
        return element["lat"], element["lon"]
    centre = element.get("center") or {}
    return centre.get("lat"), centre.get("lon")


def _in_european_netherlands(lat, lon):
    min_lat, max_lat, min_lon, max_lon = NL_BOUNDS
    return min_lat <= lat <= max_lat and min_lon <= lon <= max_lon


def _classify(tags):
    """(label, shelter) for a venue, from its tags."""
    if tags.get("leisure") == "sports_centre" and tags.get("sport") == "climbing":
        return CLIMBING_LABEL

    for (key, value), classification in VENUE_TAGS.items():
        if tags.get(key) == value:
            return classification
    return None, None


def fetch_practical_facts(attempts=5):
    """
    Opening hours and access details for venues that OSM and Wikidata share.

    The two sources describe the same museums and castles from opposite sides:
    Wikipedia says what a place is, OSM says whether you can get in on a Tuesday.
    OSM records the link itself in a `wikidata` tag, so the join needs no fuzzy
    name matching — measured: 839 Dutch museums and castles carry that tag, 391
    of them with opening hours.

    That removes this app's most-repeated caveat for those venues. It does not
    remove it everywhere: OSM's data is contributed, so an absent value means
    "nobody entered it", never "always open".

    Returns {wikidata_qid: {...facts...}}.
    """
    query = (
        f'[out:json][timeout:{OVERPASS_TIMEOUT}];'
        f'area["ISO3166-1"="NL"][admin_level=2]->.nl;'
        f'('
        f'  nwr["tourism"="museum"]["wikidata"](area.nl);'
        f'  nwr["historic"="castle"]["wikidata"](area.nl);'
        f'  nwr["tourism"="zoo"]["wikidata"](area.nl);'
        f'  nwr["tourism"="theme_park"]["wikidata"](area.nl);'
        f'  nwr["tourism"="attraction"]["wikidata"](area.nl);'
        f'  nwr["leisure"="park"]["wikidata"](area.nl);'
        f'  nwr["amenity"="theatre"]["wikidata"](area.nl);'
        f');out center tags;'
    )
    delay = 15

    for attempt in range(attempts):
        try:
            response = requests.post(
                OVERPASS_URL, data={"data": query},
                headers={"User-Agent": USER_AGENT}, timeout=OVERPASS_TIMEOUT + 60)
        except requests.exceptions.RequestException as e:
            if attempt == attempts - 1:
                raise OsmUnavailable(str(e))
            time.sleep(delay)
            delay = min(delay * 2, 120)
            continue

        if response.status_code in (429, 502, 503, 504):
            logger.info(f"Overpass {response.status_code}, retry in {delay}s")
            time.sleep(delay)
            delay = min(delay * 2, 120)
            continue

        try:
            response.raise_for_status()
            elements = response.json()["elements"]
        except Exception as e:
            raise OsmUnavailable(str(e))

        facts = {}
        for element in elements:
            tags = element.get("tags") or {}
            qid = tags.get("wikidata")
            if not qid or not qid.startswith("Q"):
                continue
            practical = {
                key: tags.get(source)
                for key, source in (("opening_hours", "opening_hours"),
                                    ("website", "website"),
                                    ("wheelchair", "wheelchair"),
                                    ("fee", "fee"))
                if tags.get(source)
            }
            if not practical:
                continue
            # Several OSM objects can carry the same qid (a building and its
            # grounds). Keep the richest.
            if len(practical) > len(facts.get(qid, {})):
                facts[qid] = practical
        return facts

    raise OsmUnavailable(f"Overpass unreachable after {attempts} attempts")


def merge_practical_facts(documents, facts):
    """
    Fold OSM's practical facts into Wikidata-sourced documents.

    Only the payload changes, plus one sentence of narrative: the description
    stays Wikipedia's, because that is what Wikipedia is good at. Both licences
    then apply to the document, so both are recorded.
    """
    merged = 0
    for document in documents:
        # psycopg2 decodes a jsonb column to a dict, while a freshly built
        # document carries the JSON string it will be written as. Both reach
        # this function, and assuming either one crashes on the other.
        raw = document["payload"]
        payload = json.loads(raw) if isinstance(raw, (str, bytes)) else dict(raw or {})

        # Normalise every document, not only the matched ones. psycopg2 decodes a
        # jsonb column to a dict and refuses to write one back ("can't adapt type
        # 'dict'"), so leaving the untouched documents as they came out of the
        # database broke the upsert of the whole batch.
        document["payload"] = json.dumps(payload, ensure_ascii=False)

        practical = facts.get(payload.get("qid"))
        if not practical:
            continue

        payload.update(practical)
        payload["praktische_info_bron"] = "OpenStreetMap"
        payload["license"] = f"{payload.get('license', '')} + {LICENSE}".strip(" +")
        document["payload"] = json.dumps(payload, ensure_ascii=False)

        if practical.get("opening_hours"):
            document["narrative_text"] += (
                f" Openingstijden volgens OpenStreetMap: {practical['opening_hours']}.")
        merged += 1

    return merged


def build_documents(venues, synced_at=None):
    """
    Turn venues into documents in the app's usual shape.

    The narrative is *written*, not quoted: OSM has no prose. That turns out to
    be an advantage — a Wikidata venue embeds an encyclopaedia intro about when
    a building was constructed, while this embeds what the place is, where it is
    and whether you can shelter in it, which is what people search for.
    """
    synced_at = synced_at or datetime.now(timezone.utc).isoformat()
    documents = []

    for venue in venues:
        # Say nothing rather than "in Nederland": every venue in this corpus is
        # in the Netherlands, so the phrase adds no information, and OSM leaves
        # the town blank often enough that it appeared on 256 of them.
        where = f" in {venue['town']}" if venue.get("town") else ""
        sentences = [
            f"{venue['name']} is een {venue['label']} ({venue['shelter']}){where}."
        ]
        # For most OSM venues this is the only sentence with any content in it:
        # a third of the corpus had nothing beyond the line above, which is too
        # little to tell one place from another. See venue_purpose.py.
        purpose = purpose_sentence(venue["label"])
        if purpose:
            sentences.append(purpose)

        # Only state what is actually recorded. An absent opening_hours means
        # nobody has entered it, not that the place is always open.
        if venue.get("opening_hours"):
            sentences.append(f"Openingstijden volgens OpenStreetMap: {venue['opening_hours']}.")
        if venue.get("wheelchair") == "yes":
            sentences.append("Rolstoeltoegankelijk volgens OpenStreetMap.")
        if venue.get("fee") == "no":
            sentences.append("Gratis toegang volgens OpenStreetMap.")

        documents.append({
            "id": hashlib.md5(f"osm_{venue['osm_id']}".encode()).hexdigest(),
            "location": venue["name"],
            "source_type": SHELTER_SOURCE_TYPE.get(venue["shelter"], MIXED),
            "headline": f"{venue['name']} ({venue['label']})",
            "narrative_text": " ".join(sentences),
            "issued_at": synced_at,
            "payload": json.dumps({
                "osm_id": venue["osm_id"],
                "type_label": venue["label"],
                "shelter": venue["shelter"],
                "town": venue.get("town"),
                "lat": venue["lat"],
                "lon": venue["lon"],
                "opening_hours": venue.get("opening_hours"),
                "website": venue.get("website"),
                "wheelchair": venue.get("wheelchair"),
                "fee": venue.get("fee"),
                "bron": "OpenStreetMap",
                "license": LICENSE,
            }),
            "synced_at": synced_at,
            "lat": venue["lat"],
            "lon": venue["lon"],
        })

    return documents
