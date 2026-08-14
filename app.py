"""
Flask application for Weather RAG Pipeline.

Serves both a frontend UI and a backend REST API for fetching and storing
Dutch weather forecasts in PostgreSQL (Lakebase) with pgvector support.
"""

from flask import Flask, jsonify, request, send_from_directory
import os
import logging
import re
from datetime import datetime

from sentence_transformers import SentenceTransformer

from weather_client import WeatherClient
from lakebase import get_connection

app = Flask(__name__, static_folder="templates")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load sentence-transformers model globally (cached, avoid reloading per request)
logger.info("Loading sentence-transformers model...")
EMBEDDING_MODEL = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
logger.info("✓ Model loaded (384-dim)")


# ============================================================================
# Utility Functions (copied from OpenWeer)
# ============================================================================

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculate the great-circle distance between two points on Earth.
    
    Args:
        lat1, lon1: First point (degrees)
        lat2, lon2: Second point (degrees)
    
    Returns:
        Distance in kilometers
    
    Implementation from OpenWeer (openweer/api/src/openweer/forecast/observations.py)
    """
    import math
    
    rlat1, rlat2 = math.radians(lat1), math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(rlat1) * math.cos(rlat2) * math.sin(dlon / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def extract_location_from_query(query_text):
    """
    Extract city/station name from a location-based query.
    
    Examples:
        "Wat is het weer in Hoek van Holland?" -> "Hoek van Holland"
        "Hoe is het in Amsterdam?" -> "Amsterdam"
        "weer bij Rotterdam" -> "Rotterdam"
    
    Returns:
        String with location name, or None if no location found
    """
    # Pattern 1: "in <Location>" or "bij <Location>"
    # Match Dutch cities (capitalized words, possibly multi-word)
    patterns = [
        r'\b(?:in|bij|rond|nabij)\s+([A-Z][a-z]+(?:\s+van\s+[A-Z][a-z]+)?(?:\s+[A-Z][a-z]+)?)',
        r'\bweer\s+(?:in|bij|van)\s+([A-Z][a-z]+(?:\s+van\s+[A-Z][a-z]+)?(?:\s+[A-Z][a-z]+)?)',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, query_text)
        if match:
            return match.group(1).strip()
    
    return None


def handle_location_query(location_name):
    """
    Handle location-specific queries using direct SQL lookup.
    
    Args:
        location_name: City or station name (e.g. "Hoek van Holland", "Amsterdam")
    
    Returns:
        Dict with answer and metadata, or None if no match found
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            # Try fuzzy matching on location column using ILIKE
            # This handles "Hoek van Holland" matching "Meetstation Hoek van Holland"
            sql = """
                SELECT DISTINCT ON (location)
                    location,
                    payload,
                    issued_at
                FROM weather_documents
                WHERE location ILIKE %s
                ORDER BY location, issued_at DESC
                LIMIT 1
            """
            
            # Use % wildcards for fuzzy matching
            location_pattern = f'%{location_name}%'
            cur.execute(sql, (location_pattern,))
            row = cur.fetchone()
            
            if not row:
                # No match found - return None to fall back to RAG
                return None
            
            import json
            payload = json.loads(row['payload']) if isinstance(row['payload'], str) else row['payload']
            
            # Extract weather details
            station = row['location']
            temp = payload.get('temperature')
            condition = payload.get('weatherdescription')
            windspeed = payload.get('windspeed')
            humidity = payload.get('humidity')
            
            # Build natural language answer
            answer_parts = [f"Het weer in {station}:"]
            
            if temp is not None:
                answer_parts.append(f"Temperatuur: {temp}°C.")
            
            if condition:
                answer_parts.append(f"Weersconditie: {condition}.")
            
            if windspeed is not None:
                answer_parts.append(f"Windsnelheid: {windspeed} m/s.")
            
            if humidity is not None:
                answer_parts.append(f"Luchtvochtigheid: {humidity}%.")
            
            answer = " ".join(answer_parts)
            
            return {
                'answer': answer,
                'route': 'location_sql',
                'stations': [{
                    'location': station,
                    'temperature': temp,
                    'condition': condition,
                    'windspeed': windspeed,
                    'humidity': humidity
                }]
            }


def route_query_intent(query_text):
    """
    Intelligent intent classification for hybrid routing.
    
    Returns:
        'location': User asks about specific city/place (Drunen, Amsterdam)
        'condition': User asks about weather conditions (waar regent het, warmste plek)
        'narrative': User asks about forecasts/trends (landelijke verwachting, weersomslag)
    """
    query_lower = query_text.lower()
    
    # Pattern 1: Location queries
    # "wat is het weer in X", "hoe is het in X", city names
    location_patterns = [
        r'\b(in|bij|rond|nabij)\s+[A-Z][a-z]+',  # "in Drunen", "bij Amsterdam"
        r'\bweer\s+(in|bij|van)\b',  # "weer in", "weer bij"
    ]
    
    for pattern in location_patterns:
        if re.search(pattern, query_text):  # Case-sensitive for city names
            return 'location'
    
    # Pattern 2: Condition queries (actuele weersconditie)
    # "waar regent het", "warmste plek", "koudste station"
    condition_keywords = [
        'waar regent',
        'waar is het',
        'warmste',
        'koudste',
        'meeste zon',
        'meeste wind',
        'droogste',
        'natste'
    ]
    
    for keyword in condition_keywords:
        if keyword in query_lower:
            return 'condition'
    
    # Pattern 3: Narrative queries (verwachting, trends, advies)
    # "landelijke verwachting", "komt er regen", "wordt het mooi weer"
    narrative_keywords = [
        'verwachting',
        'voorspelling',
        'landelijk',
        'komende dagen',
        'morgen',
        'weekend',
        'weersomslag',
        'trend',
        'wordt het',
        'komt er'
    ]
    
    for keyword in narrative_keywords:
        if keyword in query_lower:
            return 'narrative'
    
    # Default: treat as narrative (RAG can handle general questions)
    return 'narrative'


def synthesize_weather_answer(query_text, results):
    """
    Generate a natural language answer from top vector search results.
    
    Args:
        query_text: The user's question
        results: List of similar weather documents (dicts with location, narrative_text, etc.)
    
    Returns:
        A synthesized answer string
    """
    if not results:
        return "Ik heb helaas geen actuele weergegevens kunnen vinden die bij je vraag passen."
    
    # Take top 5 results for synthesis
    top_results = results[:5]
    
    # Extract key information
    locations = [r['location'] for r in top_results]
    narratives = [r['narrative_text'] for r in top_results if r.get('narrative_text')]
    
    # Try to extract temperature mentions (simple regex approach)
    import re
    temps = []
    for narrative in narratives:
        temp_matches = re.findall(r'(\d+)\s*(?:graden|°C|°)', narrative)
        temps.extend([int(t) for t in temp_matches])
    
    # Build the answer
    answer_parts = []
    
    # Start with query acknowledgment
    answer_parts.append(f"Op basis van je vraag '{query_text}':")
    
    # Temperature summary (if found)
    if temps:
        min_temp = min(temps)
        max_temp = max(temps)
        if min_temp == max_temp:
            answer_parts.append(f"De temperatuur is ongeveer {min_temp}°C.")
        else:
            answer_parts.append(f"De temperaturen variëren van {min_temp}°C tot {max_temp}°C.")
    
    # Location summary
    if len(locations) == 1:
        answer_parts.append(f"Weerstation: {locations[0]}.")
    elif len(locations) > 1:
        answer_parts.append(f"Dit is gemeten bij {len(locations)} weerstations.")
    
    # Add best narrative snippet (first 250 chars of top result)
    if narratives:
        best_narrative = narratives[0][:250]
        if len(narratives[0]) > 250:
            best_narrative += "..."
        answer_parts.append(f"\n\n{best_narrative}")
    
    # Match quality indicator
    if top_results[0].get('similarity_score'):
        score = round(top_results[0]['similarity_score'] * 100, 1)
        answer_parts.append(f"\n\n(Match: {score}%)")
    
    return " ".join(answer_parts)


def handle_condition_query(query_text):
    """
    Handle weather condition queries using structured SQL filtering.
    Examples: "Waar regent het?", "Waar is het het warmst?"
    
    Returns dict with answer and metadata.
    """
    query_lower = query_text.lower()
    
    with get_connection() as conn:
        with conn.cursor() as cur:
            # Determine what condition to filter on
            if 'regent' in query_lower or 'regen' in query_lower:
                # Filter on rain/precipitation in weatherdescription
                sql = """
                    SELECT DISTINCT ON (location)
                        location,
                        payload,
                        issued_at
                    FROM weather_documents
                    WHERE location IS NOT NULL
                      AND payload::jsonb->>'weatherdescription' ILIKE '%regen%'
                    ORDER BY location, issued_at DESC
                    LIMIT 5
                """
                cur.execute(sql)
                rows = cur.fetchall()
                
                if not rows:
                    return {
                        'answer': 'Op dit moment regent het nergens in Nederland volgens de beschikbare meetstations.',
                        'route': 'condition_sql',
                        'stations': []
                    }
                
                import json
                stations = []
                for row in rows:
                    payload = json.loads(row['payload']) if isinstance(row['payload'], str) else row['payload']
                    stations.append({
                        'location': row['location'],
                        'condition': payload.get('weatherdescription'),
                        'temperature': payload.get('temperature')
                    })
                
                locations = [s['location'] for s in stations]
                answer = f"Het regent momenteel bij: {', '.join(locations)}."
                
                return {
                    'answer': answer,
                    'route': 'condition_sql',
                    'stations': stations
                }
                
            elif 'warmst' in query_lower:
                # Find hottest station
                sql = """
                    SELECT DISTINCT ON (location)
                        location,
                        payload,
                        issued_at
                    FROM weather_documents
                    WHERE location IS NOT NULL
                      AND (payload::jsonb->>'temperature')::float IS NOT NULL
                    ORDER BY location, issued_at DESC
                """
                cur.execute(sql)
                rows = cur.fetchall()
                
                import json
                stations = []
                for row in rows:
                    payload = json.loads(row['payload']) if isinstance(row['payload'], str) else row['payload']
                    temp = payload.get('temperature')
                    if temp:
                        stations.append({
                            'location': row['location'],
                            'temperature': temp,
                            'condition': payload.get('weatherdescription')
                        })
                
                if not stations:
                    return {
                        'answer': 'Geen temperatuurdata beschikbaar.',
                        'route': 'condition_sql',
                        'stations': []
                    }
                
                # Find max temperature
                hottest = max(stations, key=lambda s: s['temperature'])
                
                answer = f"Het is het warmst in {hottest['location']} met {hottest['temperature']}°C. Weersconditie: {hottest['condition']}."
                
                return {
                    'answer': answer,
                    'route': 'condition_sql',
                    'stations': [hottest]
                }
            
            else:
                # Generic condition query - fallback to RAG
                return None


@app.route("/")
def index():
    """
    Serve the frontend UI.
    Looks for index.html in the templates directory.
    """
    return send_from_directory("templates", "index.html")


@app.route("/weather/sync", methods=["POST"])
def sync_weather():
    """
    Ingestion endpoint: Fetch weather data from ALL Dutch weather stations via Buienradar API
    and upsert into the weather_documents table.
    
    Accepts optional JSON body:
    {
        "locations": ["City A", "City B"]  # Ignored - all stations are synced
    }
    
    Returns JSON with the count of synced documents:
    {
        "synced_documents": 40
    }
    """
    try:
        # Optional: Parse request body (for API compatibility)
        # Note: locations parameter is ignored - Buienradar returns all stations
        data = request.get_json() or {}
        
        logger.info("Syncing weather data from ALL Buienradar stations")
        
        # Fetch weather documents for ALL Dutch stations
        client = WeatherClient()
        documents = client.fetch_weather()  # No locations needed - fetches all ~40 stations
        
        if not documents:
            return jsonify({
                "synced_documents": 0
            }), 200
        
        logger.info(f"Fetched {len(documents)} weather station document(s)")
        
        # Upsert all documents into PostgreSQL using the get_connection() pattern
        with get_connection() as conn:
            with conn.cursor() as cur:
                # SQL INSERT ... ON CONFLICT DO UPDATE (upsert pattern)
                upsert_sql = """
                    INSERT INTO weather_documents (
                        id, location, source_type, headline, narrative_text,
                        issued_at, payload, synced_at
                    )
                    VALUES (
                        %(id)s, %(location)s, %(source_type)s, %(headline)s,
                        %(narrative_text)s, %(issued_at)s, %(payload)s, %(synced_at)s
                    )
                    ON CONFLICT (id) DO UPDATE SET
                        location = EXCLUDED.location,
                        source_type = EXCLUDED.source_type,
                        headline = EXCLUDED.headline,
                        narrative_text = EXCLUDED.narrative_text,
                        issued_at = EXCLUDED.issued_at,
                        payload = EXCLUDED.payload,
                        synced_at = EXCLUDED.synced_at
                """
                
                # Upsert each document
                for document in documents:
                    cur.execute(upsert_sql, document)
                
                conn.commit()
                
        synced_count = len(documents)
        logger.info(f"Successfully synced {synced_count} weather document(s)")
        
        # Return homework-spec compliant response
        return jsonify({
            "synced_documents": synced_count
        }), 200
        
    except Exception as e:
        logger.error(f"Error syncing weather data: {str(e)}", exc_info=True)
        return jsonify({
            "success": False,
            "error": str(e),
            "message": "Failed to sync weather data"
        }), 500


@app.route("/weather/geocode", methods=["POST"])
def geocode_city():
    """
    Geocode a city name to coordinates.
    
    Accepts JSON body:
    {
        "city": "Drunen"
    }
    
    Returns JSON:
    {
        "city": "Drunen",
        "lat": 51.69,
        "lon": 5.13,
        "display_name": "Drunen, Noord-Brabant, Nederland"
    }
    """
    try:
        data = request.get_json()
        
        if not data or not data.get('city'):
            return jsonify({
                'success': False,
                'error': "'city' field is required"
            }), 400
        
        city = data.get('city').strip()
        logger.info(f"Geocoding city: {city}")
        
        # Use Nominatim OpenStreetMap API (free, no key needed)
        # Add Netherlands country filter to improve accuracy
        import urllib.parse
        import urllib.request
        import json
        
        query = urllib.parse.quote(f"{city}, Netherlands")
        url = f"https://nominatim.openstreetmap.org/search?q={query}&format=json&limit=1&countrycodes=nl"
        
        # Set User-Agent (required by Nominatim)
        req = urllib.request.Request(url, headers={'User-Agent': 'WeatherRAGApp/1.0'})
        
        with urllib.request.urlopen(req, timeout=5) as response:
            results = json.loads(response.read().decode())
        
        if not results:
            return jsonify({
                'success': False,
                'error': f"City '{city}' not found in the Netherlands"
            }), 404
        
        result = results[0]
        lat = float(result['lat'])
        lon = float(result['lon'])
        
        logger.info(f"Geocoded '{city}' to ({lat}, {lon})")
        
        return jsonify({
            'city': city,
            'lat': lat,
            'lon': lon,
            'display_name': result.get('display_name', city)
        }), 200
        
    except urllib.error.URLError as e:
        logger.error(f"Geocoding service error: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Geocoding service temporarily unavailable'
        }), 503
    except Exception as e:
        logger.error(f"Error geocoding city: {str(e)}", exc_info=True)
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route("/weather/user-location", methods=["POST"])
def detect_user_location():
    """
    Auto-detect user's location and find nearest weather station.
    
    Accepts JSON body from browser Geolocation API:
    {
        "lat": 52.3676,
        "lon": 4.9041
    }
    
    Returns nearest station info:
    {
        "station": {
            "location": "Meetstation Schiphol",
            "distance_km": 3.2,
            "temperature": 18,
            "weatherdescription": "Bewolkt"
        }
    }
    """
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({
                'success': False,
                'error': 'Request body is required'
            }), 400
        
        user_lat = data.get('lat')
        user_lon = data.get('lon')
        
        if user_lat is None or user_lon is None:
            return jsonify({
                'success': False,
                'error': "'lat' and 'lon' fields are required"
            }), 400
        
        logger.info(f"Auto-detecting location for user at ({user_lat}, {user_lon})")
        
        # Fetch all stations and find nearest using Haversine
        with get_connection() as conn:
            with conn.cursor() as cur:
                stations_sql = """
                    SELECT DISTINCT ON (location)
                        location,
                        payload,
                        issued_at
                    FROM weather_documents
                    WHERE location IS NOT NULL
                    ORDER BY location, issued_at DESC
                """
                
                cur.execute(stations_sql)
                rows = cur.fetchall()
        
        if not rows:
            return jsonify({
                'success': False,
                'error': 'No weather stations found'
            }), 404
        
        # Calculate distances and find nearest
        import json
        nearest_station = None
        min_distance = float('inf')
        
        for row in rows:
            payload = json.loads(row['payload']) if isinstance(row['payload'], str) else row['payload']
            station_lat = payload.get('lat')
            station_lon = payload.get('lon')
            
            if station_lat and station_lon:
                distance = haversine_km(user_lat, user_lon, station_lat, station_lon)
                
                if distance < min_distance:
                    min_distance = distance
                    nearest_station = {
                        'location': row['location'],
                        'lat': station_lat,
                        'lon': station_lon,
                        'distance_km': round(distance, 1),
                        'temperature': payload.get('temperature'),
                        'weatherdescription': payload.get('weatherdescription'),
                        'windspeed': payload.get('windspeed'),
                        'humidity': payload.get('humidity')
                    }
        
        if not nearest_station:
            return jsonify({
                'success': False,
                'error': 'Could not find nearest station'
            }), 404
        
        logger.info(f"Auto-detected nearest station: {nearest_station['location']} ({nearest_station['distance_km']} km)")
        
        return jsonify({
            'success': True,
            'station': nearest_station
        }), 200
        
    except Exception as e:
        logger.error(f"Error detecting user location: {str(e)}", exc_info=True)
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route("/weather/nearest", methods=["POST"])
def get_nearest_station():
    """
    Find the nearest weather station to given coordinates.
    
    Accepts JSON body:
    {
        "lat": 51.69,
        "lon": 5.13
    }
    
    Returns JSON:
    {
        "station": {
            "location": "Meetstation Gilze-Rijen",
            "lat": 51.5675,
            "lon": 4.9317,
            "distance_km": 8.4,
            "temperature": 12,
            "weatherdescription": "Bewolkt"
        }
    }
    """
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({
                'success': False,
                'error': 'Request body is required'
            }), 400
        
        target_lat = data.get('lat')
        target_lon = data.get('lon')
        
        if target_lat is None or target_lon is None:
            return jsonify({
                'success': False,
                'error': "'lat' and 'lon' fields are required"
            }), 400
        
        logger.info(f"Finding nearest station to ({target_lat}, {target_lon})")
        
        # Fetch all stations
        with get_connection() as conn:
            with conn.cursor() as cur:
                stations_sql = """
                    SELECT DISTINCT ON (location)
                        location,
                        payload,
                        issued_at
                    FROM weather_documents
                    WHERE location IS NOT NULL
                    ORDER BY location, issued_at DESC
                """
                
                cur.execute(stations_sql)
                rows = cur.fetchall()
        
        if not rows:
            return jsonify({
                'success': False,
                'error': 'No weather stations found'
            }), 404
        
        # Calculate distances and find nearest
        import json
        
        nearest_station = None
        min_distance = float('inf')
        
        for row in rows:
            payload = row['payload']
            data_dict = json.loads(payload) if isinstance(payload, str) else payload
            
            station_lat = data_dict.get('lat')
            station_lon = data_dict.get('lon')
            
            if station_lat and station_lon:
                distance = haversine_km(target_lat, target_lon, station_lat, station_lon)
                
                if distance < min_distance:
                    min_distance = distance
                    nearest_station = {
                        'location': row['location'],
                        'lat': station_lat,
                        'lon': station_lon,
                        'distance_km': round(distance, 1),
                        'temperature': data_dict.get('temperature'),
                        'weatherdescription': data_dict.get('weatherdescription'),
                        'icon_url': data_dict.get('icon_url'),
                        'windspeed': data_dict.get('windspeed')
                    }
        
        if not nearest_station:
            return jsonify({
                'success': False,
                'error': 'No stations with valid coordinates found'
            }), 404
        
        logger.info(f"Nearest station: {nearest_station['location']} ({nearest_station['distance_km']} km)")
        
        return jsonify({
            'station': nearest_station
        }), 200
        
    except Exception as e:
        logger.error(f"Error finding nearest station: {str(e)}", exc_info=True)
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route("/weather/stations", methods=["GET"])
def get_stations():
    """
    Get all weather stations with their coordinates.
    
    Returns JSON:
    {
        "stations": [
            {
                "location": "Meetstation Amsterdam",
                "lat": 52.3676,
                "lon": 4.9041,
                "temperature": 12,
                "weatherdescription": "Bewolkt"
            },
            ...
        ]
    }
    """
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                # Get latest weather data per station (most recent issued_at)
                stations_sql = """
                    SELECT DISTINCT ON (location)
                        location,
                        payload,
                        issued_at
                    FROM weather_documents
                    WHERE location IS NOT NULL
                    ORDER BY location, issued_at DESC
                """
                
                cur.execute(stations_sql)
                rows = cur.fetchall()
        
        stations = []
        for row in rows:
            payload = row['payload']
            
            # Parse JSON payload to extract lat/lon and current conditions
            import json
            data = json.loads(payload) if isinstance(payload, str) else payload
            
            station = {
                'location': row['location'],
                'lat': data.get('lat'),
                'lon': data.get('lon'),
                'temperature': data.get('temperature'),
                'weatherdescription': data.get('weatherdescription'),
                'icon_url': data.get('icon_url'),
                'windspeed': data.get('windspeed')
            }
            
            # Only include stations with valid coordinates
            if station['lat'] and station['lon']:
                stations.append(station)
        
        logger.info(f"Returning {len(stations)} weather stations")
        
        return jsonify({
            'stations': stations,
            'count': len(stations)
        }), 200
        
    except Exception as e:
        logger.error(f"Error fetching stations: {str(e)}", exc_info=True)
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route("/weather/query", methods=["POST"])
def query_weather():
    """
    Semantic search endpoint: Find weather documents most similar to the query.
    
    Accepts JSON body:
    {
        "query": "What's the weather like in Amsterdam?",
        "k": 3,  # Optional, defaults to 3
        "station_filter": "Meetstation Gilze Rijen"  # Optional, restrict to specific station
    }
    
    Returns JSON with top-k similar documents:
    {
        "query": "What's the weather like in Amsterdam?",
        "results": [
            {
                "location": "Meetstation Amsterdam",
                "headline": "National forecast title",
                "narrative_text": "Full weather narrative...",
                "issued_at": "2026-08-13T14:30:00",
                "similarity_score": 0.87
            },
            ...
        ],
        "count": 3
    }
    """
    try:
        # Parse request body
        data = request.get_json()
        
        if not data:
            return jsonify({
                "success": False,
                "error": "Request body is required"
            }), 400
        
        query_text = data.get("query")
        if not query_text:
            return jsonify({
                "success": False,
                "error": "'query' field is required"
            }), 400
        
        # Get k parameter (default to 3)
        k = data.get("k", 3)
        
        # Get optional station filter
        station_filter = data.get("station_filter")
        
        # Validate k
        if not isinstance(k, int) or k < 1:
            return jsonify({
                "success": False,
                "error": "'k' must be a positive integer"
            }), 400
        
        # HYBRID ROUTING: Determine query intent
        intent = route_query_intent(query_text)
        logger.info(f"Query: '{query_text}' (intent={intent}, k={k})")
        
        # Route 1: CONDITION QUERY (waar regent het, warmste plek)
        if intent == 'condition':
            result = handle_condition_query(query_text)
            if result:  # Successfully handled
                return jsonify({
                    'query': query_text,
                    'ai_answer': result['answer'],
                    'route': result['route'],
                    'results': result.get('stations', []),
                    'count': len(result.get('stations', []))
                }), 200
            # Else fall through to RAG
        
        # Route 2: LOCATION QUERY (extract station name and query SQL directly)
        if intent == 'location' and not station_filter:
            # Try to extract location from query text
            extracted_location = extract_location_from_query(query_text)
            if extracted_location:
                logger.info(f"Extracted location: '{extracted_location}'")
                result = handle_location_query(extracted_location)
                if result:  # Successfully found station data
                    return jsonify({
                        'query': query_text,
                        'ai_answer': result['answer'],
                        'route': result['route'],
                        'results': result.get('stations', []),
                        'count': len(result.get('stations', []))
                    }), 200
                # Else fall through to RAG
        
        # Route 2b: If station_filter is provided by frontend, use it
        if station_filter:
            logger.info(f"Using station filter: '{station_filter}'")
        
        # Route 3: NARRATIVE QUERY or fallback - use RAG
        logger.info(f"Using RAG (route={intent})")
        
        # Generate embedding for the query using the global model
        query_embedding = EMBEDDING_MODEL.encode(query_text, convert_to_numpy=True)
        query_embedding_list = query_embedding.tolist()
        
        # Execute pgvector similarity search
        with get_connection() as conn:
            with conn.cursor() as cur:
                # Build SQL dynamically based on station filter
                if station_filter:
                    # Filter to specific station
                    similarity_sql = """
                        SELECT 
                            location,
                            headline,
                            narrative_text,
                            issued_at,
                            1 - (embedding <=> %s::vector) AS similarity_score
                        FROM weather_documents
                        WHERE embedding IS NOT NULL
                          AND location = %s
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s
                    """
                    
                    cur.execute(similarity_sql, (
                        query_embedding_list,
                        station_filter,
                        query_embedding_list,
                        k
                    ))
                else:
                    # No filter - search all stations
                    similarity_sql = """
                        SELECT 
                            location,
                            headline,
                            narrative_text,
                            issued_at,
                            1 - (embedding <=> %s::vector) AS similarity_score
                        FROM weather_documents
                        WHERE embedding IS NOT NULL
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s
                    """
                    
                    cur.execute(similarity_sql, (
                        query_embedding_list,
                        query_embedding_list,
                        k
                    ))
                
                rows = cur.fetchall()
        
        # Format results
        results = []
        for row in rows:
            # Convert RealDictRow to regular dict and format timestamps
            result = dict(row)
            
            # Convert timestamp to ISO format string
            if result.get('issued_at'):
                if isinstance(result['issued_at'], datetime):
                    result['issued_at'] = result['issued_at'].isoformat()
            
            results.append(result)
        
        logger.info(f"Found {len(results)} similar document(s)")
        
        # Generate AI answer by synthesizing the top results
        ai_answer = synthesize_weather_answer(query_text, results)
        
        return jsonify({
            "query": query_text,
            "results": results,
            "count": len(results),
            "ai_answer": ai_answer,
            "route": "rag_narrative" if intent == 'narrative' else "rag_fallback"
        }), 200
        
    except Exception as e:
        logger.error(f"Error querying weather data: {str(e)}", exc_info=True)
        return jsonify({
            "success": False,
            "error": str(e),
            "message": "Failed to query weather data"
        }), 500


if __name__ == "__main__":
    # For local development (Databricks App deployment uses a different mechanism)
    port = int(os.environ.get("PORT", 8000))
    app.run(host="0.0.0.0", port=port, debug=True)
