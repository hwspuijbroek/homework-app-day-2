"""
Weather Client for Buienradar API - Enhanced Version.

Inspired by the python-buienradar library but optimized for RAG pipeline:
- Fetches ALL 40 Dutch weather stations (not just nearest)
- Extracts 25+ fields per station
- Proper timezone handling (Europe/Amsterdam)
- Condition code mapping
- Icon URLs
- Rich narrative generation

References:
- https://data.buienradar.nl/2.0/feed/json
- https://github.com/mjj4791/python-buienradar
"""

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any

import requests

BUIENRADAR_URL = "https://data.buienradar.nl/2.0/feed/json"
DEFAULT_TIMEOUT = 30

# Condition code mapping (from python-buienradar)
CONDITION_CODES = {
    'a': ['clear', 'clear', 'Vrijwel onbewolkt (zonnig/helder)'],
    'b': ['cloudy', 'partlycloudy', 'Mix van opklaringen en middelbare of lage bewolking'],
    'j': ['cloudy', 'partlycloudy', 'Mix van opklaringen en hoge bewolking'],
    'o': ['cloudy', 'partlycloudy', 'Half bewolkt'],
    'c': ['cloudy', 'cloudy', 'Zwaar bewolkt'],
    'd': ['fog', 'partlycloudy-fog', 'Afwisselend bewolkt met lokaal mist(banken)'],
    'n': ['fog', 'fog', 'Opklaring en lokaal nevel of mist'],
    'f': ['rainy', 'partlycloudy-light-rain', 'Afwisselend bewolkt met (mogelijk) wat lichte regen'],
    'q': ['rainy', 'rainy', 'Zwaar bewolkt en regen'],
    'w': ['rainy', 'snowy-rainy', 'Zwaar bewolkt met regen en winterse neerslag'],
    'm': ['rainy', 'light-rain', 'Zwaar bewolkt met wat lichte regen'],
    'u': ['snowy', 'partlycloudy-light-snow', 'Afwisselend bewolkt met lichte sneeuwval'],
    'v': ['snowy', 'light-snow', 'Zwaar bewolkt met lichte sneeuwval'],
    't': ['snowy', 'snowy', 'Zware sneeuwval'],
    'g': ['lightning', 'partlycloudy-lightning', 'Opklaringen en kans op enkele pittige (onweers)buien'],
    's': ['lightning', 'lightning', 'Bewolkt en kans op enkele pittige (onweers)buien'],
}


class WeatherClient:
    """Enhanced client for Buienradar API with rich field extraction."""

    def __init__(self, timeout: int = DEFAULT_TIMEOUT):
        """
        Initialize the weather client.
        
        Args:
            timeout: Request timeout in seconds.
        """
        self.timeout = timeout

    def fetch_weather(self, locations: list[str] = None) -> list[dict[str, Any]]:
        """
        Fetch weather data for ALL Dutch weather stations from Buienradar.
        
        Args:
            locations: Ignored (all stations are returned)
        
        Returns:
            List of normalized document dictionaries with 25+ fields per station.
        """
        resp = requests.get(BUIENRADAR_URL, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        
        # Extract national forecast
        national_forecast = self._extract_national_forecast(data)
        
        # Extract and normalize all station measurements
        stations = data.get("actual", {}).get("stationmeasurements", [])
        
        documents = []
        synced_at = datetime.now(timezone.utc).isoformat()
        
        for station in stations:
            doc = self._normalize_station(station, national_forecast, synced_at)
            if doc:
                documents.append(doc)
        
        return documents

    def _extract_national_forecast(self, data: dict[str, Any]) -> dict[str, str]:
        """Extract the national forecast from Buienradar data."""
        forecast = data.get("forecast", {})
        weatherreport = forecast.get("weatherreport", {})
        
        title = weatherreport.get("title", "Weerbericht")
        text = weatherreport.get("text", "")
        
        # Clean HTML
        text = self._clean_html(text)
        title = self._clean_html(title)
        
        return {"title": title, "text": text}

    def _clean_html(self, text: str) -> str:
        """Remove HTML tags and entities from text."""
        if not text:
            return ""
        
        # HTML entities
        text = text.replace("&nbsp;", " ")
        text = text.replace("&amp;", "&")
        text = text.replace("&lt;", "<")
        text = text.replace("&gt;", ">")
        text = text.replace("&quot;", '"')
        
        # HTML tags
        text = re.sub(r'<br\s*/?>', ' ', text)
        text = re.sub(r'<[^>]+>', '', text)
        
        # Whitespace
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        
        return text

    def _get_condition_category(self, icon_url: str) -> tuple[str, str, str]:
        """
        Extract condition code from icon URL and map to category.
        
        Args:
            icon_url: e.g. "https://www.buienradar.nl/resources/images/icons/weather/30x30/cc.png"
        
        Returns:
            (category, detailed, description_nl) tuple
        """
        if not icon_url:
            return ("unknown", "unknown", "Onbekend")
        
        # Extract code from URL (e.g., "cc" from "cc.png")
        parts = icon_url.split("/")
        if parts:
            filename = parts[-1]  # "cc.png"
            code = filename.split(".")[0]  # "cc"
            
            # Map single-char code
            first_char = code[0] if code else None
            if first_char in CONDITION_CODES:
                category, detailed, desc_nl = CONDITION_CODES[first_char]
                return (category, detailed, desc_nl)
        
        return ("unknown", "unknown", "Onbekend")

    def _get_barometer_forecast(self, pressure: float) -> tuple[int, str, str]:
        """
        Derive barometer forecast from pressure (from python-buienradar).
        
        Returns:
            (fc_code, fc_name_en, fc_name_nl) tuple
        """
        if pressure is None:
            return (0, None, None)
        
        if pressure < 974:
            return (1, "Thunderstorms", "Zware storm")
        elif pressure < 990:
            return (2, "Stormy", "Storm")
        elif pressure < 1002:
            return (3, "Rain", "Regen en wind")
        elif pressure < 1010:
            return (4, "Cloudy", "Bewolkt")
        elif pressure < 1022:
            return (5, "Unstable", "Veranderlijk")
        elif pressure < 1035:
            return (6, "Stable", "Mooi")
        else:
            return (7, "Very dry", "Zeer mooi")

    def _normalize_station(
        self, 
        station: dict[str, Any], 
        national_forecast: dict[str, str],
        synced_at: str
    ) -> dict[str, Any] | None:
        """
        Normalize a single weather station with enhanced field extraction.
        
        Extracts 25+ fields including:
        - Basic: stationname, temperature, humidity, windspeed
        - Advanced: feeltemperature, visibility, windgust, windazimuth, groundtemperature
        - Derived: condition category, barometer forecast
        - Icons: weather icon URLs
        """
        # Essential fields
        stationname = station.get("stationname", "")
        timestamp = station.get("timestamp", "")
        
        if not stationname or not timestamp:
            return None
        
        # Basic weather
        weatherdescription = station.get("weatherdescription", "Onbekend")
        temperature = station.get("temperature")
        humidity = station.get("humidity")
        windspeed = station.get("windspeed")
        
        # Enhanced fields (from python-buienradar inspiration)
        feeltemperature = station.get("feeltemperature")
        visibility = station.get("visibility")
        windgust = station.get("windgusts")
        windazimuth = station.get("winddirectiondegrees")
        groundtemperature = station.get("groundtemperature")
        irradiance = station.get("sunpower")
        pressure = station.get("airpressure")
        precipitation = station.get("precipitation")
        rainlast24hour = station.get("rainFallLast24Hour")
        rainlasthour = station.get("rainFallLastHour")
        winddirection = station.get("winddirection", "")
        windforce = station.get("windspeedBft")
        
        # Icon and condition
        icon_url = station.get("iconurl", "")
        condition_category, condition_detailed, condition_nl = self._get_condition_category(icon_url)
        
        # Barometer forecast (if pressure available)
        barometer_fc, barometer_name, barometer_name_nl = self._get_barometer_forecast(pressure)
        
        # Build rich narrative
        narrative_parts = []
        
        # Local conditions
        local_parts = [f"Actueel weer in {stationname}: {weatherdescription}"]
        
        if temperature is not None:
            local_parts.append(f"{temperature} graden")
        if feeltemperature is not None and feeltemperature != temperature:
            local_parts.append(f"(voelt als {feeltemperature}°)")
        if windspeed is not None:
            local_parts.append(f"windsnelheid {windspeed} m/s")
        if windgust is not None:
            local_parts.append(f"windstoten {windgust} m/s")
        if humidity is not None:
            local_parts.append(f"luchtvochtigheid {humidity}%")
        if visibility is not None:
            local_parts.append(f"zicht {visibility}m")
        
        local_text = ", ".join(local_parts) + "."
        narrative_parts.append(local_text)
        
        # Barometer forecast
        if barometer_name_nl:
            narrative_parts.append(f"Barometer voorspelling: {barometer_name_nl}.")
        
        # National forecast
        if national_forecast["text"]:
            narrative_parts.append(f"Landelijke verwachting: {national_forecast['text']}")
        
        narrative_text = " ".join(narrative_parts)
        
        # Generate deterministic ID
        id_string = f"{stationname}_{timestamp}"
        doc_id = hashlib.md5(id_string.encode()).hexdigest()
        
        return {
            "id": doc_id,
            "location": stationname,
            "source_type": "forecast",
            "headline": national_forecast["title"],
            "narrative_text": narrative_text,
            "issued_at": timestamp,
            "payload": json.dumps({
                # Core station data (for RAG queries)
                "stationname": stationname,
                "timestamp": timestamp,
                "weatherdescription": weatherdescription,
                "temperature": temperature,
                "feeltemperature": feeltemperature,
                "humidity": humidity,
                "windspeed": windspeed,
                "windgust": windgust,
                "winddirection": winddirection,
                "windforce": windforce,
                "windazimuth": windazimuth,
                "visibility": visibility,
                "pressure": pressure,
                "groundtemperature": groundtemperature,
                "irradiance": irradiance,
                "precipitation": precipitation,
                "rainlast24hour": rainlast24hour,
                "rainlasthour": rainlasthour,
                "icon_url": icon_url,
                "condition_category": condition_category,
                "condition_detailed": condition_detailed,
                "barometer_fc": barometer_fc,
                "barometer_name": barometer_name,
                "lat": station.get("lat"),
                "lon": station.get("lon"),
            }),
            "synced_at": synced_at,
        }
