"""
Weather Client for OpenWeatherMap API 4.0 - CORRECTED ENDPOINTS.

Fetches weather forecast and alert text from OpenWeatherMap API 4.0
and normalizes it into a standardized document schema for storage in PostgreSQL.

Uses the correct API 4.0 endpoints:
- Timeline 1day: /data/4.0/onecall/timeline/1day (for daily summaries)
- Current: /data/4.0/onecall/current (for current weather + alerts)

The API key is stored in a Databricks secret scope and resolved at runtime
via the Databricks SDK - it is never stored in code, env files, or app.yaml.
"""

import base64
import hashlib
import json
import os
from datetime import datetime, timezone
from typing import Any

import requests
from databricks.sdk import WorkspaceClient

GEOCODING_URL = "http://api.openweathermap.org/geo/1.0/direct"
TIMELINE_URL = "https://api.openweathermap.org/data/4.0/onecall/timeline/1day"
CURRENT_URL = "https://api.openweathermap.org/data/4.0/onecall/current"
DEFAULT_TIMEOUT = 30

_w = WorkspaceClient()

_SCOPE = os.environ.get("OWM_SECRET_SCOPE", "openweathermap")
_KEY = os.environ.get("OWM_SECRET_KEY", "openweathermap-api-key")


def _get_api_key() -> str:
    """Fetch and decode the OpenWeatherMap API key from the Databricks secret scope."""
    secret = _w.secrets.get_secret(scope=_SCOPE, key=_KEY)
    return base64.b64decode(secret.value).decode("utf-8")


class WeatherClient:
    """Client for fetching and normalizing weather data from OpenWeatherMap API 4.0."""

    def __init__(self, timeout: int = DEFAULT_TIMEOUT):
        """
        Initialize the weather client.
        
        Args:
            timeout: Request timeout in seconds.
        """
        self.api_key = _get_api_key()
        self.timeout = timeout

    def fetch_weather(self, locations: list[str], limit: int = 50) -> list[dict[str, Any]]:
        """
        Fetch weather data for multiple locations using API 4.0.
        
        Args:
            locations: List of location strings (e.g., ["Drunen, NL", "Amsterdam, NL"])
            limit: Geocoding result limit (default: 50, but typically use 1)
        
        Returns:
            List of normalized document dictionaries ready for database insertion.
        """
        all_documents = []
        
        for location in locations:
            try:
                # Step 1: Get coordinates for the location
                coords = self._geocode_location(location, limit=1)
                if not coords:
                    raise ValueError(f"Could not geocode location: {location}")
                
                lat, lon = coords["lat"], coords["lon"]
                
                # Step 2: Fetch weather data using API 4.0 endpoints
                timeline_data = self._fetch_timeline(lat, lon)
                current_data = self._fetch_current(lat, lon)
                
                # Step 3: Extract and normalize documents
                documents = self._extract_documents(location, timeline_data, current_data)
                all_documents.extend(documents)
                
            except Exception as e:
                # Log error but continue processing other locations
                print(f"Error fetching weather for {location}: {str(e)}")
                continue
        
        return all_documents

    def _geocode_location(self, location: str, limit: int = 1) -> dict[str, Any] | None:
        """
        Geocode a location string to lat/lon coordinates.
        
        Args:
            location: Location string (e.g., "Drunen, NL")
            limit: Maximum number of results
        
        Returns:
            Dictionary with 'lat' and 'lon' keys, or None if not found.
        """
        params = {
            "q": location,
            "limit": limit,
            "appid": self.api_key
        }
        
        resp = requests.get(GEOCODING_URL, params=params, timeout=self.timeout)
        resp.raise_for_status()
        results = resp.json()
        
        if results:
            return {"lat": results[0]["lat"], "lon": results[0]["lon"]}
        return None

    def _fetch_timeline(self, lat: float, lon: float) -> dict[str, Any]:
        """
        Fetch daily timeline data using API 4.0 Timeline endpoint.
        
        Args:
            lat: Latitude
            lon: Longitude
        
        Returns:
            Raw timeline data from OpenWeatherMap
        """
        params = {
            "lat": lat,
            "lon": lon,
            "appid": self.api_key,
            "lang": "nl",
            "units": "metric"
        }
        
        resp = requests.get(TIMELINE_URL, params=params, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def _fetch_current(self, lat: float, lon: float) -> dict[str, Any]:
        """
        Fetch current weather + alerts using API 4.0 Current endpoint.
        
        Args:
            lat: Latitude
            lon: Longitude
        
        Returns:
            Raw current weather data (including alerts) from OpenWeatherMap
        """
        params = {
            "lat": lat,
            "lon": lon,
            "appid": self.api_key,
            "lang": "nl"
        }
        
        resp = requests.get(CURRENT_URL, params=params, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def _extract_documents(self, location: str, timeline_data: dict[str, Any], current_data: dict[str, Any]) -> list[dict[str, Any]]:
        """
        Extract and normalize documents from API 4.0 data.
        
        Extracts two types of documents:
        1. Forecast: From timeline data (data[0].summary)
        2. Alerts: From current data (data.alerts array if present)
        
        Args:
            location: The requested location string
            timeline_data: Raw timeline data from API 4.0
            current_data: Raw current data from API 4.0
        
        Returns:
            List of normalized document dictionaries
        """
        documents = []
        synced_at = datetime.now(timezone.utc).isoformat()
        
        # Extract forecast document from timeline data
        if isinstance(timeline_data, dict) and 'data' in timeline_data:
            data_array = timeline_data['data']
            if isinstance(data_array, list) and len(data_array) > 0:
                first_day = data_array[0]
                summary = first_day.get("summary", "")
                dt = first_day.get("dt", 0)
                
                if summary:
                    forecast_doc = self._normalize_document(
                        location=location,
                        source_type="forecast",
                        headline="Dagelijkse verwachting",
                        narrative_text=summary,
                        issued_at=datetime.fromtimestamp(dt, tz=timezone.utc).isoformat(),
                        payload=first_day,
                        synced_at=synced_at
                    )
                    documents.append(forecast_doc)
        
        # Extract alert documents from current data
        if isinstance(current_data, dict) and 'data' in current_data:
            data_obj = current_data['data']
            if isinstance(data_obj, dict) and 'alerts' in data_obj:
                alerts = data_obj['alerts']
                if isinstance(alerts, list):
                    for alert in alerts:
                        event = alert.get("event", "Weather Alert")
                        description = alert.get("description", "")
                        start = alert.get("start", 0)
                        
                        if description:
                            alert_doc = self._normalize_document(
                                location=location,
                                source_type="alert",
                                headline=event,
                                narrative_text=description,
                                issued_at=datetime.fromtimestamp(start, tz=timezone.utc).isoformat(),
                                payload=alert,
                                synced_at=synced_at
                            )
                            documents.append(alert_doc)
        
        return documents

    def _normalize_document(
        self,
        location: str,
        source_type: str,
        headline: str,
        narrative_text: str,
        issued_at: str,
        payload: dict[str, Any],
        synced_at: str
    ) -> dict[str, Any]:
        """
        Normalize a document into the standardized schema.
        
        Schema:
        - id: MD5 hash of location + source_type + issued_at timestamp
        - location: The requested location string
        - source_type: "forecast" or "alert"
        - headline: Document headline
        - narrative_text: The text to embed
        - issued_at: ISO timestamp
        - payload: Raw JSON dump
        - synced_at: Current ISO timestamp
        
        Args:
            location: Location string
            source_type: "forecast" or "alert"
            headline: Document headline
            narrative_text: Main text content
            issued_at: When the document was issued
            payload: Raw data
            synced_at: When the document was synced
        
        Returns:
            Normalized document dictionary
        """
        # Generate deterministic ID using MD5 hash
        id_string = f"{location}_{source_type}_{issued_at}"
        doc_id = hashlib.md5(id_string.encode()).hexdigest()

        return {
            "id": doc_id,
            "location": location,
            "source_type": source_type,
            "headline": headline,
            "narrative_text": narrative_text,
            "issued_at": issued_at,
            "payload": json.dumps(payload),
            "synced_at": synced_at,
        }
