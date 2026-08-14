# Migration from Buienradar to OpenWeatherMap

This document summarizes the changes made to migrate from Buienradar to OpenWeatherMap API.

## Overview

The Weather RAG Pipeline has been updated to use OpenWeatherMap's comprehensive weather API instead of the Dutch-only Buienradar service. This enables:
- Multi-location support (any location worldwide)
- Weather alerts in addition to forecasts
- More detailed weather data
- Better API reliability and documentation

## Files Changed

### 1. `weather_client.py` (Complete Rewrite)

**Old Behavior:**
- Fetched single Dutch national forecast from Buienradar
- Single document per sync
- Fixed location: "Nederland"

**New Behavior:**
- Fetches weather for multiple user-specified locations
- Two-step process:
  1. Geocoding API: location string → lat/lon
  2. One Call API 3.0: lat/lon → weather data
- Extracts two document types per location:
  - **Forecast**: Daily summary (`daily[0].summary`)
  - **Alerts**: Weather warnings (if present)
- Multiple documents per sync

**Key Changes:**
```python
# Old
def fetch_forecast() -> dict

# New  
def fetch_weather(locations: list[str], limit: int = 50) -> list[dict]
```

**Document ID Generation:**
```python
# Old: "NL_forecast_" + published_date
# New: location + source_type + timestamp
id_string = f"{location}_{source_type}_{issued_at}"
```

### 2. `app.py`

**Old `/weather/sync` Endpoint:**
- No request body
- Single hardcoded location
- Returns single document ID

**New `/weather/sync` Endpoint:**
- Accepts POST JSON body:
  ```json
  {
    "locations": ["City, Country", ...],
    "limit": 50
  }
  ```
- Processes multiple locations
- Returns:
  ```json
  {
    "success": true,
    "synced_count": 6,
    "document_count": 6,
    "document_ids": [...],
    "locations_processed": [...]
  }
  ```

### 3. `templates/index.html`

**Added:**
- Textarea for entering multiple locations (one per line)
- Pre-filled with example Dutch cities
- Updated to send JSON body with locations array
- Displays document count in response

### 4. `app.yaml`

**Added:**
```yaml
- name: OWM_API_KEY
  valueFrom:
    secretKeyRef:
      name: openweathermap-api-key
```

### 5. `README.md`

**Updated:**
- Architecture diagram
- Component descriptions
- Prerequisites (added OpenWeatherMap API key setup)
- Usage examples (multiple locations)
- Data source documentation

## Database Schema

No changes to the database schema. The existing `weather_documents` table works with both implementations:

```sql
CREATE TABLE weather_documents (
    id VARCHAR(32) PRIMARY KEY,
    location VARCHAR(100) NOT NULL,
    source_type VARCHAR(50) NOT NULL,
    headline TEXT,
    narrative_text TEXT,
    issued_at TIMESTAMP,
    payload JSONB,
    synced_at TIMESTAMP NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

## Migration Checklist

- [x] Update `weather_client.py` to use OpenWeatherMap API
- [x] Update `app.py` to accept multiple locations
- [x] Update `index.html` to support location input
- [x] Update `app.yaml` with OWM_API_KEY
- [x] Update `README.md` documentation
- [ ] Configure Databricks secret: `openweathermap-api-key`
- [ ] Test with sample locations
- [ ] Deploy to Databricks Apps

## API Key Setup

1. Get your OpenWeatherMap API key:
   - Sign up at https://openweathermap.org/api
   - Subscribe to One Call API 3.0 (required for forecasts and alerts)

2. Store in Databricks secret scope:
   ```bash
   databricks secrets put-secret default openweathermap-api-key
   # Enter your API key when prompted
   ```

## Testing

**Example Request:**
```bash
curl -X POST http://localhost:8000/weather/sync \
  -H "Content-Type: application/json" \
  -d '{
    "locations": ["Drunen, NL", "Amsterdam, NL"],
    "limit": 50
  }'
```

**Expected Response:**
- 2 locations × ~1-2 documents each = 2-4 total documents
- Each location produces:
  - 1 forecast document (always)
  - 0-N alert documents (only if weather alerts are active)

## Backwards Compatibility

None. This is a breaking change:
- Old endpoint did not accept request body
- New endpoint requires `locations` array in request body
- Document IDs have different format
- Location field is now user-specified (was hardcoded to "Nederland")

## Benefits

1. **Flexibility**: Support any location worldwide, not just Netherlands
2. **Scalability**: Batch-fetch weather for multiple locations in one request
3. **Rich Data**: Get both forecasts and alerts
4. **Better RAG**: More diverse documents for embedding and retrieval
5. **API Quality**: OpenWeatherMap is more reliable and better documented
