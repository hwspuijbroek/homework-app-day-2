# Weather RAG Pipeline - Databricks App

A Flask-based Databricks App that fetches weather forecasts and alerts from OpenWeatherMap and stores them in PostgreSQL (Lakebase) with pgvector support for RAG (Retrieval-Augmented Generation) applications.

## Architecture

* **Backend API**: Flask REST API for weather data ingestion
* **Frontend UI**: Simple web interface to trigger weather syncs for multiple locations
* **Data Source**: OpenWeatherMap API (Geocoding + One Call API 3.0)
* **Storage**: Databricks Lakebase (PostgreSQL with pgvector)

## Project Structure

```
homework-app-day-2/
├── app.py                 # Flask application entry point
├── weather_client.py      # Buienradar API client
├── lakebase.py           # PostgreSQL connection helper
├── requirements.txt       # Python dependencies
├── app.yaml              # Databricks App configuration
├── templates/
│   └── index.html        # Frontend UI
└── README.md             # This file
```

## Components

### 1. weather_client.py
Fetches weather data from OpenWeatherMap for multiple locations and normalizes it into a standardized document schema.

**Process:**
1. **Geocoding**: Converts location strings (e.g., "Drunen, NL") to lat/lon coordinates
2. **One Call API 3.0**: Fetches comprehensive weather data including forecasts and alerts
3. **Document Extraction**: Extracts two types of documents per location:
   - **Forecast**: Daily summary from `daily[0].summary`
   - **Alerts**: Weather alerts (if present) from `alerts` array

**Document Schema:**
* **id**: MD5 hash of location + source_type + timestamp (ensures idempotency)
* **location**: The requested location string (e.g., "Drunen, NL")
* **source_type**: "forecast" or "alert"
* **headline**: "Dagelijkse verwachting" (forecast) or alert event name
* **narrative_text**: The main text content for embedding
* **issued_at**: ISO timestamp
* **payload**: Raw JSON from OpenWeatherMap
* **synced_at**: Sync timestamp

### 2. app.py
Flask application with two routes:

* `GET /` - Serves the frontend UI (index.html)
* `POST /weather/sync` - Ingestion endpoint that accepts multiple locations and fetches/upserts weather data

### 3. lakebase.py
Connection helper for Databricks Lakebase (PostgreSQL):

* Uses psycopg2 with `get_connection()` context manager pattern
* Fetches connection URL from Databricks secret scope
* Supports both raw SQL and SQLAlchemy

## Database Setup

Create the `weather_documents` table in your Lakebase database:

```sql
CREATE TABLE IF NOT EXISTS weather_documents (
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

-- Optional: Add index on synced_at for time-based queries
CREATE INDEX idx_weather_synced_at ON weather_documents(synced_at DESC);

-- Optional: Add index on issued_at for temporal queries
CREATE INDEX idx_weather_issued_at ON weather_documents(issued_at DESC);
```

## Prerequisites

1. **OpenWeatherMap API Key**: Sign up at https://openweathermap.org/api and get an API key with One Call API 3.0 access
2. **Lakebase Database**: A Databricks Lakebase (Postgres) instance
3. **Secret Scope**: Configure Databricks secret scopes with:
   
   **Lakebase connection URL:**
   ```bash
   databricks secrets put-secret database lakebase-url
   # Enter: postgresql://user:password@host:5432/dbname?sslmode=require
   ```
   
   **OpenWeatherMap API key:**
   ```bash
   databricks secrets create-scope openweathermap
   databricks secrets put-secret openweathermap openweathermap-api-key
   # Enter: your_openweathermap_api_key
   ```
   
   Or run the provided setup script:
   ```bash
   python setup_secrets.py
   ```

## Deployment

### Option 1: Databricks Apps

1. Ensure your Lakebase connection secret is configured
2. Deploy the app:
   ```bash
   databricks apps create weather-rag-app
   databricks apps deploy weather-rag-app --source-code-path ./homework-app-day-2
   ```

### Option 2: Local Development

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Set environment variables:
   ```bash
   export OWM_SECRET_SCOPE=openweathermap
   export OWM_SECRET_KEY=openweathermap-api-key
   export LAKEBASE_SECRET_SCOPE=database
   export LAKEBASE_SECRET_KEY=lakebase-url
   export FLASK_APP=app.py
   ```
   
   **Note**: The app fetches secrets from Databricks secret scopes at runtime.
   Make sure you've run `setup_secrets.py` or manually configured the secrets.

3. Run the app:
   ```bash
   python app.py
   ```

4. Open http://localhost:8000

## Usage

### Via UI
1. Navigate to the app URL
2. Enter locations (one per line) in the textarea (e.g., "Drunen, NL")
3. Click "Sync Weather Data"
4. View the sync status message

### Via API
```bash
curl -X POST https://your-app-url/weather/sync \
  -H "Content-Type: application/json" \
  -d '{
    "locations": ["Drunen, NL", "Amsterdam, NL", "Rotterdam, NL"],
    "limit": 50
  }'
```

Response:
```json
{
  "success": true,
  "synced_count": 6,
  "document_count": 6,
  "document_ids": ["abc123...", "def456..."],
  "locations_processed": ["Drunen, NL", "Amsterdam, NL", "Rotterdam, NL"],
  "message": "Successfully synced 6 weather document(s) for 3 location(s)"
}
```

**Note**: Each location may produce multiple documents:
- 1 forecast document (from `daily[0].summary`)
- 0-N alert documents (if weather alerts are active)

## Data Source

**OpenWeatherMap API**: https://openweathermap.org/api

This app uses two OpenWeatherMap endpoints:

1. **Geocoding API** (`http://api.openweathermap.org/geo/1.0/direct`)
   - Converts location strings to lat/lon coordinates
   - Example: "Drunen, NL" → {lat: 51.6833, lon: 5.1333}

2. **One Call API 3.0** (`https://api.openweathermap.org/data/3.0/onecall`)
   - Comprehensive weather data for any location
   - Includes: current conditions, forecasts, weather alerts
   - Returns data in Dutch (`lang=nl`) with metric units

The app extracts:
* **Forecast documents**: Daily weather summaries (`daily[0].summary`)
* **Alert documents**: Active weather warnings/alerts (`alerts` array)

## Next Steps

To extend this into a full RAG pipeline:

1. **Add pgvector embeddings**: Generate embeddings for `narrative_text`
2. **Semantic search**: Query weather forecasts by natural language
3. **LLM integration**: Use retrieved forecasts as context for weather queries
4. **Historical data**: Schedule periodic syncs to build a time-series corpus

## License

MIT
