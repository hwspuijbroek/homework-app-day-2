#!/usr/bin/env python3
"""
Test script for WeatherClient to debug API issues.
"""

import os
import base64
from databricks.sdk import WorkspaceClient

# Test 1: Check if we can retrieve the API key
print("=== Test 1: API Key Retrieval ===")
try:
    _w = WorkspaceClient()
    _SCOPE = os.environ.get("OWM_SECRET_SCOPE", "openweathermap")
    _KEY = os.environ.get("OWM_SECRET_KEY", "openweathermap-api-key")
    
    print(f"Looking for secret: scope='{_SCOPE}', key='{_KEY}'")
    
    secret = _w.secrets.get_secret(scope=_SCOPE, key=_KEY)
    print(f"Secret retrieved successfully")
    print(f"Secret value (base64): {secret.value[:20]}...")
    
    # Try decoding
    try:
        api_key = base64.b64decode(secret.value).decode("utf-8")
        print(f"API key (decoded): {api_key[:10]}...{api_key[-4:]}")
    except Exception as e:
        print(f"ERROR decoding base64: {e}")
        print("The secret might not be base64 encoded. Trying direct decode...")
        api_key = secret.value
        print(f"API key (direct): {api_key[:10]}...{api_key[-4:]}")
        
except Exception as e:
    print(f"ERROR retrieving secret: {e}")
    api_key = None

# Test 2: Test Geocoding API
if api_key:
    print("\n=== Test 2: Geocoding API ===")
    import requests
    
    test_location = "Drunen, NL"
    geocoding_url = "http://api.openweathermap.org/geo/1.0/direct"
    
    params = {
        "q": test_location,
        "limit": 1,
        "appid": api_key
    }
    
    try:
        resp = requests.get(geocoding_url, params=params, timeout=30)
        print(f"Status code: {resp.status_code}")
        print(f"Response: {resp.text[:500]}")
        
        if resp.status_code == 200:
            results = resp.json()
            if results:
                print(f"✓ Geocoding successful: {results[0]}")
                lat, lon = results[0]["lat"], results[0]["lon"]
                
                # Test 3: One Call API 3.0
                print("\n=== Test 3: One Call API 3.0 ===")
                onecall_url = "https://api.openweathermap.org/data/3.0/onecall"
                
                params = {
                    "lat": lat,
                    "lon": lon,
                    "appid": api_key,
                    "lang": "nl",
                    "units": "metric"
                }
                
                resp = requests.get(onecall_url, params=params, timeout=30)
                print(f"Status code: {resp.status_code}")
                print(f"Response: {resp.text[:500]}")
                
                if resp.status_code == 200:
                    data = resp.json()
                    print(f"✓ One Call API successful")
                    print(f"Daily forecast available: {'daily' in data}")
                    if 'daily' in data and len(data['daily']) > 0:
                        print(f"Daily[0] has summary: {'summary' in data['daily'][0]}")
                        if 'summary' in data['daily'][0]:
                            print(f"Summary: {data['daily'][0]['summary'][:100]}...")
                else:
                    print(f"✗ One Call API failed: {resp.text}")
            else:
                print("✗ No geocoding results found")
        else:
            print(f"✗ Geocoding failed: {resp.text}")
            
    except Exception as e:
        print(f"ERROR: {e}")

print("\n=== Test Complete ===")
