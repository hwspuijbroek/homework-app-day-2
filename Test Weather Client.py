# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# DBTITLE 1,Test API Key Retrieval
# MAGIC %pip install databricks-sdk requests

# COMMAND ----------

# DBTITLE 1,Test Secret Retrieval
import os
import base64
import requests
from databricks.sdk import WorkspaceClient

# Test 1: Check if we can retrieve the API key
print("=== Test 1: API Key Retrieval ===")
try:
    _w = WorkspaceClient()
    _SCOPE = os.environ.get("OWM_SECRET_SCOPE", "openweathermap")
    _KEY = os.environ.get("OWM_SECRET_KEY", "openweathermap-api-key")
    
    print(f"Looking for secret: scope='{_SCOPE}', key='{_KEY}'")
    
    secret = _w.secrets.get_secret(scope=_SCOPE, key=_KEY)
    print(f"✓ Secret retrieved successfully")
    print(f"Secret value length: {len(secret.value)}")
    
    # Try decoding - Databricks secrets are base64 encoded by default
    try:
        api_key = base64.b64decode(secret.value).decode("utf-8")
        print(f"✓ API key decoded (base64): {api_key[:10]}...{api_key[-4:]}")
    except Exception as e:
        print(f"✗ ERROR decoding base64: {e}")
        print("Trying without base64 decoding...")
        api_key = secret.value
        print(f"API key (direct): {api_key[:10]}...{api_key[-4:]}")
        
except Exception as e:
    print(f"✗ ERROR retrieving secret: {e}")
    api_key = None

if not api_key:
    raise Exception("Could not retrieve API key. Make sure you've run setup_secrets.py")

# COMMAND ----------

# DBTITLE 1,Test Geocoding API
# Test 2: Test Geocoding API
print("\n=== Test 2: Geocoding API ===")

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
    
    if resp.status_code == 200:
        results = resp.json()
        print(f"✓ Response received: {results}")
        
        if results:
            print(f"✓ Geocoding successful!")
            lat, lon = results[0]["lat"], results[0]["lon"]
            print(f"  Location: {results[0].get('name', test_location)}")
            print(f"  Coordinates: lat={lat}, lon={lon}")
        else:
            print("✗ No geocoding results found")
    else:
        print(f"✗ Geocoding failed: {resp.text}")
        
except Exception as e:
    print(f"✗ ERROR: {e}")
    lat, lon = None, None

# COMMAND ----------

# DBTITLE 1,Test One Call API 3.0
# Test 3: One Call API 3.0
if lat and lon:
    print("\n=== Test 3: One Call API 4.0 ===")
    onecall_url = "https://api.openweathermap.org/data/4.0/onecall"
    
    params = {
        "lat": lat,
        "lon": lon,
        "appid": api_key,
        "lang": "nl",
        "units": "metric"
    }
    
    try:
        resp = requests.get(onecall_url, params=params, timeout=30)
        print(f"Status code: {resp.status_code}")
        print(f"Response preview: {resp.text[:500]}...")
        
        if resp.status_code == 200:
            data = resp.json()
            print(f"✓ One Call API 4.0 successful!")
            print(f"  Available keys: {list(data.keys())}")
            
            # Check for daily forecast
            if 'daily' in data and len(data['daily']) > 0:
                print(f"✓ Daily forecast available ({len(data['daily'])} days)")
                daily_0 = data['daily'][0]
                print(f"  Daily[0] keys: {list(daily_0.keys())}")
                
                if 'summary' in daily_0:
                    print(f"✓ Summary found: {daily_0['summary'][:100]}...")
                else:
                    print("✗ No 'summary' field in daily[0]")
                    print(f"  Available fields: {list(daily_0.keys())}")
            else:
                print("✗ No daily forecast in response")
                
            # Check for alerts
            if 'alerts' in data:
                print(f"✓ Alerts found: {len(data['alerts'])} alert(s)")
            else:
                print("No alerts (this is normal if no active weather alerts)")
        else:
            print(f"✗ One Call API 3.0 failed")
            print(f"  Error: {resp.text}")
            
    except Exception as e:
        print(f"✗ ERROR: {e}")
else:
    print("\nSkipping One Call API test (no coordinates available)")

# COMMAND ----------

# DBTITLE 1,Troubleshooting 401 Error
# MAGIC %md
# MAGIC ## 🔍 Troubleshooting One Call API 3.0 - 401 Error
# MAGIC
# MAGIC Je API key werkt voor Geocoding, maar niet voor One Call API 3.0. Dit betekent:
# MAGIC
# MAGIC ### Mogelijke Oorzaken:
# MAGIC
# MAGIC 1. **Subscription niet geactiveerd**
# MAGIC    - Je hebt mogelijk een subscription gekocht, maar deze is nog niet actief
# MAGIC    - Check: https://home.openweathermap.org/subscriptions
# MAGIC    - Het kan 10-30 minuten duren voordat een nieuwe subscription actief wordt
# MAGIC
# MAGIC 2. **Verkeerde API Key**
# MAGIC    - Je gebruikt mogelijk een oude API key die gemaakt was vóór de subscription
# MAGIC    - Check: https://home.openweathermap.org/api_keys
# MAGIC    - Genereer een nieuwe API key NADAT je subscription actief is
# MAGIC
# MAGIC 3. **One Call API niet ingeschakeld**
# MAGIC    - Sommige accounts vereisen dat je expliciet One Call API activeert
# MAGIC    - Check je subscription details en zorg dat "One Call by Call" is ingeschakeld
# MAGIC
# MAGIC ### Volgende Stappen:
# MAGIC
# MAGIC ✅ **Optie 1: Wacht en probeer opnieuw** (als je net een subscription hebt gekocht)
# MAGIC    - Wacht 30 minuten
# MAGIC    - Run deze test opnieuw
# MAGIC
# MAGIC ✅ **Optie 2: Genereer nieuwe API key**
# MAGIC    1. Ga naar https://home.openweathermap.org/api_keys
# MAGIC    2. Maak een nieuwe API key aan
# MAGIC    3. Update je Databricks secret:
# MAGIC    ```python
# MAGIC    # Run setup_secrets.py opnieuw met de nieuwe key
# MAGIC    ```
# MAGIC
# MAGIC ✅ **Optie 3: Gebruik gratis API's** (tijdelijke oplossing)
# MAGIC    - Ik kan de code aanpassen naar de gratis Current Weather + 5 Day Forecast API's
# MAGIC    - Deze hebben geen subscription nodig
# MAGIC    - Je krijgt iets minder gedetailleerde data, maar het werkt direct

# COMMAND ----------

# DBTITLE 1,Check Subscription Status
# Quick check: Try to hit the endpoint and parse the exact error
print("=== Subscription Status Check ===")
print("\n1. Checking your API key details...")
print(f"   API Key: {api_key[:10]}...{api_key[-4:]}")
print(f"   Length: {len(api_key)} characters")

if lat and lon:
    print("\n2. Testing One Call API 3.0 endpoint...")
    onecall_url = "https://api.openweathermap.org/data/3.0/onecall"
    
    params = {
        "lat": lat,
        "lon": lon,
        "appid": api_key,
        "lang": "nl",
        "units": "metric"
    }
    
    resp = requests.get(onecall_url, params=params, timeout=30)
    
    if resp.status_code == 401:
        print("   ❌ Status: 401 Unauthorized")
        print("\n3. Diagnosis:")
        error_data = resp.json()
        print(f"   Error Message: {error_data.get('message', 'Unknown error')}")
        
        print("\n4. Next Steps:")
        print("   🔑 Option A: Activate your subscription")
        print("      1. Go to: https://home.openweathermap.org/subscriptions")
        print("      2. Verify your 'One Call by Call' subscription is ACTIVE")
        print("      3. If just purchased, wait 10-30 minutes for activation")
        print("\n   🔑 Option B: Generate new API key (after subscription is active)")
        print("      1. Go to: https://home.openweathermap.org/api_keys")
        print("      2. Create a new API key")
        print("      3. Run: python setup_secrets.py")
        print("      4. Re-run this test")
        print("\n   ⚡ Option C: Use free API (fallback solution)")
        print("      Ask me to update weather_client.py to use free tier APIs")
        
    elif resp.status_code == 200:
        print("   ✅ Status: 200 OK")
        print("   ✅ Your subscription is working!")
        data = resp.json()
        print(f"\n   Available data: {list(data.keys())}")
        if 'daily' in data:
            print(f"   ✅ Daily forecasts: {len(data['daily'])} days")
        if 'alerts' in data:
            print(f"   ⚠️ Active alerts: {len(data['alerts'])}")
    else:
        print(f"   ❌ Status: {resp.status_code}")
        print(f"   Error: {resp.text}")

# COMMAND ----------

# DBTITLE 1,Test One Call API 4.0 (Correct Endpoint)
# Test 4: One Call API 4.0 (Correct endpoint for 4.0 subscription)
if lat and lon:
    print("\n=== Test 4: One Call API 4.0 ===")
    print("Testing with the correct v4 endpoint...")
    
    # One Call API 4.0 uses /data/4.0/onecall endpoint
    onecall_url = "https://api.openweathermap.org/data/4.0/onecall"
    
    params = {
        "lat": lat,
        "lon": lon,
        "appid": api_key,
        "lang": "nl",
        "units": "metric"
    }
    
    try:
        resp = requests.get(onecall_url, params=params, timeout=30)
        print(f"Status code: {resp.status_code}")
        
        if resp.status_code == 200:
            data = resp.json()
            print(f"✅ One Call API 4.0 WORKS!")
            print(f"\nAvailable data keys: {list(data.keys())}")
            
            # Check for daily forecast
            if 'daily' in data and len(data['daily']) > 0:
                print(f"\n✅ Daily forecast available: {len(data['daily'])} days")
                daily_0 = data['daily'][0]
                print(f"Daily[0] keys: {list(daily_0.keys())}")
                
                if 'summary' in daily_0:
                    print(f"\n✅ Summary found!")
                    print(f"Summary text: {daily_0['summary'][:150]}...")
                else:
                    print("\n⚠️ No 'summary' field in daily[0]")
                    print(f"Available fields: {list(daily_0.keys())}")
            else:
                print("\n⚠️ No daily forecast in response")
                
            # Check for alerts
            if 'alerts' in data:
                print(f"\n✅ Alerts found: {len(data['alerts'])} alert(s)")
                for i, alert in enumerate(data['alerts']):
                    print(f"\n  Alert {i+1}:")
                    print(f"    Event: {alert.get('event', 'N/A')}")
                    print(f"    Description: {alert.get('description', 'N/A')[:100]}...")
            else:
                print("\n✓ No alerts (normal if no active weather warnings)")
                
            print("\n" + "="*60)
            print("🎉 SUCCESS! Your API key works with One Call API 4.0")
            print("="*60)
            
        elif resp.status_code == 401:
            print(f"❌ Still getting 401 with v4 endpoint")
            error_data = resp.json()
            print(f"Error: {error_data.get('message', 'Unknown error')}")
            print("\nThis means your subscription is still not active.")
            print("Next steps:")
            print("1. Check: https://home.openweathermap.org/subscriptions")
            print("2. Verify 'One Call API 4.0' status is ACTIVE")
            print("3. If just purchased, wait 10-30 minutes")
            print("4. Generate new API key after subscription is active")
        else:
            print(f"❌ Status: {resp.status_code}")
            print(f"Response: {resp.text[:500]}")
            
    except Exception as e:
        print(f"❌ ERROR: {e}")
else:
    print("\nSkipping test (no coordinates available)")