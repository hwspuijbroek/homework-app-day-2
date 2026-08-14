"""
Check if your new OpenWeatherMap API key is activated.
Run this every few minutes until you see SUCCESS.
"""
import os
import base64
import requests
from databricks.sdk import WorkspaceClient
from datetime import datetime

def check_api_key_status():
    """Test if API key is activated and works."""
    
    # Get API key from secrets
    _w = WorkspaceClient()
    secret = _w.secrets.get_secret(scope="openweathermap", key="openweathermap-api-key")
    api_key = base64.b64decode(secret.value).decode("utf-8")
    
    print("="*70)
    print(f"🕐 API Key Activation Check - {datetime.now().strftime('%H:%M:%S')}")
    print("="*70)
    print(f"API Key: {api_key[:10]}...{api_key[-4:]}")
    
    # Test geocoding (simplest FREE endpoint)
    print("\n1️⃣ Testing Geocoding API (FREE)...")
    geocoding_url = "http://api.openweathermap.org/geo/1.0/direct"
    
    resp = requests.get(geocoding_url, params={
        "q": "London,UK",
        "limit": 1,
        "appid": api_key
    }, timeout=30)
    
    if resp.status_code == 401:
        print("   ❌ Still not activated (401 Invalid API key)")
        print("   ⏳ Wait 5-10 more minutes and run this again")
        print("\n💡 Tips while waiting:")
        print("   • Check: https://home.openweathermap.org/api_keys")
        print("   • Verify the key status shows 'Active'")
        print("   • Sometimes takes up to 15 minutes")
        return False
        
    elif resp.status_code == 200:
        print("   ✅ Geocoding works!")
        
        results = resp.json()
        if results:
            lat, lon = results[0]["lat"], results[0]["lon"]
            print(f"   Coordinates: lat={lat}, lon={lon}")
            
            # Now test One Call API 4.0 - Corrected Endpoints
            print("\n2️⃣ Testing One Call API 4.0 Timeline (Daily) endpoint...")
            daily_url = "https://api.openweathermap.org/data/4.0/onecall/timeline/1day"
            
            resp_daily = requests.get(daily_url, params={
                "lat": lat,
                "lon": lon,
                "appid": api_key,
                "lang": "nl",
                "units": "metric"
            }, timeout=30)
            
            print("\n3️⃣ Testing One Call API 4.0 Current (for alerts) endpoint...")
            current_url = "https://api.openweathermap.org/data/4.0/onecall/current"
            
            resp_current = requests.get(current_url, params={
                "lat": lat,
                "lon": lon,
                "appid": api_key,
                "lang": "nl"
            }, timeout=30)
            
            # Check results
            daily_ok = resp_daily.status_code == 200
            current_ok = resp_current.status_code == 200
            
            if daily_ok:
                print(f"   ✅ Daily timeline works! (Status: {resp_daily.status_code})")
                daily_data = resp_daily.json()
                print(f"   Sleutels in de Daily JSON: {list(daily_data.keys()) if isinstance(daily_data, dict) else 'List format'}")
                # Laten we kijken of 'data' erin zit en hoe de summary heet
                if isinstance(daily_data, dict) and 'data' in daily_data and len(daily_data['data']) > 0:
                    first_day_keys = list(daily_data['data'][0].keys())
                    print(f"   Voorbeeld data uit dag 1: {first_day_keys[:8]}...")
                    if 'summary' in daily_data['data'][0]:
                        print(f"   ✅ Daily summaries available!")
                        print(f"   Summary: {daily_data['data'][0]['summary'][:100]}...")
            else:
                print(f"   ❌ Daily endpoint failed: {resp_daily.status_code}")
                print(f"   {resp_daily.text[:300]}")
            
            if current_ok:
                print(f"   ✅ Current endpoint works! (Status: {resp_current.status_code})")
                current_data = resp_current.json()
                print(f"   Sleutels in de Current JSON: {list(current_data.keys()) if isinstance(current_data, dict) else 'List format'}")
                if isinstance(current_data, dict) and 'data' in current_data:
                    if 'alerts' in current_data['data']:
                        alerts_count = len(current_data['data']['alerts']) if isinstance(current_data['data']['alerts'], list) else 0
                        print(f"   ⚠️ Alerts gevonden: {alerts_count} alert(s)")
                    else:
                        print(f"   Geen actieve alerts op dit moment.")
            else:
                print(f"   ❌ Current endpoint failed: {resp_current.status_code}")
                print(f"   {resp_current.text[:300]}")
            
            if daily_ok and current_ok:
                print("\n" + "="*70)
                print("🎉 SUCCESS! Your API key is fully activated for API 4.0!")
                print("="*70)
                print("\n✅ Next steps:")
                print("   1. Update weather_client.py to use these endpoints:")
                print("      - /data/4.0/onecall/timeline/1day")
                print("      - /data/4.0/onecall/current")
                print("   2. Test: from weather_client import WeatherClient")
                print("   3. Your app can now use One Call API 4.0!")
                return True
            elif resp_daily.status_code == 401 or resp_current.status_code == 401:
                print("\n   ⚠️ One Call API 4.0 still needs subscription activation")
                print("   💡 The FREE APIs work, but One Call 4.0 needs more time")
                print("   ⏳ Wait a few more minutes and try again")
                return False
            else:
                print("\n   ⚠️ One or both API 4.0 endpoints failed")
                print("   💡 Check if your subscription includes API 4.0 access")
                print("   Status codes: Daily={}, Current={}".format(resp_daily.status_code, resp_current.status_code))
                return False
    else:
        print(f"   ❌ Unexpected error: {resp.status_code}")
        print(f"   {resp.text[:200]}")
        return False


if __name__ == "__main__":
    check_api_key_status()
