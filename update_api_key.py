#!/usr/bin/env python3
"""
Helper script to update OpenWeatherMap API key in Databricks secrets.
Run this after generating a NEW API key with active One Call API subscription.
"""

import base64
from databricks.sdk import WorkspaceClient

def update_api_key(new_key: str):
    """Update the API key in Databricks secrets."""
    if not new_key or new_key == "YOUR_NEW_API_KEY_HERE":
        print("❌ Error: Please provide a valid API key")
        print("   Edit this script and replace YOUR_NEW_API_KEY_HERE with your actual key")
        return False
    
    try:
        _w = WorkspaceClient()
        encoded = base64.b64encode(new_key.encode()).decode()
        
        _w.secrets.put_secret(
            scope="openweathermap",
            key="openweathermap-api-key",
            string_value=encoded
        )
        
        print(f"✅ API key updated successfully!")
        print(f"   Key: {new_key[:10]}...{new_key[-4:]}")
        print("\n🔄 Next steps:")
        print("   1. Restore One Call API version: cp weather_client_v4_backup.py weather_client.py")
        print("   2. Test with: python -c 'from weather_client import WeatherClient; print(WeatherClient().fetch_weather(["Drunen, NL"]))'")
        return True
        
    except Exception as e:
        print(f"❌ Error updating secret: {e}")
        return False


if __name__ == "__main__":
    # EDIT THIS LINE - Replace with your new API key from OpenWeatherMap
    NEW_API_KEY = "YOUR_NEW_API_KEY_HERE"
    
    print("="*60)
    print("OpenWeatherMap API Key Updater")
    print("="*60)
    print("")
    
    update_api_key(NEW_API_KEY)
