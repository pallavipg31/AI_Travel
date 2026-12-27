"""
Places & Geocoding Helper Module:
Handles geocoding and coordinates lookup.
Uses dataset latitude/longitude directly and provides OpenStreetMap / Nominatim fallback if needed.
"""
from typing import Dict, Any, List, Optional
import pandas as pd
import requests

def get_location_coordinates(place_name: str, fallback_lat: float = 12.9716, fallback_lon: float = 77.5946) -> Dict[str, float]:
    """
    Attempt to fetch latitude & longitude for a place name using OpenStreetMap Nominatim.
    Falls back safely to fallback coordinates if offline or request fails.
    """
    try:
        url = f"https://nominatim.openstreetmap.org/search?q={place_name},India&format=json&limit=1"
        headers = {"User-Agent": "AITravelPlanner/1.0 (contact@travelplanner.local)"}
        resp = requests.get(url, headers=headers, timeout=3)
        if resp.status_code == 200:
            data = resp.json()
            if data and len(data) > 0:
                return {
                    "latitude": float(data[0]["lat"]),
                    "longitude": float(data[0]["lon"])
                }
    except Exception:
        pass
    
    return {"latitude": fallback_lat, "longitude": fallback_lon}

def format_map_dataframe(itinerary_items: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Prepares a clean pandas DataFrame ready for Streamlit st.map() or Plotly scatter_mapbox.
    """
    records = []
    for item in itinerary_items:
        lat = item.get("latitude")
        lon = item.get("longitude")
        if lat is not None and lon is not None and str(lat).strip() and str(lon).strip():
            try:
                records.append({
                    "day": f"Day {item.get('day', 1)}",
                    "time": item.get("start_time", ""),
                    "activity": item.get("activity_name", ""),
                    "category": item.get("category", ""),
                    "latitude": float(lat),
                    "longitude": float(lon),
                    "cost": f"₹{item.get('cost', 0)}"
                })
            except (ValueError, TypeError):
                continue
                
    if not records:
        # Fallback single coordinate
        return pd.DataFrame([{"latitude": 12.4244, "longitude": 75.7382, "activity": "Center"}])
        
    return pd.DataFrame(records)
