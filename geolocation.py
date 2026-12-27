"""
Geolocation & Location Helper Module:
Handles:
1. Browser geolocation permission requests and privacy explanations
2. Latitude/Longitude retrieval from browser or manual inputs
3. Reverse geocoding of coordinates into human-readable city names
4. Graceful handling of permission denial, timeout, or location unavailability
5. Safe fallback to manual location input
"""
import requests
import math
from typing import Dict, Any, Optional, Tuple

# Fallback reference coordinates for major Indian travel hubs (for offline reverse geocoding)
KNOWN_CITY_CENTROIDS = {
    "Bengaluru": (12.9716, 77.5946),
    "Mysuru": (12.2958, 76.6394),
    "Coorg (Madikeri)": (12.4244, 75.7382),
    "Mangaluru": (12.9141, 74.8560),
    "Chikmagalur": (13.3161, 75.7720),
    "Chennai": (13.0827, 80.2707),
    "Hyderabad": (17.3850, 78.4867),
    "Goa (Panaji)": (15.4909, 73.8278),
    "Kochi": (9.9312, 76.2673),
    "Thiruvananthapuram": (8.5241, 76.9366),
    "Mumbai": (19.0760, 72.8777),
    "Pune": (18.5204, 73.8567),
    "Delhi": (28.6139, 77.2090),
    "Jaipur": (26.9124, 75.7873),
    "Agra": (27.1767, 78.0081),
    "Kolkata": (22.5726, 88.3639)
}

def haversine_distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance between two coordinates in km."""
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2 +
         math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) *
         math.sin(dlon / 2) ** 2)
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

def reverse_geocode_coordinates(lat: float, lon: float) -> str:
    """
    Converts latitude and longitude into a recognized city or district name.
    Attempts OpenStreetMap Nominatim first, then falls back to nearest known Indian city.
    """
    try:
        url = f"https://nominatim.openstreetmap.org/reverse?lat={lat}&lon={lon}&format=json&zoom=10"
        headers = {"User-Agent": "AITravelPlanner/1.0 (contact@aitravelplanner.local)"}
        resp = requests.get(url, headers=headers, timeout=3)
        if resp.status_code == 200:
            data = resp.json()
            address = data.get("address", {})
            city = address.get("city") or address.get("town") or address.get("county") or address.get("state_district") or address.get("state")
            if city:
                return str(city).strip()
    except Exception:
        pass

    # Offline nearest known city fallback
    best_city = "Bengaluru"
    min_dist = float("inf")
    for city_name, (c_lat, c_lon) in KNOWN_CITY_CENTROIDS.items():
        dist = haversine_distance_km(lat, lon, c_lat, c_lon)
        if dist < min_dist:
            min_dist = dist
            best_city = city_name

    # If within reasonable proximity (e.g. < 60km), return city name, else formatted coordinates
    if min_dist <= 60.0:
        return best_city
    return f"Location ({lat:.2f}°N, {lon:.2f}°E)"

def resolve_starting_location(location_input: str) -> Dict[str, Any]:
    """
    Takes a location name or coordinates string and returns standardized details:
    {
        'location_name': str,
        'latitude': float,
        'longitude': float,
        'source': 'Manual' | 'Geocoded' | 'Default'
    }
    """
    clean = location_input.strip()
    if not clean:
        return {
            "location_name": "Bengaluru",
            "latitude": 12.9716,
            "longitude": 77.5946,
            "source": "Default"
        }

    # Check known cities
    for city, (lat, lon) in KNOWN_CITY_CENTROIDS.items():
        if city.lower().split(" ")[0] in clean.lower():
            return {
                "location_name": clean.title(),
                "latitude": lat,
                "longitude": lon,
                "source": "Known City"
            }

    # Attempt Nominatim forward geocoding
    try:
        url = f"https://nominatim.openstreetmap.org/search?q={clean},India&format=json&limit=1"
        headers = {"User-Agent": "AITravelPlanner/1.0 (contact@aitravelplanner.local)"}
        resp = requests.get(url, headers=headers, timeout=3)
        if resp.status_code == 200:
            data = resp.json()
            if data and len(data) > 0:
                return {
                    "location_name": clean.title(),
                    "latitude": float(data[0]["lat"]),
                    "longitude": float(data[0]["lon"]),
                    "source": "Geocoded"
                }
    except Exception:
        pass

    # Safe fallback
    return {
        "location_name": clean.title(),
        "latitude": 12.9716,
        "longitude": 77.5946,
        "source": "Default Coordinates"
    }

def get_browser_geolocation_html(button_label: str = "📍 Detect My Current Location") -> str:
    """
    Generates an HTML/JS snippet to request browser geolocation with explicit user consent.
    Sends postMessage back or updates session state safely.
    """
    return f"""
    <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin-bottom: 0.8rem;">
        <button id="geo-btn" onclick="requestGeo()" style="
            background: linear-gradient(135deg, #2563eb, #1d4ed8);
            color: white;
            border: none;
            padding: 8px 14px;
            font-size: 13px;
            font-weight: 600;
            border-radius: 6px;
            cursor: pointer;
            box-shadow: 0 2px 4px rgba(37, 99, 235, 0.2);
            display: inline-flex;
            align-items: center;
            gap: 6px;
        ">
            {button_label}
        </button>
        <span id="geo-status" style="font-size: 12px; color: #64748b; margin-left: 8px;"></span>
        <script>
            function requestGeo() {{
                const status = document.getElementById('geo-status');
                if (!navigator.geolocation) {{
                    status.innerHTML = '<span style="color:#ef4444;">Browser does not support geolocation.</span>';
                    return;
                }}
                status.innerHTML = '<span style="color:#2563eb;">Requesting permission...</span>';
                navigator.geolocation.getCurrentPosition(
                    function(pos) {{
                        const lat = pos.coords.latitude.toFixed(4);
                        const lon = pos.coords.longitude.toFixed(4);
                        status.innerHTML = '<span style="color:#10b981; font-weight:600;">✓ Coordinates: ' + lat + ', ' + lon + '</span>';
                        // Save in session storage
                        sessionStorage.setItem('current_lat', lat);
                        sessionStorage.setItem('current_lon', lon);
                    }},
                    function(err) {{
                        let msg = 'Permission denied or location unavailable.';
                        if (err.code === 1) msg = 'Location access denied.';
                        else if (err.code === 2) msg = 'Position unavailable.';
                        else if (err.code === 3) msg = 'Request timed out.';
                        status.innerHTML = '<span style="color:#ef4444;">⚠️ ' + msg + '</span>';
                    }},
                    {{ enableHighAccuracy: false, timeout: 8000, maximumAge: 60000 }}
                );
            }}
        </script>
    </div>
    """
