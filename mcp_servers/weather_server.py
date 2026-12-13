"""
MCP Server: Ambient Weather & Environmental Telemetry
Uses free Open-Meteo Geocoding + Forecast APIs (no API key needed),
with a graceful offline fallback so air/temperature checks never crash.
"""

import json
import requests
from typing import Any, Dict

from mcp.server import MCPServer

mcp = MCPServer("ambient-weather-telemetry")

def _compute_diagnostic_correlation(temp_c: float, humidity: float) -> str:
    """Translates raw weather metrics into actionable automotive diagnostic hints."""
    notes = []
    if temp_c <= 5.0:
        notes.append(
            "Cold ambient air increases fuel vaporization difficulty and battery CCA load; "
            "verify resting battery voltage (>=12.4V) and cold-start fuel trims."
        )
    elif temp_c >= 32.0:
        notes.append(
            "High ambient heat raises under-hood soak temperatures; check for heat-soaked "
            "ignition coil breakdown, fuel vapor lock, or A/C load idle dips."
        )
    else:
        notes.append(
            f"Moderate ambient temperature ({temp_c} C): extreme cold-start bias unlikely; "
            "any -40C/-40F IAT reading strongly indicates an open sensor circuit."
        )

    if humidity >= 75.0:
        notes.append(
            "High relative humidity increases risk of secondary ignition arcing across "
            "hairline-cracked coil boots or spark plug insulators."
        )
    return " ".join(notes)


@mcp.tool()
def get_ambient_conditions(location: str = "Detroit") -> str:
    """
    Fetch current ambient temperature (C/F) and relative humidity for a city,
    along with automotive diagnostic correlation notes.
    """
    clean_location = (location or "Detroit").strip()

    try:
        # 1. Resolve city name to lat/lon using Open-Meteo Geocoding API
        geo_resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": clean_location, "count": 1, "language": "en", "format": "json"},
            timeout=4,
        )
        geo_resp.raise_for_status()
        geo_data = geo_resp.json()

        results = geo_data.get("results") or []
        if not results:
            raise ValueError(f"Location '{clean_location}' not found.")

        place = results[0]
        lat, lon = place["latitude"], place["longitude"]
        resolved_name = f"{place.get('name', clean_location)}, {place.get('country_code', '')}".strip(", ")

        # 2. Fetch live current weather
        wx_resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m",
            },
            timeout=4,
        )
        wx_resp.raise_for_status()
        current = wx_resp.json().get("current", {})

        temp_c = float(current.get("temperature_2m", 18.0))
        humidity = float(current.get("relative_humidity_2m", 55.0))
        source = "open-meteo-live"

    except Exception as e:
        # Graceful offline/sandbox fallback
        resolved_name = clean_location
        temp_c = 18.5
        humidity = 58.0
        source = f"offline-fallback ({type(e).__name__})"

    temp_f = round((temp_c * 9 / 5) + 32, 1)
    payload: Dict[str, Any] = {
        "location": resolved_name,
        "temperature_c": round(temp_c, 1),
        "temperature_f": temp_f,
        "relative_humidity_pct": round(humidity, 1),
        "source": source,
        "diagnostic_correlation": _compute_diagnostic_correlation(temp_c, humidity),
    }
    return json.dumps(payload)


if __name__ == "__main__":
    mcp.run(transport="stdio")

    
