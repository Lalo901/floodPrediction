"""Lightweight geocoding helper (direct lat/lon parsing + OpenStreetMap Nominatim).

Zero Streamlit dependencies, hardcoded HTTPS endpoint (no SSRF), strict timeouts.
"""

from __future__ import annotations

import re
from typing import Any

import requests

NOMINATIM_SEARCH_URL = "https://nominatim.openstreetmap.org/search"
NOMINATIM_REVERSE_URL = "https://nominatim.openstreetmap.org/reverse"
USER_AGENT = "FloodMapperMVP/1.0 (https://github.com/Lalo901/floodPrediction)"
_COORD_RE = re.compile(
    r"^\s*([+-]?\d{1,2}(?:\.\d+)?)\s*[,;\s]\s*([+-]?\d{1,3}(?:\.\d+)?)\s*$"
)


def parse_direct_coordinates(query: str) -> tuple[float, float] | None:
    """Parse direct `lat, lon` strings (e.g., `-14.8, -64.9`) without network calls."""
    m = _COORD_RE.match(query.strip())
    if not m:
        return None
    lat = float(m.group(1))
    lon = float(m.group(2))
    if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
        return lat, lon
    return None


def _estimate_zoom(place_type: str, addresstype: str) -> int:
    kind = (addresstype or place_type or "").lower()
    if kind in ("country", "continent"):
        return 5
    if kind in ("state", "region", "province"):
        return 7
    if kind in ("county", "municipality", "district"):
        return 10
    if kind in ("city", "town", "village", "suburb", "hamlet"):
        return 12
    return 11


def geocode_place(
    query: str,
    *,
    limit: int = 5,
    timeout_s: float = 6.0,
) -> list[dict[str, Any]]:
    """Search a country, province, city, or direct coordinates (`lat, lon`).

    Returns a list of normalized dicts:
      `{"display_name", "lat", "lon", "bounds", "zoom", "place_type"}`
    where `bounds` is `[[south, west], [north, east]]` for Folium `fit_bounds`, or `None`.
    """
    clean = query.strip()[:120]
    if not clean:
        return []

    coords = parse_direct_coordinates(clean)
    if coords is not None:
        lat, lon = coords
        return [
            {
                "display_name": f"Coordenadas ({lat:.4f}, {lon:.4f})",
                "lat": lat,
                "lon": lon,
                "bounds": None,
                "zoom": 12,
                "place_type": "coordinates",
            }
        ]

    try:
        resp = requests.get(
            NOMINATIM_SEARCH_URL,
            params={
                "q": clean,
                "format": "jsonv2",
                "limit": max(1, min(limit, 8)),
                "addressdetails": 0,
            },
            headers={"User-Agent": USER_AGENT, "Accept-Language": "es,en"},
            timeout=timeout_s,
        )
        resp.raise_for_status()
        raw_items = resp.json()
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"No se pudo consultar el buscador de ubicaciones (Nominatim): {exc}"
        ) from None

    results: list[dict[str, Any]] = []
    for item in raw_items:
        try:
            lat = float(item["lat"])
            lon = float(item["lon"])
        except (KeyError, TypeError, ValueError):
            continue

        bbox = item.get("boundingbox")
        bounds: list[list[float]] | None = None
        if isinstance(bbox, list) and len(bbox) == 4:
            try:
                south, north, west, east = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
                bounds = [[south, west], [north, east]]
            except (TypeError, ValueError):
                bounds = None

        place_type = str(item.get("type", ""))
        addresstype = str(item.get("addresstype", ""))
        results.append(
            {
                "display_name": str(item.get("display_name", clean)),
                "lat": lat,
                "lon": lon,
                "bounds": bounds,
                "zoom": _estimate_zoom(place_type, addresstype),
                "place_type": addresstype or place_type,
            }
        )
    return results


def reverse_geocode_place(
    lat: float,
    lon: float,
    *,
    timeout_s: float = 5.0,
) -> str | None:
    """Resolve a concise human-readable place name (e.g. `Zárate, Buenos Aires, Argentina`)
    from WGS84 coordinates via OpenStreetMap Nominatim. Returns `None` on network errors."""
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None
    try:
        resp = requests.get(
            NOMINATIM_REVERSE_URL,
            params={
                "lat": f"{lat:.6f}",
                "lon": f"{lon:.6f}",
                "format": "jsonv2",
                "zoom": 10,
                "addressdetails": 1,
            },
            headers={"User-Agent": USER_AGENT, "Accept-Language": "es,en"},
            timeout=timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception:  # noqa: BLE001
        return None

    addr = data.get("address") if isinstance(data, dict) else None
    if not isinstance(addr, dict):
        return None

    # Guard against giant rural municipalities (>0.60 deg ~65 km, e.g. San Ignacio de Moxos in Beni)
    # where the town center can lie 80+ km away from the actual satellite scene.
    oversized_admin = False
    bbox = data.get("boundingbox")
    if isinstance(bbox, list) and len(bbox) == 4:
        try:
            span_lat = abs(float(bbox[1]) - float(bbox[0]))
            span_lon = abs(float(bbox[3]) - float(bbox[2]))
            oversized_admin = max(span_lat, span_lon) > 0.60
        except (TypeError, ValueError):
            oversized_admin = False

    locality = None
    if not oversized_admin:
        locality = (
            addr.get("city")
            or addr.get("town")
            or addr.get("municipality")
            or addr.get("village")
            or addr.get("county")
            or addr.get("state_district")
        )
        # Strip Argentine administrative prefixes like "Partido de " or "Departamento "
        if isinstance(locality, str):
            locality = re.sub(
                r"^(?:Partido|Departamento|Municipio)\s+de\s+", "", locality.strip(), flags=re.IGNORECASE
            )

    state = addr.get("state") or addr.get("province") or addr.get("region")
    country = addr.get("country")

    parts: list[str] = []
    for p in (locality, state, country):
        if isinstance(p, str):
            clean = p.strip()
            if clean and clean.lower() not in [x.lower() for x in parts]:
                parts.append(clean)
    if not parts:
        return None
    label = ", ".join(parts)
    if oversized_admin:
        lat_h = "N" if lat >= 0 else "S"
        lon_h = "E" if lon >= 0 else "O"
        lat_s = f"{abs(lat):.2f}".replace(".", ",")
        lon_s = f"{abs(lon):.2f}".replace(".", ",")
        return f"{label} (≈{lat_s}°{lat_h}, {lon_s}°{lon_h})"
    return label

