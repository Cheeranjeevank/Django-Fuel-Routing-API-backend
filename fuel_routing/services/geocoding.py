"""Offline-first US geocoding and strict US boundary validation."""

from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import requests
from django.conf import settings

US_STATE_CODES: frozenset[str] = frozenset(
    {
        "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA",
        "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD",
        "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ",
        "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC",
        "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
        "DC",
    }
)

US_STATE_NAME_TO_CODE: dict[str, str] = {
    "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR",
    "california": "CA", "colorado": "CO", "connecticut": "CT", "delaware": "DE",
    "florida": "FL", "georgia": "GA", "hawaii": "HI", "idaho": "ID",
    "illinois": "IL", "indiana": "IN", "iowa": "IA", "kansas": "KS",
    "kentucky": "KY", "louisiana": "LA", "maine": "ME", "maryland": "MD",
    "massachusetts": "MA", "michigan": "MI", "minnesota": "MN", "mississippi": "MS",
    "missouri": "MO", "montana": "MT", "nebraska": "NE", "nevada": "NV",
    "new hampshire": "NH", "new jersey": "NJ", "new mexico": "NM", "new york": "NY",
    "north carolina": "NC", "north dakota": "ND", "ohio": "OH", "oklahoma": "OK",
    "oregon": "OR", "pennsylvania": "PA", "rhode island": "RI", "south carolina": "SC",
    "south dakota": "SD", "tennessee": "TN", "texas": "TX", "utah": "UT",
    "vermont": "VT", "virginia": "VA", "washington": "WA", "west virginia": "WV",
    "wisconsin": "WI", "wyoming": "WY", "district of columbia": "DC",
    "washington dc": "DC", "washington d.c.": "DC", "d.c.": "DC",
}

CANADIAN_PROVINCES: frozenset[str] = frozenset(
    {
        "AB", "BC", "MB", "NB", "NL", "NS", "NT", "NU", "ON", "PE", "QC", "SK", "YT",
        "ALBERTA", "BRITISH COLUMBIA", "MANITOBA", "NEW BRUNSWICK",
        "NEWFOUNDLAND AND LABRADOR", "NOVA SCOTIA", "NORTHWEST TERRITORIES",
        "NUNAVUT", "ONTARIO", "PRINCE EDWARD ISLAND", "QUEBEC", "QUÉBEC",
        "SASKATCHEWAN", "YUKON",
    }
)

NON_US_COUNTRY_NAMES: frozenset[str] = frozenset(
    {
        "UK", "U.K.", "UNITED KINGDOM", "GREAT BRITAIN", "ENGLAND", "SCOTLAND", "WALES",
        "CANADA", "CA-ON", "MEXICO", "FRANCE", "GERMANY", "SPAIN", "ITALY", "JAPAN",
        "CHINA", "INDIA", "AUSTRALIA", "BRAZIL", "IRELAND", "NETHERLANDS", "BELGIUM",
        "SWITZERLAND", "SWEDEN", "NORWAY", "DENMARK", "PORTUGAL", "RUSSIA", "POLAND",
        "SOUTH KOREA", "ARGENTINA", "CHILE", "COLOMBIA", "BAHAMAS", "CUBA",
    }
)

US_COUNTRY_ALIASES: frozenset[str] = frozenset(
    {"US", "U.S.", "USA", "U.S.A.", "UNITED STATES", "UNITED STATES OF AMERICA"}
)

WELL_KNOWN_US_CITIES: dict[str, tuple[str, str]] = {
    "new york": ("New York", "NY"),
    "new york city": ("New York", "NY"),
    "nyc": ("New York", "NY"),
    "los angeles": ("Los Angeles", "CA"),
    "la": ("Los Angeles", "CA"),
    "chicago": ("Chicago", "IL"),
    "houston": ("Houston", "TX"),
    "phoenix": ("Phoenix", "AZ"),
    "philadelphia": ("Philadelphia", "PA"),
    "san antonio": ("San Antonio", "TX"),
    "san diego": ("San Diego", "CA"),
    "dallas": ("Dallas", "TX"),
    "austin": ("Austin", "TX"),
    "jacksonville": ("Jacksonville", "FL"),
    "san jose": ("San Jose", "CA"),
    "fort worth": ("Fort Worth", "TX"),
    "ft worth": ("Fort Worth", "TX"),
    "columbus": ("Columbus", "OH"),
    "charlotte": ("Charlotte", "NC"),
    "indianapolis": ("Indianapolis", "IN"),
    "san francisco": ("San Francisco", "CA"),
    "seattle": ("Seattle", "WA"),
    "denver": ("Denver", "CO"),
    "oklahoma city": ("Oklahoma City", "OK"),
    "nashville": ("Nashville", "TN"),
    "el paso": ("El Paso", "TX"),
    "washington": ("Washington", "DC"),
    "washington dc": ("Washington", "DC"),
    "washington d.c.": ("Washington", "DC"),
    "las vegas": ("Las Vegas", "NV"),
    "boston": ("Boston", "MA"),
    "portland": ("Portland", "OR"),
    "detroit": ("Detroit", "MI"),
    "memphis": ("Memphis", "TN"),
    "louisville": ("Louisville", "KY"),
    "baltimore": ("Baltimore", "MD"),
    "milwaukee": ("Milwaukee", "WI"),
    "albuquerque": ("Albuquerque", "NM"),
    "tucson": ("Tucson", "AZ"),
    "fresno": ("Fresno", "CA"),
    "sacramento": ("Sacramento", "CA"),
    "kansas city": ("Kansas City", "MO"),
    "mesa": ("Mesa", "AZ"),
    "atlanta": ("Atlanta", "GA"),
    "omaha": ("Omaha", "NE"),
    "raleigh": ("Raleigh", "NC"),
    "miami": ("Miami", "FL"),
    "minneapolis": ("Minneapolis", "MN"),
    "tulsa": ("Tulsa", "OK"),
    "cleveland": ("Cleveland", "OH"),
    "new orleans": ("New Orleans", "LA"),
    "tampa": ("Tampa", "FL"),
    "orlando": ("Orlando", "FL"),
    "pittsburgh": ("Pittsburgh", "PA"),
    "cincinnati": ("Cincinnati", "OH"),
    "saint louis": ("Saint Louis", "MO"),
    "st louis": ("Saint Louis", "MO"),
    "st. louis": ("Saint Louis", "MO"),
    "salt lake city": ("Salt Lake City", "UT"),
    "anchorage": ("Anchorage", "AK"),
    "honolulu": ("Honolulu", "HI"),
    "boise": ("Boise", "ID"),
    "des moines": ("Des Moines", "IA"),
    "little rock": ("Little Rock", "AR"),
}

# Land & coastal polygon for the contiguous United States, calibrated against all
# 29,500+ CONUS GeoNames cities so coastal islands (Florida Keys, Long Island,
# Point Roberts) pass while Southern Ontario/Quebec/BC/Mexico/Caribbean are excluded.
_CONUS_POLYGON: tuple[tuple[float, float], ...] = (
    (48.39, -124.85), (48.35, -123.30), (48.75, -123.05), (49.00, -123.10), (49.00, -95.18),
    (49.39, -95.16), (49.39, -94.85), (48.75, -94.60), (48.62, -93.35),
    (48.10, -91.60), (48.02, -89.48), (47.55, -87.70), (46.55, -84.35),
    (46.05, -83.50), (45.30, -82.40), (43.00, -82.40), (42.55, -82.50),
    (42.36, -82.92), (42.33, -83.04), (42.26, -83.11), (42.04, -83.13), (41.72, -83.35), (41.95, -81.90),
    (42.88, -78.92), (43.26, -79.07), (43.38, -78.70), (43.36, -77.70), (43.52, -76.35),
    (44.15, -76.38), (44.88, -75.20), (45.00, -74.70),
    (45.01, -71.50), (45.28, -71.20), (45.32, -70.85), (46.45, -70.05),
    (47.48, -69.23), (47.36, -68.15), (47.15, -67.85), (45.65, -67.40), (45.19, -67.20), (44.85, -66.85),
    (43.75, -68.80), (43.50, -69.80), (42.10, -69.80), (41.20, -69.85), (40.55, -73.10), (40.50, -73.95),
    (39.40, -74.00), (37.00, -75.60), (35.20, -75.35), (33.80, -77.70),
    (32.00, -80.60), (30.40, -81.20), (27.10, -79.95), (25.70, -80.05), (24.98, -80.40), (24.55, -81.10), (24.45, -81.85),
    (24.55, -83.00), (26.50, -82.40), (28.00, -82.95), (29.60, -83.60), (29.58, -85.10),
    (30.15, -86.60), (30.10, -88.40), (29.00, -89.25), (29.50, -93.80), (27.80, -96.90), (25.84, -97.14),
    (26.05, -98.25), (26.40, -99.10), (27.02, -99.48), (27.50, -99.52), (28.70, -100.52),
    (29.75, -101.40), (28.95, -103.15), (29.55, -104.40), (31.76, -106.48),
    (31.78, -108.21), (31.33, -108.21), (31.33, -111.07), (32.49, -114.81),
    (32.53, -117.13),
    (33.40, -118.60), (34.40, -120.75), (37.15, -122.45), (37.80, -122.70),
    (38.95, -123.85), (40.45, -124.55), (42.85, -124.65), (46.25, -124.20),
)

_LAT_LON_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*$")
_ZIP_RE = re.compile(r"^\s*(\d{5})(?:-\d{4})?\s*$")


class InvalidLocationError(ValueError):
    """Raised when a start/finish location is invalid or outside the United States."""


class ExternalGeocodingError(RuntimeError):
    """Raised when external fallback geocoding services fail unexpectedly."""


@dataclass(frozen=True, slots=True)
class GeocodedLocation:
    """Resolved US location coordinates and provenance."""

    query: str
    display_name: str
    latitude: float
    longitude: float
    source: str
    state: str | None = None
    external_calls: int = 0


def _point_in_polygon(lat: float, lon: float, polygon: tuple[tuple[float, float], ...]) -> bool:
    """Ray-casting point-in-polygon check in (lat, lon) coordinates."""
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        yi, xi = polygon[i]
        yj, xj = polygon[j]
        if ((yi > lat) != (yj > lat)) and (lon < (xj - xi) * (lat - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def is_within_us_bounds(latitude: float, longitude: float) -> bool:
    """Validate whether (latitude, longitude) falls within CONUS, Alaska, or Hawaii."""
    if not (-90.0 <= latitude <= 90.0 and -180.0 <= longitude <= 180.0):
        return False

    # Contiguous United States (48 states + DC)
    if 24.39 <= latitude <= 49.40 and -124.85 <= longitude <= -66.85:
        if _point_in_polygon(latitude, longitude, _CONUS_POLYGON):
            return True

    # Alaska (including Aleutian cross-antimeridian bounds)
    if 51.20 <= latitude <= 71.55 and (
        -179.20 <= longitude <= -129.97 or 172.40 <= longitude <= 180.0
    ):
        return True

    # Hawaii
    if 18.90 <= latitude <= 22.25 and -160.26 <= longitude <= -154.80:
        return True

    return False


def _normalize_city_variants(city: str) -> list[str]:
    """Generate normalized city name variants for resilient offline matching."""
    cleaned = " ".join(city.strip().lower().split())
    variants = [cleaned]

    # Expand and contract common US place prefixes/abbreviations
    swaps = (
        (r"\bst\.?\b", "saint"),
        (r"\bsaint\b", "st"),
        (r"\bft\.?\b", "fort"),
        (r"\bfort\b", "ft"),
        (r"\bmt\.?\b", "mount"),
        (r"\bmount\b", "mt"),
    )
    for pattern, repl in swaps:
        swapped = re.sub(pattern, repl, cleaned)
        if swapped not in variants:
            variants.append(swapped)

    compact_variants: list[str] = []
    for item in variants:
        no_punct = re.sub(r"[^a-z0-9 ]+", " ", item)
        no_punct = " ".join(no_punct.split())
        if no_punct and no_punct not in compact_variants:
            compact_variants.append(no_punct)
        squashed = no_punct.replace(" ", "")
        if squashed and squashed not in compact_variants:
            compact_variants.append(squashed)

    for item in compact_variants:
        if item not in variants:
            variants.append(item)
    return variants


@lru_cache(maxsize=1)
def load_us_geo_data() -> dict[str, Any]:
    """Load bundled US city centroids and ZIP codes into process memory once."""
    data_path = Path(__file__).resolve().parent.parent / "data" / "us_cities.json.gz"
    with gzip.open(data_path, "rt", encoding="utf-8") as fh:
        raw = json.load(fh)

    cities_by_state: dict[str, dict[str, tuple[float, float]]] = {}
    compact_by_state: dict[str, dict[str, tuple[float, float, str]]] = {}

    for state_code, city_map in raw["cities"].items():
        state_exact: dict[str, tuple[float, float]] = {}
        state_compact: dict[str, tuple[float, float, str]] = {}
        for city_name, coords in city_map.items():
            lat, lon = float(coords[0]), float(coords[1])
            state_exact[city_name] = (lat, lon)
            compact_key = re.sub(r"[^a-z0-9]", "", city_name)
            state_compact.setdefault(compact_key, (lat, lon, city_name.title()))
        cities_by_state[state_code] = state_exact
        compact_by_state[state_code] = state_compact

    zips = {
        k: (float(v[0]), float(v[1]), str(v[2]), str(v[3]))
        for k, v in raw.get("zips", {}).items()
    }
    return {
        "cities": cities_by_state,
        "compact": compact_by_state,
        "zips": zips,
    }


def lookup_us_city_centroid(city: str, state: str) -> tuple[float, float] | None:
    """Resolve a US (city, state) pair from the offline bundled US dataset."""
    state_code = state.strip().upper()
    if state_code not in US_STATE_CODES:
        return None

    geo = load_us_geo_data()
    state_exact = geo["cities"].get(state_code, {})
    state_compact = geo["compact"].get(state_code, {})

    for variant in _normalize_city_variants(city):
        if variant in state_exact:
            return state_exact[variant]
        compact_key = re.sub(r"[^a-z0-9]", "", variant)
        if compact_key in state_compact:
            lat, lon, _ = state_compact[compact_key]
            return lat, lon
    return None


def _parse_state_token(token: str) -> str | None:
    """Resolve a US state code or full state name, returning 2-letter code or None."""
    cleaned = " ".join(token.strip().split())
    upper = cleaned.upper()
    if upper in US_STATE_CODES:
        return upper
    return US_STATE_NAME_TO_CODE.get(cleaned.lower())


def _is_explicitly_non_us_token(token: str) -> bool:
    """Return True if a trailing comma-separated token explicitly indicates non-US."""
    cleaned = " ".join(token.strip().split())
    upper = cleaned.upper()
    if upper in CANADIAN_PROVINCES or upper in NON_US_COUNTRY_NAMES:
        return True
    # Any 2-letter code that isn't a US state (e.g., ON, BC, UK, GB, FR, MX)
    if len(upper) == 2 and upper.isalpha() and upper not in US_STATE_CODES:
        return True
    return False


def _geocode_via_photon(query: str) -> GeocodedLocation | None:
    """Fallback geocoding via Komoot Photon API, strictly validating US countrycode."""
    url = getattr(settings, "PHOTON_BASE_URL", "https://photon.komoot.io/api/")
    timeout = getattr(settings, "GEOCODING_TIMEOUT_SECONDS", 5.0)
    user_agent = getattr(settings, "GEOCODER_USER_AGENT", "spotter-fuel-route-api/1.0")
    resp = requests.get(
        url,
        params={"q": query, "limit": 3},
        headers={"User-Agent": user_agent},
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    features = payload.get("features") or []
    if not features:
        return None

    for feat in features:
        props = feat.get("properties") or {}
        country_code = str(props.get("countrycode") or "").strip().upper()
        coords = (feat.get("geometry") or {}).get("coordinates") or []
        if len(coords) < 2:
            continue
        lon, lat = float(coords[0]), float(coords[1])
        if country_code == "US" and is_within_us_bounds(lat, lon):
            name_parts = [props.get("name"), props.get("city"), props.get("state")]
            label = ", ".join(str(p) for p in name_parts if p) or query
            return GeocodedLocation(
                query=query,
                display_name=label,
                latitude=lat,
                longitude=lon,
                source="photon",
                external_calls=1,
            )
    # Top result existed but wasn't US
    top_country = (features[0].get("properties") or {}).get("countrycode") or "non-US"
    raise InvalidLocationError(
        f"Location '{query}' is outside the United States (resolved country: {top_country})."
    )


def _geocode_via_nominatim(query: str) -> GeocodedLocation | None:
    """Secondary fallback geocoding via OSM Nominatim, strictly validating US country."""
    url = getattr(settings, "NOMINATIM_BASE_URL", "https://nominatim.openstreetmap.org/search")
    timeout = getattr(settings, "GEOCODING_TIMEOUT_SECONDS", 5.0)
    user_agent = getattr(settings, "GEOCODER_USER_AGENT", "spotter-fuel-route-api/1.0")
    resp = requests.get(
        url,
        params={"q": query, "format": "jsonv2", "addressdetails": 1, "limit": 3},
        headers={"User-Agent": user_agent},
        timeout=timeout,
    )
    resp.raise_for_status()
    results = resp.json() or []
    if not results:
        return None

    for item in results:
        addr = item.get("address") or {}
        country_code = str(addr.get("country_code") or "").strip().upper()
        lat = float(item["lat"])
        lon = float(item["lon"])
        if country_code == "US" and is_within_us_bounds(lat, lon):
            return GeocodedLocation(
                query=query,
                display_name=str(item.get("display_name") or query),
                latitude=lat,
                longitude=lon,
                source="nominatim",
                external_calls=1,
            )
    top_country = ((results[0].get("address") or {}).get("country_code") or "non-US").upper()
    raise InvalidLocationError(
        f"Location '{query}' is outside the United States (resolved country: {top_country})."
    )


def geocode_location(location_str: str) -> GeocodedLocation:
    """Resolve a US location string or 'lat,lon' pair, offline first with external fallback.

    Raises InvalidLocationError for non-US or unresolvable locations.
    """
    raw = " ".join(str(location_str or "").strip().split())
    if not raw:
        raise InvalidLocationError("Location cannot be empty.")

    # 1. Raw "lat,lon" coordinates
    latlon_match = _LAT_LON_RE.match(raw)
    if latlon_match:
        lat = float(latlon_match.group(1))
        lon = float(latlon_match.group(2))
        if not is_within_us_bounds(lat, lon):
            raise InvalidLocationError(
                f"Coordinates ({lat:.4f}, {lon:.4f}) lie outside the United States."
            )
        return GeocodedLocation(
            query=raw,
            display_name=f"{lat:.4f}, {lon:.4f}",
            latitude=lat,
            longitude=lon,
            source="coordinates",
            external_calls=0,
        )

    # 2. US 5-digit ZIP code
    zip_match = _ZIP_RE.match(raw)
    if zip_match:
        zipcode = zip_match.group(1)
        zips = load_us_geo_data()["zips"]
        if zipcode in zips:
            lat, lon, city_name, state_code = zips[zipcode]
            return GeocodedLocation(
                query=raw,
                display_name=f"{city_name}, {state_code} {zipcode}",
                latitude=lat,
                longitude=lon,
                source="local_zip",
                state=state_code,
                external_calls=0,
            )
        raise InvalidLocationError(f"US ZIP code '{zipcode}' was not found.")

    # 3. Comma-separated location strings (e.g. "Los Angeles, CA", "Toronto, ON", "London, UK")
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) >= 2:
        # Strip explicit US country suffix if provided ("Los Angeles, CA, USA")
        if parts[-1].upper() in US_COUNTRY_ALIASES:
            parts = parts[:-1]

        if parts:
            last_token = parts[-1]
            if _is_explicitly_non_us_token(last_token):
                raise InvalidLocationError(
                    f"Location '{raw}' is outside the United States (non-US region '{last_token}')."
                )

            state_code = _parse_state_token(last_token)
            if state_code is not None and len(parts) == 2:
                city_part = parts[0]
                coords = lookup_us_city_centroid(city_part, state_code)
                if coords is not None:
                    lat, lon = coords
                    return GeocodedLocation(
                        query=raw,
                        display_name=f"{city_part}, {state_code}",
                        latitude=lat,
                        longitude=lon,
                        source="local_city",
                        state=state_code,
                        external_calls=0,
                    )
            elif state_code is None and len(parts) == 2:
                # Reject unknown/foreign trailing regions like "Paris, France" or "London, Ontario"
                # unless it might be a landmark with a US city name (check well-known US cities)
                if last_token.lower() not in WELL_KNOWN_US_CITIES:
                    raise InvalidLocationError(
                        f"Location '{raw}' must specify a valid US state or US location."
                    )

    # 4. State-less well-known US cities ("Chicago", "Los Angeles", "Dallas")
    if len(parts) == 1:
        wk = WELL_KNOWN_US_CITIES.get(raw.lower())
        if wk is not None:
            city_name, state_code = wk
            coords = lookup_us_city_centroid(city_name, state_code)
            if coords is not None:
                lat, lon = coords
                return GeocodedLocation(
                    query=raw,
                    display_name=f"{city_name}, {state_code}",
                    latitude=lat,
                    longitude=lon,
                    source="local_city",
                    state=state_code,
                    external_calls=0,
                )

    # 5. External fallback: Photon -> Nominatim (both strictly verify US country & bounds)
    last_err: Exception | None = None
    for provider in (_geocode_via_photon, _geocode_via_nominatim):
        try:
            resolved = provider(raw)
            if resolved is not None:
                return resolved
        except InvalidLocationError:
            raise
        except Exception as exc:  # noqa: BLE001
            last_err = exc

    if last_err is not None:
        raise ExternalGeocodingError(
            f"Unable to geocode location '{raw}': {last_err}"
        ) from last_err
    raise InvalidLocationError(f"Could not resolve US location '{raw}'.")
