"""Single-call OSRM routing client and vectorized polyline geometry utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import requests
from django.conf import settings

from .exceptions import RoutingServiceError, UnreachableRouteError

EARTH_RADIUS_MILES = 3958.7613
METERS_PER_MILE = 1609.344


@dataclass(slots=True)
class RouteData:
    """Decoded OSRM driving route with precomputed cumulative polyline mileage."""

    coordinates: list[list[float]]
    lats: np.ndarray
    lons: np.ndarray
    cumulative_miles: np.ndarray
    total_distance_miles: float
    estimated_duration_hours: float
    external_calls: int = 1


def compute_cumulative_miles(
    lons: np.ndarray,
    lats: np.ndarray,
    target_total_miles: float | None = None,
) -> np.ndarray:
    """Compute cumulative Haversine mileage along polyline vertices in vectorized NumPy."""
    n = len(lats)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if n == 1:
        return np.zeros(1, dtype=np.float64)

    rad_lats = np.radians(lats)
    rad_lons = np.radians(lons)
    dlat = np.diff(rad_lats)
    dlon = np.diff(rad_lons)

    sin_dlat = np.sin(dlat * 0.5)
    sin_dlon = np.sin(dlon * 0.5)
    a = sin_dlat * sin_dlat + np.cos(rad_lats[:-1]) * np.cos(rad_lats[1:]) * sin_dlon * sin_dlon
    seg_miles = 2.0 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

    cum_miles = np.empty(n, dtype=np.float64)
    cum_miles[0] = 0.0
    np.cumsum(seg_miles, out=cum_miles[1:])

    if target_total_miles is not None and target_total_miles > 0.0 and cum_miles[-1] > 0.0:
        # Align spherical Haversine sum with OSRM's WGS84 geodesic route length
        cum_miles *= target_total_miles / cum_miles[-1]

    return cum_miles


def fetch_osrm_route(
    start_lat: float,
    start_lon: float,
    end_lat: float,
    end_lon: float,
) -> RouteData:
    """Execute exactly 1 HTTP GET call to OSRM and compute route geometry and mileage."""
    base_url = getattr(settings, "OSRM_BASE_URL", "https://router.project-osrm.org").rstrip("/")
    timeout = getattr(settings, "OSRM_TIMEOUT_SECONDS", 15.0)
    url = f"{base_url}/route/v1/driving/{start_lon},{start_lat};{end_lon},{end_lat}"
    params = {"overview": "full", "geometries": "geojson"}

    try:
        resp = requests.get(url, params=params, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
    except requests.RequestException as exc:
        raise RoutingServiceError(f"Failed to contact OSRM routing service: {exc}") from exc
    except ValueError as exc:
        raise RoutingServiceError(f"Invalid JSON returned by OSRM routing service: {exc}") from exc

    code = payload.get("code")
    if code in ("NoRoute", "NoSegment"):
        raise UnreachableRouteError(
            payload.get("message") or "No drivable route found between start and finish."
        )
    if code != "Ok":
        raise RoutingServiceError(
            f"OSRM routing error ({code}): {payload.get('message', 'unknown error')}"
        )

    routes = payload.get("routes") or []
    if not routes:
        raise UnreachableRouteError("OSRM returned no routes between the specified locations.")

    primary = routes[0]
    coords = (primary.get("geometry") or {}).get("coordinates") or []
    if len(coords) < 2:
        raise RoutingServiceError("OSRM returned an invalid route geometry.")

    total_distance_miles = float(primary["distance"]) / METERS_PER_MILE
    estimated_duration_hours = float(primary["duration"]) / 3600.0

    pts = np.asarray(coords, dtype=np.float64)
    lons = pts[:, 0]
    lats = pts[:, 1]
    cum_miles = compute_cumulative_miles(lons, lats, target_total_miles=total_distance_miles)

    return RouteData(
        coordinates=coords,
        lats=lats,
        lons=lons,
        cumulative_miles=cum_miles,
        total_distance_miles=total_distance_miles,
        estimated_duration_hours=estimated_duration_hours,
        external_calls=1,
    )
