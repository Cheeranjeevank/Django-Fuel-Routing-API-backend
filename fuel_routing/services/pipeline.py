"""End-to-end route fuel optimization pipeline orchestrating all services."""

from __future__ import annotations

import time
from dataclasses import asdict
from typing import Any

from .geocoding import GeocodedLocation, geocode_location
from .optimizer import MAX_RANGE_MILES, MPG, OptimizationResult, optimize_fuel_stops
from .routing import RouteData, fetch_osrm_route
from .spatial import find_corridor_stations


def build_route_geojson(
    start_geo: GeocodedLocation,
    finish_geo: GeocodedLocation,
    route: RouteData,
    optimization: OptimizationResult,
) -> dict[str, Any]:
    """Build a GeoJSON FeatureCollection containing route LineString and Point markers."""
    features: list[dict[str, Any]] = [
        {
            "type": "Feature",
            "properties": {
                "role": "route",
                "start": start_geo.display_name,
                "finish": finish_geo.display_name,
                "total_distance_miles": optimization.total_distance_miles,
                "estimated_duration_hours": round(route.estimated_duration_hours, 2),
            },
            "geometry": {
                "type": "LineString",
                "coordinates": route.coordinates,
            },
        },
        {
            "type": "Feature",
            "properties": {
                "role": "start",
                "name": start_geo.display_name,
            },
            "geometry": {
                "type": "Point",
                "coordinates": [round(start_geo.longitude, 6), round(start_geo.latitude, 6)],
            },
        },
        {
            "type": "Feature",
            "properties": {
                "role": "finish",
                "name": finish_geo.display_name,
            },
            "geometry": {
                "type": "Point",
                "coordinates": [round(finish_geo.longitude, 6), round(finish_geo.latitude, 6)],
            },
        },
    ]

    for stop in optimization.fuel_stops:
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "role": "fuel_stop",
                    "stop_number": stop.stop_number,
                    "opis_id": stop.opis_id,
                    "truckstop_name": stop.truckstop_name,
                    "address": stop.address,
                    "city": stop.city,
                    "state": stop.state,
                    "mile_marker": stop.mile_marker,
                    "distance_from_route_miles": stop.distance_from_route_miles,
                    "retail_price": stop.retail_price,
                    "gallons_purchased": stop.gallons_purchased,
                    "stop_cost": stop.stop_cost,
                    "leg_distance_miles": stop.leg_distance_miles,
                },
                "geometry": {
                    "type": "Point",
                    "coordinates": [round(stop.longitude, 6), round(stop.latitude, 6)],
                },
            }
        )

    return {
        "type": "FeatureCollection",
        "features": features,
    }


def run_route_optimization(
    start_input: str,
    finish_input: str,
    initial_fuel_miles: float = MAX_RANGE_MILES,
    start_geo: GeocodedLocation | None = None,
    finish_geo: GeocodedLocation | None = None,
    started_at: float | None = None,
) -> dict[str, Any]:
    """Execute full route optimization: geocode -> 1 OSRM call -> spatial -> optimizer."""
    t_total_start = started_at if started_at is not None else time.perf_counter()

    if start_geo is None:
        start_geo = geocode_location(start_input)
    if finish_geo is None:
        finish_geo = geocode_location(finish_input)

    t_osrm_start = time.perf_counter()
    route = fetch_osrm_route(
        start_lat=start_geo.latitude,
        start_lon=start_geo.longitude,
        end_lat=finish_geo.latitude,
        end_lon=finish_geo.longitude,
    )
    osrm_elapsed_ms = (time.perf_counter() - t_osrm_start) * 1000.0

    corridor_stations, corridor_width_miles = find_corridor_stations(
        route=route,
        max_range_miles=MAX_RANGE_MILES,
        initial_fuel_miles=initial_fuel_miles,
    )

    optimization = optimize_fuel_stops(
        corridor_stations=corridor_stations,
        total_route_miles=route.total_distance_miles,
        initial_fuel_miles=initial_fuel_miles,
        max_range_miles=MAX_RANGE_MILES,
        mpg=MPG,
    )

    route_geojson = build_route_geojson(start_geo, finish_geo, route, optimization)
    total_elapsed_ms = (time.perf_counter() - t_total_start) * 1000.0
    processing_elapsed_ms = max(0.0, total_elapsed_ms - osrm_elapsed_ms)

    summary = {
        "start": start_geo.display_name,
        "finish": finish_geo.display_name,
        "start_coordinates": {
            "latitude": round(start_geo.latitude, 6),
            "longitude": round(start_geo.longitude, 6),
        },
        "finish_coordinates": {
            "latitude": round(finish_geo.latitude, 6),
            "longitude": round(finish_geo.longitude, 6),
        },
        "total_distance_miles": optimization.total_distance_miles,
        "estimated_duration_hours": round(route.estimated_duration_hours, 2),
        "vehicle_range_miles": MAX_RANGE_MILES,
        "mpg": MPG,
        "initial_fuel_miles": round(initial_fuel_miles, 2),
        "corridor_width_miles": corridor_width_miles,
        "corridor_stations_evaluated": len(corridor_stations),
        "total_fuel_stops": len(optimization.fuel_stops),
        "total_gallons_consumed": optimization.total_gallons_consumed,
        "total_gallons_purchased": optimization.total_gallons_purchased,
        "total_fuel_cost_usd": optimization.total_fuel_cost_usd,
        "average_route_fuel_price_usd": optimization.average_route_fuel_price_usd,
        "estimated_savings_usd": optimization.estimated_savings_usd,
        "external_routing_api_calls": route.external_calls,
        "execution_time_ms": round(total_elapsed_ms, 2),
        "processing_time_ms": round(processing_elapsed_ms, 2),
    }

    return {
        "summary": summary,
        "fuel_stops": [asdict(stop) for stop in optimization.fuel_stops],
        "route_geojson": route_geojson,
    }
