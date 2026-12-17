"""DRF serializers for strict US-only route request and response validation."""

from __future__ import annotations

from rest_framework import serializers

from fuel_routing.services.geocoding import (
    ExternalGeocodingError,
    InvalidLocationError,
    geocode_location,
)
from fuel_routing.services.optimizer import MAX_RANGE_MILES


class RouteOptimizeInputSerializer(serializers.Serializer):
    """Validates start, finish (US-only), and optional initial_fuel_miles."""

    start = serializers.CharField(
        max_length=255,
        trim_whitespace=True,
        help_text="US starting city/state, ZIP, or 'lat,lon' (e.g. 'Los Angeles, CA').",
    )
    finish = serializers.CharField(
        max_length=255,
        trim_whitespace=True,
        help_text="US destination city/state, ZIP, or 'lat,lon' (e.g. 'New York, NY').",
    )
    initial_fuel_miles = serializers.FloatField(
        required=False,
        default=MAX_RANGE_MILES,
        min_value=0.0,
        max_value=MAX_RANGE_MILES,
        help_text="Remaining fuel in miles at trip start (0 to 500, default 500).",
    )

    def validate(self, attrs: dict) -> dict:
        errors: dict[str, list[str]] = {}

        for field_name in ("start", "finish"):
            raw_value = attrs[field_name]
            try:
                attrs[f"{field_name}_geo"] = geocode_location(raw_value)
            except InvalidLocationError as exc:
                errors[field_name] = [str(exc)]
            except ExternalGeocodingError as exc:
                # Propagate external provider outage cleanly so view can return 502
                raise exc

        if errors:
            raise serializers.ValidationError(errors)
        return attrs


class CoordinatesSerializer(serializers.Serializer):
    """Latitude/longitude pair."""

    latitude = serializers.FloatField()
    longitude = serializers.FloatField()


class RouteSummarySerializer(serializers.Serializer):
    """Summary metrics for an optimized fuel route."""

    start = serializers.CharField()
    finish = serializers.CharField()
    start_coordinates = CoordinatesSerializer()
    finish_coordinates = CoordinatesSerializer()
    total_distance_miles = serializers.FloatField()
    estimated_duration_hours = serializers.FloatField()
    vehicle_range_miles = serializers.FloatField()
    mpg = serializers.FloatField()
    initial_fuel_miles = serializers.FloatField()
    corridor_width_miles = serializers.FloatField()
    corridor_stations_evaluated = serializers.IntegerField()
    total_fuel_stops = serializers.IntegerField()
    total_gallons_consumed = serializers.FloatField()
    total_gallons_purchased = serializers.FloatField()
    total_fuel_cost_usd = serializers.FloatField()
    average_route_fuel_price_usd = serializers.FloatField()
    estimated_savings_usd = serializers.FloatField()
    external_routing_api_calls = serializers.IntegerField()
    execution_time_ms = serializers.FloatField()
    processing_time_ms = serializers.FloatField()


class FuelStopSerializer(serializers.Serializer):
    """Detailed information for one optimal refueling stop."""

    stop_number = serializers.IntegerField()
    opis_id = serializers.IntegerField()
    truckstop_name = serializers.CharField()
    address = serializers.CharField()
    city = serializers.CharField()
    state = serializers.CharField()
    latitude = serializers.FloatField()
    longitude = serializers.FloatField()
    mile_marker = serializers.FloatField()
    distance_from_route_miles = serializers.FloatField()
    retail_price = serializers.FloatField()
    gallons_purchased = serializers.FloatField()
    stop_cost = serializers.FloatField()
    leg_distance_miles = serializers.FloatField()


class RouteOptimizeResponseSerializer(serializers.Serializer):
    """Top-level response schema validation for route optimization."""

    summary = RouteSummarySerializer()
    fuel_stops = FuelStopSerializer(many=True)
    map_url = serializers.CharField()
    route_geojson = serializers.DictField()

    def validate_map_url(self, value: str) -> str:
        if not value.startswith(("http://", "https://", "/")):
            raise serializers.ValidationError("map_url must be a valid HTTP(S) or relative URL.")
        return value

    def validate_route_geojson(self, value: dict) -> dict:
        if value.get("type") != "FeatureCollection" or not isinstance(value.get("features"), list):
            raise serializers.ValidationError("route_geojson must be a GeoJSON FeatureCollection.")
        return value
