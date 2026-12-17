"""API views and interactive Leaflet map view for fuel route optimization."""

from __future__ import annotations

import time
from html import escape
from urllib.parse import urlencode

from django.http import HttpRequest, HttpResponse
from django.shortcuts import render
from rest_framework import status
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from fuel_routing.models import FuelStation
from fuel_routing.serializers import (
    RouteOptimizeInputSerializer,
    RouteOptimizeResponseSerializer,
)
from fuel_routing.services.exceptions import RoutingServiceError, UnreachableRouteError
from fuel_routing.services.geocoding import ExternalGeocodingError
from fuel_routing.services.optimizer import MAX_RANGE_MILES
from fuel_routing.services.pipeline import run_route_optimization


def _build_map_url(
    request: HttpRequest | Request,
    start: str,
    finish: str,
    initial_fuel_miles: float,
) -> str:
    """Build an absolute URL for the interactive Leaflet route map endpoint."""
    params: dict[str, str] = {"start": start, "finish": finish}
    if abs(initial_fuel_miles - MAX_RANGE_MILES) > 1e-6:
        params["initial_fuel_miles"] = (
            str(int(initial_fuel_miles))
            if float(initial_fuel_miles).is_integer()
            else f"{initial_fuel_miles:g}"
        )
    relative_url = f"/api/route/map/?{urlencode(params)}"
    return request.build_absolute_uri(relative_url)


class HealthCheckView(APIView):
    """Lightweight service health and station count endpoint."""

    def get(self, request: Request) -> Response:
        return Response(
            {
                "status": "ok",
                "stations_loaded": FuelStation.objects.count(),
                "endpoints": {
                    "optimize": request.build_absolute_uri("/api/route/optimize/"),
                    "map": request.build_absolute_uri("/api/route/map/"),
                },
            },
            status=status.HTTP_200_OK,
        )


class RouteOptimizeView(APIView):
    """Optimize fuel stops along a US driving route (supports POST JSON and GET query)."""

    def post(self, request: Request) -> Response:
        return self._handle_request(request, request.data)

    def get(self, request: Request) -> Response:
        return self._handle_request(request, request.query_params)

    def _handle_request(self, request: Request, raw_params: object) -> Response:
        started_at = time.perf_counter()
        input_serializer = RouteOptimizeInputSerializer(data=raw_params)

        try:
            input_serializer.is_valid(raise_exception=True)
        except ExternalGeocodingError as exc:
            return Response(
                {"error": str(exc), "code": "external_geocoding_error"},
                status=status.HTTP_502_BAD_GATEWAY,
            )

        validated = input_serializer.validated_data
        start_str = validated["start"]
        finish_str = validated["finish"]
        initial_fuel_miles = validated["initial_fuel_miles"]

        try:
            result = run_route_optimization(
                start_input=start_str,
                finish_input=finish_str,
                initial_fuel_miles=initial_fuel_miles,
                start_geo=validated["start_geo"],
                finish_geo=validated["finish_geo"],
                started_at=started_at,
            )
        except UnreachableRouteError as exc:
            return Response(
                {"error": str(exc), "code": "unreachable_route"},
                status=status.HTTP_422_UNPROCESSABLE_ENTITY,
            )
        except RoutingServiceError as exc:
            return Response(
                {"error": str(exc), "code": "routing_service_error"},
                status=status.HTTP_502_BAD_GATEWAY,
            )

        result["map_url"] = _build_map_url(request, start_str, finish_str, initial_fuel_miles)
        serialized = RouteOptimizeResponseSerializer(result).data
        return Response(serialized, status=status.HTTP_200_OK)


def route_map_view(request: HttpRequest) -> HttpResponse:
    """Render a self-contained Leaflet.js interactive map for the optimized route."""
    input_serializer = RouteOptimizeInputSerializer(data=request.GET)
    if not input_serializer.is_valid():
        err_msg = escape(str(input_serializer.errors))
        return HttpResponse(
            f"<html><body style='font-family:sans-serif;padding:24px;'>"
            f"<h2>Invalid Route Parameters</h2><p>{err_msg}</p></body></html>",
            status=400,
        )

    validated = input_serializer.validated_data
    try:
        result = run_route_optimization(
            start_input=validated["start"],
            finish_input=validated["finish"],
            initial_fuel_miles=validated["initial_fuel_miles"],
            start_geo=validated["start_geo"],
            finish_geo=validated["finish_geo"],
        )
    except UnreachableRouteError as exc:
        return HttpResponse(
            f"<html><body style='font-family:sans-serif;padding:24px;'>"
            f"<h2>Unreachable Route</h2><p>{escape(str(exc))}</p></body></html>",
            status=422,
        )
    except RoutingServiceError as exc:
        return HttpResponse(
            f"<html><body style='font-family:sans-serif;padding:24px;'>"
            f"<h2>Routing Service Unavailable</h2><p>{escape(str(exc))}</p></body></html>",
            status=502,
        )

    return render(
        request,
        "fuel_routing/route_map.html",
        {
            "summary": result["summary"],
            "map_payload": result,
        },
    )
