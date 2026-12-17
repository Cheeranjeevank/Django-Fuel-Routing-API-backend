"""End-to-end API and integration tests (offline mocked and optional live OSRM)."""

from __future__ import annotations

import csv
import os
import tempfile
import time
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

import requests
from django.core.management import call_command
from django.test import TestCase
from rest_framework import status
from rest_framework.test import APITestCase

from fuel_routing.models import FuelStation
from fuel_routing.services.geocoding import geocode_location
from fuel_routing.services.optimizer import MAX_RANGE_MILES, MPG
from fuel_routing.services.routing import METERS_PER_MILE


def _interpolate_polyline(
    waypoints: list[tuple[float, float]],
    points_per_leg: int = 20,
) -> list[list[float]]:
    """Build a GeoJSON [lon, lat] coordinate array interpolated along waypoints."""
    coords: list[list[float]] = []
    for idx in range(len(waypoints) - 1):
        lat0, lon0 = waypoints[idx]
        lat1, lon1 = waypoints[idx + 1]
        steps = points_per_leg
        start_step = 0 if idx == 0 else 1
        for s in range(start_step, steps + 1):
            t = s / steps
            lat = lat0 + (lat1 - lat0) * t
            lon = lon0 + (lon1 - lon0) * t
            coords.append([round(lon, 6), round(lat, 6)])
    return coords


def _make_osrm_response(
    waypoints: list[tuple[float, float]],
    distance_miles: float,
    duration_hours: float,
) -> Mock:
    """Create a mock requests.Response mimicking OSRM route/v1/driving JSON."""
    mock_resp = Mock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "code": "Ok",
        "routes": [
            {
                "distance": distance_miles * METERS_PER_MILE,
                "duration": duration_hours * 3600.0,
                "geometry": {
                    "type": "LineString",
                    "coordinates": _interpolate_polyline(waypoints, points_per_leg=25),
                },
            }
        ],
    }
    return mock_resp


class RouteOptimizeAPIMockedTests(APITestCase):
    """Comprehensive API tests using real ingested DB stations and mocked OSRM."""

    la_ny_waypoints: list[tuple[float, float]]
    austin_dallas_waypoints: list[tuple[float, float]]

    @classmethod
    def setUpTestData(cls) -> None:
        call_command("ingest_fuel_prices", stdout=StringIO())

        la_ny_cities = [
            "Los Angeles, CA",
            "Barstow, CA",
            "Kingman, AZ",
            "Flagstaff, AZ",
            "Gallup, NM",
            "Albuquerque, NM",
            "Amarillo, TX",
            "Oklahoma City, OK",
            "Tulsa, OK",
            "Springfield, MO",
            "St. Louis, MO",
            "Indianapolis, IN",
            "Columbus, OH",
            "Pittsburgh, PA",
            "Harrisburg, PA",
            "New York, NY",
        ]
        cls.la_ny_waypoints = [
            (geo.latitude, geo.longitude) for geo in (geocode_location(c) for c in la_ny_cities)
        ]

        austin_dallas_cities = ["Austin, TX", "Temple, TX", "Waco, TX", "Dallas, TX"]
        cls.austin_dallas_waypoints = [
            (geo.latitude, geo.longitude)
            for geo in (geocode_location(c) for c in austin_dallas_cities)
        ]

    def test_health_endpoint_reports_loaded_stations(self) -> None:
        resp = self.client.get("/api/health/")
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.assertEqual(resp.data["status"], "ok")
        self.assertEqual(resp.data["stations_loaded"], 6626)
        self.assertIn("optimize", resp.data["endpoints"])
        self.assertIn("map", resp.data["endpoints"])

    @patch("requests.get")
    def test_cross_country_la_to_ny_post_optimality_and_latency(
        self,
        mock_http_get: Mock,
    ) -> None:
        osrm_urls: list[str] = []

        def _dispatch(url: str, **kwargs):
            if "router.project-osrm.org" in url:
                osrm_urls.append(url)
                return _make_osrm_response(
                    self.la_ny_waypoints,
                    distance_miles=2797.98,
                    duration_hours=49.86,
                )
            raise AssertionError(f"Unexpected external HTTP call during offline test: {url}")

        mock_http_get.side_effect = _dispatch

        t0 = time.perf_counter()
        resp = self.client.post(
            "/api/route/optimize/",
            data={"start": "Los Angeles, CA", "finish": "New York, NY"},
            format="json",
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0

        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.assertEqual(len(osrm_urls), 1)
        self.assertEqual(mock_http_get.call_count, 1)

        summary = resp.data["summary"]
        stops = resp.data["fuel_stops"]
        geojson = resp.data["route_geojson"]

        self.assertEqual(summary["external_routing_api_calls"], 1)
        self.assertEqual(summary["vehicle_range_miles"], MAX_RANGE_MILES)
        self.assertEqual(summary["mpg"], MPG)
        self.assertAlmostEqual(summary["total_distance_miles"], 2797.98, places=2)
        self.assertGreaterEqual(summary["total_fuel_stops"], 5)
        self.assertEqual(len(stops), summary["total_fuel_stops"])
        self.assertLess(summary["execution_time_ms"], 150.0)
        self.assertLess(summary["processing_time_ms"], 150.0)
        self.assertLess(wall_ms, 250.0)

        # Verify every leg <= 500 miles and stops strictly advance
        prev_mile = 0.0
        for idx, stop in enumerate(stops, start=1):
            self.assertEqual(stop["stop_number"], idx)
            self.assertGreater(stop["mile_marker"], prev_mile)
            self.assertLessEqual(stop["mile_marker"] - prev_mile, MAX_RANGE_MILES + 1e-4)
            self.assertLessEqual(stop["leg_distance_miles"], MAX_RANGE_MILES + 1e-4)
            self.assertGreater(stop["gallons_purchased"], 0.0)
            self.assertLessEqual(stop["gallons_purchased"], MAX_RANGE_MILES / MPG + 1e-4)
            prev_mile = stop["mile_marker"]

        final_leg = summary["total_distance_miles"] - prev_mile
        self.assertLessEqual(final_leg, MAX_RANGE_MILES + 1e-4)

        # Verify exact 10 MPG energy conservation and cost totals
        expected_gallons = (summary["total_distance_miles"] - MAX_RANGE_MILES) / MPG
        self.assertAlmostEqual(summary["total_gallons_purchased"], expected_gallons, delta=0.05)

        summed_cost = sum(s["stop_cost"] for s in stops)
        self.assertAlmostEqual(summary["total_fuel_cost_usd"], summed_cost, delta=0.05)
        self.assertGreaterEqual(summary["estimated_savings_usd"], 0.0)

        # Verify map URL and GeoJSON structure
        self.assertIn("/api/route/map/?", resp.data["map_url"])
        self.assertEqual(geojson["type"], "FeatureCollection")
        roles = [f["properties"]["role"] for f in geojson["features"]]
        self.assertEqual(roles.count("route"), 1)
        self.assertEqual(roles.count("start"), 1)
        self.assertEqual(roles.count("finish"), 1)
        self.assertEqual(roles.count("fuel_stop"), len(stops))

    @patch("fuel_routing.services.routing.requests.get")
    def test_get_optimize_matches_post_results(self, mock_osrm_get: Mock) -> None:
        mock_osrm_get.return_value = _make_osrm_response(
            self.la_ny_waypoints,
            distance_miles=2797.98,
            duration_hours=49.86,
        )
        post_resp = self.client.post(
            "/api/route/optimize/",
            data={"start": "Los Angeles, CA", "finish": "New York, NY"},
            format="json",
        )
        mock_osrm_get.return_value = _make_osrm_response(
            self.la_ny_waypoints,
            distance_miles=2797.98,
            duration_hours=49.86,
        )
        get_resp = self.client.get(
            "/api/route/optimize/",
            {"start": "Los Angeles, CA", "finish": "New York, NY"},
        )
        self.assertEqual(post_resp.status_code, status.HTTP_200_OK)
        self.assertEqual(get_resp.status_code, status.HTTP_200_OK)
        self.assertEqual(
            get_resp.data["summary"]["total_fuel_cost_usd"],
            post_resp.data["summary"]["total_fuel_cost_usd"],
        )
        self.assertEqual(
            [s["opis_id"] for s in get_resp.data["fuel_stops"]],
            [s["opis_id"] for s in post_resp.data["fuel_stops"]],
        )

    @patch("fuel_routing.services.routing.requests.get")
    def test_short_route_austin_to_dallas_zero_stops_on_full_tank(
        self,
        mock_osrm_get: Mock,
    ) -> None:
        mock_osrm_get.return_value = _make_osrm_response(
            self.austin_dallas_waypoints,
            distance_miles=195.0,
            duration_hours=3.1,
        )

        resp = self.client.post(
            "/api/route/optimize/",
            data={"start": "Austin, TX", "finish": "Dallas, TX"},
            format="json",
        )
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        summary = resp.data["summary"]
        self.assertEqual(summary["total_fuel_stops"], 0)
        self.assertEqual(summary["total_gallons_purchased"], 0.0)
        self.assertEqual(summary["total_fuel_cost_usd"], 0.0)
        self.assertEqual(summary["external_routing_api_calls"], 1)
        self.assertEqual(resp.data["fuel_stops"], [])

    @patch("fuel_routing.services.routing.requests.get")
    def test_short_route_austin_to_dallas_with_initial_fuel_100(
        self,
        mock_osrm_get: Mock,
    ) -> None:
        mock_osrm_get.return_value = _make_osrm_response(
            self.austin_dallas_waypoints,
            distance_miles=195.0,
            duration_hours=3.1,
        )

        resp = self.client.post(
            "/api/route/optimize/",
            data={
                "start": "Austin, TX",
                "finish": "Dallas, TX",
                "initial_fuel_miles": 100.0,
            },
            format="json",
        )
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        summary = resp.data["summary"]
        stops = resp.data["fuel_stops"]

        self.assertGreaterEqual(summary["total_fuel_stops"], 1)
        self.assertLessEqual(stops[0]["mile_marker"], 100.0 + 1e-4)
        self.assertAlmostEqual(summary["total_gallons_purchased"], 9.5, delta=0.05)

    @patch("fuel_routing.services.routing.requests.get")
    def test_coordinate_pair_inputs_accepted(self, mock_osrm_get: Mock) -> None:
        mock_osrm_get.return_value = _make_osrm_response(
            self.austin_dallas_waypoints,
            distance_miles=195.0,
            duration_hours=3.1,
        )
        resp = self.client.post(
            "/api/route/optimize/",
            data={"start": "30.2672,-97.7431", "finish": "32.7767,-96.7970"},
            format="json",
        )
        self.assertEqual(resp.status_code, status.HTTP_200_OK)

    @patch("requests.get")
    def test_rejects_non_us_locations_and_bad_fuel_values(
        self,
        mock_http_get: Mock,
    ) -> None:
        osrm_calls = 0

        def _dispatch(url: str, **kwargs):
            nonlocal osrm_calls
            if "router.project-osrm.org" in url:
                osrm_calls += 1
                raise AssertionError("OSRM must not be called for invalid locations")
            uk_resp = Mock()
            uk_resp.raise_for_status.return_value = None
            uk_resp.json.return_value = {
                "features": [
                    {
                        "geometry": {"coordinates": [-0.1276, 51.5072]},
                        "properties": {"countrycode": "GB", "name": "London"},
                    }
                ]
            }
            return uk_resp

        mock_http_get.side_effect = _dispatch

        # 1. Explicit Canadian province
        resp_ca = self.client.post(
            "/api/route/optimize/",
            data={"start": "Toronto, ON", "finish": "New York, NY"},
            format="json",
        )
        self.assertEqual(resp_ca.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn("start", resp_ca.data)

        # 2. Foreign city (London, UK) returning UK country code from Photon fallback
        resp_uk = self.client.post(
            "/api/route/optimize/",
            data={"start": "Los Angeles, CA", "finish": "London, UK"},
            format="json",
        )
        self.assertEqual(resp_uk.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn("finish", resp_uk.data)

        # 3. Raw Canadian coordinates
        resp_coord = self.client.post(
            "/api/route/optimize/",
            data={"start": "43.6532,-79.3832", "finish": "New York, NY"},
            format="json",
        )
        self.assertEqual(resp_coord.status_code, status.HTTP_400_BAD_REQUEST)

        # 4. Out-of-range initial_fuel_miles
        resp_fuel = self.client.post(
            "/api/route/optimize/",
            data={
                "start": "Austin, TX",
                "finish": "Dallas, TX",
                "initial_fuel_miles": 650,
            },
            format="json",
        )
        self.assertEqual(resp_fuel.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn("initial_fuel_miles", resp_fuel.data)

        # None of these rejected requests should ever call OSRM
        self.assertEqual(osrm_calls, 0)

    @patch("fuel_routing.services.routing.requests.get")
    def test_no_route_returns_422_and_timeout_returns_502(self, mock_osrm_get: Mock) -> None:
        no_route_resp = Mock()
        no_route_resp.raise_for_status.return_value = None
        no_route_resp.json.return_value = {
            "code": "NoRoute",
            "message": "Impossible route between points.",
        }
        mock_osrm_get.return_value = no_route_resp

        resp_422 = self.client.post(
            "/api/route/optimize/",
            data={"start": "Los Angeles, CA", "finish": "New York, NY"},
            format="json",
        )
        self.assertEqual(resp_422.status_code, status.HTTP_422_UNPROCESSABLE_ENTITY)
        self.assertEqual(resp_422.data["code"], "unreachable_route")

        mock_osrm_get.side_effect = requests.Timeout("timed out")
        resp_502 = self.client.post(
            "/api/route/optimize/",
            data={"start": "Los Angeles, CA", "finish": "New York, NY"},
            format="json",
        )
        self.assertEqual(resp_502.status_code, status.HTTP_502_BAD_GATEWAY)
        self.assertEqual(resp_502.data["code"], "routing_service_error")

    @patch("fuel_routing.services.routing.requests.get")
    def test_empty_station_corridor_returns_422(self, mock_osrm_get: Mock) -> None:
        FuelStation.objects.all().delete()
        mock_osrm_get.return_value = _make_osrm_response(
            self.la_ny_waypoints,
            distance_miles=2797.98,
            duration_hours=49.86,
        )

        resp = self.client.post(
            "/api/route/optimize/",
            data={"start": "Los Angeles, CA", "finish": "New York, NY"},
            format="json",
        )
        self.assertEqual(resp.status_code, status.HTTP_422_UNPROCESSABLE_ENTITY)
        self.assertEqual(resp.data["code"], "unreachable_route")

    @patch("fuel_routing.services.routing.requests.get")
    def test_map_endpoint_renders_leaflet_html_and_validates_params(
        self,
        mock_osrm_get: Mock,
    ) -> None:
        mock_osrm_get.return_value = _make_osrm_response(
            self.la_ny_waypoints,
            distance_miles=2797.98,
            duration_hours=49.86,
        )

        resp = self.client.get(
            "/api/route/map/",
            {"start": "Los Angeles, CA", "finish": "New York, NY"},
        )
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.assertIn("text/html", resp["Content-Type"])
        html = resp.content.decode("utf-8")
        self.assertIn("leaflet", html.lower())
        self.assertIn("Los Angeles, CA", html)
        self.assertIn("New York, NY", html)

        bad_resp = self.client.get(
            "/api/route/map/",
            {"start": "Toronto, ON", "finish": "New York, NY"},
        )
        self.assertEqual(bad_resp.status_code, status.HTTP_400_BAD_REQUEST)


class IngestCommandTests(TestCase):
    """Tests cleaning, Canadian filtering, OPIS deduplication, and idempotency."""

    def test_ingest_filters_canada_deduplicates_lowest_price_and_is_idempotent(self) -> None:
        rows = [
            ["9001", "CANADIAN STOP", "1 King St", "Toronto", "ON", "1", "4.50"],
            ["9002", "HIGH PRICE STOP", "I-35 Exit 1", "Dallas ", "TX", "2", "3.49"],
            ["9002", "LOW PRICE STOP", "I-35 Exit 1", "Dallas", "TX", "2", "3.19"],
            ["9003", "SECOND DALLAS STOP", "I-20 Exit 5", "Dallas", "TX", "3", "3.29"],
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "sample_fuel.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(
                    [
                        "OPIS Truckstop ID",
                        "Truckstop Name",
                        "Address",
                        "City",
                        "State",
                        "Rack ID",
                        "Retail Price",
                    ]
                )
                writer.writerows(rows)

            out1 = StringIO()
            call_command("ingest_fuel_prices", csv_path=str(csv_path), stdout=out1)
            self.assertEqual(FuelStation.objects.count(), 2)
            self.assertFalse(FuelStation.objects.filter(opis_id=9001).exists())

            s1 = FuelStation.objects.get(opis_id=9002)
            s2 = FuelStation.objects.get(opis_id=9003)
            self.assertAlmostEqual(s1.retail_price, 3.19, places=4)
            # Same city stations get distinct coordinates
            self.assertNotEqual((s1.latitude, s1.longitude), (s2.latitude, s2.longitude))

            # Second run updates in place cleanly with identical count
            out2 = StringIO()
            call_command("ingest_fuel_prices", csv_path=str(csv_path), stdout=out2)
            self.assertEqual(FuelStation.objects.count(), 2)


@unittest.skipUnless(
    os.environ.get("RUN_LIVE_TESTS") == "1",
    "Set RUN_LIVE_TESTS=1 to execute live OSRM API integration tests.",
)
class LiveOSRMIntegrationTests(APITestCase):
    """Live end-to-end verification hitting router.project-osrm.org."""

    @classmethod
    def setUpTestData(cls) -> None:
        call_command("ingest_fuel_prices", stdout=StringIO())

    def test_live_cross_country_la_to_ny(self) -> None:
        resp = self.client.post(
            "/api/route/optimize/",
            data={"start": "Los Angeles, CA", "finish": "New York, NY"},
            format="json",
        )
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        summary = resp.data["summary"]
        stops = resp.data["fuel_stops"]
        self.assertEqual(summary["external_routing_api_calls"], 1)
        self.assertGreater(summary["total_distance_miles"], 2650.0)
        self.assertLess(summary["total_distance_miles"], 2950.0)
        self.assertGreaterEqual(summary["total_fuel_stops"], 5)
        self.assertLess(summary["processing_time_ms"], 150.0)
        for stop in stops:
            self.assertLessEqual(stop["leg_distance_miles"], MAX_RANGE_MILES + 1e-4)

    def test_live_midwest_chicago_to_denver(self) -> None:
        resp = self.client.post(
            "/api/route/optimize/",
            data={"start": "Chicago, IL", "finish": "Denver, CO"},
            format="json",
        )
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        summary = resp.data["summary"]
        self.assertEqual(summary["external_routing_api_calls"], 1)
        self.assertGreater(summary["total_distance_miles"], 900.0)
        self.assertGreaterEqual(summary["total_fuel_stops"], 1)
        self.assertLess(summary["processing_time_ms"], 150.0)

    def test_live_short_route_austin_to_dallas(self) -> None:
        resp = self.client.get(
            "/api/route/optimize/",
            {"start": "Austin, TX", "finish": "Dallas, TX"},
        )
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.assertEqual(resp.data["summary"]["total_fuel_stops"], 0)
        self.assertEqual(resp.data["summary"]["total_fuel_cost_usd"], 0.0)
