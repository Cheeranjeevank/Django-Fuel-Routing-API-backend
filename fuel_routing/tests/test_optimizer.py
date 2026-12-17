"""Unit tests for the exact 500-mile, 10 MPG fuel stop optimizer, spatial filter, and geocoding."""

from __future__ import annotations

import random
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
from django.test import TestCase

from fuel_routing.models import FuelStation
from fuel_routing.services.exceptions import UnreachableRouteError
from fuel_routing.services.geocoding import (
    InvalidLocationError,
    geocode_location,
    is_within_us_bounds,
)
from fuel_routing.services.optimizer import MAX_RANGE_MILES, MPG, optimize_fuel_stops
from fuel_routing.services.routing import RouteData, compute_cumulative_miles
from fuel_routing.services.spatial import find_corridor_stations


@dataclass(frozen=True)
class FakeStation:
    opis_id: int
    truckstop_name: str
    address: str
    city: str
    state: str
    latitude: float
    longitude: float
    retail_price: float
    mile_marker: float
    distance_from_route_miles: float = 0.5


def _dp_reference_min_cost(
    stations: list[FakeStation],
    total_miles: float,
    initial_fuel_miles: float,
    max_range_miles: float = 500.0,
    mpg: float = 10.0,
) -> float:
    """Exact Dynamic Programming reference oracle (discrete 1-mile grid) for verification."""
    # Works for integer mile positions & integer range to double-check greedy optimality
    n = len(stations)
    points = [0] + [int(round(s.mile_marker)) for s in stations] + [int(round(total_miles))]
    prices = [float("inf")] + [s.retail_price for s in stations] + [0.0]
    cap = int(round(max_range_miles))
    init_f = int(round(initial_fuel_miles))

    # dp[i][f] = min cost to reach node i with f miles of fuel in tank BEFORE buying at node i
    inf = 1e18
    dp = [[inf] * (cap + 1) for _ in range(n + 2)]
    dp[0][init_f] = 0.0

    for i in range(n + 1):
        d_next = points[i + 1] - points[i]
        for f in range(cap + 1):
            if dp[i][f] >= inf:
                continue
            if i == 0:
                # Cannot buy at origin
                if f >= d_next:
                    dp[1][f - d_next] = min(dp[1][f - d_next], dp[0][f])
            else:
                min_buy = max(0, d_next - f)
                max_buy = cap - f
                for b in range(min_buy, max_buy + 1):
                    nf = f + b - d_next
                    cost = dp[i][f] + (b / mpg) * prices[i]
                    if cost < dp[i + 1][nf]:
                        dp[i + 1][nf] = cost

    return min(dp[n + 1])


class OptimizerUnitTests(TestCase):
    """Exhaustive unit tests for the 1D refueling algorithm."""

    def test_short_route_zero_stops_when_initial_tank_suffices(self) -> None:
        stations = [
            FakeStation(1, "Station A", "I-35", "Georgetown", "TX", 30.6, -97.6, 2.80, 25.0),
            FakeStation(2, "Station B", "I-35", "Waco", "TX", 31.5, -97.1, 3.00, 100.0),
        ]
        result = optimize_fuel_stops(stations, total_route_miles=195.0, initial_fuel_miles=500.0)

        self.assertEqual(result.fuel_stops, [])
        self.assertEqual(result.total_gallons_purchased, 0.0)
        self.assertEqual(result.total_fuel_cost_usd, 0.0)
        self.assertEqual(result.estimated_savings_usd, 0.0)
        self.assertAlmostEqual(result.total_gallons_consumed, 19.5, places=4)

    def test_short_route_exact_single_stop_with_initial_fuel_100(self) -> None:
        stations = [
            FakeStation(10, "Austin North Stop", "I-35", "Round Rock", "TX", 30.5, -97.6, 3.20, 60.0),
        ]
        result = optimize_fuel_stops(stations, total_route_miles=195.0, initial_fuel_miles=100.0)

        self.assertEqual(len(result.fuel_stops), 1)
        stop = result.fuel_stops[0]
        self.assertEqual(stop.opis_id, 10)
        # Need 195 - 100 = 95 miles = 9.5 gallons @ $3.20 = $30.40
        self.assertAlmostEqual(stop.gallons_purchased, 9.5, places=4)
        self.assertAlmostEqual(stop.stop_cost, 30.40, places=2)
        self.assertAlmostEqual(result.total_gallons_purchased, 9.5, places=4)
        self.assertAlmostEqual(result.total_fuel_cost_usd, 30.40, places=2)
        self.assertAlmostEqual(result.total_gallons_consumed, 19.5, places=4)

    def test_lookahead_fills_full_tank_at_local_minimum(self) -> None:
        # Start full (500 mi). Arrive at Station 1 (200, $2.50) with 300 mi left;
        # Station 1 is cheapest within [200, 700], next station at 600 ($3.50), dest 800.
        # Fill to 500 mi at 200 (buy 200 mi = 20 gal @ $2.50 = $50.00),
        # arrive at 600 with 100 mi, buy remaining 100 mi = 10 gal @ $3.50 = $35.00.
        stations = [
            FakeStation(1, "Cheap Hub", "I-80", "CheapCity", "NE", 40.8, -97.5, 2.50, 200.0),
            FakeStation(2, "Pricey Hub", "I-80", "PriceyCity", "IA", 41.5, -93.6, 3.50, 600.0),
        ]
        result = optimize_fuel_stops(stations, total_route_miles=800.0, initial_fuel_miles=500.0)

        self.assertEqual(len(result.fuel_stops), 2)
        self.assertAlmostEqual(result.fuel_stops[0].gallons_purchased, 20.0, places=4)
        self.assertAlmostEqual(result.fuel_stops[0].stop_cost, 50.00, places=2)
        self.assertAlmostEqual(result.fuel_stops[1].gallons_purchased, 10.0, places=4)
        self.assertAlmostEqual(result.fuel_stops[1].stop_cost, 35.00, places=2)
        self.assertAlmostEqual(result.total_fuel_cost_usd, 85.00, places=2)

    def test_lookahead_buys_only_enough_to_reach_cheaper_station(self) -> None:
        # Start full (500 mi). Station 1 at 400 ($3.50), Station 2 at 600 ($2.50), Dest at 1000.
        # At 400 ($3.50) with 100 fuel left, Station 2 ($2.50) is 200 miles ahead -> buy only 100 mi (10 gal)!
        # At 600 ($2.50) with 0 fuel left, Dest (1000) is 400 miles ahead -> buy 400 mi (40 gal)!
        stations = [
            FakeStation(1, "Midway", "I-80", "Mid", "CO", 39.7, -104.9, 3.50, 400.0),
            FakeStation(2, "Bargain", "I-80", "Cheap", "NE", 40.8, -97.5, 2.50, 600.0),
        ]
        result = optimize_fuel_stops(stations, total_route_miles=1000.0, initial_fuel_miles=500.0)

        self.assertEqual(len(result.fuel_stops), 2)
        self.assertAlmostEqual(result.fuel_stops[0].gallons_purchased, 10.0, places=4)
        self.assertAlmostEqual(result.fuel_stops[1].gallons_purchased, 40.0, places=4)
        self.assertAlmostEqual(result.total_fuel_cost_usd, 135.00, places=2)

    def test_colocated_stations_select_cheapest_deterministically(self) -> None:
        stations = [
            FakeStation(101, "Expensive", "I-40", "Flagstaff", "AZ", 35.1, -111.6, 4.20, 300.0),
            FakeStation(102, "Cheapest", "I-40", "Flagstaff", "AZ", 35.1, -111.6, 3.10, 300.0),
        ]
        result = optimize_fuel_stops(stations, total_route_miles=700.0, initial_fuel_miles=500.0)
        self.assertEqual(len(result.fuel_stops), 1)
        self.assertEqual(result.fuel_stops[0].opis_id, 102)
        self.assertAlmostEqual(result.fuel_stops[0].gallons_purchased, 20.0, places=4)
        self.assertAlmostEqual(result.total_fuel_cost_usd, 62.00, places=2)

    def test_exact_500_mile_boundary_is_reachable_and_500_1_is_unreachable(self) -> None:
        stations_ok = [FakeStation(1, "Edge", "I-80", "Edge", "WY", 41.1, -104.8, 3.00, 500.0)]
        res = optimize_fuel_stops(stations_ok, total_route_miles=1000.0, initial_fuel_miles=500.0)
        self.assertEqual(len(res.fuel_stops), 1)
        self.assertAlmostEqual(res.fuel_stops[0].gallons_purchased, 50.0, places=4)

        stations_bad = [FakeStation(1, "TooFar", "I-80", "Far", "WY", 41.1, -104.8, 3.00, 500.1)]
        with self.assertRaises(UnreachableRouteError):
            optimize_fuel_stops(stations_bad, total_route_miles=1000.0, initial_fuel_miles=500.0)

    def test_unreachable_middle_and_tail_gaps_raise_descriptive_error(self) -> None:
        mid_gap = [
            FakeStation(1, "West", "I-80", "Reno", "NV", 39.5, -119.8, 3.50, 200.0),
            FakeStation(2, "East", "I-80", "SLC", "UT", 40.7, -111.9, 3.40, 750.0),
        ]
        with self.assertRaises(UnreachableRouteError) as ctx_mid:
            optimize_fuel_stops(mid_gap, total_route_miles=900.0)
        self.assertIn("550.0 miles", str(ctx_mid.exception))

        tail_gap = [
            FakeStation(1, "West", "I-80", "Reno", "NV", 39.5, -119.8, 3.50, 200.0),
        ]
        with self.assertRaises(UnreachableRouteError) as ctx_tail:
            optimize_fuel_stops(tail_gap, total_route_miles=750.0)
        self.assertIn("550.0 miles", str(ctx_tail.exception))

    def test_matches_exact_dp_oracle_across_randomized_routes(self) -> None:
        rng = random.Random(42)
        for trial in range(15):
            total_miles = float(rng.randint(800, 2800))
            init_fuel = float(rng.choice([100, 250, 500]))
            pos = rng.randint(20, min(int(init_fuel), 150))
            stations: list[FakeStation] = []
            idx = 1
            while pos < total_miles:
                stations.append(
                    FakeStation(
                        opis_id=idx,
                        truckstop_name=f"Stop {idx}",
                        address="I-80",
                        city="Town",
                        state="NE",
                        latitude=40.0,
                        longitude=-100.0,
                        retail_price=round(rng.uniform(2.50, 4.80), 2),
                        mile_marker=float(pos),
                    )
                )
                idx += 1
                pos += rng.randint(60, 450)
            if total_miles - stations[-1].mile_marker > MAX_RANGE_MILES:
                stations.append(
                    FakeStation(
                        opis_id=idx,
                        truckstop_name=f"Stop {idx}",
                        address="I-80",
                        city="EndTown",
                        state="NY",
                        latitude=40.7,
                        longitude=-74.0,
                        retail_price=3.40,
                        mile_marker=total_miles - 100.0,
                    )
                )

            greedy_res = optimize_fuel_stops(
                stations, total_route_miles=total_miles, initial_fuel_miles=init_fuel
            )
            dp_cost = _dp_reference_min_cost(
                stations, total_miles=total_miles, initial_fuel_miles=init_fuel
            )
            self.assertAlmostEqual(
                greedy_res.total_fuel_cost_usd,
                round(dp_cost, 2),
                delta=0.02,
                msg=f"Trial {trial} diverged from DP oracle",
            )
            self.assertAlmostEqual(
                greedy_res.total_gallons_purchased,
                round((total_miles - init_fuel) / MPG, 4),
                places=3,
            )


class SpatialCorridorTests(TestCase):
    """Tests for SQL bounding box, equirectangular projection, and 25-mile rural widening."""

    def test_corridor_widens_to_25_miles_when_10_mile_corridor_has_500_mile_gap(self) -> None:
        # Synthetic 800-mile straight west-east route along lat=40.0 from lon=-105 to -90.0
        lons = np.linspace(-105.0, -90.0, 200)
        lats = np.full_like(lons, 40.0)
        cum = compute_cumulative_miles(lons, lats)
        total_miles = float(cum[-1])  # ~795 miles

        route = RouteData(
            coordinates=[[float(lo), float(la)] for lo, la in zip(lons, lats)],
            lats=lats,
            lons=lons,
            cumulative_miles=cum,
            total_distance_miles=total_miles,
            estimated_duration_hours=12.0,
        )

        # No station within 10 miles near the midpoint (~400 miles),
        # but one rural station 18 miles (~0.26 deg) north of the highway at lon=-97.5!
        FuelStation.objects.create(
            opis_id=99001,
            truckstop_name="Rural Oasis",
            address="US-81",
            city="Rural",
            state="NE",
            retail_price=3.10,
            latitude=40.26,  # ~18 miles off route
            longitude=-97.5,
        )

        stations, corridor_width = find_corridor_stations(route)
        self.assertEqual(corridor_width, 25.0)
        self.assertEqual(len(stations), 1)
        self.assertEqual(stations[0].opis_id, 99001)
        self.assertGreater(stations[0].distance_from_route_miles, 10.0)
        self.assertLess(stations[0].distance_from_route_miles, 25.0)


class GeocodingUnitTests(TestCase):
    """Tests for local offline US city geocoding, boundary checks, and external fallbacks."""

    def test_major_us_cities_resolve_locally_with_zero_external_calls(self) -> None:
        with patch("fuel_routing.services.geocoding.requests.get") as mock_get:
            for query in ("Los Angeles, CA", "New York, NY", "Dallas, TX", "Chicago, IL", "St. Louis, MO", "90001", "34.0522,-118.2437"):
                loc = geocode_location(query)
                self.assertEqual(loc.external_calls, 0)
                self.assertTrue(is_within_us_bounds(loc.latitude, loc.longitude))
            mock_get.assert_not_called()

    def test_rejects_non_us_locations_and_coordinates(self) -> None:
        invalid_queries = [
            "Toronto, ON",
            "London, UK",
            "Vancouver, BC",
            "Montreal, QC",
            "Paris, France",
            "43.6532,-79.3832",  # Toronto coordinates (inside naive CONUS bbox!)
            "51.5074,-0.1278",   # London UK coordinates
            "19.4326,-99.1332",  # Mexico City coordinates
        ]
        for query in invalid_queries:
            with self.assertRaises(InvalidLocationError, msg=f"Failed to reject {query}"):
                geocode_location(query)

    def test_photon_fallback_accepts_us_and_rejects_foreign(self) -> None:
        class MockResp:
            def __init__(self, payload: dict):
                self._payload = payload
            def raise_for_status(self): pass
            def json(self): return self._payload

        us_payload = {
            "features": [
                {
                    "geometry": {"coordinates": [-73.9855, 40.7580]},
                    "properties": {"name": "Times Square", "city": "New York", "state": "New York", "countrycode": "US"},
                }
            ]
        }
        with patch("fuel_routing.services.geocoding.requests.get", return_value=MockResp(us_payload)) as m:
            loc = geocode_location("Times Square Landmark")
            self.assertEqual(loc.source, "photon")
            self.assertAlmostEqual(loc.latitude, 40.7580, places=3)
            m.assert_called_once()

        uk_payload = {
            "features": [
                {
                    "geometry": {"coordinates": [-0.1278, 51.5074]},
                    "properties": {"name": "London", "countrycode": "GB"},
                }
            ]
        }
        with patch("fuel_routing.services.geocoding.requests.get", return_value=MockResp(uk_payload)):
            with self.assertRaises(InvalidLocationError):
                geocode_location("London")
