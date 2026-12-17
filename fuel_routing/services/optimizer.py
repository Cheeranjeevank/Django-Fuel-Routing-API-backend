"""Exact 1D Minimum-Cost Refueling Algorithm (500-mile range, 10 MPG)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

from .exceptions import UnreachableRouteError

MAX_RANGE_MILES = 500.0
MPG = 10.0
TANK_CAPACITY_GALLONS = MAX_RANGE_MILES / MPG  # 50.0 gallons


class StationLike(Protocol):
    """Protocol for any fuel station object passed to the optimizer."""

    opis_id: int
    truckstop_name: str
    address: str
    city: str
    state: str
    latitude: float
    longitude: float
    retail_price: float
    mile_marker: float
    distance_from_route_miles: float


@dataclass(frozen=True, slots=True)
class FuelStopPlan:
    """Single optimal refueling stop along the route."""

    stop_number: int
    opis_id: int
    truckstop_name: str
    address: str
    city: str
    state: str
    latitude: float
    longitude: float
    mile_marker: float
    distance_from_route_miles: float
    retail_price: float
    gallons_purchased: float
    stop_cost: float
    leg_distance_miles: float


@dataclass(frozen=True, slots=True)
class OptimizationResult:
    """Complete optimal refueling plan and cost/efficiency totals."""

    fuel_stops: list[FuelStopPlan]
    total_distance_miles: float
    total_gallons_consumed: float
    total_gallons_purchased: float
    total_fuel_cost_usd: float
    average_route_fuel_price_usd: float
    estimated_savings_usd: float


@dataclass(frozen=True, slots=True)
class _Node:
    mile_marker: float
    retail_price: float
    station: StationLike | None


def _collapse_co_located_stations(sorted_stations: list[StationLike]) -> list[StationLike]:
    """Keep only the cheapest station when multiple stations share the exact same mile marker."""
    collapsed: list[StationLike] = []
    for stn in sorted_stations:
        if collapsed and abs(stn.mile_marker - collapsed[-1].mile_marker) <= 1e-7:
            # Already sorted by (mile_marker, retail_price, opis_id), so earlier is cheaper
            continue
        collapsed.append(stn)
    return collapsed


def optimize_fuel_stops(
    corridor_stations: Sequence[StationLike],
    total_route_miles: float,
    initial_fuel_miles: float = MAX_RANGE_MILES,
    max_range_miles: float = MAX_RANGE_MILES,
    mpg: float = MPG,
) -> OptimizationResult:
    """Compute the globally minimum-cost sequence of refueling stops on a 1D route.

    Uses the exact greedy look-ahead policy for fixed tank capacity:
    - If a strictly cheaper station (or the virtual $0.00 destination) lies within
      `max_range_miles`, purchase only enough fuel to reach that station with an empty tank.
    - Otherwise, fill the tank completely to `max_range_miles` and advance to the cheapest
      station reachable within `max_range_miles`.
    """
    if total_route_miles < 0.0:
        raise ValueError("total_route_miles must be non-negative.")
    if not (0.0 <= initial_fuel_miles <= max_range_miles):
        raise ValueError(
            f"initial_fuel_miles must be between 0 and {max_range_miles}."
        )
    if mpg <= 0.0:
        raise ValueError("mpg must be positive.")

    valid_stations = [
        s for s in corridor_stations if 0.0 <= s.mile_marker <= total_route_miles + 1e-6
    ]
    avg_price = (
        sum(s.retail_price for s in valid_stations) / len(valid_stations)
        if valid_stations
        else 0.0
    )
    total_gallons_consumed = total_route_miles / mpg

    # Fast path: initial tank already reaches the destination without refueling
    if total_route_miles <= initial_fuel_miles + 1e-9:
        return OptimizationResult(
            fuel_stops=[],
            total_distance_miles=round(total_route_miles, 2),
            total_gallons_consumed=round(total_gallons_consumed, 4),
            total_gallons_purchased=0.0,
            total_fuel_cost_usd=0.0,
            average_route_fuel_price_usd=round(avg_price, 4),
            estimated_savings_usd=0.0,
        )

    ordered = sorted(
        valid_stations,
        key=lambda s: (s.mile_marker, s.retail_price, s.opis_id),
    )
    deduped = _collapse_co_located_stations(ordered)

    # Feasibility checks before optimization
    if not deduped:
        raise UnreachableRouteError(
            f"Route is {total_route_miles:.1f} miles with {initial_fuel_miles:.1f} miles of "
            f"initial fuel, but no fuel stations were found along the route corridor."
        )

    if deduped[0].mile_marker > initial_fuel_miles + 1e-6:
        raise UnreachableRouteError(
            f"Unreachable start segment: first station ({deduped[0].city}, {deduped[0].state}) "
            f"is at mile {deduped[0].mile_marker:.1f}, exceeding initial fuel of "
            f"{initial_fuel_miles:.1f} miles."
        )

    for i in range(len(deduped) - 1):
        gap = deduped[i + 1].mile_marker - deduped[i].mile_marker
        if gap > max_range_miles + 1e-6:
            raise UnreachableRouteError(
                f"Unreachable segment of {gap:.1f} miles between "
                f"{deduped[i].city}, {deduped[i].state} (mile {deduped[i].mile_marker:.1f}) and "
                f"{deduped[i + 1].city}, {deduped[i + 1].state} "
                f"(mile {deduped[i + 1].mile_marker:.1f}) exceeds {max_range_miles:.0f}-mile range."
            )

    tail_gap = total_route_miles - deduped[-1].mile_marker
    if tail_gap > max_range_miles + 1e-6:
        raise UnreachableRouteError(
            f"Unreachable final segment of {tail_gap:.1f} miles from "
            f"{deduped[-1].city}, {deduped[-1].state} (mile {deduped[-1].mile_marker:.1f}) "
            f"to destination (mile {total_route_miles:.1f}) exceeds "
            f"{max_range_miles:.0f}-mile range."
        )

    # Append virtual destination node at total_route_miles with price = 0.0
    nodes: list[_Node] = [
        _Node(mile_marker=min(s.mile_marker, total_route_miles), retail_price=s.retail_price, station=s)
        for s in deduped
    ]
    nodes.append(_Node(mile_marker=total_route_miles, retail_price=0.0, station=None))
    dest_idx = len(nodes) - 1

    # Advance from origin (mile 0.0) to first reachable station with initial fuel
    idx = 0
    curr_fuel_miles = initial_fuel_miles - nodes[0].mile_marker
    last_recorded_mile = 0.0

    fuel_stops: list[FuelStopPlan] = []
    exact_total_gallons = 0.0
    exact_total_cost = 0.0

    while idx < dest_idx:
        curr_node = nodes[idx]
        curr_mile = curr_node.mile_marker
        curr_price = curr_node.retail_price

        # All stations (and/or destination) reachable within max_range_miles
        reachable: list[int] = []
        s_cheaper: int | None = None
        for j in range(idx + 1, len(nodes)):
            delta = nodes[j].mile_marker - curr_mile
            if delta > max_range_miles + 1e-6:
                break
            if delta > 0.0:
                reachable.append(j)
                if s_cheaper is None and nodes[j].retail_price < curr_price:
                    s_cheaper = j

        if not reachable:
            raise UnreachableRouteError(
                f"No stations reachable within {max_range_miles:.0f} miles from mile {curr_mile:.1f}."
            )

        if s_cheaper is not None:
            target_idx = s_cheaper
            dist_to_target = nodes[target_idx].mile_marker - curr_mile
            needed_miles = max(0.0, dist_to_target - curr_fuel_miles)
        else:
            # Fill tank completely to max_range_miles, then drive to cheapest reachable station
            needed_miles = max(0.0, max_range_miles - curr_fuel_miles)
            target_idx = min(
                reachable,
                key=lambda j: (nodes[j].retail_price, -nodes[j].mile_marker),
            )
            dist_to_target = nodes[target_idx].mile_marker - curr_mile

        next_fuel_miles = (curr_fuel_miles + needed_miles) - dist_to_target
        if next_fuel_miles < -1e-6:
            raise UnreachableRouteError(
                f"Insufficient fuel to reach mile {nodes[target_idx].mile_marker:.1f} "
                f"from mile {curr_mile:.1f}."
            )
        next_fuel_miles = max(0.0, next_fuel_miles)

        if needed_miles > 1e-6 and curr_node.station is not None:
            stn = curr_node.station
            gallons = needed_miles / mpg
            cost = gallons * stn.retail_price
            exact_total_gallons += gallons
            exact_total_cost += cost
            leg_distance = stn.mile_marker - last_recorded_mile
            last_recorded_mile = stn.mile_marker

            fuel_stops.append(
                FuelStopPlan(
                    stop_number=len(fuel_stops) + 1,
                    opis_id=stn.opis_id,
                    truckstop_name=stn.truckstop_name,
                    address=stn.address,
                    city=stn.city,
                    state=stn.state,
                    latitude=stn.latitude,
                    longitude=stn.longitude,
                    mile_marker=round(stn.mile_marker, 2),
                    distance_from_route_miles=round(stn.distance_from_route_miles, 2),
                    retail_price=round(stn.retail_price, 4),
                    gallons_purchased=round(gallons, 4),
                    stop_cost=round(cost, 2),
                    leg_distance_miles=round(leg_distance, 2),
                )
            )

        curr_fuel_miles = next_fuel_miles
        idx = target_idx

    baseline_cost = exact_total_gallons * avg_price
    estimated_savings = max(0.0, baseline_cost - exact_total_cost)

    return OptimizationResult(
        fuel_stops=fuel_stops,
        total_distance_miles=round(total_route_miles, 2),
        total_gallons_consumed=round(total_gallons_consumed, 4),
        total_gallons_purchased=round(exact_total_gallons, 4),
        total_fuel_cost_usd=round(exact_total_cost, 2),
        average_route_fuel_price_usd=round(avg_price, 4),
        estimated_savings_usd=round(estimated_savings, 2),
    )
