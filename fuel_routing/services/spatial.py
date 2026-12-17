"""Fast SQL bounding-box query and vectorized equirectangular corridor matching."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from fuel_routing.models import FuelStation
from .routing import RouteData

MILES_PER_DEGREE_LAT = 69.046767
PRIMARY_CORRIDOR_MILES = 10.0
WIDENED_CORRIDOR_MILES = 25.0
DEFAULT_MAX_RANGE_MILES = 500.0


@dataclass(frozen=True, slots=True)
class CorridorStation:
    """Fuel station projected onto the driving route corridor."""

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


def _project_candidates_onto_route(
    cand_lats: np.ndarray,
    cand_lons: np.ndarray,
    route_lats: np.ndarray,
    route_lons: np.ndarray,
    cum_miles: np.ndarray,
    max_search_miles: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Project candidate points onto route polyline segments using block-AABB pruning
    followed by vectorized flat-earth equirectangular point-to-segment projection.

    Returns (best_distance_miles, mile_markers) arrays aligned with candidates.
    """
    n_cands = len(cand_lats)
    n_verts = len(route_lats)
    n_segs = n_verts - 1
    if n_cands == 0 or n_segs <= 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    # For small routes (e.g. unit tests or short trips), evaluate all segments directly
    if n_segs <= 64:
        cand_idx = np.repeat(np.arange(n_cands, dtype=np.int64), n_segs)
        seg_idx = np.tile(np.arange(n_segs, dtype=np.int64), n_cands)
    else:
        # Group segments into contiguous blocks to prune >95% of non-local station pairs
        block_size = 32
        n_blocks = (n_segs + block_size - 1) // block_size
        b_min_lat = np.empty(n_blocks, dtype=np.float64)
        b_max_lat = np.empty(n_blocks, dtype=np.float64)
        b_min_lon = np.empty(n_blocks, dtype=np.float64)
        b_max_lon = np.empty(n_blocks, dtype=np.float64)

        for b in range(n_blocks):
            start_v = b * block_size
            end_v = min(n_verts, (b + 1) * block_size + 1)
            lat_slice = route_lats[start_v:end_v]
            lon_slice = route_lons[start_v:end_v]
            b_min_lat[b] = lat_slice.min()
            b_max_lat[b] = lat_slice.max()
            b_min_lon[b] = lon_slice.min()
            b_max_lon[b] = lon_slice.max()

        max_abs_lat = float(np.max(np.abs(route_lats)))
        cos_guard = max(0.2, math.cos(math.radians(min(max_abs_lat, 80.0))))
        tol_lat = max_search_miles / MILES_PER_DEGREE_LAT + 0.05
        tol_lon = max_search_miles / (MILES_PER_DEGREE_LAT * cos_guard) + 0.05

        lat_ok = (cand_lats[:, None] >= b_min_lat[None, :] - tol_lat) & (
            cand_lats[:, None] <= b_max_lat[None, :] + tol_lat
        )
        lon_ok = (cand_lons[:, None] >= b_min_lon[None, :] - tol_lon) & (
            cand_lons[:, None] <= b_max_lon[None, :] + tol_lon
        )
        hit_cand, hit_blk = np.nonzero(lat_ok & lon_ok)

        if len(hit_cand) == 0:
            return np.full(n_cands, np.inf, dtype=np.float64), np.zeros(n_cands, dtype=np.float64)

        seg_starts = hit_blk * block_size
        seg_ends = np.minimum(n_segs, (hit_blk + 1) * block_size)
        counts = seg_ends - seg_starts
        total_pairs = int(counts.sum())

        cand_idx = np.repeat(hit_cand, counts)
        group_starts = np.repeat(np.cumsum(counts) - counts, counts)
        offsets = np.arange(total_pairs, dtype=np.int64) - group_starts
        seg_idx = np.repeat(seg_starts, counts) + offsets

    p_lat = cand_lats[cand_idx]
    p_lon = cand_lons[cand_idx]
    a_lat = route_lats[seg_idx]
    a_lon = route_lons[seg_idx]
    b_lat = route_lats[seg_idx + 1]
    b_lon = route_lons[seg_idx + 1]

    cos_mid = np.cos(np.radians(0.5 * (a_lat + b_lat)))
    bx = (b_lon - a_lon) * MILES_PER_DEGREE_LAT * cos_mid
    by = (b_lat - a_lat) * MILES_PER_DEGREE_LAT
    px = (p_lon - a_lon) * MILES_PER_DEGREE_LAT * cos_mid
    py = (p_lat - a_lat) * MILES_PER_DEGREE_LAT

    ab2 = bx * bx + by * by
    safe_ab2 = np.where(ab2 > 1e-12, ab2, 1.0)
    t = np.where(ab2 > 1e-12, (px * bx + py * by) / safe_ab2, 0.0)
    t = np.clip(t, 0.0, 1.0)

    dx = px - t * bx
    dy = py - t * by
    dist2 = dx * dx + dy * dy

    best_dist2 = np.full(n_cands, np.inf, dtype=np.float64)
    np.minimum.at(best_dist2, cand_idx, dist2)

    is_best = dist2 == best_dist2[cand_idx]
    best_pair_indices = np.nonzero(is_best)[0]
    best_c = cand_idx[best_pair_indices]

    best_seg = np.zeros(n_cands, dtype=np.int64)
    best_t = np.zeros(n_cands, dtype=np.float64)
    best_seg[best_c] = seg_idx[best_pair_indices]
    best_t[best_c] = t[best_pair_indices]

    best_dist = np.sqrt(best_dist2)
    mile_markers = cum_miles[best_seg] + best_t * (cum_miles[best_seg + 1] - cum_miles[best_seg])
    return best_dist, mile_markers


def _find_unreachable_gaps(
    stations: list[CorridorStation],
    total_distance_miles: float,
    max_range_miles: float,
    initial_fuel_miles: float,
) -> list[tuple[float, float]]:
    """Identify consecutive mile intervals exceeding vehicle range."""
    if total_distance_miles <= initial_fuel_miles:
        return []
    if not stations:
        return [(0.0, total_distance_miles)]

    gaps: list[tuple[float, float]] = []
    if stations[0].mile_marker > initial_fuel_miles + 1e-6:
        gaps.append((0.0, stations[0].mile_marker))

    for i in range(len(stations) - 1):
        m0 = stations[i].mile_marker
        m1 = stations[i + 1].mile_marker
        if m1 - m0 > max_range_miles + 1e-6:
            gaps.append((m0, m1))

    if total_distance_miles - stations[-1].mile_marker > max_range_miles + 1e-6:
        gaps.append((stations[-1].mile_marker, total_distance_miles))

    return gaps


def find_corridor_stations(
    route: RouteData,
    max_range_miles: float = DEFAULT_MAX_RANGE_MILES,
    initial_fuel_miles: float = DEFAULT_MAX_RANGE_MILES,
    primary_corridor_miles: float = PRIMARY_CORRIDOR_MILES,
    widened_corridor_miles: float = WIDENED_CORRIDOR_MILES,
) -> tuple[list[CorridorStation], float]:
    """Find fuel stations along the route corridor, widening to 25 mi on sparse stretches."""
    if len(route.lats) < 2:
        return [], primary_corridor_miles

    min_lat = float(route.lats.min())
    max_lat = float(route.lats.max())
    min_lon = float(route.lons.min())
    max_lon = float(route.lons.max())

    max_abs_lat = max(abs(min_lat), abs(max_lat))
    cos_guard = max(0.2, math.cos(math.radians(min(max_abs_lat, 80.0))))
    lat_pad = max(0.3, widened_corridor_miles / MILES_PER_DEGREE_LAT + 0.05)
    lon_pad = max(0.3, widened_corridor_miles / (MILES_PER_DEGREE_LAT * cos_guard) + 0.05)

    rows = list(
        FuelStation.objects.filter(
            latitude__gte=min_lat - lat_pad,
            latitude__lte=max_lat + lat_pad,
            longitude__gte=min_lon - lon_pad,
            longitude__lte=max_lon + lon_pad,
        ).values_list(
            "opis_id",
            "truckstop_name",
            "address",
            "city",
            "state",
            "retail_price",
            "latitude",
            "longitude",
        )
    )

    if not rows:
        return [], primary_corridor_miles

    cand_lats = np.fromiter((r[6] for r in rows), dtype=np.float64, count=len(rows))
    cand_lons = np.fromiter((r[7] for r in rows), dtype=np.float64, count=len(rows))

    dists, mile_markers = _project_candidates_onto_route(
        cand_lats=cand_lats,
        cand_lons=cand_lons,
        route_lats=route.lats,
        route_lons=route.lons,
        cum_miles=route.cumulative_miles,
        max_search_miles=widened_corridor_miles,
    )

    primary: list[CorridorStation] = []
    extended_only: list[CorridorStation] = []

    for idx in np.nonzero(dists <= widened_corridor_miles)[0]:
        r = rows[int(idx)]
        station = CorridorStation(
            opis_id=r[0],
            truckstop_name=r[1],
            address=r[2],
            city=r[3],
            state=r[4],
            retail_price=float(r[5]),
            latitude=float(r[6]),
            longitude=float(r[7]),
            mile_marker=float(mile_markers[idx]),
            distance_from_route_miles=float(dists[idx]),
        )
        if station.distance_from_route_miles <= primary_corridor_miles:
            primary.append(station)
        else:
            extended_only.append(station)

    primary.sort(key=lambda s: (s.mile_marker, s.retail_price, s.opis_id))
    gaps = _find_unreachable_gaps(
        primary, route.total_distance_miles, max_range_miles, initial_fuel_miles
    )
    if not gaps or not extended_only:
        return primary, primary_corridor_miles

    # Selectively include widened stations within sparse rural gap intervals first
    supplemented = list(primary)
    for stn in extended_only:
        if any(g_start - 1e-6 <= stn.mile_marker <= g_end + 1e-6 for g_start, g_end in gaps):
            supplemented.append(stn)
    supplemented.sort(key=lambda s: (s.mile_marker, s.retail_price, s.opis_id))

    remaining_gaps = _find_unreachable_gaps(
        supplemented, route.total_distance_miles, max_range_miles, initial_fuel_miles
    )
    if remaining_gaps:
        # Fall back to all 25-mile stations if a gap still requires bridging near its boundary
        full_widened = primary + extended_only
        full_widened.sort(key=lambda s: (s.mile_marker, s.retail_price, s.opis_id))
        return full_widened, widened_corridor_miles

    return supplemented, widened_corridor_miles
