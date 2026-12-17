"""Idempotent management command to clean, deduplicate, geocode, and ingest fuel prices."""

from __future__ import annotations

import csv
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction

from fuel_routing.models import FuelStation
from fuel_routing.services.geocoding import (
    US_STATE_CODES,
    lookup_us_city_centroid,
)

# Golden angle in radians for collision-free phyllotaxis spiral distribution
_GOLDEN_ANGLE_RAD = math.pi * (3.0 - math.sqrt(5.0))
_JITTER_STEP_DEGREES = 0.003  # ~0.21 miles base radius (~1.0 mile max for 22 stations)


def _clean_text(value: str | None) -> str:
    """Collapse extra whitespace and strip leading/trailing spaces."""
    return " ".join((value or "").strip().split())


def _apply_city_jitter(
    base_lat: float,
    base_lon: float,
    index_in_city: int,
    total_in_city: int,
) -> tuple[float, float]:
    """Deterministically offset co-located stations in a city so map pins never overlap."""
    if total_in_city <= 1 or index_in_city == 0:
        return round(base_lat, 6), round(base_lon, 6)

    radius_deg = _JITTER_STEP_DEGREES * math.sqrt(index_in_city)
    theta = index_in_city * _GOLDEN_ANGLE_RAD
    cos_lat = max(0.2, math.cos(math.radians(base_lat)))
    dlat = radius_deg * math.sin(theta)
    dlon = (radius_deg * math.cos(theta)) / cos_lat
    return round(base_lat + dlat, 6), round(base_lon + dlon, 6)


class Command(BaseCommand):
    """Ingest and geocode US fuel stations from the assessment CSV into SQLite."""

    help = "Clean, deduplicate, offline-geocode, and upsert US fuel stations from CSV."

    def add_arguments(self, parser: Any) -> None:
        parser.add_argument(
            "--csv-path",
            type=str,
            default=str(settings.FUEL_CSV_PATH),
            help="Path to the fuel prices CSV file.",
        )

    def handle(self, *args: Any, **options: Any) -> None:
        t0 = time.perf_counter()
        csv_path = Path(options["csv_path"])
        if not csv_path.exists():
            raise CommandError(f"CSV file not found: {csv_path}")

        total_rows = 0
        non_us_rows = 0
        invalid_rows = 0
        us_rows = 0

        # Deduplicate by OPIS Truckstop ID, keeping lowest retail price
        best_by_opis: dict[int, dict[str, Any]] = {}

        with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                total_rows += 1
                state = _clean_text(row.get("State")).upper()
                if state not in US_STATE_CODES:
                    non_us_rows += 1
                    continue

                us_rows += 1
                try:
                    opis_id = int(_clean_text(row.get("OPIS Truckstop ID")))
                    retail_price = float(_clean_text(row.get("Retail Price")))
                except (TypeError, ValueError):
                    invalid_rows += 1
                    continue

                if retail_price <= 0:
                    invalid_rows += 1
                    continue

                rack_raw = _clean_text(row.get("Rack ID"))
                rack_id = int(rack_raw) if rack_raw.isdigit() else None
                name = _clean_text(row.get("Truckstop Name"))
                address = _clean_text(row.get("Address"))
                city = _clean_text(row.get("City"))

                candidate = {
                    "opis_id": opis_id,
                    "truckstop_name": name,
                    "address": address,
                    "city": city,
                    "state": state,
                    "rack_id": rack_id,
                    "retail_price": retail_price,
                }

                prev = best_by_opis.get(opis_id)
                if prev is None:
                    best_by_opis[opis_id] = candidate
                else:
                    # Strictly keep lowest price; deterministic tie-breaker
                    if (candidate["retail_price"], -len(name), name) < (
                        prev["retail_price"],
                        -len(prev["truckstop_name"]),
                        prev["truckstop_name"],
                    ):
                        best_by_opis[opis_id] = candidate

        # Group by (state, normalized city) to apply deterministic non-overlapping offsets
        by_city: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for rec in best_by_opis.values():
            by_city[(rec["state"], rec["city"].lower())].append(rec)

        station_objects: list[FuelStation] = []
        unmatched: list[tuple[int, str, str]] = []

        for (state, city_key), group in by_city.items():
            centroid = lookup_us_city_centroid(group[0]["city"], state)
            if centroid is None:
                for rec in group:
                    unmatched.append((rec["opis_id"], rec["city"], state))
                continue

            base_lat, base_lon = centroid
            group.sort(key=lambda item: item["opis_id"])
            total_in_city = len(group)

            for idx, rec in enumerate(group):
                lat, lon = _apply_city_jitter(base_lat, base_lon, idx, total_in_city)
                station_objects.append(
                    FuelStation(
                        opis_id=rec["opis_id"],
                        truckstop_name=rec["truckstop_name"],
                        address=rec["address"],
                        city=rec["city"],
                        state=rec["state"],
                        rack_id=rec["rack_id"],
                        retail_price=rec["retail_price"],
                        latitude=lat,
                        longitude=lon,
                    )
                )

        if unmatched:
            self.stderr.write(
                self.style.WARNING(
                    f"Skipped {len(unmatched)} unmatched stations (first 5: {unmatched[:5]})."
                )
            )

        valid_opis_ids = {obj.opis_id for obj in station_objects}
        with transaction.atomic():
            FuelStation.objects.bulk_create(
                station_objects,
                batch_size=1000,
                update_conflicts=True,
                unique_fields=["opis_id"],
                update_fields=[
                    "truckstop_name",
                    "address",
                    "city",
                    "state",
                    "rack_id",
                    "retail_price",
                    "latitude",
                    "longitude",
                ],
            )
            existing_ids = set(FuelStation.objects.values_list("opis_id", flat=True))
            stale_ids = list(existing_ids - valid_opis_ids)
            for i in range(0, len(stale_ids), 500):
                FuelStation.objects.filter(opis_id__in=stale_ids[i : i + 500]).delete()

        elapsed = time.perf_counter() - t0
        dups_collapsed = us_rows - invalid_rows - len(best_by_opis)
        self.stdout.write(
            self.style.SUCCESS(
                f"Ingested {len(station_objects)} unique US stations in {elapsed:.2f}s "
                f"(total_rows={total_rows}, excluded_non_us={non_us_rows}, "
                f"duplicates_collapsed={dups_collapsed}, unmatched={len(unmatched)})."
            )
        )
