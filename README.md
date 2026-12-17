# Spotter Fuel Route Optimization API

A Django + Django REST Framework (DRF) backend service that computes the **mathematically minimum-cost US fuel stop plan** along a real driving route for a vehicle with a **500-mile range** (`10 MPG` / `50.0 gallon` tank capacity), using **at most 1 external routing API call per request**, an offline US station & city dataset pre-loaded in SQLite, an interactive **Leaflet.js map endpoint**, and a **GeoJSON** response ready for Postman visualization.

---

## Architecture & Key Design Decisions

1. **Offline-First Ingestion & Geocoding (`0.30s` total ingest time)**
   - [`ingest_fuel_prices.py`](fuel_routing/management/commands/ingest_fuel_prices.py) cleans `data/fuel-prices-for-be-assessment.csv` (8,151 rows), excludes the 620 Canadian rows (`AB, BC, MB, NB, NS, ON, QC, SK, YT`), collapses duplicate OPIS Truckstop IDs by keeping the lowest `Retail Price` (905 duplicates across US rows), and ingests **6,626 unique US fuel stations** across 50 US states/DC with **0 unmatched stations**.
   - Station `(city, state)` pairs are resolved offline using the bundled GeoNames US dataset ([`fuel_routing/data/us_cities.json.gz`](fuel_routing/data/us_cities.json.gz), 29,541 unique `(state, city)` centroids and 40,977 5-digit ZIP codes) with deterministic golden-angle phyllotaxis spiral jitter so stations sharing a city never overlap on maps.
   - Start/finish locations (`"City, ST"`, `"City, State"`, 5-digit US ZIP codes, `"lat,lon"`, or unambiguous US cities) resolve locally in memory (`0` external calls), falling back to Photon / Nominatim only when needed and strictly enforcing US geographic bounds (`CONUS polygon + AK/HI`).

2. **Single External Routing Call (`routing.py`)**
   - Makes **1 HTTP GET request** per optimization request to OSRM:
     `https://router.project-osrm.org/route/v1/driving/{start_lon},{start_lat};{end_lon},{end_lat}?overview=full&geometries=geojson`
   - Vectorized NumPy Haversine calculation computes cumulative mileage along all decoded polyline vertices (e.g., ~33,985 vertices for LA to NY) scaled to OSRM's WGS84 geodesic route length.

3. **Sub-150ms Corridor Matching (`spatial.py`)**
   - Pre-filters `FuelStation` records using SQL composite/indexed bounding-box queries (`idx_station_lat_lon`, `idx_station_price`).
   - Groups polyline segments into 32-segment axis-aligned bounding-box blocks and projects candidate stations via vectorized flat-earth equirectangular geometry to compute exact `mile_marker` and `distance_from_route_miles`.
   - Keeps stations within `10.0` miles of the highway corridor, automatically widening to `25.0` miles on sparse rural stretches if a >500-mile fueling gap would otherwise occur.

4. **Exact Minimum-Cost Refueling Algorithm (`optimizer.py`)**
   - Solves the 1D Gas Station Problem (`MAX_RANGE_MILES = 500.0`, `MPG = 10.0`, default `initial_fuel_miles = 500.0` with optional override `0 <= initial_fuel_miles <= 500`):
     - Appends a virtual `$0.00/gal` destination node at `total_distance_miles`.
     - At each reachable station, looks ahead up to `500.0` miles:
       - If a strictly cheaper station (or the destination) is within `500.0` miles, purchases **only enough fuel** to reach it with an empty tank.
       - Otherwise, fills the tank completely to `500.0` miles and drives to the cheapest reachable station ahead.
     - Verified against an exact Dynamic Programming oracle across randomized multi-stop routes.

---

## Project Structure

```text
spotter-fuel-route-api/
├── config/
│   ├── settings.py
│   ├── urls.py
│   ├── wsgi.py
│   └── asgi.py
├── fuel_routing/
│   ├── data/
│   │   └── us_cities.json.gz               # Bundled offline US city centroids & ZIPs
│   ├── management/commands/
│   │   └── ingest_fuel_prices.py           # Idempotent CSV cleaner & offline geocoder
│   ├── migrations/
│   │   └── 0001_initial.py
│   ├── services/
│   │   ├── exceptions.py                   # UnreachableRouteError, RoutingServiceError
│   │   ├── geocoding.py                    # Local US city/ZIP/coord resolver + Photon/Nominatim fallback
│   │   ├── optimizer.py                    # Exact 500-mi, 10 MPG greedy look-ahead optimizer
│   │   ├── pipeline.py                     # End-to-end orchestration & GeoJSON builder
│   │   ├── routing.py                      # Single-call OSRM client & cumulative mileage
│   │   └── spatial.py                      # SQL bbox + block-pruned corridor projection
│   ├── templates/fuel_routing/
│   │   └── route_map.html                  # Self-contained interactive Leaflet.js map UI
│   ├── tests/
│   │   ├── test_api.py                     # Offline mocked & optional live OSRM API tests
│   │   └── test_optimizer.py               # Unit, DP oracle, spatial & geocoding tests
│   ├── admin.py
│   ├── models.py                           # Indexed FuelStation model
│   ├── serializers.py                      # US validation & response serialization
│   ├── urls.py
│   └── views.py                            # Health, JSON optimize, and HTML map endpoints
├── data/
│   └── fuel-prices-for-be-assessment.csv
├── db.sqlite3                              # Pre-populated SQLite DB (6,626 US stations)
├── postman_collection.json                 # Ready-to-import Postman v2.1 collection + visualizer
├── pytest.ini
├── manage.py
└── requirements.txt
```

---

## Quick Start

The repository includes a pre-populated `db.sqlite3` database (`6,626` US stations), so you can start the server immediately after installing dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Optional: rebuild / re-ingest database cleanly (idempotent, ~0.3s)
python manage.py migrate
python manage.py ingest_fuel_prices

# Start development server
python manage.py runserver
```

---

## API Endpoints

### 1. Health Check
- `GET /api/health/`
- Returns database station count and endpoint URLs.

### 2. Optimize Fuel Route
- `POST /api/route/optimize/` (JSON body)
- `GET /api/route/optimize/?start=...&finish=...&initial_fuel_miles=...`

#### Request Body
```json
{
  "start": "Los Angeles, CA",
  "finish": "New York, NY",
  "initial_fuel_miles": 500
}
```
- `initial_fuel_miles` is optional (defaults to `500.0`, valid range `0` to `500`).

#### Sample `curl` Request & Observed Response (`Los Angeles, CA` -> `New York, NY`)

```bash
curl -s -X POST http://127.0.0.1:8000/api/route/optimize/ \
  -H "Content-Type: application/json" \
  -d '{"start": "Los Angeles, CA", "finish": "New York, NY"}' | python3 -m json.tool
```

```json
{
  "summary": {
    "start": "Los Angeles, CA",
    "finish": "New York, NY",
    "start_coordinates": {
      "latitude": 34.0522,
      "longitude": -118.2554
    },
    "finish_coordinates": {
      "latitude": 40.76,
      "longitude": -73.9772
    },
    "total_distance_miles": 2797.98,
    "estimated_duration_hours": 49.86,
    "vehicle_range_miles": 500.0,
    "mpg": 10.0,
    "initial_fuel_miles": 500.0,
    "corridor_width_miles": 10.0,
    "corridor_stations_evaluated": 453,
    "total_fuel_stops": 16,
    "total_gallons_consumed": 279.7984,
    "total_gallons_purchased": 229.7984,
    "total_fuel_cost_usd": 694.57,
    "average_route_fuel_price_usd": 3.4915,
    "estimated_savings_usd": 107.78,
    "external_routing_api_calls": 1,
    "execution_time_ms": 2338.72,
    "processing_time_ms": 120.56
  },
  "fuel_stops": [
    {
      "stop_number": 1,
      "opis_id": 72965,
      "truckstop_name": "Maverik #674",
      "address": "I-15, Exit 45",
      "city": "North Las Vegas",
      "state": "NV",
      "latitude": 36.254374,
      "longitude": -115.13989,
      "mile_marker": 275.4,
      "distance_from_route_miles": 2.21,
      "retail_price": 3.2823,
      "gallons_purchased": 27.5404,
      "stop_cost": 90.4,
      "leg_distance_miles": 275.4
    },
    {
      "stop_number": 2,
      "opis_id": 71712,
      "truckstop_name": "MAVERIK COUNTRY STORE #693",
      "address": "I-70, Exit 160 & hwy 191",
      "city": "Green River",
      "state": "UT",
      "latitude": 39.004324,
      "longitude": -110.155732,
      "mile_marker": 675.25,
      "distance_from_route_miles": 1.34,
      "retail_price": 3.2823,
      "gallons_purchased": 23.1637,
      "stop_cost": 76.03,
      "leg_distance_miles": 399.84
    }
  ],
  "map_url": "http://127.0.0.1:8000/api/route/map/?start=Los+Angeles%2C+CA&finish=New+York%2C+NY",
  "route_geojson": {
    "type": "FeatureCollection",
    "features": ["...route LineString, start/finish Points, and 16 fuel_stop Points..."]
  }
}
```

#### Additional Live Benchmarks Observed
- **Chicago, IL -> Denver, CO** (`1002.93` mi): `2` optimal stops, `50.2928` gal purchased, `$141.47` total cost (`$28.40` savings vs `$3.3776` corridor average), `16.93 ms` backend processing, `1` OSRM call.
- **Austin, TX -> Dallas, TX** (`193.29` mi): `0` fuel stops (`$0.00` spent) with default 500-mile initial tank, `8.52 ms` backend processing, `1` OSRM call.

### 3. Interactive Leaflet Route Map
- `GET /api/route/map/?start=Los+Angeles,+CA&finish=New+York,+NY`
- Returns a self-contained HTML Leaflet.js map displaying the driving route polyline, start/finish pins, interactive stop cards, and clickable color-coded fuel stop markers with price/gallon, gallons bought, and leg cost popups.

### Error Responses
- `400 Bad Request`: Non-US locations (`"Toronto, ON"`, `"London, UK"`, out-of-US `"lat,lon"`), invalid coordinates, or `initial_fuel_miles` outside `[0, 500]`.
- `422 Unprocessable Entity` (`code: "unreachable_route"`): No drivable route found or gap exceeding `500.0` miles even after adaptive corridor widening.
- `502 Bad Gateway` (`code: "routing_service_error"` / `"external_geocoding_error"`): Upstream OSRM or geocoding network failure.

---

## Testing & Verification

```bash
# Default offline test suite (unit tests + mocked end-to-end API tests; live tests skipped)
python manage.py test
pytest -v

# Full suite including live OSRM integration tests (requires outbound internet access)
RUN_LIVE_TESTS=1 python manage.py test
RUN_LIVE_TESTS=1 pytest -v
```

### Postman Collection
Import [`postman_collection.json`](postman_collection.json) directly into Postman (uses `{{base_url}}` = `http://127.0.0.1:8000`). Includes automated assertions on all requests and a built-in **Postman Visualizer** table for the `Los Angeles, CA -> New York, NY` route.
