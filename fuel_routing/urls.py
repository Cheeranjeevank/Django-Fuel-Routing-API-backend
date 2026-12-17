"""URL routes for the fuel_routing app."""

from django.urls import path

from .views import HealthCheckView, RouteOptimizeView, route_map_view

app_name = "fuel_routing"

urlpatterns = [
    path("health/", HealthCheckView.as_view(), name="health"),
    path("route/optimize/", RouteOptimizeView.as_view(), name="route-optimize"),
    path("route/map/", route_map_view, name="route-map"),
]
