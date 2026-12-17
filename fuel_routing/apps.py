"""App configuration for fuel_routing."""

from django.apps import AppConfig


class FuelRoutingConfig(AppConfig):
    """Django AppConfig for the fuel routing engine."""

    default_auto_field = "django.db.models.BigAutoField"
    name = "fuel_routing"
    verbose_name = "Fuel Route Optimization"
