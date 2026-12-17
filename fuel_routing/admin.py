"""Django admin registration for FuelStation."""

from django.contrib import admin

from .models import FuelStation


@admin.register(FuelStation)
class FuelStationAdmin(admin.ModelAdmin):
    """Admin view for inspecting ingested US fuel stations."""

    list_display = ("opis_id", "truckstop_name", "city", "state", "retail_price", "latitude", "longitude")
    list_filter = ("state",)
    search_fields = ("opis_id", "truckstop_name", "city", "address")
    ordering = ("retail_price", "opis_id")
