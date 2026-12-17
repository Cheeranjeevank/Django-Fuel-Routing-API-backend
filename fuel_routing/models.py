"""Database models for US fuel stations."""

from django.db import models


class FuelStation(models.Model):
    """Represents a deduplicated US retail truckstop with geocoded coordinates."""

    opis_id = models.PositiveIntegerField(unique=True, db_index=True)
    truckstop_name = models.CharField(max_length=255)
    address = models.CharField(max_length=255)
    city = models.CharField(max_length=120)
    state = models.CharField(max_length=2, db_index=True)
    rack_id = models.PositiveIntegerField(null=True, blank=True)
    retail_price = models.FloatField(db_index=True)
    latitude = models.FloatField(db_index=True)
    longitude = models.FloatField(db_index=True)

    class Meta:
        ordering = ["opis_id"]
        indexes = [
            models.Index(fields=["latitude", "longitude"], name="idx_station_lat_lon"),
            models.Index(fields=["retail_price"], name="idx_station_price"),
            models.Index(fields=["state", "city"], name="idx_station_state_city"),
        ]

    def __str__(self) -> str:
        return f"{self.truckstop_name} ({self.city}, {self.state}) - ${self.retail_price:.3f}"
