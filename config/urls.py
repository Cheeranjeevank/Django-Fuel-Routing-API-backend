"""Root URL configuration for spotter-fuel-route-api."""

from django.contrib import admin
from django.urls import include, path

urlpatterns = [
    path("admin/", admin.site.urls),
    path("api/", include("fuel_routing.urls")),
]
