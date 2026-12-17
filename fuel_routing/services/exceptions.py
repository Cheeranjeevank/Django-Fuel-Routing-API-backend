"""Domain exceptions for fuel routing services."""


class FuelRoutingError(Exception):
    """Base exception for fuel routing errors."""


class UnreachableRouteError(FuelRoutingError):
    """Raised when no valid refueling path exists within the 500-mile range constraint."""


class RoutingServiceError(FuelRoutingError):
    """Raised when the external OSRM routing service fails or returns an invalid payload."""
