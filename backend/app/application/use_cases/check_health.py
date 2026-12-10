"""Use case for checking application and database health."""

from datetime import datetime, timezone

from app.domain.entities.health import ServiceHealthStatus
from app.domain.interfaces.health_checker import DatabaseHealthChecker


class CheckSystemHealthUseCase:
    """Coordinates system readiness check using an injected DB health checker."""

    def __init__(
        self,
        db_checker: DatabaseHealthChecker,
        app_name: str,
        environment: str,
    ) -> None:
        self._db_checker = db_checker
        self._app_name = app_name
        self._environment = environment

    def execute(self) -> ServiceHealthStatus:
        """Run database connectivity probe and return overall system status."""
        connected, detail = self._db_checker.check_connection()
        return ServiceHealthStatus(
            status="ok" if connected else "degraded",
            app_name=self._app_name,
            environment=self._environment,
            database_connected=connected,
            database_detail=detail,
            checked_at=datetime.now(timezone.utc),
        )
