"""Domain entity for system and database health state."""

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class ServiceHealthStatus:
    """Represents the operational health of the application and database."""

    status: str
    app_name: str
    environment: str
    database_connected: bool
    database_detail: str
    checked_at: datetime
