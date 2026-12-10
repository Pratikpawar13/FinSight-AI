"""Domain interface for verifying database connectivity."""

from typing import Protocol


class DatabaseHealthChecker(Protocol):
    """Port implemented by infrastructure to verify relational store reachability."""

    def check_connection(self) -> tuple[bool, str]:
        """Return (is_connected, human_readable_detail) without exposing secrets."""
        ...
