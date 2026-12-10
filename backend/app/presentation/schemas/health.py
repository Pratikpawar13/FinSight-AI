"""Pydantic schemas for health and workspace endpoints."""

from datetime import datetime
from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Liveness response schema."""

    status: str
    app_name: str
    environment: str
    api_version: str


class DatabaseHealthResponse(BaseModel):
    """Readiness and PostgreSQL connectivity response schema."""

    status: str
    app_name: str
    environment: str
    database_status: str
    database_detail: str
    checked_at: datetime


class WorkspaceModeItem(BaseModel):
    """Single view mode entry for v1 single-workspace demo."""

    id: str
    label: str
    description: str


class WorkspaceModesResponse(BaseModel):
    """Supported workspace perspective modes."""

    workspace_id: str
    auth_enabled: bool
    modes: list[WorkspaceModeItem]
