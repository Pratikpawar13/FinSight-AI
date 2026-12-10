"""Automated tests for Phase 1 backend foundation, domain rules, and health routes."""

from fastapi.testclient import TestClient

from app.application.use_cases.check_health import CheckSystemHealthUseCase
from app.config import Settings, _normalize_database_url, get_settings
from app.domain.entities.workspace import WorkspaceContext, WorkspaceRole
from app.main import create_app
from app.presentation.api.v1.health import get_health_use_case


class _FakeConnectedDbChecker:
    def check_connection(self) -> tuple[bool, str]:
        return True, "Connected to localhost:5432/finsight_db"


class _FakeUnavailableDbChecker:
    def check_connection(self) -> tuple[bool, str]:
        return False, "Unavailable (OperationalError on localhost:5432/finsight_db)"


def test_liveness_health_endpoint() -> None:
    app = create_app()
    client = TestClient(app)

    response = client.get("/api/v1/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["api_version"] == "v1"
    assert body["app_name"] == "FinSight AI"


def test_database_health_endpoint_when_connected() -> None:
    app = create_app()
    app.dependency_overrides[get_health_use_case] = lambda: CheckSystemHealthUseCase(
        db_checker=_FakeConnectedDbChecker(),
        app_name="FinSight AI",
        environment="test",
    )
    client = TestClient(app)

    response = client.get("/api/v1/health/db")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database_status"] == "connected"


def test_database_health_endpoint_when_unavailable() -> None:
    app = create_app()
    app.dependency_overrides[get_health_use_case] = lambda: CheckSystemHealthUseCase(
        db_checker=_FakeUnavailableDbChecker(),
        app_name="FinSight AI",
        environment="test",
    )
    client = TestClient(app)

    response = client.get("/api/v1/health/db")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "degraded"
    assert body["database_status"] == "unavailable"


def test_workspace_modes_endpoint() -> None:
    app = create_app()
    client = TestClient(app)

    response = client.get("/api/v1/workspace/modes")

    assert response.status_code == 200
    body = response.json()
    assert body["workspace_id"] == "default"
    assert body["auth_enabled"] is False
    mode_ids = [m["id"] for m in body["modes"]]
    assert mode_ids == ["sme_owner", "credit_analyst"]


def test_settings_safe_database_target_omits_password() -> None:
    settings = Settings(
        app_name="FinSight AI",
        app_env="test",
        log_level="INFO",
        api_v1_prefix="/api/v1",
        postgres_host="localhost",
        postgres_port=5432,
        postgres_db="finsight_db",
        postgres_user="finsight_user",
        postgres_password="super_secret_password",
        database_url="postgresql+psycopg://finsight_user:super_secret_password@localhost:5432/finsight_db",
        cors_origins=("http://localhost:5173",),
    )
    safe = settings.safe_database_target()
    assert "super_secret_password" not in safe
    assert safe == "localhost:5432/finsight_db"
    assert get_settings().api_v1_prefix == "/api/v1"


def test_workspace_context_defaults() -> None:
    ctx = WorkspaceContext()
    assert ctx.workspace_id == "default"
    assert ctx.active_role == WorkspaceRole.SME_OWNER
    assert ctx.user_id is None


def test_normalize_database_url_for_cloud_postgres() -> None:
    assert (
        _normalize_database_url("postgres://u:p@host:5432/db?sslmode=require")
        == "postgresql+psycopg://u:p@host:5432/db?sslmode=require"
    )
    assert (
        _normalize_database_url("postgresql://u:p@host/db")
        == "postgresql+psycopg://u:p@host/db"
    )
    assert (
        _normalize_database_url("psql 'postgresql://u:p@host/db?sslmode=require'")
        == "postgresql+psycopg://u:p@host/db?sslmode=require"
    )
    assert (
        _normalize_database_url('"postgresql://u:p@host/db"')
        == "postgresql+psycopg://u:p@host/db"
    )
    assert (
        _normalize_database_url("postgresql+psycopg://u:p@host/db")
        == "postgresql+psycopg://u:p@host/db"
    )
