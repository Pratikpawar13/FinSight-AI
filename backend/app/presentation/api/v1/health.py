"""Version 1 health-check and workspace mode API routes."""

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from app.application.use_cases.check_health import CheckSystemHealthUseCase
from app.config import Settings, get_settings
from app.domain.entities.workspace import WorkspaceRole
from app.infrastructure.database.session import SqlAlchemyHealthChecker, get_engine
from app.presentation.schemas.health import (
    DatabaseHealthResponse,
    HealthResponse,
    WorkspaceModeItem,
    WorkspaceModesResponse,
)

router = APIRouter(tags=["system"])


def get_health_use_case(
    settings: Settings = Depends(get_settings),
) -> CheckSystemHealthUseCase:
    """Build CheckSystemHealthUseCase with concrete SQLAlchemy health checker."""
    checker = SqlAlchemyHealthChecker(
        engine=get_engine(),
        safe_target=settings.safe_database_target(),
    )
    return CheckSystemHealthUseCase(
        db_checker=checker,
        app_name=settings.app_name,
        environment=settings.app_env,
    )


@router.get("/health", response_model=HealthResponse)
def liveness_check(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Return API liveness without touching external services."""
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        environment=settings.app_env,
        api_version="v1",
    )


@router.get("/health/db", response_model=DatabaseHealthResponse)
def database_readiness_check(
    use_case: CheckSystemHealthUseCase = Depends(get_health_use_case),
) -> JSONResponse:
    """Verify PostgreSQL connectivity and return structured readiness status."""
    result = use_case.execute()
    payload = DatabaseHealthResponse(
        status=result.status,
        app_name=result.app_name,
        environment=result.environment,
        database_status="connected" if result.database_connected else "unavailable",
        database_detail=result.database_detail,
        checked_at=result.checked_at,
    )
    status_code = 200 if result.database_connected else 503
    return JSONResponse(status_code=status_code, content=payload.model_dump(mode="json"))


@router.get("/workspace/modes", response_model=WorkspaceModesResponse)
def list_workspace_modes() -> WorkspaceModesResponse:
    """Return available perspective modes in single-workspace v1 demo mode."""
    return WorkspaceModesResponse(
        workspace_id="default",
        auth_enabled=False,
        modes=[
            WorkspaceModeItem(
                id=WorkspaceRole.SME_OWNER.value,
                label="SME Owner",
                description="Cash flow health, forecasts, transactions, and early warnings.",
            ),
            WorkspaceModeItem(
                id=WorkspaceRole.CREDIT_ANALYST.value,
                label="Credit Analyst",
                description="Default risk assessment, SHAP explanations, and pipeline operations.",
            ),
        ],
    )
