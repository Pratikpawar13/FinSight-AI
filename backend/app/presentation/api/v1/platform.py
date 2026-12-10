"""Version 1 REST API endpoints for FinSight AI."""

from datetime import date
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.application.use_cases.platform_use_cases import (
    ConflictError,
    FinancialIntelligenceService,
    ResourceNotFoundError,
)
from app.config import BASE_DIR
from app.infrastructure.csv_ingestion import ingest_uploaded_transactions_csv
from app.infrastructure.database.session import get_db
from app.infrastructure.ml_models.adapters import MlInferenceAdapter, ModelArtifactError
from app.infrastructure.repositories.analytics_repo import SqlAlchemyAnalyticsRepository
from app.infrastructure.repositories.financial_repo import SqlAlchemyFinancialRepository
from app.presentation.schemas.platform import (
    AnomalyReviewRequest,
    BusinessCreateRequest,
    BusinessResponse,
    CashflowForecastRequest,
    CashflowScenarioRequest,
    CreditRiskPredictRequest,
    TransactionCategorizeRequest,
    TransactionVerifyCategoryRequest,
    WarningAcknowledgeRequest,
)

router = APIRouter(tags=["platform"])
_ml_adapter = MlInferenceAdapter()


def get_service(db: Session = Depends(get_db)) -> FinancialIntelligenceService:
    return FinancialIntelligenceService(
        financial_repo=SqlAlchemyFinancialRepository(db),
        analytics_repo=SqlAlchemyAnalyticsRepository(db),
        ml_adapter=_ml_adapter,
    )


def get_analytics_repo(db: Session = Depends(get_db)) -> SqlAlchemyAnalyticsRepository:
    return SqlAlchemyAnalyticsRepository(db)


def get_financial_repo(db: Session = Depends(get_db)) -> SqlAlchemyFinancialRepository:
    return SqlAlchemyFinancialRepository(db)


# ---------------------------------------------------------------------------
# Businesses & Financial Data Upload
# ---------------------------------------------------------------------------


@router.get("/businesses")
def list_businesses(
    service: FinancialIntelligenceService = Depends(get_service),
) -> dict[str, Any]:
    items = service.list_businesses()
    return {"count": len(items), "businesses": items}


@router.post("/businesses", response_model=BusinessResponse, status_code=201)
def create_business(
    payload: BusinessCreateRequest,
    service: FinancialIntelligenceService = Depends(get_service),
) -> BusinessResponse:
    try:
        created = service.create_business(payload.model_dump())
        return BusinessResponse(**created.__dict__)
    except ConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/businesses/{business_id}")
def get_business_detail(
    business_id: str,
    service: FinancialIntelligenceService = Depends(get_service),
) -> dict[str, Any]:
    try:
        return service.get_financial_health(business_id)
    except ResourceNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/data/upload")
async def upload_transactions_csv(
    file: UploadFile = File(...),
    business_id: str | None = Form(default=None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    raw_bytes = await file.read()
    try:
        return ingest_uploaded_transactions_csv(
            session=db,
            csv_bytes=raw_bytes,
            filename=file.filename or "upload.csv",
            target_business_id=business_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/data/sample-template")
def download_sample_template() -> FileResponse:
    template_path = BASE_DIR / "data" / "sample" / "sme_transactions_template.csv"
    if not template_path.exists():
        raise HTTPException(status_code=404, detail="Sample CSV template not found.")
    return FileResponse(
        path=template_path,
        media_type="text/csv",
        filename="sme_transactions_template.csv",
    )


# ---------------------------------------------------------------------------
# Financial Health
# ---------------------------------------------------------------------------


@router.get("/financial-health/{business_id}")
def get_financial_health(
    business_id: str,
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
    service: FinancialIntelligenceService = Depends(get_service),
) -> dict[str, Any]:
    try:
        return service.get_financial_health(business_id, start_date, end_date)
    except ResourceNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Credit Risk Assessment (Decision Support Only)
# ---------------------------------------------------------------------------


@router.post("/credit-risk/predict")
def predict_credit_risk(
    payload: CreditRiskPredictRequest,
    service: FinancialIntelligenceService = Depends(get_service),
) -> dict[str, Any]:
    try:
        return service.predict_credit_risk(
            dataset_schema=payload.dataset_schema,
            features=payload.features,
            business_id=payload.business_id,
            analyst_notes=payload.analyst_notes,
        )
    except ResourceNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid feature payload: {exc}") from exc
    except ModelArtifactError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/credit-risk/history")
def list_credit_risk_history(
    limit: int = Query(default=50, ge=1, le=200),
    repo: SqlAlchemyAnalyticsRepository = Depends(get_analytics_repo),
) -> dict[str, Any]:
    rows = repo.list_credit_predictions(limit=limit)
    return {"count": len(rows), "predictions": rows}


@router.get("/credit-risk/evaluation")
def get_credit_risk_evaluation() -> dict[str, Any]:
    report = MlInferenceAdapter.load_evaluation_summary("credit_risk_evaluation.json")
    if report is None:
        raise HTTPException(status_code=404, detail="Credit risk evaluation report not found.")
    return report


# ---------------------------------------------------------------------------
# Cash Flow Forecasting & Scenario Simulator
# ---------------------------------------------------------------------------


@router.post("/cashflow/forecast")
def generate_cashflow_forecast(
    payload: CashflowForecastRequest,
    service: FinancialIntelligenceService = Depends(get_service),
) -> dict[str, Any]:
    try:
        return service.forecast_cashflow(payload.business_id, payload.horizon_days)
    except ResourceNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelArtifactError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/cashflow/scenario")
def simulate_cashflow_scenario(
    payload: CashflowScenarioRequest,
    service: FinancialIntelligenceService = Depends(get_service),
) -> dict[str, Any]:
    try:
        return service.simulate_scenario(
            business_id=payload.business_id,
            horizon_days=payload.horizon_days,
            delayed_customer_pct=payload.delayed_customer_pct,
            delay_days=payload.delay_days,
            expense_increase_pct=payload.expense_increase_pct,
        )
    except ResourceNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelArtifactError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Transactions & Anomaly Intelligence
# ---------------------------------------------------------------------------


@router.get("/transactions/{business_id}")
def list_business_transactions(
    business_id: str,
    category: str | None = Query(default=None),
    transaction_type: str | None = Query(default=None),
    search: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    repo: SqlAlchemyFinancialRepository = Depends(get_financial_repo),
) -> dict[str, Any]:
    if repo.get_business(business_id) is None:
        raise HTTPException(status_code=404, detail=f"Business '{business_id}' not found.")
    items, total = repo.list_transactions(
        business_id=business_id,
        category=category,
        transaction_type=transaction_type,
        search=search,
        limit=limit,
        offset=offset,
    )
    return {"total": total, "limit": limit, "offset": offset, "transactions": items}


@router.post("/transactions/categorize")
def categorize_transactions(payload: TransactionCategorizeRequest) -> dict[str, Any]:
    try:
        results = _ml_adapter.categorize_descriptions(payload.descriptions)
        return {"count": len(results), "results": results}
    except ModelArtifactError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.patch("/transactions/{transaction_id}/category")
def verify_transaction_category(
    transaction_id: str,
    payload: TransactionVerifyCategoryRequest,
    repo: SqlAlchemyFinancialRepository = Depends(get_financial_repo),
) -> dict[str, Any]:
    updated = repo.update_transaction_verified_category(transaction_id, payload.category)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Transaction '{transaction_id}' not found.")
    return updated


@router.post("/anomalies/{business_id}/scan")
def scan_anomalies(
    business_id: str,
    service: FinancialIntelligenceService = Depends(get_service),
) -> dict[str, Any]:
    try:
        return service.scan_business_anomalies(business_id)
    except ResourceNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ModelArtifactError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/anomalies/{business_id}")
def get_anomalies(
    business_id: str,
    repo: SqlAlchemyAnalyticsRepository = Depends(get_analytics_repo),
    fin_repo: SqlAlchemyFinancialRepository = Depends(get_financial_repo),
) -> dict[str, Any]:
    if fin_repo.get_business(business_id) is None:
        raise HTTPException(status_code=404, detail=f"Business '{business_id}' not found.")
    rows = repo.list_anomalies(business_id)
    return {"business_id": business_id, "count": len(rows), "anomalies": rows}


@router.patch("/anomalies/{anomaly_id}/review")
def review_anomaly(
    anomaly_id: int,
    payload: AnomalyReviewRequest,
    repo: SqlAlchemyAnalyticsRepository = Depends(get_analytics_repo),
) -> dict[str, Any]:
    updated = repo.update_anomaly_review(anomaly_id, payload.review_status)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Anomaly '{anomaly_id}' not found.")
    return updated


# ---------------------------------------------------------------------------
# Early Financial Warnings
# ---------------------------------------------------------------------------


@router.post("/warnings/{business_id}/evaluate")
def evaluate_warnings(
    business_id: str,
    service: FinancialIntelligenceService = Depends(get_service),
) -> dict[str, Any]:
    try:
        return service.evaluate_business_warnings(business_id)
    except ResourceNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/warnings/{business_id}")
def get_warnings(
    business_id: str,
    repo: SqlAlchemyAnalyticsRepository = Depends(get_analytics_repo),
    fin_repo: SqlAlchemyFinancialRepository = Depends(get_financial_repo),
) -> dict[str, Any]:
    if fin_repo.get_business(business_id) is None:
        raise HTTPException(status_code=404, detail=f"Business '{business_id}' not found.")
    rows = repo.list_warnings(business_id)
    return {"business_id": business_id, "count": len(rows), "warnings": rows}


@router.patch("/warnings/{warning_id}/acknowledge")
def acknowledge_warning(
    warning_id: int,
    payload: WarningAcknowledgeRequest,
    repo: SqlAlchemyAnalyticsRepository = Depends(get_analytics_repo),
) -> dict[str, Any]:
    updated = repo.acknowledge_warning(warning_id, payload.is_acknowledged)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Warning '{warning_id}' not found.")
    return updated


# ---------------------------------------------------------------------------
# Data Engineering Operations & Model Registry
# ---------------------------------------------------------------------------


@router.get("/pipeline-runs")
def list_pipeline_runs(
    limit: int = Query(default=50, ge=1, le=200),
    repo: SqlAlchemyAnalyticsRepository = Depends(get_analytics_repo),
) -> dict[str, Any]:
    runs = repo.list_pipeline_runs(limit=limit)
    return {"count": len(runs), "pipeline_runs": runs}


@router.get("/data-quality/batch/{batch_id}")
def get_quality_report_by_batch(
    batch_id: str,
    repo: SqlAlchemyAnalyticsRepository = Depends(get_analytics_repo),
) -> dict[str, Any]:
    report = repo.get_quality_report(batch_id)
    if report is None:
        raise HTTPException(status_code=404, detail=f"Pipeline batch '{batch_id}' not found.")
    return report


@router.get("/data-quality/{source_dataset}")
def get_latest_quality_report(
    source_dataset: str,
    repo: SqlAlchemyAnalyticsRepository = Depends(get_analytics_repo),
) -> dict[str, Any]:
    report = repo.get_latest_quality_report(source_dataset)
    if report is None:
        raise HTTPException(
            status_code=404, detail=f"No quality report found for dataset '{source_dataset}'."
        )
    return report


@router.get("/models")
def list_registered_models(
    repo: SqlAlchemyAnalyticsRepository = Depends(get_analytics_repo),
) -> dict[str, Any]:
    models_list = repo.list_models()
    return {"count": len(models_list), "models": models_list}


@router.get("/olist/sellers")
def list_top_olist_sellers(
    limit: int = Query(default=20, ge=1, le=100),
    repo: SqlAlchemyAnalyticsRepository = Depends(get_analytics_repo),
) -> dict[str, Any]:
    sellers = repo.list_top_olist_sellers(limit=limit)
    return {"count": len(sellers), "sellers": sellers}
