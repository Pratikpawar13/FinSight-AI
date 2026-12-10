"""API unit and live PostgreSQL+ML integration tests for Phase 5 /api/v1 endpoints."""

from fastapi.testclient import TestClient
from sqlalchemy import delete

from app.infrastructure.database import models
from app.infrastructure.database.session import get_session_factory
from app.main import create_app


def test_sample_template_download() -> None:
    client = TestClient(create_app())
    res = client.get("/api/v1/data/sample-template")
    assert res.status_code == 200
    assert "transaction_id,business_id" in res.text


def test_invalid_inputs_and_not_found_handling() -> None:
    client = TestClient(create_app())

    res_404 = client.get("/api/v1/financial-health/UNKNOWN_BIZ")
    assert res_404.status_code == 404

    res_422_horizon = client.post(
        "/api/v1/cashflow/forecast",
        json={"business_id": "SME001", "horizon_days": 15},
    )
    assert res_422_horizon.status_code == 422

    res_422_schema = client.post(
        "/api/v1/credit-risk/predict",
        json={"dataset_schema": "invalid", "features": {"a": 1}},
    )
    assert res_422_schema.status_code == 422

    res_400_empty_csv = client.post(
        "/api/v1/data/upload",
        files={"file": ("empty.csv", b"   ", "text/csv")},
    )
    assert res_400_empty_csv.status_code == 400


def test_live_end_to_end_business_health_forecast_and_alerts() -> None:
    client = TestClient(create_app())

    # 1. Businesses & Financial Health
    biz_res = client.get("/api/v1/businesses")
    assert biz_res.status_code == 200
    assert biz_res.json()["count"] >= 75

    health_res = client.get("/api/v1/financial-health/SME001")
    assert health_res.status_code == 200
    health = health_res.json()
    assert health["business_id"] == "SME001"
    assert len(health["daily_series"]) > 0
    assert "current_unified_balance" in health

    # 2. Cash Flow Forecast & Delayed Payment Scenario
    fc_res = client.post(
        "/api/v1/cashflow/forecast",
        json={"business_id": "SME001", "horizon_days": 30},
    )
    assert fc_res.status_code == 200
    fc = fc_res.json()
    assert len(fc["points"]) == 30

    scen_res = client.post(
        "/api/v1/cashflow/scenario",
        json={
            "business_id": "SME001",
            "horizon_days": 30,
            "delayed_customer_pct": 20.0,
            "delay_days": 15,
            "expense_increase_pct": 0.0,
        },
    )
    assert scen_res.status_code == 200
    scen = scen_res.json()
    assert len(scen["points"]) == 30
    assert "ending_balance_impact" in scen["summary"]

    # 3. Transactions, Categorization, Anomalies & Early Warnings
    txn_res = client.get("/api/v1/transactions/SME001?limit=10")
    assert txn_res.status_code == 200
    assert txn_res.json()["total"] > 0

    cat_res = client.post(
        "/api/v1/transactions/categorize",
        json={"descriptions": ["Office and premises rent", "Monthly employee salary"]},
    )
    assert cat_res.status_code == 200
    cats = [r["predicted_category"] for r in cat_res.json()["results"]]
    assert cats == ["Rent", "Payroll"]

    anom_res = client.post("/api/v1/anomalies/SME001/scan")
    assert anom_res.status_code == 200
    assert anom_res.json()["transactions_scanned"] > 0

    warn_res = client.post("/api/v1/warnings/SME001/evaluate")
    assert warn_res.status_code == 200
    assert "warnings" in warn_res.json()

    # 4. Credit Risk Prediction + Audit History (clean up test row afterward)
    pred_res = client.post(
        "/api/v1/credit-risk/predict",
        json={
            "dataset_schema": "lending_club",
            "analyst_notes": "pytest integration check",
            "features": {
                "loan_amnt": 12000.0,
                "term_months": 36,
                "int_rate": 13.5,
                "installment": 407.0,
                "grade": "C",
                "sub_grade": "C2",
                "emp_length_years": 4.0,
                "home_ownership": "RENT",
                "annual_inc": 62000.0,
                "verification_status": "Verified",
                "purpose": "debt_consolidation",
                "dti": 19.0,
                "delinq_2yrs": 0.0,
                "fico_mid": 692.0,
                "open_acc": 7.0,
                "pub_rec": 0.0,
                "revol_bal": 9500.0,
                "revol_util": 55.0,
                "total_acc": 14.0,
                "application_type": "Individual",
            },
        },
    )
    assert pred_res.status_code == 200
    pred = pred_res.json()
    assert 0.0 <= pred["probability_of_default"] <= 1.0
    assert len(pred["top_factors"]) == 5
    assert "human analyst review" in pred["decision_support_notice"].lower()

    with get_session_factory()() as db:
        db.execute(
            delete(models.CreditPredictionModel).where(
                models.CreditPredictionModel.prediction_id == pred["prediction_id"]
            )
        )
        db.commit()

    # 5. Pipeline Monitoring, Data Quality & Models
    runs_res = client.get("/api/v1/pipeline-runs")
    assert runs_res.status_code == 200
    assert runs_res.json()["count"] >= 4

    dq_res = client.get("/api/v1/data-quality/synthetic_sme")
    assert dq_res.status_code == 200
    assert dq_res.json()["source_dataset"] == "synthetic_sme"

    models_res = client.get("/api/v1/models")
    assert models_res.status_code == 200
    assert models_res.json()["count"] >= 5
