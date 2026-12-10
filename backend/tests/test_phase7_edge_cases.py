"""Phase 7 edge-case, failure-mode, incremental CSV upload, and resilience tests."""

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import delete

from app.infrastructure.database import models
from app.infrastructure.database.session import get_session_factory
from app.infrastructure.ml_models import adapters
from app.main import create_app


def test_empty_business_edge_cases_and_duplicate_conflict() -> None:
    client = TestClient(create_app())
    biz_id = "TEST_P7_EMPTY"

    # Cleanup pre-existing leftover if any
    with get_session_factory()() as db:
        db.execute(delete(models.BusinessModel).where(models.BusinessModel.business_id == biz_id))
        db.commit()

    try:
        create_payload = {
            "business_id": biz_id,
            "business_name": "Phase 7 Test Empty SME",
            "industry": "Retail",
            "business_location": "Pune, Maharashtra",
            "business_start_date": "2026-01-01",
            "initial_cash_balance": 250000.0,
        }
        res_create = client.post("/api/v1/businesses", json=create_payload)
        assert res_create.status_code == 201

        # Duplicate creation -> 409 Conflict
        res_dup = client.post("/api/v1/businesses", json=create_payload)
        assert res_dup.status_code == 409

        # Financial health on business with 0 transactions -> 200 with initial balance
        res_health = client.get(f"/api/v1/financial-health/{biz_id}")
        assert res_health.status_code == 200
        assert res_health.json()["current_unified_balance"] == 250000.0
        assert res_health.json()["daily_series"] == []

        # Cash flow forecast with 0 historical records -> 400 (not 500!)
        res_fc = client.post(
            "/api/v1/cashflow/forecast",
            json={"business_id": biz_id, "horizon_days": 30},
        )
        assert res_fc.status_code == 400

        # Anomaly scan with 0 transactions -> 200 with 0 scanned
        res_anom = client.post(f"/api/v1/anomalies/{biz_id}/scan")
        assert res_anom.status_code == 200
        assert res_anom.json()["transactions_scanned"] == 0

        # Early warning evaluation with 0 transactions -> 200 cleanly
        res_warn = client.post(f"/api/v1/warnings/{biz_id}/evaluate")
        assert res_warn.status_code == 200
        assert res_warn.json()["warning_count"] == 0
    finally:
        with get_session_factory()() as db:
            db.execute(delete(models.BusinessModel).where(models.BusinessModel.business_id == biz_id))
            db.commit()


def test_incremental_csv_upload_quarantine_and_idempotency() -> None:
    client = TestClient(create_app())
    biz_id = "TEST_P7_CSV"
    batch_ids: list[str] = []

    with get_session_factory()() as db:
        db.execute(delete(models.BusinessModel).where(models.BusinessModel.business_id == biz_id))
        db.commit()

    try:
        client.post(
            "/api/v1/businesses",
            json={
                "business_id": biz_id,
                "business_name": "Phase 7 CSV Upload SME",
                "industry": "Wholesale",
                "business_location": "Mumbai, Maharashtra",
                "business_start_date": "2026-01-01",
                "initial_cash_balance": 100000.0,
            },
        )

        # 1. Missing required columns -> 400
        bad_cols_csv = b"transaction_id,amount\nT1,100\n"
        res_bad_cols = client.post(
            "/api/v1/data/upload",
            files={"file": ("bad_cols.csv", bad_cols_csv, "text/csv")},
        )
        assert res_bad_cols.status_code == 400

        # 2. Header-only CSV -> 400
        header_only = (
            b"transaction_id,business_id,transaction_date,description,transaction_type,"
            b"category,amount,payment_method,counterparty_id,balance_after_transaction\n"
        )
        res_empty_rows = client.post(
            "/api/v1/data/upload",
            files={"file": ("empty_rows.csv", header_only, "text/csv")},
        )
        assert res_empty_rows.status_code == 400

        # 3. Mixed valid + invalid negative amount CSV
        mixed_csv = (
            "transaction_id,business_id,transaction_date,description,transaction_type,"
            "category,amount,payment_method,counterparty_id,balance_after_transaction\n"
            f"TXN_P7_1,{biz_id},2026-02-01,Customer payment for INV1,Credit,Sales Revenue,50000.00,NEFT,CUST1,150000.00\n"
            f"TXN_P7_BAD,{biz_id},2026-02-02,Invalid negative row,Debit,Rent,-200.00,NEFT,VEND1,149800.00\n"
        ).encode("utf-8")

        res_up1 = client.post(
            "/api/v1/data/upload",
            data={"business_id": biz_id},
            files={"file": ("mixed.csv", mixed_csv, "text/csv")},
        )
        assert res_up1.status_code == 200
        body1 = res_up1.json()
        batch_ids.append(body1["batch_id"])
        assert body1["records_received"] == 2
        assert body1["records_processed"] == 1
        assert body1["records_rejected"] == 1

        # Verify daily cashflow updated for TEST_P7_CSV
        res_h = client.get(f"/api/v1/financial-health/{biz_id}")
        assert res_h.status_code == 200
        assert res_h.json()["current_unified_balance"] == 150000.0

        # Verify quality report & quarantine sample accessible via API
        res_qr = client.get(f"/api/v1/data-quality/batch/{body1['batch_id']}")
        assert res_qr.status_code == 200
        assert len(res_qr.json()["quarantine_sample"]) == 1

        # 4. Re-upload exact same valid row -> 0 inserted, 1 skipped duplicate
        valid_only_csv = (
            "transaction_id,business_id,transaction_date,description,transaction_type,"
            "category,amount,payment_method,counterparty_id,balance_after_transaction\n"
            f"TXN_P7_1,{biz_id},2026-02-01,Customer payment for INV1,Credit,Sales Revenue,50000.00,NEFT,CUST1,150000.00\n"
        ).encode("utf-8")
        res_up2 = client.post(
            "/api/v1/data/upload",
            data={"business_id": biz_id},
            files={"file": ("reupload.csv", valid_only_csv, "text/csv")},
        )
        assert res_up2.status_code == 200
        body2 = res_up2.json()
        batch_ids.append(body2["batch_id"])
        assert body2["records_processed"] == 0
        assert body2["records_skipped_duplicate"] == 1
    finally:
        with get_session_factory()() as db:
            db.execute(delete(models.BusinessModel).where(models.BusinessModel.business_id == biz_id))
            if batch_ids:
                db.execute(
                    delete(models.PipelineRunModel).where(
                        models.PipelineRunModel.batch_id.in_(batch_ids)
                    )
                )
            # Also clean any failed upload_txn runs generated by the negative tests above
            db.execute(
                delete(models.PipelineRunModel).where(
                    models.PipelineRunModel.source_dataset == "csv_upload_transactions",
                    models.PipelineRunModel.status == "failed",
                )
            )
            db.commit()


def test_model_loading_error_returns_503(monkeypatch: pytest.MonkeyPatch) -> None:
    client = TestClient(create_app())

    def _raise_missing(*args, **kwargs):
        raise adapters.ModelArtifactError("Model artifact not found at: test_missing.joblib")

    monkeypatch.setattr(adapters._load_joblib_safe, "__call__", _raise_missing, raising=False)
    monkeypatch.setattr(
        "app.infrastructure.ml_models.adapters.get_txn_classifier_artifact",
        _raise_missing,
    )
    monkeypatch.setattr(
        "app.infrastructure.ml_models.adapters.get_credit_risk_artifact",
        _raise_missing,
    )
    monkeypatch.setattr(
        "app.infrastructure.ml_models.adapters.get_cashflow_artifact",
        _raise_missing,
    )

    r1 = client.post("/api/v1/transactions/categorize", json={"descriptions": ["Rent"]})
    assert r1.status_code == 503

    r2 = client.post(
        "/api/v1/cashflow/forecast",
        json={"business_id": "SME001", "horizon_days": 7},
    )
    assert r2.status_code == 503

    r3 = client.post(
        "/api/v1/credit-risk/predict",
        json={"dataset_schema": "uci_credit_default", "features": {"limit_bal": 50000}},
    )
    assert r3.status_code == 503


def test_uci_prediction_and_human_feedback_routes() -> None:
    client = TestClient(create_app())

    # UCI Credit Risk predict -> verify audit row -> delete afterward
    uci_payload = {
        "dataset_schema": "uci_credit_default",
        "analyst_notes": "Phase 7 UCI test",
        "features": {
            "limit_bal": 80000,
            "sex": 2,
            "education": 2,
            "marriage": 1,
            "age": 34,
            "pay_0": 1,
            "pay_2": 0,
            "pay_3": 0,
            "pay_4": 0,
            "pay_5": 0,
            "pay_6": 0,
            "bill_amt1": 42000,
            "bill_amt2": 40000,
            "bill_amt3": 38000,
            "bill_amt4": 35000,
            "bill_amt5": 32000,
            "bill_amt6": 30000,
            "pay_amt1": 2000,
            "pay_amt2": 2000,
            "pay_amt3": 2000,
            "pay_amt4": 2000,
            "pay_amt5": 2000,
            "pay_amt6": 2000,
        },
    }
    res_uci = client.post("/api/v1/credit-risk/predict", json=uci_payload)
    assert res_uci.status_code == 200
    pred_id = res_uci.json()["prediction_id"]

    try:
        hist = client.get("/api/v1/credit-risk/history?limit=5")
        assert hist.status_code == 200
        assert any(p["prediction_id"] == pred_id for p in hist.json()["predictions"])
    finally:
        with get_session_factory()() as db:
            db.execute(
                delete(models.CreditPredictionModel).where(
                    models.CreditPredictionModel.prediction_id == pred_id
                )
            )
            db.commit()

    # Check human-in-the-loop anomaly review and warning acknowledge on SME001
    anoms = client.get("/api/v1/anomalies/SME001").json()["anomalies"]
    if anoms:
        aid = anoms[0]["anomaly_id"]
        orig_status = anoms[0]["review_status"]
        r_rev = client.patch(
            f"/api/v1/anomalies/{aid}/review", json={"review_status": "legitimate"}
        )
        assert r_rev.status_code == 200
        assert r_rev.json()["review_status"] == "legitimate"
        client.patch(
            f"/api/v1/anomalies/{aid}/review", json={"review_status": orig_status}
        )

    warns = client.get("/api/v1/warnings/SME001").json()["warnings"]
    if warns:
        wid = warns[0]["warning_id"]
        orig_ack = warns[0]["is_acknowledged"]
        r_ack = client.patch(
            f"/api/v1/warnings/{wid}/acknowledge", json={"is_acknowledged": not orig_ack}
        )
        assert r_ack.status_code == 200
        assert r_ack.json()["is_acknowledged"] is (not orig_ack)
        client.patch(
            f"/api/v1/warnings/{wid}/acknowledge", json={"is_acknowledged": orig_ack}
        )

    # Check Olist sellers endpoint
    ol = client.get("/api/v1/olist/sellers?limit=5")
    assert ol.status_code == 200
    assert ol.json()["count"] == 5
