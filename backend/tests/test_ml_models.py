"""Automated tests for Phase 4 ML inference, SHAP explanations, scenarios, and warning rules."""

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.anomaly_detection.features import build_transaction_anomaly_features  # noqa: E402
from ml.anomaly_detection.train import score_transactions_anomalies  # noqa: E402
from ml.cashflow.predict import (  # noqa: E402
    forecast_business_cashflow,
    load_cashflow_artifact,
    simulate_payment_delay_scenario,
)
from ml.credit_risk.predict import (  # noqa: E402
    classify_risk_band,
    load_credit_risk_artifact,
    predict_credit_risk_from_artifact,
)
from ml.early_warning.rules import evaluate_business_warnings  # noqa: E402
from ml.transaction_classification.train import predict_transaction_category  # noqa: E402


def test_uci_credit_risk_inference_and_shap() -> None:
    artifact = load_credit_risk_artifact("uci_credit_default")
    sample = {
        "limit_bal": 50000,
        "sex": 2,
        "education": 2,
        "marriage": 1,
        "age": 32,
        "pay_0": 2,
        "pay_2": 2,
        "pay_3": 0,
        "pay_4": 0,
        "pay_5": 0,
        "pay_6": 0,
        "bill_amt1": 45000,
        "bill_amt2": 44000,
        "bill_amt3": 42000,
        "bill_amt4": 40000,
        "bill_amt5": 38000,
        "bill_amt6": 36000,
        "pay_amt1": 0,
        "pay_amt2": 1000,
        "pay_amt3": 1000,
        "pay_amt4": 1000,
        "pay_amt5": 1000,
        "pay_amt6": 1000,
    }
    res = predict_credit_risk_from_artifact(artifact, sample, top_k=5)
    assert 0.0 <= res["probability_of_default"] <= 1.0
    assert res["risk_band"] in {"Low", "Moderate", "High", "Critical"}
    assert len(res["top_factors"]) == 5


def test_lending_club_credit_risk_inference_and_shap() -> None:
    artifact = load_credit_risk_artifact("lending_club")
    sample = {
        "loan_amnt": 15000.0,
        "term_months": 36,
        "int_rate": 14.5,
        "installment": 516.0,
        "grade": "C",
        "sub_grade": "C3",
        "emp_length_years": 5.0,
        "home_ownership": "RENT",
        "annual_inc": 55000.0,
        "verification_status": "Verified",
        "purpose": "debt_consolidation",
        "dti": 21.5,
        "delinq_2yrs": 0.0,
        "fico_mid": 685.0,
        "open_acc": 8.0,
        "pub_rec": 0.0,
        "revol_bal": 12000.0,
        "revol_util": 62.0,
        "total_acc": 15.0,
        "application_type": "Individual",
    }
    res = predict_credit_risk_from_artifact(artifact, sample, top_k=5)
    assert 0.0 <= res["probability_of_default"] <= 1.0
    assert classify_risk_band(0.05) == "Low"
    assert classify_risk_band(0.60) == "Critical"
    assert len(res["top_factors"]) == 5


def test_cashflow_forecast_and_delayed_payment_scenario() -> None:
    artifact = load_cashflow_artifact()
    daily_df = pd.read_parquet(
        PROJECT_ROOT / "data" / "processed" / "synthetic_sme" / "sme_daily_features.parquet"
    )
    sme1 = daily_df[daily_df["business_id"] == "SME001"].tail(60)
    fc = forecast_business_cashflow(
        artifact=artifact,
        history_df=sme1,
        horizon_days=30,
        industry=str(sme1["industry"].iloc[-1]),
        emi_amount=float(sme1["emi_amount"].iloc[-1]),
    )
    assert len(fc) == 30
    assert fc[0]["lower_bound"] <= fc[0]["predicted_balance"] <= fc[0]["upper_bound"]

    opening_bal = float(sme1["unified_closing_balance"].iloc[-1])
    scen = simulate_payment_delay_scenario(
        baseline_forecast=fc,
        opening_balance=opening_bal,
        delayed_customer_pct=20.0,
        delay_days=15,
    )
    assert len(scen["points"]) == 30
    assert scen["summary"]["deferred_inflow_beyond_horizon"] >= 0.0
    assert scen["summary"]["ending_balance_impact"] <= 0.01


def test_transaction_classifier_and_anomaly_scorer() -> None:
    cat = predict_transaction_category("Office and premises rent")
    assert cat == "Rent"

    txn = pd.DataFrame(
        [
            {
                "transaction_id": f"T{i}",
                "business_id": "SME001",
                "transaction_date": f"2026-01-{i + 1:02d}",
                "description": "Raw materials and supplier settlement",
                "transaction_type": "Debit",
                "category": "Supplier Payment",
                "amount": 50000.0 if i < 5 else 2500000.0,
                "payment_method": "NEFT",
                "counterparty_id": "V1" if i < 5 else "V_NEW",
            }
            for i in range(6)
        ]
    )
    feat = build_transaction_anomaly_features(txn)
    scored = score_transactions_anomalies(feat)
    assert bool(scored.iloc[-1]["is_anomaly"]) is True
    assert "not confirmed fraud" in scored.iloc[-1]["reason_summary"]


def test_early_warning_rules_detect_multiple_stress_signals() -> None:
    warnings_list = evaluate_business_warnings(
        current_balance=25000.0,
        predicted_30d_min_balance=-10000.0,
        recent_30d_revenue=100000.0,
        prior_30d_revenue=150000.0,
        recent_30d_expenses=130000.0,
        prior_30d_expenses=100000.0,
        upcoming_30d_emi=35000.0,
        avg_invoice_delay_days=22.0,
        overdue_receivables=80000.0,
        total_open_receivables=100000.0,
        recent_anomaly_count=3,
    )
    types = {w["warning_type"] for w in warnings_list}
    assert "PROJECTED_LIQUIDITY_SHORTAGE" in types
    assert "UPCOMING_REPAYMENT_PRESSURE" in types
    assert "DECLINING_REVENUE" in types
    assert "RISING_EXPENSES" in types
    assert "DELAYED_CUSTOMER_PAYMENTS" in types
    assert "UNUSUAL_TRANSACTION_ACTIVITY" in types
