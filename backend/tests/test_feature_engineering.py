"""Automated tests verifying Phase 3 feature engineering and anti-leakage guarantees."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.anomaly_detection.features import build_transaction_anomaly_features  # noqa: E402
from ml.cashflow.features import (  # noqa: E402
    build_dense_sme_daily_calendar,
    build_sme_daily_forecast_features,
    build_sme_weekly_forecast_features,
)
from ml.common.olist_features import build_olist_seller_features  # noqa: E402
from ml.credit_risk.features import (  # noqa: E402
    build_lending_club_features,
    build_uci_features,
)
from ml.transaction_classification.features import (  # noqa: E402
    prepare_transaction_text_dataset,
)


def test_uci_feature_engineering_no_infinities() -> None:
    df = pd.DataFrame(
        [
            {
                "client_id": 1,
                "limit_bal": 100000,
                "sex": 2,
                "education": 2,
                "marriage": 1,
                "age": 30,
                "pay_0": 2,
                "pay_2": 0,
                "pay_3": -1,
                "pay_4": 0,
                "pay_5": 0,
                "pay_6": 0,
                "bill_amt1": 50000,
                "bill_amt2": 40000,
                "bill_amt3": 30000,
                "bill_amt4": 20000,
                "bill_amt5": 10000,
                "bill_amt6": 5000,
                "pay_amt1": 2500,
                "pay_amt2": 2000,
                "pay_amt3": 1500,
                "pay_amt4": 1000,
                "pay_amt5": 500,
                "pay_amt6": 500,
                "default_next_month": 1,
            }
        ]
    )
    out = build_uci_features(df)
    assert out.loc[0, "utilization_m1"] == pytest.approx(0.5)
    assert out.loc[0, "max_delinquency_months"] == 2
    assert out.loc[0, "num_delayed_months"] == 1
    assert out.loc[0, "recent_delay_flag"] == 1
    assert not np.isinf(out.select_dtypes(include=[np.number]).to_numpy()).any()


def test_lending_club_features_no_leakage_columns() -> None:
    df = pd.DataFrame(
        [
            {
                "loan_id": "L1",
                "issue_date": "2016-05-01",
                "issue_year": 2016,
                "loan_amnt": 12000.0,
                "term_months": 36,
                "int_rate": 12.5,
                "installment": 400.0,
                "grade": "B",
                "sub_grade": "B3",
                "emp_length_years": None,
                "home_ownership": "RENT",
                "annual_inc": 60000.0,
                "verification_status": "Verified",
                "purpose": "debt_consolidation",
                "addr_state": "CA",
                "dti": 18.0,
                "delinq_2yrs": 0.0,
                "fico_mid": 702.0,
                "open_acc": 5.0,
                "pub_rec": 0.0,
                "revol_bal": 6000.0,
                "revol_util": 45.0,
                "total_acc": 10.0,
                "application_type": "Individual",
                "loan_status": "Fully Paid",
                "is_default": 0,
            }
        ]
    )
    out = build_lending_club_features(df)
    assert out.loc[0, "loan_to_income"] == pytest.approx(0.2)
    assert out.loc[0, "emp_length_missing"] == 1
    assert out.loc[0, "grade_ordinal"] == 2
    assert out.loc[0, "sub_grade_ordinal"] == 8
    for forbidden in ["total_pymnt", "out_prncp", "recoveries", "last_fico_range_high"]:
        assert forbidden not in out.columns


def test_sme_cashflow_features_strictly_backward_looking_and_no_scenario() -> None:
    biz = pd.DataFrame(
        [{"business_id": "SME001", "initial_cash_balance": 1000.0, "industry": "Retail", "scenario": "Healthy"}]
    )
    dcf = pd.DataFrame(
        [
            {
                "business_id": "SME001",
                "flow_date": "2024-01-01",
                "operating_inflow": 500.0,
                "operating_outflow": 100.0,
                "loan_repayment_outflow": 0.0,
                "net_cash_flow": 400.0,
                "operating_closing_balance": 1400.0,
                "unified_closing_balance": 1400.0,
            },
            {
                "business_id": "SME001",
                "flow_date": "2024-01-03",
                "operating_inflow": 0.0,
                "operating_outflow": 200.0,
                "loan_repayment_outflow": 50.0,
                "net_cash_flow": -250.0,
                "operating_closing_balance": 1200.0,
                "unified_closing_balance": 1150.0,
            },
        ]
    )
    inv = pd.DataFrame(
        [
            {
                "invoice_id": "INV1",
                "business_id": "SME001",
                "invoice_date": "2024-01-02",
                "due_date": "2024-01-05",
                "invoice_amount": 300.0,
                "payment_status": "Unpaid",
                "actual_payment_date": None,
            }
        ]
    )
    loans = pd.DataFrame([{"business_id": "SME001", "emi_amount": 50.0}])

    dense = build_dense_sme_daily_calendar(
        biz, dcf, start_date="2024-01-01", end_date="2024-01-04"
    )
    assert len(dense) == 4
    # Day 2 (2024-01-02) had no events -> carries forward balance 1400.0
    assert dense.loc[1, "unified_closing_balance"] == pytest.approx(1400.0)

    feat = build_sme_daily_forecast_features(dense, inv, loans)
    assert "scenario" not in feat.columns
    # On 2024-01-02 (invoice_date), open_receivables_prev must STILL be 0 (strictly <= t-1)
    assert feat.loc[1, "open_receivables_prev"] == pytest.approx(0.0)
    # On 2024-01-03, open_receivables_prev sees the 300.0 invoice issued on 2024-01-02
    assert feat.loc[2, "open_receivables_prev"] == pytest.approx(300.0)
    # lag_1 on 2024-01-02 reflects 2024-01-01 inflow (500.0), not day 2's own inflow
    assert feat.loc[1, "operating_inflow_lag_1"] == pytest.approx(500.0)

    weekly = build_sme_weekly_forecast_features(dense)
    assert len(weekly) == 1
    assert weekly.loc[0, "net_cash_flow"] == pytest.approx(150.0)


def test_anomaly_features_use_only_prior_history() -> None:
    txn = pd.DataFrame(
        [
            {
                "transaction_id": "T1",
                "business_id": "SME001",
                "transaction_date": "2024-01-01",
                "description": "Supplier settlement",
                "transaction_type": "Debit",
                "category": "Supplier Payment",
                "amount": 100.0,
                "payment_method": "NEFT",
                "counterparty_id": "V1",
            },
            {
                "transaction_id": "T2",
                "business_id": "SME001",
                "transaction_date": "2024-01-10",
                "description": "Supplier settlement",
                "transaction_type": "Debit",
                "category": "Supplier Payment",
                "amount": 1000.0,
                "payment_method": "NEFT",
                "counterparty_id": "V2",
            },
        ]
    )
    out = build_transaction_anomaly_features(txn)
    # T1 cannot see T2's 1000.0 amount
    assert out.loc[0, "prior_cat_mean_amount"] == pytest.approx(100.0)
    assert out.loc[1, "prior_cat_mean_amount"] == pytest.approx(100.0)
    assert out.loc[1, "amount_to_prior_mean_ratio"] == pytest.approx(10.0)
    assert out.loc[1, "is_first_time_counterparty"] == 1


def test_text_split_and_olist_seller_features() -> None:
    txn = pd.DataFrame(
        [
            {
                "transaction_id": "T1",
                "business_id": "SME001",
                "transaction_date": "2025-12-31",
                "description": " Office Rent ",
                "transaction_type": "Debit",
                "amount": 50000.0,
                "payment_method": "NEFT",
                "category": "Rent",
            },
            {
                "transaction_id": "T2",
                "business_id": "SME001",
                "transaction_date": "2026-01-05",
                "description": " Office Rent ",
                "transaction_type": "Debit",
                "amount": 50000.0,
                "payment_method": "NEFT",
                "category": "Rent",
            },
        ]
    )
    txt = prepare_transaction_text_dataset(txn)
    assert list(txt["split"]) == ["train", "test"]
    assert txt.loc[0, "description_clean"] == "office rent"

    sellers = pd.DataFrame(
        [
            {
                "seller_id": "S1",
                "total_orders": 10,
                "delivered_orders": 9,
                "total_gmv": 1000.0,
                "total_freight": 100.0,
                "first_order_date": "2018-01-01",
                "last_order_date": "2018-03-02",
            }
        ]
    )
    ol = build_olist_seller_features(sellers)
    assert ol.loc[0, "avg_order_value"] == pytest.approx(100.0)
    assert ol.loc[0, "freight_to_gmv_ratio"] == pytest.approx(0.1)
    assert ol.loc[0, "delivery_completion_rate"] == pytest.approx(0.9)
