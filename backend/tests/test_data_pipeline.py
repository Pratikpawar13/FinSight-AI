"""Automated tests for ETL validation, cleaning, quarantine, and transformations."""

from datetime import date
from decimal import Decimal
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_pipeline.cleaning import (  # noqa: E402
    compute_row_hash,
    deduplicate_dataframe,
    parse_emp_length_years,
    parse_percentage_or_float,
    parse_term_months,
)
from data_pipeline.transformations import (  # noqa: E402
    build_olist_seller_aggregates,
    build_sme_daily_cashflow,
)
from data_pipeline.validation import (  # noqa: E402
    quarantine_mask,
    validate_required_columns,
)


def test_validate_required_columns_raises_on_missing() -> None:
    df = pd.DataFrame({"a": [1], "b": [2]})
    with pytest.raises(ValueError, match="missing columns"):
        validate_required_columns(df, ["a", "b", "c"], "test_ds")


def test_quarantine_mask_captures_invalid_rows_with_reasons() -> None:
    df = pd.DataFrame(
        {
            "transaction_id": ["T1", "T2", "T3"],
            "amount": [100.0, -50.0, 200.0],
        }
    )
    bucket = []
    valid = quarantine_mask(
        df,
        df["amount"] <= 0,
        reason="non_positive_amount",
        table_name="transactions",
        quarantine_bucket=bucket,
    )
    assert list(valid["transaction_id"]) == ["T1", "T3"]
    assert len(bucket) == 1
    assert bucket[0]["reason"] == "non_positive_amount"
    assert bucket[0]["payload"]["transaction_id"] == "T2"


def test_cleaning_parsers_and_deterministic_hashing() -> None:
    df = pd.DataFrame(
        {
            "id": ["A", "A", "B"],
            "val": ["10", "10", "20"],
        }
    )
    h = compute_row_hash(df, ["id", "val"])
    assert h.iloc[0] == h.iloc[1]
    assert h.iloc[0] != h.iloc[2]

    deduped, dups = deduplicate_dataframe(df, subset=["id"])
    assert dups == 1
    assert len(deduped) == 2

    pct = parse_percentage_or_float(pd.Series(["13.56%", " 8.2% ", None]))
    assert pct.iloc[0] == pytest.approx(13.56)
    assert pct.iloc[1] == pytest.approx(8.2)
    assert pd.isna(pct.iloc[2])

    emp = parse_emp_length_years(pd.Series(["< 1 year", "10+ years", "5 years"]))
    assert list(emp) == [0.0, 10.0, 5.0]

    term = parse_term_months(pd.Series([" 36 months", " 60 months"]))
    assert list(term) == [36, 60]


def test_build_sme_daily_cashflow_prevents_double_counting() -> None:
    biz = pd.DataFrame(
        [{"business_id": "SME001", "initial_cash_balance": 1000.0}]
    )
    txn = pd.DataFrame(
        [
            {
                "business_id": "SME001",
                "transaction_date": date(2025, 1, 1),
                "transaction_type": "Credit",
                "amount": 500.0,
            },
            {
                "business_id": "SME001",
                "transaction_date": date(2025, 1, 2),
                "transaction_type": "Debit",
                "amount": 200.0,
            },
        ]
    )
    rep = pd.DataFrame(
        [
            {
                "business_id": "SME001",
                "payment_date": date(2025, 1, 2),
                "amount_paid": 100.0,
            },
            {
                "business_id": "SME001",
                "payment_date": None,
                "amount_paid": 0.0,
            },
        ]
    )

    daily = build_sme_daily_cashflow(biz, txn, rep)
    assert len(daily) == 2

    day1 = daily.iloc[0]
    assert day1["operating_closing_balance"] == Decimal("1500.00")
    assert day1["unified_closing_balance"] == Decimal("1500.00")

    day2 = daily.iloc[1]
    assert day2["operating_outflow"] == Decimal("200.00")
    assert day2["loan_repayment_outflow"] == Decimal("100.00")
    assert day2["net_cash_flow"] == Decimal("-300.00")
    assert day2["operating_closing_balance"] == Decimal("1300.00")
    assert day2["unified_closing_balance"] == Decimal("1200.00")


def test_build_olist_seller_aggregates_avoids_review_duplication() -> None:
    orders = pd.DataFrame(
        [
            {
                "order_id": "O1",
                "order_status": "delivered",
                "purchase_date": date(2018, 1, 10),
                "delivered_customer_date": date(2018, 1, 20),
                "estimated_delivery_date": date(2018, 1, 15),
            }
        ]
    )
    items = pd.DataFrame(
        [
            {
                "order_id": "O1",
                "order_item_id": 1,
                "seller_id": "S1",
                "price": 120.0,
                "freight_value": 15.0,
            }
        ]
    )
    # Two reviews for the same order must NOT double-count total_gmv
    reviews = pd.DataFrame(
        [
            {"order_id": "O1", "review_score": 4},
            {"order_id": "O1", "review_score": 2},
        ]
    )
    sellers = pd.DataFrame(
        [{"seller_id": "S1", "seller_city": "sao paulo", "seller_state": "SP"}]
    )

    summary, monthly = build_olist_seller_aggregates(orders, items, reviews, sellers)
    assert len(summary) == 1
    assert summary.iloc[0]["total_gmv"] == Decimal("120.00")
    assert summary.iloc[0]["avg_review_score"] == pytest.approx(3.0)
    assert summary.iloc[0]["late_delivery_rate"] == pytest.approx(1.0)
    assert len(monthly) == 1
    assert monthly.iloc[0]["year_month"] == "2018-01"
