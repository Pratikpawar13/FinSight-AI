"""Leakage-free feature engineering for UCI Credit Default and LendingClub datasets."""

import numpy as np
import pandas as pd

SUB_GRADE_ORDER = [
    f"{grade}{num}"
    for grade in ["A", "B", "C", "D", "E", "F", "G"]
    for num in range(1, 6)
]
SUB_GRADE_MAP = {sg: idx + 1 for idx, sg in enumerate(SUB_GRADE_ORDER)}
GRADE_MAP = {g: idx + 1 for idx, g in enumerate(["A", "B", "C", "D", "E", "F", "G"])}


def build_uci_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer behavioral payment & utilization features for UCI Credit Default.

    All inputs represent historical 6-month billing/payment status prior to the
    target month ('default_next_month'). 'client_id' is retained only as an ID.
    """
    out = df.copy()
    bill_cols = [f"bill_amt{i}" for i in range(1, 7)]
    pay_amt_cols = [f"pay_amt{i}" for i in range(1, 7)]
    pay_status_cols = ["pay_0", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6"]

    limit_safe = out["limit_bal"].clip(lower=1).astype(float)

    out["avg_bill_amt"] = out[bill_cols].mean(axis=1)
    out["max_bill_amt"] = out[bill_cols].max(axis=1)
    out["avg_pay_amt"] = out[pay_amt_cols].mean(axis=1)
    out["total_pay_amt_6m"] = out[pay_amt_cols].sum(axis=1)

    out["utilization_m1"] = out["bill_amt1"] / limit_safe
    out["avg_utilization_6m"] = out["avg_bill_amt"] / limit_safe
    out["bill_trend_m1_vs_m6"] = out["bill_amt1"] - out["bill_amt6"]
    out["pay_trend_m1_vs_m6"] = out["pay_amt1"] - out["pay_amt6"]

    bill_pos = out["bill_amt1"].clip(lower=1).astype(float)
    out["pay_to_bill_ratio_m1"] = (out["pay_amt1"] / bill_pos).clip(upper=5.0)
    total_bill_pos = out[bill_cols].sum(axis=1).clip(lower=1).astype(float)
    out["total_pay_to_bill_ratio_6m"] = (out["total_pay_amt_6m"] / total_bill_pos).clip(upper=5.0)

    status_mat = out[pay_status_cols]
    out["max_delinquency_months"] = status_mat.clip(lower=0).max(axis=1)
    out["num_delayed_months"] = (status_mat > 0).sum(axis=1)
    out["recent_delay_flag"] = (out["pay_0"] > 0).astype(int)

    return out


def build_lending_club_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer strictly origination-time features for LendingClub 2014-2018 loans.

    Post-origination columns were already excluded in Phase 2; no future payment
    information is used. Missing indicators are added before model-time imputation.
    """
    out = df.copy()

    inc_safe = out["annual_inc"].clip(lower=1.0).astype(float)
    monthly_inc_safe = (inc_safe / 12.0).clip(lower=1.0)

    out["grade_ordinal"] = out["grade"].map(GRADE_MAP).fillna(4).astype(int)
    out["sub_grade_ordinal"] = out["sub_grade"].map(SUB_GRADE_MAP).fillna(18).astype(int)

    out["loan_to_income"] = (out["loan_amnt"] / inc_safe).clip(upper=10.0)
    out["installment_to_monthly_inc"] = (out["installment"] / monthly_inc_safe).clip(upper=2.0)
    out["revol_bal_to_income"] = (out["revol_bal"].fillna(0.0) / inc_safe).clip(upper=10.0)
    out["open_to_total_acc_ratio"] = np.where(
        out["total_acc"].fillna(0) > 0,
        out["open_acc"].fillna(0) / out["total_acc"].clip(lower=1),
        0.0,
    )

    out["emp_length_missing"] = out["emp_length_years"].isna().astype(int)
    out["dti_missing"] = out["dti"].isna().astype(int)
    out["revol_util_missing"] = out["revol_util"].isna().astype(int)

    # Cap extreme DTI outliers recorded in LendingClub (> 100%) for linear stability while preserving flag
    out["dti_clipped"] = out["dti"].clip(lower=0.0, upper=100.0)

    return out
