"""Leakage-free transaction anomaly feature engineering using expanding historical baselines."""

import numpy as np
import pandas as pd


def build_transaction_anomaly_features(transactions_df: pd.DataFrame) -> pd.DataFrame:
    """Build trailing/expanding per-(business, category) features for anomaly detection.

    Strictly uses prior transactions (shift(1)) per (business_id, category) so
    no future transaction amounts leak into a transaction's baseline.
    """
    df = transactions_df.copy()
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])
    df["amount"] = df["amount"].astype(float)
    df = df.sort_values(["business_id", "transaction_date", "transaction_id"]).reset_index(
        drop=True
    )

    df["log_amount"] = np.log1p(df["amount"])
    df["is_debit"] = (df["transaction_type"] == "Debit").astype(int)
    df["day_of_month"] = df["transaction_date"].dt.day
    df["day_of_week"] = df["transaction_date"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Expanding historical mean/std per (business_id, category) shifted by 1
    grp = df.groupby(["business_id", "category"])["amount"]
    prior_count = grp.cumcount()
    shifted_amt = grp.shift(1)
    prior_mean = (
        shifted_amt.groupby([df["business_id"], df["category"]])
        .expanding(min_periods=1)
        .mean()
        .reset_index(level=[0, 1], drop=True)
    )
    prior_std = (
        shifted_amt.groupby([df["business_id"], df["category"]])
        .expanding(min_periods=2)
        .std()
        .reset_index(level=[0, 1], drop=True)
    )

    # Fallback to business-level prior mean for first transaction in a category
    biz_shifted = df.groupby("business_id")["amount"].shift(1)
    biz_prior_mean = (
        biz_shifted.groupby(df["business_id"])
        .expanding(min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    baseline_mean = prior_mean.fillna(biz_prior_mean).fillna(df["amount"])
    baseline_std = prior_std.fillna(baseline_mean * 0.25).clip(lower=1.0)

    df["prior_cat_txn_count"] = prior_count
    df["prior_cat_mean_amount"] = baseline_mean
    df["amount_to_prior_mean_ratio"] = (df["amount"] / baseline_mean.clip(lower=1.0)).clip(
        upper=50.0
    )
    df["amount_zscore_prior"] = ((df["amount"] - baseline_mean) / baseline_std).clip(
        lower=-10.0, upper=20.0
    )

    # Prior counterparty frequency per business (detects unfamiliar counterparties)
    cp_prior_count = df.groupby(["business_id", "counterparty_id"]).cumcount()
    df["prior_counterparty_txn_count"] = cp_prior_count
    df["is_first_time_counterparty"] = (cp_prior_count == 0).astype(int)

    return df
