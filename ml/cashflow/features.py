"""Chronological, leakage-free time-series feature engineering for SME cash flow."""

import numpy as np
import pandas as pd


def build_dense_sme_daily_calendar(
    businesses_df: pd.DataFrame,
    daily_cashflow_df: pd.DataFrame,
    start_date: str = "2024-01-01",
    end_date: str = "2026-12-31",
) -> pd.DataFrame:
    """Expand sparse event dates onto a complete daily calendar for all 75 SMEs.

    Non-event days receive 0.0 inflows/outflows and carry forward the prior closing
    balance, ensuring lag_1/lag_7/lag_30 represent true calendar days.
    """
    calendar = pd.date_range(start=start_date, end=end_date, freq="D")
    biz_ids = sorted(businesses_df["business_id"].unique())
    grid = pd.MultiIndex.from_product(
        [biz_ids, calendar], names=["business_id", "flow_date"]
    ).to_frame(index=False)

    dcf = daily_cashflow_df.copy()
    dcf["flow_date"] = pd.to_datetime(dcf["flow_date"])
    for col in [
        "operating_inflow",
        "operating_outflow",
        "loan_repayment_outflow",
        "net_cash_flow",
        "operating_closing_balance",
        "unified_closing_balance",
    ]:
        dcf[col] = dcf[col].astype(float)

    dcf = dcf[(dcf["flow_date"] >= start_date) & (dcf["flow_date"] <= end_date)]
    merged = grid.merge(dcf, on=["business_id", "flow_date"], how="left")
    merged = merged.merge(
        businesses_df[["business_id", "initial_cash_balance", "industry"]],
        on="business_id",
        how="left",
    )
    merged["initial_cash_balance"] = merged["initial_cash_balance"].astype(float)

    for col in [
        "operating_inflow",
        "operating_outflow",
        "loan_repayment_outflow",
        "net_cash_flow",
    ]:
        merged[col] = merged[col].fillna(0.0)

    merged = merged.sort_values(["business_id", "flow_date"]).reset_index(drop=True)
    merged["operating_net"] = merged["operating_inflow"] - merged["operating_outflow"]
    merged["operating_closing_balance"] = (
        merged["initial_cash_balance"]
        + merged.groupby("business_id")["operating_net"].cumsum()
    )
    merged["unified_closing_balance"] = (
        merged["initial_cash_balance"]
        + merged.groupby("business_id")["net_cash_flow"].cumsum()
    )
    merged["total_outflow"] = (
        merged["operating_outflow"] + merged["loan_repayment_outflow"]
    )
    return merged.drop(columns=["operating_net", "initial_cash_balance"])


def _compute_daily_open_receivables(
    dense_df: pd.DataFrame,
    invoices_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute open and overdue receivables visible at start of day t (strictly <= t-1)."""
    inv = invoices_df.copy()
    inv["invoice_date"] = pd.to_datetime(inv["invoice_date"])
    inv["due_date"] = pd.to_datetime(inv["due_date"])
    inv["actual_payment_date"] = pd.to_datetime(inv["actual_payment_date"])
    inv["invoice_amount"] = inv["invoice_amount"].astype(float)

    # Vectorized daily event deltas per business: +amount on invoice_date, -amount on payment_date
    issued = (
        inv.groupby(["business_id", "invoice_date"], as_index=False)["invoice_amount"]
        .sum()
        .rename(columns={"invoice_date": "flow_date", "invoice_amount": "issued_amt"})
    )
    paid = (
        inv[inv["actual_payment_date"].notna()]
        .groupby(["business_id", "actual_payment_date"], as_index=False)["invoice_amount"]
        .sum()
        .rename(columns={"actual_payment_date": "flow_date", "invoice_amount": "paid_amt"})
    )
    due = (
        inv.groupby(["business_id", "due_date"], as_index=False)["invoice_amount"]
        .sum()
        .rename(columns={"due_date": "flow_date", "invoice_amount": "due_amt"})
    )

    out = dense_df[["business_id", "flow_date"]].merge(
        issued, on=["business_id", "flow_date"], how="left"
    )
    out = out.merge(paid, on=["business_id", "flow_date"], how="left")
    out = out.merge(due, on=["business_id", "flow_date"], how="left")
    out[["issued_amt", "paid_amt", "due_amt"]] = out[
        ["issued_amt", "paid_amt", "due_amt"]
    ].fillna(0.0)

    out = out.sort_values(["business_id", "flow_date"]).reset_index(drop=True)
    cum_issued = out.groupby("business_id")["issued_amt"].cumsum()
    cum_paid = out.groupby("business_id")["paid_amt"].cumsum()
    cum_due = out.groupby("business_id")["due_amt"].cumsum()

    # Shift by 1 day so day t only observes receivables known prior to day t
    out["open_receivables_prev"] = (
        (cum_issued - cum_paid).groupby(out["business_id"]).shift(1).fillna(0.0).clip(lower=0.0)
    )
    out["overdue_receivables_prev"] = (
        (cum_due - cum_paid).groupby(out["business_id"]).shift(1).fillna(0.0).clip(lower=0.0)
    )
    return out[["business_id", "flow_date", "open_receivables_prev", "overdue_receivables_prev"]]


def build_sme_daily_forecast_features(
    dense_df: pd.DataFrame,
    invoices_df: pd.DataFrame,
    loans_df: pd.DataFrame,
) -> pd.DataFrame:
    """Create strictly backward-looking daily features for cash flow forecasting.

    Important: 'scenario' from businesses.csv is intentionally NOT included to avoid
    target leakage. Every lag/rolling feature uses shift(1) relative to flow_date.
    """
    df = dense_df.sort_values(["business_id", "flow_date"]).reset_index(drop=True).copy()

    # Attach known loan EMI obligation (fixed contractual schedule known at loan origination)
    df = df.merge(
        loans_df[["business_id", "emi_amount"]],
        on="business_id",
        how="left",
    )
    df["emi_amount"] = df["emi_amount"].fillna(0.0).astype(float)

    # Receivables known before start of day t
    rec_df = _compute_daily_open_receivables(df, invoices_df)
    df = df.merge(rec_df, on=["business_id", "flow_date"], how="left")

    # Calendar signals
    dt = df["flow_date"]
    df["day_of_week"] = dt.dt.dayofweek
    df["day_of_month"] = dt.dt.day
    df["month"] = dt.dt.month
    df["is_month_end"] = dt.dt.is_month_end.astype(int)
    df["sin_month"] = np.sin(2 * np.pi * df["month"] / 12.0)
    df["cos_month"] = np.cos(2 * np.pi * df["month"] / 12.0)

    g = df.groupby("business_id", group_keys=False)
    df["prev_unified_balance"] = g["unified_closing_balance"].shift(1)

    for target_col in ["operating_inflow", "total_outflow", "net_cash_flow"]:
        for lag in [1, 7, 14, 30]:
            df[f"{target_col}_lag_{lag}"] = g[target_col].shift(lag)
        shifted = g[target_col].shift(1)
        for win in [7, 30]:
            df[f"{target_col}_roll_mean_{win}"] = (
                shifted.groupby(df["business_id"]).rolling(win, min_periods=1).mean().reset_index(level=0, drop=True)
            )
            df[f"{target_col}_roll_std_{win}"] = (
                shifted.groupby(df["business_id"])
                .rolling(win, min_periods=2)
                .std()
                .fillna(0.0)
                .reset_index(level=0, drop=True)
            )

    return df


def build_sme_weekly_forecast_features(daily_dense_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate dense daily flows into weekly totals with strictly past lags (shift 1+)."""
    df = daily_dense_df.copy()
    df["week_start"] = df["flow_date"] - pd.to_timedelta(df["flow_date"].dt.dayofweek, unit="D")

    weekly = (
        df.sort_values(["business_id", "flow_date"])
        .groupby(["business_id", "industry", "week_start"], as_index=False)
        .agg(
            operating_inflow=("operating_inflow", "sum"),
            operating_outflow=("operating_outflow", "sum"),
            loan_repayment_outflow=("loan_repayment_outflow", "sum"),
            total_outflow=("total_outflow", "sum"),
            net_cash_flow=("net_cash_flow", "sum"),
            unified_closing_balance=("unified_closing_balance", "last"),
        )
        .sort_values(["business_id", "week_start"])
        .reset_index(drop=True)
    )

    g = weekly.groupby("business_id", group_keys=False)
    weekly["prev_week_balance"] = g["unified_closing_balance"].shift(1)
    weekly["week_of_year"] = weekly["week_start"].dt.isocalendar().week.astype(int)
    weekly["month"] = weekly["week_start"].dt.month

    for col in ["operating_inflow", "total_outflow", "net_cash_flow"]:
        for lag in [1, 2, 4, 8, 12]:
            weekly[f"{col}_lag_{lag}"] = g[col].shift(lag)
        shifted = g[col].shift(1)
        weekly[f"{col}_roll_mean_4w"] = (
            shifted.groupby(weekly["business_id"]).rolling(4, min_periods=1).mean().reset_index(level=0, drop=True)
        )
        weekly[f"{col}_roll_std_4w"] = (
            shifted.groupby(weekly["business_id"])
            .rolling(4, min_periods=2)
            .std()
            .fillna(0.0)
            .reset_index(level=0, drop=True)
        )

    return weekly
