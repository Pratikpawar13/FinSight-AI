"""Multi-horizon cash flow forecasting and delayed-payment scenario simulation."""

from datetime import timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_cashflow_artifact() -> dict[str, Any]:
    """Load saved daily SME cash flow forecasting artifact."""
    return joblib.load(
        PROJECT_ROOT / "ml/cashflow/saved_models/sme_cashflow_forecaster_v1.joblib"
    )


def _compute_lag_roll_row(
    hist_inflow: list[float],
    hist_outflow: list[float],
    hist_net: list[float],
    current_balance: float,
    flow_dt: pd.Timestamp,
    industry: str,
    emi_amount: float,
    open_receivables: float,
    overdue_receivables: float,
) -> dict[str, Any]:
    def lag(arr: list[float], k: int) -> float:
        return arr[-k] if len(arr) >= k else (arr[0] if arr else 0.0)

    def rmean(arr: list[float], w: int) -> float:
        sub = arr[-w:] if len(arr) >= 1 else [0.0]
        return float(np.mean(sub))

    def rstd(arr: list[float], w: int) -> float:
        sub = arr[-w:]
        return float(np.std(sub, ddof=1)) if len(sub) >= 2 else 0.0

    m = int(flow_dt.month)
    return {
        "industry": industry,
        "emi_amount": float(emi_amount),
        "open_receivables_prev": float(open_receivables),
        "overdue_receivables_prev": float(overdue_receivables),
        "day_of_week": int(flow_dt.dayofweek),
        "day_of_month": int(flow_dt.day),
        "month": m,
        "is_month_end": int(flow_dt.is_month_end),
        "sin_month": float(np.sin(2 * np.pi * m / 12.0)),
        "cos_month": float(np.cos(2 * np.pi * m / 12.0)),
        "prev_unified_balance": float(current_balance),
        "operating_inflow_lag_1": lag(hist_inflow, 1),
        "operating_inflow_lag_7": lag(hist_inflow, 7),
        "operating_inflow_lag_14": lag(hist_inflow, 14),
        "operating_inflow_lag_30": lag(hist_inflow, 30),
        "operating_inflow_roll_mean_7": rmean(hist_inflow, 7),
        "operating_inflow_roll_std_7": rstd(hist_inflow, 7),
        "operating_inflow_roll_mean_30": rmean(hist_inflow, 30),
        "operating_inflow_roll_std_30": rstd(hist_inflow, 30),
        "total_outflow_lag_1": lag(hist_outflow, 1),
        "total_outflow_lag_7": lag(hist_outflow, 7),
        "total_outflow_lag_14": lag(hist_outflow, 14),
        "total_outflow_lag_30": lag(hist_outflow, 30),
        "total_outflow_roll_mean_7": rmean(hist_outflow, 7),
        "total_outflow_roll_std_7": rstd(hist_outflow, 7),
        "total_outflow_roll_mean_30": rmean(hist_outflow, 30),
        "total_outflow_roll_std_30": rstd(hist_outflow, 30),
        "net_cash_flow_lag_1": lag(hist_net, 1),
        "net_cash_flow_lag_7": lag(hist_net, 7),
        "net_cash_flow_lag_14": lag(hist_net, 14),
        "net_cash_flow_lag_30": lag(hist_net, 30),
        "net_cash_flow_roll_mean_7": rmean(hist_net, 7),
        "net_cash_flow_roll_std_7": rstd(hist_net, 7),
        "net_cash_flow_roll_mean_30": rmean(hist_net, 30),
        "net_cash_flow_roll_std_30": rstd(hist_net, 30),
    }


def forecast_business_cashflow(
    artifact: dict[str, Any],
    history_df: pd.DataFrame,
    horizon_days: int = 30,
    industry: str = "Wholesale",
    emi_amount: float = 0.0,
    open_receivables: float = 0.0,
    overdue_receivables: float = 0.0,
) -> list[dict[str, Any]]:
    """Recursively forecast daily inflows, outflows, balance, and 80% uncertainty band."""
    if history_df.empty:
        raise ValueError("Cannot forecast cash flow without historical daily records.")

    hist = history_df.sort_values("flow_date").copy()
    hist_inflow = hist["operating_inflow"].astype(float).tolist()
    hist_outflow = hist["total_outflow"].astype(float).tolist()
    hist_net = hist["net_cash_flow"].astype(float).tolist()
    balance = float(hist["unified_closing_balance"].iloc[-1])
    last_date = pd.to_datetime(hist["flow_date"].iloc[-1])

    prep = artifact["preprocessor"]
    feature_cols = artifact["feature_cols"]
    inflow_bundle = artifact["inflow_bundle"]
    outflow_bundle = artifact["outflow_bundle"]

    cum_var = 0.0
    rows: list[dict[str, Any]] = []

    for step in range(1, horizon_days + 1):
        fc_date = last_date + timedelta(days=step)
        row_dict = _compute_lag_roll_row(
            hist_inflow=hist_inflow,
            hist_outflow=hist_outflow,
            hist_net=hist_net,
            current_balance=balance,
            flow_dt=fc_date,
            industry=industry,
            emi_amount=emi_amount,
            open_receivables=open_receivables,
            overdue_receivables=overdue_receivables,
        )
        X_step = prep.transform(pd.DataFrame([row_dict])[feature_cols])

        pred_in = max(0.0, float(inflow_bundle["point_estimator"].predict(X_step)[0]))
        pred_out = max(0.0, float(outflow_bundle["point_estimator"].predict(X_step)[0]))
        pred_net = pred_in - pred_out
        balance += pred_net

        in_spread = max(
            0.0,
            float(inflow_bundle["q90_estimator"].predict(X_step)[0])
            - float(inflow_bundle["q10_estimator"].predict(X_step)[0]),
        )
        out_spread = max(
            0.0,
            float(outflow_bundle["q90_estimator"].predict(X_step)[0])
            - float(outflow_bundle["q10_estimator"].predict(X_step)[0]),
        )
        daily_half_width = 0.5 * (in_spread + out_spread)
        # Aggregate cumulative balance uncertainty assuming independent daily noise (sqrt-sum-sq)
        cum_var += daily_half_width**2
        cum_margin = float(np.sqrt(cum_var))

        hist_inflow.append(pred_in)
        hist_outflow.append(pred_out)
        hist_net.append(pred_net)

        rows.append(
            {
                "forecast_date": fc_date.date().isoformat(),
                "predicted_inflow": round(pred_in, 2),
                "predicted_outflow": round(pred_out, 2),
                "predicted_net_cash_flow": round(pred_net, 2),
                "predicted_balance": round(balance, 2),
                "lower_bound": round(balance - cum_margin, 2),
                "upper_bound": round(balance + cum_margin, 2),
            }
        )

    return rows


def simulate_payment_delay_scenario(
    baseline_forecast: list[dict[str, Any]],
    opening_balance: float,
    delayed_customer_pct: float = 20.0,
    delay_days: int = 15,
    expense_increase_pct: float = 0.0,
) -> dict[str, Any]:
    """Simulate delayed customer inflows and/or higher expenses over a baseline forecast."""
    n = len(baseline_forecast)
    if n == 0:
        return {"points": [], "summary": {}}

    delay_frac = max(0.0, min(1.0, delayed_customer_pct / 100.0))
    exp_mult = 1.0 + max(-0.5, expense_increase_pct / 100.0)
    shift = max(0, int(delay_days))

    inflows = [float(p["predicted_inflow"]) for p in baseline_forecast]
    outflows = [float(p["predicted_outflow"]) * exp_mult for p in baseline_forecast]

    shifted_inflows = [0.0] * n
    deferred_beyond_horizon = 0.0
    for i, val in enumerate(inflows):
        kept = val * (1.0 - delay_frac)
        delayed_amt = val * delay_frac
        shifted_inflows[i] += kept
        target_idx = i + shift
        if target_idx < n:
            shifted_inflows[target_idx] += delayed_amt
        else:
            deferred_beyond_horizon += delayed_amt

    bal = float(opening_balance)
    sim_points: list[dict[str, Any]] = []
    shortage_dates: list[str] = []

    for i, base in enumerate(baseline_forecast):
        net = shifted_inflows[i] - outflows[i]
        bal += net
        if bal < 0:
            shortage_dates.append(base["forecast_date"])
        sim_points.append(
            {
                "forecast_date": base["forecast_date"],
                "baseline_balance": base["predicted_balance"],
                "scenario_inflow": round(shifted_inflows[i], 2),
                "scenario_outflow": round(outflows[i], 2),
                "scenario_balance": round(bal, 2),
                "balance_difference": round(bal - float(base["predicted_balance"]), 2),
            }
        )

    base_min = min(float(p["predicted_balance"]) for p in baseline_forecast)
    scen_min = min(float(p["scenario_balance"]) for p in sim_points)
    return {
        "points": sim_points,
        "summary": {
            "delayed_customer_pct": delayed_customer_pct,
            "delay_days": shift,
            "expense_increase_pct": expense_increase_pct,
            "baseline_ending_balance": baseline_forecast[-1]["predicted_balance"],
            "scenario_ending_balance": sim_points[-1]["scenario_balance"],
            "ending_balance_impact": round(
                sim_points[-1]["scenario_balance"] - float(baseline_forecast[-1]["predicted_balance"]),
                2,
            ),
            "baseline_min_balance": round(base_min, 2),
            "scenario_min_balance": round(scen_min, 2),
            "deferred_inflow_beyond_horizon": round(deferred_beyond_horizon, 2),
            "liquidity_shortage_days": len(shortage_dates),
            "first_shortage_date": shortage_dates[0] if shortage_dates else None,
        },
    }
