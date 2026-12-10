"""Train and chronologically evaluate Cash Flow Forecasting models (Daily & Weekly)."""

import json
from pathlib import Path
import sys
from typing import Any
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from statsmodels.tsa.arima.model import ARIMA
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.common.metrics import compute_forecast_metrics  # noqa: E402
from ml.common.registry import register_model, save_artifact  # noqa: E402

RANDOM_STATE = 42
CUTOFF_DATE = "2026-07-01"

DAILY_FEATURE_COLS = [
    "industry",
    "emi_amount",
    "open_receivables_prev",
    "overdue_receivables_prev",
    "day_of_week",
    "day_of_month",
    "month",
    "is_month_end",
    "sin_month",
    "cos_month",
    "prev_unified_balance",
    "operating_inflow_lag_1",
    "operating_inflow_lag_7",
    "operating_inflow_lag_14",
    "operating_inflow_lag_30",
    "operating_inflow_roll_mean_7",
    "operating_inflow_roll_std_7",
    "operating_inflow_roll_mean_30",
    "operating_inflow_roll_std_30",
    "total_outflow_lag_1",
    "total_outflow_lag_7",
    "total_outflow_lag_14",
    "total_outflow_lag_30",
    "total_outflow_roll_mean_7",
    "total_outflow_roll_std_7",
    "total_outflow_roll_mean_30",
    "total_outflow_roll_std_30",
    "net_cash_flow_lag_1",
    "net_cash_flow_lag_7",
    "net_cash_flow_lag_14",
    "net_cash_flow_lag_30",
    "net_cash_flow_roll_mean_7",
    "net_cash_flow_roll_std_7",
    "net_cash_flow_roll_mean_30",
    "net_cash_flow_roll_std_30",
]

WEEKLY_FEATURE_COLS = [
    "industry",
    "prev_week_balance",
    "week_of_year",
    "month",
    "operating_inflow_lag_1",
    "operating_inflow_lag_2",
    "operating_inflow_lag_4",
    "operating_inflow_lag_8",
    "operating_inflow_lag_12",
    "operating_inflow_roll_mean_4w",
    "operating_inflow_roll_std_4w",
    "total_outflow_lag_1",
    "total_outflow_lag_2",
    "total_outflow_lag_4",
    "total_outflow_lag_8",
    "total_outflow_lag_12",
    "total_outflow_roll_mean_4w",
    "total_outflow_roll_std_4w",
    "net_cash_flow_lag_1",
    "net_cash_flow_lag_2",
    "net_cash_flow_lag_4",
    "net_cash_flow_lag_8",
    "net_cash_flow_lag_12",
    "net_cash_flow_roll_mean_4w",
    "net_cash_flow_roll_std_4w",
]


def _make_preprocessor(feature_cols: list[str]) -> ColumnTransformer:
    num_cols = [c for c in feature_cols if c != "industry"]
    return ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["industry"],
            ),
        ],
        remainder="drop",
    )


def _evaluate_weekly_arima(weekly_df: pd.DataFrame) -> dict[str, float]:
    """Fit per-business ARIMA(1,0,1) on weekly net_cash_flow (train <= 2026-06, test >= 2026-07)."""
    y_true_all: list[float] = []
    y_pred_all: list[float] = []
    lower_all: list[float] = []
    upper_all: list[float] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _, grp in weekly_df.groupby("business_id"):
            grp = grp.sort_values("week_start")
            train_y = grp.loc[grp["week_start"] < CUTOFF_DATE, "net_cash_flow"].to_numpy(float)
            test_y = grp.loc[grp["week_start"] >= CUTOFF_DATE, "net_cash_flow"].to_numpy(float)
            if len(train_y) < 20 or len(test_y) == 0:
                continue
            try:
                fit = ARIMA(train_y, order=(1, 0, 1)).fit()
                fc = fit.get_forecast(steps=len(test_y))
                pred = np.asarray(fc.predicted_mean, dtype=float)
                ci = np.asarray(fc.conf_int(alpha=0.20), dtype=float)
                lo, hi = ci[:, 0], ci[:, 1]
            except Exception:
                mean_val = float(np.mean(train_y))
                std_val = float(np.std(train_y))
                pred = np.full(len(test_y), mean_val)
                lo = pred - 1.28 * std_val
                hi = pred + 1.28 * std_val

            y_true_all.extend(test_y.tolist())
            y_pred_all.extend(pred.tolist())
            lower_all.extend(lo.tolist())
            upper_all.extend(hi.tolist())

    return compute_forecast_metrics(
        np.array(y_true_all),
        np.array(y_pred_all),
        np.array(lower_all),
        np.array(upper_all),
    )


def train_weekly_comparison(weekly_df: pd.DataFrame) -> dict[str, Any]:
    """Compare Naive, Moving Average, ARIMA, XGBoost, and LightGBM on weekly net cash flow."""
    df = weekly_df.copy()
    df["week_start"] = pd.to_datetime(df["week_start"])
    df = df.dropna(subset=["net_cash_flow_lag_12"]).reset_index(drop=True)

    train_df = df[df["week_start"] < CUTOFF_DATE]
    test_df = df[df["week_start"] >= CUTOFF_DATE]
    y_train = train_df["net_cash_flow"].to_numpy(float)
    y_test = test_df["net_cash_flow"].to_numpy(float)

    results: dict[str, dict[str, float]] = {}
    results["naive_last_week"] = compute_forecast_metrics(
        y_test, test_df["net_cash_flow_lag_1"].to_numpy(float)
    )
    results["moving_avg_4w"] = compute_forecast_metrics(
        y_test, test_df["net_cash_flow_roll_mean_4w"].to_numpy(float)
    )
    results["arima_1_0_1"] = _evaluate_weekly_arima(weekly_df)

    prep = _make_preprocessor(WEEKLY_FEATURE_COLS)
    X_train = prep.fit_transform(train_df[WEEKLY_FEATURE_COLS])
    X_test = prep.transform(test_df[WEEKLY_FEATURE_COLS])

    xgb_model = xgb.XGBRegressor(
        n_estimators=250,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    ).fit(X_train, y_train)
    results["xgboost"] = compute_forecast_metrics(y_test, xgb_model.predict(X_test))

    lgb_point = lgb.LGBMRegressor(
        n_estimators=250,
        num_leaves=31,
        learning_rate=0.05,
        n_jobs=-1,
        verbose=-1,
        random_state=RANDOM_STATE,
    ).fit(X_train, y_train)
    lgb_lo = lgb.LGBMRegressor(
        objective="quantile",
        alpha=0.10,
        n_estimators=200,
        num_leaves=31,
        learning_rate=0.05,
        n_jobs=-1,
        verbose=-1,
        random_state=RANDOM_STATE,
    ).fit(X_train, y_train)
    lgb_hi = lgb.LGBMRegressor(
        objective="quantile",
        alpha=0.90,
        n_estimators=200,
        num_leaves=31,
        learning_rate=0.05,
        n_jobs=-1,
        verbose=-1,
        random_state=RANDOM_STATE,
    ).fit(X_train, y_train)

    results["lightgbm"] = compute_forecast_metrics(
        y_test,
        lgb_point.predict(X_test),
        lower=lgb_lo.predict(X_test),
        upper=lgb_hi.predict(X_test),
    )

    return {
        "split": f"train < {CUTOFF_DATE} ({len(train_df)} rows), test >= {CUTOFF_DATE} ({len(test_df)} rows)",
        "metrics": results,
    }


def train_daily_forecast_models(
    daily_df: pd.DataFrame,
    register: bool = True,
) -> dict[str, Any]:
    """Train and evaluate daily inflow & outflow models for 7/30/90-day balance forecasting."""
    df = daily_df.copy()
    df["flow_date"] = pd.to_datetime(df["flow_date"])
    df = df.dropna(subset=["operating_inflow_lag_30", "total_outflow_lag_30"]).reset_index(
        drop=True
    )

    train_df = df[df["flow_date"] < CUTOFF_DATE]
    test_df = df[df["flow_date"] >= CUTOFF_DATE]

    prep = _make_preprocessor(DAILY_FEATURE_COLS)
    X_train = prep.fit_transform(train_df[DAILY_FEATURE_COLS])
    X_test = prep.transform(test_df[DAILY_FEATURE_COLS])

    daily_results: dict[str, dict[str, dict[str, float]]] = {}
    trained_bundles: dict[str, dict[str, Any]] = {}

    for target_col in ["operating_inflow", "total_outflow"]:
        y_tr = train_df[target_col].to_numpy(float)
        y_te = test_df[target_col].to_numpy(float)

        target_metrics: dict[str, dict[str, float]] = {}
        target_metrics["naive_lag_7"] = compute_forecast_metrics(
            y_te, test_df[f"{target_col}_lag_7"].to_numpy(float)
        )
        target_metrics["moving_avg_30d"] = compute_forecast_metrics(
            y_te, test_df[f"{target_col}_roll_mean_30"].to_numpy(float)
        )

        xgb_reg = xgb.XGBRegressor(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ).fit(X_train, y_tr)
        xgb_pred = np.clip(xgb_reg.predict(X_test), 0.0, None)
        target_metrics["xgboost"] = compute_forecast_metrics(y_te, xgb_pred)

        lgb_reg = lgb.LGBMRegressor(
            n_estimators=250,
            num_leaves=31,
            learning_rate=0.05,
            n_jobs=-1,
            verbose=-1,
            random_state=RANDOM_STATE,
        ).fit(X_train, y_tr)
        lgb_pred = np.clip(lgb_reg.predict(X_test), 0.0, None)

        lgb_q10 = lgb.LGBMRegressor(
            objective="quantile",
            alpha=0.10,
            n_estimators=200,
            num_leaves=31,
            learning_rate=0.05,
            n_jobs=-1,
            verbose=-1,
            random_state=RANDOM_STATE,
        ).fit(X_train, y_tr)
        lgb_q90 = lgb.LGBMRegressor(
            objective="quantile",
            alpha=0.90,
            n_estimators=200,
            num_leaves=31,
            learning_rate=0.05,
            n_jobs=-1,
            verbose=-1,
            random_state=RANDOM_STATE,
        ).fit(X_train, y_tr)
        lo_pred = np.clip(lgb_q10.predict(X_test), 0.0, None)
        hi_pred = np.maximum(lo_pred, np.clip(lgb_q90.predict(X_test), 0.0, None))
        target_metrics["lightgbm"] = compute_forecast_metrics(
            y_te, lgb_pred, lower=lo_pred, upper=hi_pred
        )

        best_model_name = (
            "lightgbm"
            if target_metrics["lightgbm"]["mae"] <= target_metrics["xgboost"]["mae"]
            else "xgboost"
        )
        best_est = lgb_reg if best_model_name == "lightgbm" else xgb_reg

        daily_results[target_col] = target_metrics
        trained_bundles[target_col] = {
            "best_model_name": best_model_name,
            "point_estimator": best_est,
            "q10_estimator": lgb_q10,
            "q90_estimator": lgb_q90,
        }

    # Evaluate implied net cash flow accuracy (predicted_inflow - predicted_outflow)
    inflow_est = trained_bundles["operating_inflow"]["point_estimator"]
    outflow_est = trained_bundles["total_outflow"]["point_estimator"]
    net_pred = np.clip(inflow_est.predict(X_test), 0.0, None) - np.clip(
        outflow_est.predict(X_test), 0.0, None
    )
    net_true = test_df["net_cash_flow"].to_numpy(float)
    daily_results["implied_net_cash_flow"] = {
        "naive_lag_7": compute_forecast_metrics(
            net_true, test_df["net_cash_flow_lag_7"].to_numpy(float)
        ),
        "moving_avg_30d": compute_forecast_metrics(
            net_true, test_df["net_cash_flow_roll_mean_30"].to_numpy(float)
        ),
        "ml_inflow_minus_outflow": compute_forecast_metrics(net_true, net_pred),
    }

    artifact = {
        "module": "cashflow_forecasting",
        "feature_cols": DAILY_FEATURE_COLS,
        "preprocessor": prep,
        "inflow_bundle": trained_bundles["operating_inflow"],
        "outflow_bundle": trained_bundles["total_outflow"],
        "metrics": daily_results,
        "split_info": {
            "cutoff_date": CUTOFF_DATE,
            "train_rows": len(train_df),
            "test_rows": len(test_df),
        },
    }
    rel_path = "ml/cashflow/saved_models/sme_cashflow_forecaster_v1.joblib"
    save_artifact(artifact, rel_path)

    if register:
        register_model(
            module_name="cashflow",
            model_name=f"inflow_{trained_bundles['operating_inflow']['best_model_name']}_outflow_{trained_bundles['total_outflow']['best_model_name']}",
            version="v1",
            dataset_source="synthetic_sme",
            metrics={
                "daily_inflow": daily_results["operating_inflow"],
                "daily_outflow": daily_results["total_outflow"],
                "daily_net": daily_results["implied_net_cash_flow"],
            },
            artifact_relative_path=rel_path,
            is_active=True,
        )

    return {
        "artifact_path": rel_path,
        "split_info": artifact["split_info"],
        "daily_metrics": daily_results,
    }


def main() -> None:
    sme_dir = PROJECT_ROOT / "data" / "processed" / "synthetic_sme"
    daily_df = pd.read_parquet(sme_dir / "sme_daily_features.parquet")
    weekly_df = pd.read_parquet(sme_dir / "sme_weekly_features.parquet")

    weekly_report = train_weekly_comparison(weekly_df)
    daily_report = train_daily_forecast_models(daily_df, register=True)

    full_report = {
        "weekly_net_cashflow_comparison": weekly_report,
        "daily_inflow_outflow_comparison": daily_report,
    }
    out_path = PROJECT_ROOT / "data" / "processed" / "eda" / "cashflow_evaluation.json"
    out_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(json.dumps(full_report, indent=2))


if __name__ == "__main__":
    main()
