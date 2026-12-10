"""Infrastructure adapters loading serialized Phase 4 ML artifacts safely."""

from functools import lru_cache
import json
from pathlib import Path
import sys
from typing import Any

import joblib
import pandas as pd

from app.config import BASE_DIR

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ml.anomaly_detection.features import build_transaction_anomaly_features  # noqa: E402
from ml.anomaly_detection.train import explain_anomaly_row  # noqa: E402
from ml.cashflow.predict import (  # noqa: E402
    forecast_business_cashflow,
    simulate_payment_delay_scenario,
)
from ml.credit_risk.predict import predict_credit_risk_from_artifact  # noqa: E402


class ModelArtifactError(RuntimeError):
    """Raised when a required ML model artifact cannot be loaded."""


def _load_joblib_safe(path: Path) -> Any:
    if not path.exists():
        raise ModelArtifactError(f"Model artifact not found at: {path.name}")
    try:
        return joblib.load(path)
    except Exception as exc:
        raise ModelArtifactError(f"Failed to load model artifact {path.name}: {exc}") from exc


@lru_cache(maxsize=1)
def get_credit_risk_artifact(dataset_schema: str) -> dict[str, Any]:
    if dataset_schema == "uci_credit_default":
        path = BASE_DIR / "ml/credit_risk/saved_models/uci_credit_risk_v1.joblib"
    elif dataset_schema == "lending_club":
        path = BASE_DIR / "ml/credit_risk/saved_models/lending_club_credit_risk_v1.joblib"
    else:
        raise ValueError(f"Unsupported dataset_schema: {dataset_schema}")
    return _load_joblib_safe(path)


@lru_cache(maxsize=1)
def get_cashflow_artifact() -> dict[str, Any]:
    return _load_joblib_safe(
        BASE_DIR / "ml/cashflow/saved_models/sme_cashflow_forecaster_v1.joblib"
    )


@lru_cache(maxsize=1)
def get_txn_classifier_artifact() -> dict[str, Any]:
    return _load_joblib_safe(
        BASE_DIR / "ml/transaction_classification/saved_models/txn_classifier_v1.joblib"
    )


@lru_cache(maxsize=1)
def get_anomaly_detector_artifact() -> dict[str, Any]:
    return _load_joblib_safe(
        BASE_DIR / "ml/anomaly_detection/saved_models/anomaly_detector_v1.joblib"
    )


class MlInferenceAdapter:
    """Unified inference facade used by application use cases."""

    def predict_credit_risk(
        self, dataset_schema: str, raw_features: dict[str, Any], top_k: int = 5
    ) -> dict[str, Any]:
        artifact = get_credit_risk_artifact(dataset_schema)
        return predict_credit_risk_from_artifact(artifact, raw_features, top_k=top_k)

    def forecast_cashflow(
        self,
        history_rows: list[dict[str, Any]],
        horizon_days: int,
        industry: str,
        emi_amount: float,
        open_receivables: float,
        overdue_receivables: float,
    ) -> list[dict[str, Any]]:
        artifact = get_cashflow_artifact()
        df = pd.DataFrame(history_rows)
        # Reindex sparse event history onto a dense daily grid up to latest observed date
        df["flow_date"] = pd.to_datetime(df["flow_date"])
        df = df.sort_values("flow_date")
        full_dates = pd.date_range(df["flow_date"].min(), df["flow_date"].max(), freq="D")
        dense = pd.DataFrame({"flow_date": full_dates}).merge(df, on="flow_date", how="left")
        for col in ["operating_inflow", "operating_outflow", "loan_repayment_outflow", "total_outflow", "net_cash_flow"]:
            dense[col] = dense[col].fillna(0.0).astype(float)
        dense["unified_closing_balance"] = dense["unified_closing_balance"].ffill().bfill().astype(float)

        return forecast_business_cashflow(
            artifact=artifact,
            history_df=dense.tail(90),
            horizon_days=horizon_days,
            industry=industry,
            emi_amount=emi_amount,
            open_receivables=open_receivables,
            overdue_receivables=overdue_receivables,
        )

    def simulate_scenario(
        self,
        baseline_forecast: list[dict[str, Any]],
        opening_balance: float,
        delayed_customer_pct: float,
        delay_days: int,
        expense_increase_pct: float,
    ) -> dict[str, Any]:
        return simulate_payment_delay_scenario(
            baseline_forecast=baseline_forecast,
            opening_balance=opening_balance,
            delayed_customer_pct=delayed_customer_pct,
            delay_days=delay_days,
            expense_increase_pct=expense_increase_pct,
        )

    def categorize_descriptions(self, descriptions: list[str]) -> list[dict[str, str]]:
        artifact = get_txn_classifier_artifact()
        pipe = artifact["pipeline"]
        cleaned = [str(d).strip().lower() for d in descriptions]
        preds = pipe.predict(cleaned)
        return [
            {
                "description": orig,
                "predicted_category": str(pred),
                "model_name": artifact["best_model_name"],
            }
            for orig, pred in zip(descriptions, preds)
        ]

    def score_anomalies(self, transactions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not transactions:
            return []
        artifact = get_anomaly_detector_artifact()
        df_raw = pd.DataFrame(transactions)
        feat_df = build_transaction_anomaly_features(df_raw)
        pipe = artifact["pipeline"]
        X = feat_df[artifact["feature_cols"]].to_numpy(float)
        preds = pipe.predict(X)
        scores = -pipe.decision_function(X)

        flagged: list[dict[str, Any]] = []
        for idx, is_out in enumerate(preds == -1):
            if is_out:
                row = feat_df.iloc[idx]
                flagged.append(
                    {
                        "transaction_id": str(row["transaction_id"]),
                        "anomaly_score": round(float(scores[idx]), 4),
                        "reason_summary": explain_anomaly_row(row),
                    }
                )
        return flagged

    @staticmethod
    def load_evaluation_summary(filename: str) -> dict[str, Any] | None:
        for folder in (BASE_DIR / "data" / "processed" / "eda", BASE_DIR / "data" / "demo"):
            path = folder / filename
            if path.exists():
                return json.loads(path.read_text(encoding="utf-8"))
        return None
