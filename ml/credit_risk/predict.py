"""Inference & SHAP explanation helper for Credit Risk models."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ml.credit_risk.features import build_lending_club_features, build_uci_features

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def classify_risk_band(pd_prob: float) -> str:
    """Map calibrated probability of default into human-readable decision-support band."""
    if pd_prob < 0.15:
        return "Low"
    if pd_prob < 0.30:
        return "Moderate"
    if pd_prob < 0.50:
        return "High"
    return "Critical"


def _extract_positive_shap(shap_values: Any) -> np.ndarray:
    if isinstance(shap_values, list):
        arr = np.asarray(shap_values[-1])
        return arr[0] if arr.ndim == 2 else arr
    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        return arr[0, :, -1]
    if arr.ndim == 2:
        return arr[0]
    return arr


def load_credit_risk_artifact(dataset_schema: str) -> dict[str, Any]:
    """Load saved credit risk model bundle for UCI or LendingClub."""
    if dataset_schema == "uci_credit_default":
        path = PROJECT_ROOT / "ml/credit_risk/saved_models/uci_credit_risk_v1.joblib"
    elif dataset_schema == "lending_club":
        path = PROJECT_ROOT / "ml/credit_risk/saved_models/lending_club_credit_risk_v1.joblib"
    else:
        raise ValueError(f"Unsupported dataset_schema: {dataset_schema}")
    return joblib.load(path)


def predict_credit_risk_from_artifact(
    artifact: dict[str, Any],
    raw_input: dict[str, Any],
    top_k: int = 5,
) -> dict[str, Any]:
    """Predict calibrated default probability and top SHAP risk drivers for one record."""
    schema = artifact["dataset_schema"]
    df_raw = pd.DataFrame([raw_input])

    if schema == "uci_credit_default":
        df_feat = build_uci_features(df_raw)
    elif schema == "lending_club":
        df_feat = build_lending_club_features(df_raw)
    else:
        raise ValueError(f"Unsupported artifact schema: {schema}")

    X = df_feat[artifact["input_columns"]]
    X_proc = artifact["preprocessor"].transform(X)
    prob = float(artifact["calibrated_model"].predict_proba(X_proc)[0, 1])

    shap_vals = artifact["explainer"].shap_values(X_proc)
    contrib = _extract_positive_shap(shap_vals)
    feat_names = artifact["feature_names"]
    order = np.argsort(np.abs(contrib))[::-1][:top_k]

    top_factors = [
        {
            "feature": str(feat_names[i]).replace("num__", "").replace("cat__", ""),
            "shap_impact": round(float(contrib[i]), 4),
            "direction": "increases_risk" if contrib[i] >= 0 else "reduces_risk",
        }
        for i in order
    ]

    return {
        "dataset_schema": schema,
        "model_name": artifact["best_model_name"],
        "probability_of_default": round(prob, 4),
        "risk_band": classify_risk_band(prob),
        "top_factors": top_factors,
    }
