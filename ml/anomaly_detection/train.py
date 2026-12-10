"""Train, compare, and explain unsupervised Transaction Anomaly Detection models."""

import json
from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.common.registry import register_model, save_artifact  # noqa: E402

ANOMALY_FEATURE_COLS = [
    "log_amount",
    "amount_to_prior_mean_ratio",
    "amount_zscore_prior",
    "is_first_time_counterparty",
    "is_weekend",
    "is_debit",
]

CONTAMINATION = 0.03
RANDOM_STATE = 42


def explain_anomaly_row(row: pd.Series) -> str:
    """Build an auditable, non-accusatory explanation for a flagged transaction."""
    reasons: list[str] = []
    ratio = float(row.get("amount_to_prior_mean_ratio", 1.0))
    zscore = float(row.get("amount_zscore_prior", 0.0))
    if ratio >= 2.0:
        reasons.append(f"Amount is {ratio:.1f}x the prior category average")
    elif ratio <= 0.35 and float(row.get("prior_cat_txn_count", 0)) >= 3:
        reasons.append(f"Amount is unusually low ({ratio:.2f}x prior category average)")
    if abs(zscore) >= 2.5:
        reasons.append(f"statistical deviation z={zscore:+.1f}")
    if int(row.get("is_first_time_counterparty", 0)) == 1 and float(row.get("prior_cat_txn_count", 0)) >= 3:
        reasons.append("first-time counterparty for this business")
    if int(row.get("is_weekend", 0)) == 1:
        reasons.append("weekend transaction timing")
    if not reasons:
        reasons.append("unusual combination of amount, timing, and history")
    return "Unusual transaction pattern (review recommended, not confirmed fraud): " + "; ".join(reasons) + "."


def train_anomaly_detectors(register: bool = True) -> dict[str, Any]:
    """Fit and compare Isolation Forest, LOF (novelty), and One-Class SVM chronologically."""
    df = pd.read_parquet(
        PROJECT_ROOT
        / "data"
        / "processed"
        / "synthetic_sme"
        / "sme_transaction_anomaly_features.parquet"
    )
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])
    train_df = df[df["transaction_date"] < "2026-01-01"].copy()
    test_df = df[df["transaction_date"] >= "2026-01-01"].copy()

    X_train = train_df[ANOMALY_FEATURE_COLS].to_numpy(float)
    X_test = test_df[ANOMALY_FEATURE_COLS].to_numpy(float)

    candidates = {
        "isolation_forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    IsolationForest(
                        n_estimators=200,
                        contamination=CONTAMINATION,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "local_outlier_factor": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LocalOutlierFactor(
                        n_neighbors=35,
                        contamination=CONTAMINATION,
                        novelty=True,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "one_class_svm": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", OneClassSVM(kernel="rbf", nu=CONTAMINATION, gamma="scale")),
            ]
        ),
    }

    comparison: dict[str, dict[str, Any]] = {}
    flagged_masks: dict[str, np.ndarray] = {}
    fitted: dict[str, Pipeline] = {}

    for name, pipe in candidates.items():
        pipe.fit(X_train)
        pred = pipe.predict(X_test)  # -1 = anomaly, 1 = normal
        is_flagged = pred == -1
        flagged_masks[name] = is_flagged
        fitted[name] = pipe

        flagged_rows = test_df.loc[is_flagged]
        normal_rows = test_df.loc[~is_flagged]
        comparison[name] = {
            "test_rows": int(len(test_df)),
            "flagged_count": int(is_flagged.sum()),
            "flagged_rate": round(float(is_flagged.mean()), 4),
            "flagged_mean_amount_ratio": round(
                float(flagged_rows["amount_to_prior_mean_ratio"].mean()), 3
            )
            if not flagged_rows.empty
            else 0.0,
            "normal_mean_amount_ratio": round(
                float(normal_rows["amount_to_prior_mean_ratio"].mean()), 3
            )
            if not normal_rows.empty
            else 0.0,
            "flagged_mean_abs_zscore": round(
                float(flagged_rows["amount_zscore_prior"].abs().mean()), 3
            )
            if not flagged_rows.empty
            else 0.0,
        }

    # Overlap between Isolation Forest and LOF / OC-SVM for stability check
    iso_mask = flagged_masks["isolation_forest"]
    for other in ["local_outlier_factor", "one_class_svm"]:
        other_mask = flagged_masks[other]
        union = int((iso_mask | other_mask).sum())
        inter = int((iso_mask & other_mask).sum())
        comparison[other]["jaccard_vs_isolation_forest"] = (
            round(inter / union, 4) if union > 0 else 0.0
        )

    selected_name = "isolation_forest"
    artifact = {
        "module": "anomaly_detection",
        "model_name": selected_name,
        "feature_cols": ANOMALY_FEATURE_COLS,
        "pipeline": fitted[selected_name],
        "comparison": comparison,
    }
    rel_path = "ml/anomaly_detection/saved_models/anomaly_detector_v1.joblib"
    save_artifact(artifact, rel_path)

    if register:
        register_model(
            module_name="anomaly_detection",
            model_name=selected_name,
            version="v1",
            dataset_source="synthetic_sme",
            metrics=comparison[selected_name],
            artifact_relative_path=rel_path,
            is_active=True,
        )

    return {
        "selected_model": selected_name,
        "artifact_path": rel_path,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "comparison": comparison,
    }


def score_transactions_anomalies(df_features: pd.DataFrame) -> pd.DataFrame:
    """Score transactions using saved Isolation Forest and attach explanations."""
    artifact = joblib.load(
        PROJECT_ROOT / "ml/anomaly_detection/saved_models/anomaly_detector_v1.joblib"
    )
    pipe: Pipeline = artifact["pipeline"]
    X = df_features[artifact["feature_cols"]].to_numpy(float)
    preds = pipe.predict(X)
    # Higher score = more anomalous (invert decision_function)
    scores = -pipe.decision_function(X)

    out = df_features.copy()
    out["is_anomaly"] = preds == -1
    out["anomaly_score"] = np.round(scores, 4)
    out["reason_summary"] = [
        explain_anomaly_row(row) if flag else ""
        for flag, (_, row) in zip(out["is_anomaly"], out.iterrows())
    ]
    return out


def main() -> None:
    report = train_anomaly_detectors(register=True)
    out_path = PROJECT_ROOT / "data" / "processed" / "eda" / "anomaly_detection_evaluation.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
