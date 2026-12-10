"""Train and chronologically evaluate TF-IDF Transaction Classifiers."""

import json
from pathlib import Path
import sys
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.common.registry import register_model, save_artifact  # noqa: E402


def train_transaction_classifiers(register: bool = True) -> dict[str, Any]:
    """Compare TF-IDF + Logistic Regression vs TF-IDF + Linear SVM chronologically."""
    df = pd.read_parquet(
        PROJECT_ROOT
        / "data"
        / "processed"
        / "synthetic_sme"
        / "sme_transaction_text_features.parquet"
    )
    train_df = df[df["split"] == "train"]
    test_df = df[df["split"] == "test"]

    X_train = train_df["description_clean"].tolist()
    y_train = train_df["category"].tolist()
    X_test = test_df["description_clean"].tolist()
    y_test = test_df["category"].tolist()

    candidates = {
        "tfidf_logistic_regression": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "tfidf_linear_svm": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
                ("clf", LinearSVC(random_state=42)),
            ]
        ),
    }

    metrics: dict[str, dict[str, float]] = {}
    fitted: dict[str, Pipeline] = {}
    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        metrics[name] = {
            "macro_f1": round(float(f1_score(y_test, preds, average="macro")), 4),
            "macro_precision": round(
                float(precision_score(y_test, preds, average="macro", zero_division=0)), 4
            ),
            "macro_recall": round(
                float(recall_score(y_test, preds, average="macro", zero_division=0)), 4
            ),
        }
        fitted[name] = pipe

    best_name = max(metrics, key=lambda k: metrics[k]["macro_f1"])
    artifact = {
        "module": "transaction_classification",
        "best_model_name": best_name,
        "pipeline": fitted[best_name],
        "categories": sorted(df["category"].unique().tolist()),
        "metrics": metrics,
        "limitation_note": (
            "Synthetic SME uses 6 fixed template strings for expenses and 'Customer payment for INV...' "
            "for revenue; 1.0 macro-F1 reflects synthetic template uniformity, not real-world NLP noise."
        ),
    }
    rel_path = "ml/transaction_classification/saved_models/txn_classifier_v1.joblib"
    save_artifact(artifact, rel_path)

    if register:
        register_model(
            module_name="transaction_classification",
            model_name=best_name,
            version="v1",
            dataset_source="synthetic_sme",
            metrics=metrics[best_name],
            artifact_relative_path=rel_path,
            is_active=True,
        )

    return {
        "best_model": best_name,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "artifact_path": rel_path,
        "metrics": metrics,
        "limitation_note": artifact["limitation_note"],
    }


def predict_transaction_category(description: str) -> str:
    """Load saved classifier and predict category for a transaction description."""
    artifact = joblib.load(
        PROJECT_ROOT / "ml/transaction_classification/saved_models/txn_classifier_v1.joblib"
    )
    cleaned = str(description).strip().lower()
    return str(artifact["pipeline"].predict([cleaned])[0])


def main() -> None:
    report = train_transaction_classifiers(register=True)
    out_path = PROJECT_ROOT / "data" / "processed" / "eda" / "transaction_classification_evaluation.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
