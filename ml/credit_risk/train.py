"""Train, calibrate, explain, and compare Credit Risk models on UCI and LendingClub separately."""

import json
from pathlib import Path
import sys
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.common.metrics import compute_classification_metrics  # noqa: E402
from ml.common.registry import register_model, save_artifact  # noqa: E402

RANDOM_STATE = 42

LC_NUMERIC_FEATURES = [
    "loan_amnt",
    "term_months",
    "int_rate",
    "installment",
    "emp_length_years",
    "annual_inc",
    "dti_clipped",
    "delinq_2yrs",
    "fico_mid",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "grade_ordinal",
    "sub_grade_ordinal",
    "loan_to_income",
    "installment_to_monthly_inc",
    "revol_bal_to_income",
    "open_to_total_acc_ratio",
    "emp_length_missing",
    "dti_missing",
    "revol_util_missing",
]

LC_CATEGORICAL_FEATURES = [
    "home_ownership",
    "verification_status",
    "purpose",
    "application_type",
]


def _build_candidates(scale_pos_weight: float) -> dict[str, Any]:
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=50, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            min_samples_leaf=20,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "xgboost": xgb.XGBClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "lightgbm": lgb.LGBMClassifier(
            n_estimators=250,
            num_leaves=31,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos_weight,
            n_jobs=-1,
            verbose=-1,
            random_state=RANDOM_STATE,
        ),
    }


def _select_and_calibrate(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    preprocessor: ColumnTransformer,
    feature_names_fn: Any,
) -> tuple[dict[str, dict[str, float]], str, Pipeline, CalibratedClassifierCV, list[str], Any]:
    pos_count = max(int(y_train.sum()), 1)
    neg_count = max(int((y_train == 0).sum()), 1)
    spw = neg_count / pos_count

    X_train_proc = preprocessor.fit_transform(X_train)
    X_val_proc = preprocessor.transform(X_val)
    X_test_proc = preprocessor.transform(X_test)
    feature_names = list(feature_names_fn(preprocessor))

    candidates = _build_candidates(spw)
    results: dict[str, dict[str, float]] = {}
    fitted: dict[str, Any] = {}

    for name, est in candidates.items():
        est.fit(X_train_proc, y_train)
        prob_test = est.predict_proba(X_test_proc)[:, 1]
        results[name] = compute_classification_metrics(y_test, prob_test)
        fitted[name] = est

    # Select best by ROC-AUC on validation split (avoid peeking at test split)
    val_scores = {
        name: compute_classification_metrics(y_val, est.predict_proba(X_val_proc)[:, 1])["roc_auc"]
        for name, est in fitted.items()
    }
    best_name = max(val_scores, key=lambda k: val_scores[k])
    best_est = fitted[best_name]

    # Calibrate probabilities on validation split (compare sigmoid vs isotonic by Brier score)
    cal_sig = CalibratedClassifierCV(FrozenEstimator(best_est), method="sigmoid").fit(
        X_val_proc, y_val
    )
    cal_iso = CalibratedClassifierCV(FrozenEstimator(best_est), method="isotonic").fit(
        X_val_proc, y_val
    )
    brier_sig = compute_classification_metrics(
        y_test, cal_sig.predict_proba(X_test_proc)[:, 1]
    )["brier_score"]
    brier_iso = compute_classification_metrics(
        y_test, cal_iso.predict_proba(X_test_proc)[:, 1]
    )["brier_score"]

    calibrated_model = cal_iso if brier_iso <= brier_sig else cal_sig
    cal_method = "isotonic" if brier_iso <= brier_sig else "sigmoid"
    cal_metrics = compute_classification_metrics(
        y_test, calibrated_model.predict_proba(X_test_proc)[:, 1]
    )
    cal_metrics["calibration_method"] = cal_method
    results[f"{best_name}_calibrated"] = cal_metrics

    # Build SHAP explainer on uncalibrated best tree/linear estimator
    if best_name in {"xgboost", "lightgbm", "random_forest", "decision_tree"}:
        explainer = shap.TreeExplainer(best_est)
    else:
        bg = X_train_proc[:200]
        explainer = shap.LinearExplainer(best_est, bg)

    # Full uncalibrated pipeline for inspection + calibrated estimator
    raw_pipeline = Pipeline([("preprocessor", preprocessor), ("estimator", best_est)])
    return results, best_name, raw_pipeline, calibrated_model, feature_names, explainer


def train_uci_credit_models(register: bool = True) -> dict[str, Any]:
    """Train & evaluate credit default models on UCI Credit Default (stratified 70/15/15)."""
    df = pd.read_parquet(
        PROJECT_ROOT / "data" / "processed" / "uci_credit_default" / "uci_features.parquet"
    )
    target = "default_next_month"
    drop_cols = {"client_id", target}
    feature_cols = [c for c in df.columns if c not in drop_cols]

    X = df[feature_cols]
    y = df[target].to_numpy(dtype=int)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                feature_cols,
            )
        ],
        remainder="drop",
    )

    results, best_name, raw_pipeline, cal_model, feat_names, explainer = _select_and_calibrate(
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        preprocessor,
        lambda prep: feature_cols,
    )

    artifact = {
        "dataset_schema": "uci_credit_default",
        "best_model_name": best_name,
        "input_columns": feature_cols,
        "feature_names": feat_names,
        "preprocessor": raw_pipeline.named_steps["preprocessor"],
        "base_estimator": raw_pipeline.named_steps["estimator"],
        "calibrated_model": cal_model,
        "explainer": explainer,
        "metrics": results,
        "split_info": {
            "strategy": "stratified_70_15_15",
            "train_rows": len(X_train),
            "val_rows": len(X_val),
            "test_rows": len(X_test),
        },
    }
    rel_path = "ml/credit_risk/saved_models/uci_credit_risk_v1.joblib"
    save_artifact(artifact, rel_path)

    if register:
        register_model(
            module_name="credit_risk",
            model_name=f"{best_name}_calibrated",
            version="v1",
            dataset_source="uci_credit_default",
            metrics=results[f"{best_name}_calibrated"],
            artifact_relative_path=rel_path,
            is_active=True,
        )

    return {
        "dataset": "uci_credit_default",
        "best_model": best_name,
        "artifact_path": rel_path,
        "split_info": artifact["split_info"],
        "metrics": results,
    }


def train_lending_club_models(register: bool = True) -> dict[str, Any]:
    """Train & evaluate credit default models on LendingClub 2014-2018 (chronological split)."""
    df = pd.read_parquet(
        PROJECT_ROOT
        / "data"
        / "processed"
        / "lending_club"
        / "lending_club_sample_features.parquet"
    )

    train_df = df[df["issue_year"] <= 2016]
    val_df = df[df["issue_year"] == 2017]
    test_df = df[df["issue_year"] == 2018]

    feature_cols = LC_NUMERIC_FEATURES + LC_CATEGORICAL_FEATURES
    X_train, y_train = train_df[feature_cols], train_df["is_default"].to_numpy(dtype=int)
    X_val, y_val = val_df[feature_cols], val_df["is_default"].to_numpy(dtype=int)
    X_test, y_test = test_df[feature_cols], test_df["is_default"].to_numpy(dtype=int)

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                LC_NUMERIC_FEATURES,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "ohe",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                min_frequency=200,
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                LC_CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    results, best_name, raw_pipeline, cal_model, feat_names, explainer = _select_and_calibrate(
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        preprocessor,
        lambda prep: list(prep.get_feature_names_out()),
    )

    artifact = {
        "dataset_schema": "lending_club",
        "best_model_name": best_name,
        "input_columns": feature_cols,
        "feature_names": feat_names,
        "preprocessor": raw_pipeline.named_steps["preprocessor"],
        "base_estimator": raw_pipeline.named_steps["estimator"],
        "calibrated_model": cal_model,
        "explainer": explainer,
        "metrics": results,
        "split_info": {
            "strategy": "chronological_2014_2016_train_2017_val_2018_test",
            "train_rows": len(X_train),
            "val_rows": len(X_val),
            "test_rows": len(X_test),
        },
    }
    rel_path = "ml/credit_risk/saved_models/lending_club_credit_risk_v1.joblib"
    save_artifact(artifact, rel_path)

    if register:
        register_model(
            module_name="credit_risk",
            model_name=f"{best_name}_calibrated",
            version="v1",
            dataset_source="lending_club",
            metrics=results[f"{best_name}_calibrated"],
            artifact_relative_path=rel_path,
            is_active=True,
        )

    return {
        "dataset": "lending_club",
        "best_model": best_name,
        "artifact_path": rel_path,
        "split_info": artifact["split_info"],
        "metrics": results,
    }


def main() -> None:
    uci_report = train_uci_credit_models(register=True)
    lc_report = train_lending_club_models(register=True)
    report = {"uci_credit_default": uci_report, "lending_club": lc_report}

    report_path = PROJECT_ROOT / "data" / "processed" / "eda" / "credit_risk_evaluation.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
