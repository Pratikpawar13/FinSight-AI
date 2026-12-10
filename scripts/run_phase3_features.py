"""Generate Phase 3 feature datasets and EDA summary JSON from cleaned Parquet files."""

import json
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.anomaly_detection.features import build_transaction_anomaly_features  # noqa: E402
from ml.cashflow.features import (  # noqa: E402
    build_dense_sme_daily_calendar,
    build_sme_daily_forecast_features,
    build_sme_weekly_forecast_features,
)
from ml.common.olist_features import build_olist_seller_features  # noqa: E402
from ml.credit_risk.features import (  # noqa: E402
    build_lending_club_features,
    build_uci_features,
)
from ml.transaction_classification.features import (  # noqa: E402
    prepare_transaction_text_dataset,
)


def main() -> None:
    processed_dir = PROJECT_ROOT / "data" / "processed"
    eda_dir = processed_dir / "eda"
    eda_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, dict] = {}

    # 1. UCI Credit Default features
    uci = pd.read_parquet(processed_dir / "uci_credit_default" / "uci_clean.parquet")
    uci_feat = build_uci_features(uci)
    uci_out = processed_dir / "uci_credit_default" / "uci_features.parquet"
    uci_feat.to_parquet(uci_out, index=False)
    summary["uci_credit_default"] = {
        "rows": int(len(uci_feat)),
        "columns": int(uci_feat.shape[1]),
        "default_rate": round(float(uci_feat["default_next_month"].mean()), 4),
        "output_path": str(uci_out),
    }

    # 2. LendingClub 2014-2018 features (both full clean and 200k stratified sample)
    lc_sample = pd.read_parquet(
        processed_dir / "lending_club" / "lending_club_2014_2018_sample.parquet"
    )
    lc_sample_feat = build_lending_club_features(lc_sample)
    lc_sample_out = processed_dir / "lending_club" / "lending_club_sample_features.parquet"
    lc_sample_feat.to_parquet(lc_sample_out, index=False)

    lc_full = pd.read_parquet(
        processed_dir / "lending_club" / "lending_club_2014_2018_clean.parquet"
    )
    lc_full_feat = build_lending_club_features(lc_full)
    lc_full_out = processed_dir / "lending_club" / "lending_club_full_features.parquet"
    lc_full_feat.to_parquet(lc_full_out, index=False)

    summary["lending_club"] = {
        "full_rows": int(len(lc_full_feat)),
        "sample_rows": int(len(lc_sample_feat)),
        "columns": int(lc_sample_feat.shape[1]),
        "default_rate_full": round(float(lc_full_feat["is_default"].mean()), 4),
        "default_rate_sample": round(float(lc_sample_feat["is_default"].mean()), 4),
        "chronological_counts": {
            str(k): int(v) for k, v in lc_full_feat["issue_year"].value_counts().sort_index().items()
        },
        "sample_output_path": str(lc_sample_out),
        "full_output_path": str(lc_full_out),
    }

    # 3. Olist Seller features
    olist_sellers = pd.read_parquet(
        processed_dir / "olist_ecommerce" / "olist_seller_summary.parquet"
    )
    olist_feat = build_olist_seller_features(olist_sellers)
    olist_out = processed_dir / "olist_ecommerce" / "olist_seller_features.parquet"
    olist_feat.to_parquet(olist_out, index=False)
    summary["olist_ecommerce"] = {
        "seller_rows": int(len(olist_feat)),
        "columns": int(olist_feat.shape[1]),
        "median_gmv": round(float(olist_feat["total_gmv"].median()), 2),
        "mean_late_delivery_rate": round(float(olist_feat["late_delivery_rate"].mean()), 4),
        "output_path": str(olist_out),
    }

    # 4. Synthetic SME Cash Flow, Transaction Text, and Anomaly features
    sme_dir = processed_dir / "synthetic_sme"
    biz = pd.read_parquet(sme_dir / "businesses_clean.parquet")
    txn = pd.read_parquet(sme_dir / "transactions_clean.parquet")
    inv = pd.read_parquet(sme_dir / "invoices_clean.parquet")
    loans = pd.read_parquet(sme_dir / "loans_clean.parquet")
    dcf = pd.read_parquet(sme_dir / "sme_daily_cashflow.parquet")

    dense_cf = build_dense_sme_daily_calendar(biz, dcf)
    daily_feat = build_sme_daily_forecast_features(dense_cf, inv, loans)
    weekly_feat = build_sme_weekly_forecast_features(dense_cf)
    txn_text_feat = prepare_transaction_text_dataset(txn)
    txn_anom_feat = build_transaction_anomaly_features(txn)

    daily_out = sme_dir / "sme_daily_features.parquet"
    weekly_out = sme_dir / "sme_weekly_features.parquet"
    text_out = sme_dir / "sme_transaction_text_features.parquet"
    anom_out = sme_dir / "sme_transaction_anomaly_features.parquet"

    daily_feat.to_parquet(daily_out, index=False)
    weekly_feat.to_parquet(weekly_out, index=False)
    txn_text_feat.to_parquet(text_out, index=False)
    txn_anom_feat.to_parquet(anom_out, index=False)

    summary["synthetic_sme"] = {
        "daily_feature_rows": int(len(daily_feat)),
        "daily_feature_cols": int(daily_feat.shape[1]),
        "weekly_feature_rows": int(len(weekly_feat)),
        "weekly_feature_cols": int(weekly_feat.shape[1]),
        "transaction_rows": int(len(txn_anom_feat)),
        "scenario_excluded_from_features": "scenario" not in daily_feat.columns,
        "daily_output_path": str(daily_out),
        "weekly_output_path": str(weekly_out),
        "text_output_path": str(text_out),
        "anomaly_output_path": str(anom_out),
    }

    summary_path = eda_dir / "eda_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
