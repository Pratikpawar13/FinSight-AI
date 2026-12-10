"""ETL pipeline for the Olist Brazilian E-Commerce multi-table dataset."""

from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from data_pipeline.cleaning import deduplicate_dataframe, parse_date_column
from data_pipeline.db import (
    bulk_upsert_ignore,
    finish_pipeline_run,
    make_batch_id,
    models,
    save_quality_checks,
    save_quarantined_rows,
    start_pipeline_run,
)
from data_pipeline.transformations import build_olist_seller_aggregates
from data_pipeline.validation import (
    QualityCheckResult,
    quarantine_mask,
    validate_required_columns,
    write_quarantine_and_quality_files,
)

OLIST_FILES = {
    "orders": "olist_orders_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "translations": "product_category_name_translation.csv",
}


def run_olist_pipeline(
    session: Session,
    raw_dir: Path,
    processed_dir: Path,
    load_to_db: bool = True,
) -> dict[str, Any]:
    """Ingest, deduplicate, join, and aggregate the 9-table Olist e-commerce dataset."""
    source_dataset = "olist_ecommerce"
    batch_id = make_batch_id(source_dataset)
    start_pipeline_run(session, batch_id, source_dataset)

    checks: list[QualityCheckResult] = []
    quarantined: list[dict[str, Any]] = []
    records_received = 0

    try:
        for key, fname in OLIST_FILES.items():
            fpath = raw_dir / fname
            if not fpath.exists():
                raise FileNotFoundError(f"Missing Olist file '{key}': {fpath}")

        orders = pd.read_csv(raw_dir / OLIST_FILES["orders"])
        items = pd.read_csv(raw_dir / OLIST_FILES["items"])
        payments = pd.read_csv(raw_dir / OLIST_FILES["payments"])
        customers = pd.read_csv(raw_dir / OLIST_FILES["customers"])
        reviews = pd.read_csv(raw_dir / OLIST_FILES["reviews"])
        products = pd.read_csv(raw_dir / OLIST_FILES["products"])
        sellers = pd.read_csv(raw_dir / OLIST_FILES["sellers"])
        geo = pd.read_csv(raw_dir / OLIST_FILES["geolocation"])
        trans = pd.read_csv(raw_dir / OLIST_FILES["translations"])

        records_received = (
            len(orders)
            + len(items)
            + len(payments)
            + len(customers)
            + len(reviews)
            + len(products)
            + len(sellers)
            + len(geo)
            + len(trans)
        )

        checks.append(
            validate_required_columns(
                orders,
                [
                    "order_id",
                    "customer_id",
                    "order_status",
                    "order_purchase_timestamp",
                    "order_delivered_customer_date",
                    "order_estimated_delivery_date",
                ],
                "olist_orders",
            )
        )
        checks.append(
            validate_required_columns(
                items,
                ["order_id", "order_item_id", "product_id", "seller_id", "price", "freight_value"],
                "olist_order_items",
            )
        )
        checks.append(
            validate_required_columns(
                sellers,
                ["seller_id", "seller_zip_code_prefix", "seller_city", "seller_state"],
                "olist_sellers",
            )
        )

        # Deduplicate geolocation exact duplicates (raw file has 261,831 exact duplicates)
        geo_dedup, geo_exact_dups = deduplicate_dataframe(geo)
        geo_centroids = geo_dedup.groupby("geolocation_zip_code_prefix", as_index=False).agg(
            lat=("geolocation_lat", "mean"),
            lng=("geolocation_lng", "mean"),
        )
        checks.append(
            QualityCheckResult(
                check_name="olist_geolocation_exact_duplicates_removed",
                passed=True,
                affected_records=geo_exact_dups,
                details={
                    "raw_rows": len(geo),
                    "deduped_rows": len(geo_dedup),
                    "zip_centroids": len(geo_centroids),
                },
            )
        )

        # Standardize order dates & quarantine invalid orders
        orders["purchase_date"] = parse_date_column(orders["order_purchase_timestamp"])
        orders["delivered_customer_date"] = parse_date_column(
            orders["order_delivered_customer_date"]
        )
        orders["estimated_delivery_date"] = parse_date_column(
            orders["order_estimated_delivery_date"]
        )
        bad_orders = orders["order_id"].isna() | orders["purchase_date"].isna()
        orders = quarantine_mask(
            orders, bad_orders, "missing_order_id_or_purchase_date", "olist_orders", quarantined
        )

        # Validate items monetary fields
        items["price"] = pd.to_numeric(items["price"], errors="coerce")
        items["freight_value"] = pd.to_numeric(items["freight_value"], errors="coerce")
        bad_items = (
            items["price"].isna()
            | (items["price"] < 0)
            | items["freight_value"].isna()
            | (items["freight_value"] < 0)
        )
        items = quarantine_mask(
            items, bad_items, "invalid_item_price_or_freight", "olist_order_items", quarantined
        )

        # Fix raw Olist typo & enrich products with English category names
        products_clean = products.rename(
            columns={
                "product_name_lenght": "product_name_length",
                "product_description_lenght": "product_description_length",
            }
        ).merge(trans, on="product_category_name", how="left")
        null_cats = int(products_clean["product_category_name"].isna().sum())
        untranslated = int(
            (
                products_clean["product_category_name"].notna()
                & products_clean["product_category_name_english"].isna()
            ).sum()
        )
        products_clean["product_category_name_english"] = (
            products_clean["product_category_name_english"]
            .fillna(products_clean["product_category_name"])
            .fillna("unknown")
        )
        checks.append(
            QualityCheckResult(
                check_name="olist_product_category_translation_coverage",
                passed=True,
                affected_records=null_cats + untranslated,
                details={
                    "null_category_products": null_cats,
                    "untranslated_products_fallback": untranslated,
                },
            )
        )

        # Referential completeness checks
        orders_without_items = len(set(orders["order_id"]) - set(items["order_id"]))
        orders_without_payments = len(set(orders["order_id"]) - set(payments["order_id"]))
        checks.append(
            QualityCheckResult(
                check_name="olist_order_referential_completeness",
                passed=True,
                affected_records=orders_without_items + orders_without_payments,
                details={
                    "orders_without_items": orders_without_items,
                    "orders_without_payments": orders_without_payments,
                },
            )
        )

        seller_summary, monthly_seller = build_olist_seller_aggregates(
            orders_df=orders,
            items_df=items,
            reviews_df=reviews,
            sellers_df=sellers,
        )

        out_dir = processed_dir / source_dataset
        out_dir.mkdir(parents=True, exist_ok=True)
        orders_clean_path = out_dir / "olist_orders_clean.parquet"
        items_clean_path = out_dir / "olist_order_items_clean.parquet"
        products_clean_path = out_dir / "olist_products_clean.parquet"
        geo_path = out_dir / "olist_geo_centroids.parquet"
        seller_summary_path = out_dir / "olist_seller_summary.parquet"
        monthly_seller_path = out_dir / "olist_monthly_seller_revenue.parquet"

        orders.to_parquet(orders_clean_path, index=False)
        items.to_parquet(items_clean_path, index=False)
        products_clean.to_parquet(products_clean_path, index=False)
        geo_centroids.to_parquet(geo_path, index=False)
        seller_summary.to_parquet(seller_summary_path, index=False)
        monthly_seller.to_parquet(monthly_seller_path, index=False)

        if load_to_db and not seller_summary.empty:
            seller_db = seller_summary.copy()
            seller_db["batch_id"] = batch_id
            # Convert NaN floats to None for SQLAlchemy/Postgres
            seller_records = [
                {k: (None if pd.isna(v) else v) for k, v in rec.items()}
                for rec in seller_db.to_dict(orient="records")
            ]
            bulk_upsert_ignore(
                session,
                models.OlistSellerSummaryModel,
                seller_records,
                conflict_columns=["seller_id"],
            )

            monthly_db = monthly_seller.copy()
            monthly_db["batch_id"] = batch_id
            bulk_upsert_ignore(
                session,
                models.OlistMonthlySellerRevenueModel,
                monthly_db.to_dict(orient="records"),
                conflict_columns=["seller_id", "year_month"],
            )

        records_rejected = len(quarantined)
        records_processed = len(seller_summary) + len(monthly_seller)

        write_quarantine_and_quality_files(
            processed_dir / "quality_reports",
            batch_id,
            source_dataset,
            checks,
            quarantined,
            {
                "records_received_all_9_tables": records_received,
                "seller_summary_rows": len(seller_summary),
                "monthly_seller_rows": len(monthly_seller),
                "records_rejected": records_rejected,
                "geolocation_duplicates_removed": geo_exact_dups,
            },
        )
        save_quality_checks(session, batch_id, source_dataset, [c.to_dict() for c in checks])
        save_quarantined_rows(session, batch_id, source_dataset, "olist_orders", quarantined)
        finish_pipeline_run(
            session,
            batch_id,
            status="success",
            records_received=records_received,
            records_processed=records_processed,
            records_rejected=records_rejected,
            records_skipped_duplicate=geo_exact_dups,
        )
        return {
            "batch_id": batch_id,
            "source_dataset": source_dataset,
            "status": "success",
            "records_received": records_received,
            "records_processed": records_processed,
            "records_rejected": records_rejected,
            "geolocation_duplicates_removed": geo_exact_dups,
            "seller_summary_rows": len(seller_summary),
            "monthly_seller_rows": len(monthly_seller),
        }
    except Exception as exc:
        finish_pipeline_run(
            session,
            batch_id,
            status="failed",
            records_received=records_received,
            records_processed=0,
            records_rejected=len(quarantined),
            error_details=str(exc),
        )
        raise
