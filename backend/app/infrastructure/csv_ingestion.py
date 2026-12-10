"""Infrastructure adapter for validating and ingesting uploaded SME transaction CSVs."""

from decimal import Decimal
import io
import sys
from typing import Any

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import BASE_DIR
from app.infrastructure.database import models

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from data_pipeline.cleaning import compute_row_hash, deduplicate_dataframe, parse_date_column  # noqa: E402
from data_pipeline.db import (  # noqa: E402
    bulk_upsert_ignore,
    finish_pipeline_run,
    make_batch_id,
    replace_rows_for_keys,
    save_quality_checks,
    save_quarantined_rows,
    start_pipeline_run,
)
from data_pipeline.transformations import build_sme_daily_cashflow  # noqa: E402
from data_pipeline.validation import QualityCheckResult, quarantine_mask, validate_required_columns  # noqa: E402

REQUIRED_UPLOAD_COLUMNS = [
    "transaction_id",
    "business_id",
    "transaction_date",
    "description",
    "transaction_type",
    "category",
    "amount",
    "payment_method",
    "counterparty_id",
    "balance_after_transaction",
]


def ingest_uploaded_transactions_csv(
    session: Session,
    csv_bytes: bytes,
    filename: str,
    target_business_id: str | None = None,
) -> dict[str, Any]:
    """Validate, quarantine, deduplicate, and incrementally load an uploaded SME transactions CSV."""
    source_dataset = "csv_upload_transactions"
    batch_id = make_batch_id("upload_txn")
    start_pipeline_run(session, batch_id, source_dataset)

    checks: list[QualityCheckResult] = []
    quarantined: list[dict[str, Any]] = []
    records_received = 0

    try:
        if not csv_bytes.strip():
            raise ValueError("Uploaded CSV file is empty.")

        df = pd.read_csv(io.BytesIO(csv_bytes))
        records_received = len(df)
        if records_received == 0:
            raise ValueError("Uploaded CSV contains header only and 0 rows.")

        checks.append(validate_required_columns(df, REQUIRED_UPLOAD_COLUMNS, source_dataset))

        if target_business_id:
            mismatch_mask = df["business_id"].astype(str) != target_business_id
            df = quarantine_mask(
                df,
                mismatch_mask,
                f"business_id_mismatch_expected_{target_business_id}",
                "transactions",
                quarantined,
            )

        valid_biz_ids = set(session.scalars(select(models.BusinessModel.business_id)).all())

        df["transaction_date"] = parse_date_column(df["transaction_date"])
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
        df["balance_after_transaction"] = pd.to_numeric(
            df["balance_after_transaction"], errors="coerce"
        )

        bad_mask = (
            df["transaction_id"].isna()
            | (~df["business_id"].isin(valid_biz_ids))
            | df["transaction_date"].isna()
            | df["amount"].isna()
            | (df["amount"] <= 0)
            | (~df["transaction_type"].isin(["Credit", "Debit"]))
        )
        df = quarantine_mask(
            df, bad_mask, "invalid_transaction_amount_date_type_or_unknown_business", "transactions", quarantined
        )

        df, in_file_dups = deduplicate_dataframe(df, subset=["transaction_id"])
        skipped_dups = in_file_dups

        inserted_count = 0
        affected_businesses: list[str] = []

        if not df.empty:
            df["record_hash"] = compute_row_hash(
                df,
                [
                    "transaction_id",
                    "business_id",
                    "transaction_date",
                    "transaction_type",
                    "category",
                    "amount",
                ],
            )
            existing_hashes = set(session.scalars(select(models.TransactionModel.record_hash)).all())
            existing_ids = set(session.scalars(select(models.TransactionModel.transaction_id)).all())
            new_mask = (~df["record_hash"].isin(existing_hashes)) & (
                ~df["transaction_id"].isin(existing_ids)
            )
            skipped_dups += int((~new_mask).sum())
            new_df = df.loc[new_mask].copy()
            inserted_count = len(new_df)

            if not new_df.empty:
                affected_businesses = sorted(new_df["business_id"].unique().tolist())
                for col in ["amount", "balance_after_transaction"]:
                    new_df[col] = (
                        pd.to_numeric(new_df[col], errors="coerce")
                        .round(2)
                        .map(lambda x: Decimal(f"{x:.2f}"))
                    )
                new_df["batch_id"] = batch_id
                bulk_upsert_ignore(
                    session,
                    models.TransactionModel,
                    new_df.to_dict(orient="records"),
                    conflict_columns=["transaction_id"],
                )

                db_biz = pd.read_sql(
                    select(
                        models.BusinessModel.business_id,
                        models.BusinessModel.initial_cash_balance,
                    ).where(models.BusinessModel.business_id.in_(affected_businesses)),
                    session.bind,
                )
                db_txn = pd.read_sql(
                    select(
                        models.TransactionModel.business_id,
                        models.TransactionModel.transaction_date,
                        models.TransactionModel.transaction_type,
                        models.TransactionModel.amount,
                    ).where(models.TransactionModel.business_id.in_(affected_businesses)),
                    session.bind,
                )
                db_rep = pd.read_sql(
                    select(
                        models.LoanRepaymentModel.business_id,
                        models.LoanRepaymentModel.payment_date,
                        models.LoanRepaymentModel.amount_paid,
                    ).where(models.LoanRepaymentModel.business_id.in_(affected_businesses)),
                    session.bind,
                )
                daily_cf = build_sme_daily_cashflow(db_biz, db_txn, db_rep)
                replace_rows_for_keys(
                    session,
                    models.SmeDailyCashflowModel,
                    models.SmeDailyCashflowModel.business_id,
                    affected_businesses,
                    daily_cf.to_dict(orient="records"),
                )

        checks.append(
            QualityCheckResult(
                check_name="csv_upload_validation_and_dedup",
                passed=len(quarantined) == 0,
                affected_records=len(quarantined) + skipped_dups,
                details={
                    "filename": filename,
                    "inserted": inserted_count,
                    "duplicates_skipped": skipped_dups,
                    "quarantined": len(quarantined),
                },
            )
        )

        save_quality_checks(session, batch_id, source_dataset, [c.to_dict() for c in checks])
        save_quarantined_rows(session, batch_id, source_dataset, "transactions", quarantined)
        finish_pipeline_run(
            session,
            batch_id,
            status="success",
            records_received=records_received,
            records_processed=inserted_count,
            records_rejected=len(quarantined),
            records_skipped_duplicate=skipped_dups,
        )
        return {
            "batch_id": batch_id,
            "filename": filename,
            "status": "success",
            "records_received": records_received,
            "records_processed": inserted_count,
            "records_skipped_duplicate": skipped_dups,
            "records_rejected": len(quarantined),
            "affected_businesses": affected_businesses,
        }
    except Exception as exc:
        session.rollback()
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
