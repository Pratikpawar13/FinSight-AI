"""ETL pipeline for the UCI Default of Credit Card Clients dataset."""

from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from data_pipeline.cleaning import deduplicate_dataframe
from data_pipeline.db import (
    bulk_upsert_ignore,
    finish_pipeline_run,
    make_batch_id,
    models,
    save_quality_checks,
    save_quarantined_rows,
    start_pipeline_run,
)
from data_pipeline.validation import (
    QualityCheckResult,
    quarantine_mask,
    validate_required_columns,
    write_quarantine_and_quality_files,
)

UCI_FILENAME = "default of credit card clients.xls"
REQUIRED_COLUMNS = [
    "ID",
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
    "default payment next month",
]


def run_uci_pipeline(
    session: Session,
    raw_dir: Path,
    processed_dir: Path,
    load_to_db: bool = True,
) -> dict[str, Any]:
    """Extract, validate, clean, and store UCI Credit Default benchmark data."""
    source_dataset = "uci_credit_default"
    batch_id = make_batch_id(source_dataset)
    start_pipeline_run(session, batch_id, source_dataset)

    checks: list[QualityCheckResult] = []
    quarantined: list[dict[str, Any]] = []
    records_received = 0

    try:
        excel_path = raw_dir / UCI_FILENAME
        if not excel_path.exists():
            raise FileNotFoundError(f"UCI raw file not found: {excel_path}")

        df = pd.read_excel(excel_path, header=1)
        records_received = len(df)
        checks.append(validate_required_columns(df, REQUIRED_COLUMNS, source_dataset))

        # Quarantine null/non-positive IDs, invalid target labels, out-of-range age, or non-positive limits
        invalid_id = pd.to_numeric(df["ID"], errors="coerce").isna() | (
            pd.to_numeric(df["ID"], errors="coerce") <= 0
        )
        df = quarantine_mask(df, invalid_id, "invalid_or_missing_id", "uci_credit_records", quarantined)

        invalid_target = ~df["default payment next month"].isin([0, 1])
        df = quarantine_mask(
            df, invalid_target, "invalid_target_label", "uci_credit_records", quarantined
        )

        invalid_limit = pd.to_numeric(df["LIMIT_BAL"], errors="coerce") <= 0
        df = quarantine_mask(
            df, invalid_limit, "non_positive_limit_bal", "uci_credit_records", quarantined
        )

        invalid_age = ~pd.to_numeric(df["AGE"], errors="coerce").between(18, 100)
        df = quarantine_mask(df, invalid_age, "age_out_of_range", "uci_credit_records", quarantined)

        df, dup_count = deduplicate_dataframe(df, subset=["ID"])
        checks.append(
            QualityCheckResult(
                check_name="uci_duplicate_id_check",
                passed=dup_count == 0,
                affected_records=dup_count,
                details={"duplicates_removed": dup_count},
            )
        )

        # Standardize undocumented category codes (0, 5, 6 -> 4 'Other' for EDUCATION; 0 -> 3 'Other' for MARRIAGE)
        undoc_edu = int(df["EDUCATION"].isin([0, 5, 6]).sum())
        undoc_mar = int((df["MARRIAGE"] == 0).sum())
        df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
        df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
        checks.append(
            QualityCheckResult(
                check_name="uci_categorical_code_standardization",
                passed=True,
                affected_records=undoc_edu + undoc_mar,
                details={"education_remapped": undoc_edu, "marriage_remapped": undoc_mar},
            )
        )

        # Rename to clean lowercase warehouse schema
        renamed = df.rename(
            columns={
                "ID": "client_id",
                "LIMIT_BAL": "limit_bal",
                "SEX": "sex",
                "EDUCATION": "education",
                "MARRIAGE": "marriage",
                "AGE": "age",
                "PAY_0": "pay_0",
                "PAY_2": "pay_2",
                "PAY_3": "pay_3",
                "PAY_4": "pay_4",
                "PAY_5": "pay_5",
                "PAY_6": "pay_6",
                "BILL_AMT1": "bill_amt1",
                "BILL_AMT2": "bill_amt2",
                "BILL_AMT3": "bill_amt3",
                "BILL_AMT4": "bill_amt4",
                "BILL_AMT5": "bill_amt5",
                "BILL_AMT6": "bill_amt6",
                "PAY_AMT1": "pay_amt1",
                "PAY_AMT2": "pay_amt2",
                "PAY_AMT3": "pay_amt3",
                "PAY_AMT4": "pay_amt4",
                "PAY_AMT5": "pay_amt5",
                "PAY_AMT6": "pay_amt6",
                "default payment next month": "default_next_month",
            }
        ).copy()
        for col in renamed.columns:
            renamed[col] = renamed[col].astype(int)

        out_dir = processed_dir / source_dataset
        out_dir.mkdir(parents=True, exist_ok=True)
        parquet_path = out_dir / "uci_clean.parquet"
        renamed.to_parquet(parquet_path, index=False)

        if load_to_db and not renamed.empty:
            renamed["batch_id"] = batch_id
            records = renamed.to_dict(orient="records")
            bulk_upsert_ignore(
                session,
                models.UciCreditRecordModel,
                records,
                conflict_columns=["client_id"],
            )

        records_rejected = len(quarantined)
        records_processed = len(renamed)
        checks.append(
            QualityCheckResult(
                check_name="uci_null_check_after_cleaning",
                passed=int(renamed.isna().sum().sum()) == 0,
                affected_records=int(renamed.isna().sum().sum()),
                details={"default_rate": round(float(renamed["default_next_month"].mean()), 4)},
            )
        )

        write_quarantine_and_quality_files(
            processed_dir / "quality_reports",
            batch_id,
            source_dataset,
            checks,
            quarantined,
            {
                "records_received": records_received,
                "records_processed": records_processed,
                "records_rejected": records_rejected,
                "duplicates_removed": dup_count,
                "parquet_path": str(parquet_path),
            },
        )
        save_quality_checks(session, batch_id, source_dataset, [c.to_dict() for c in checks])
        save_quarantined_rows(session, batch_id, source_dataset, "uci_credit_records", quarantined)
        finish_pipeline_run(
            session,
            batch_id,
            status="success",
            records_received=records_received,
            records_processed=records_processed,
            records_rejected=records_rejected,
            records_skipped_duplicate=dup_count,
        )
        return {
            "batch_id": batch_id,
            "source_dataset": source_dataset,
            "status": "success",
            "records_received": records_received,
            "records_processed": records_processed,
            "records_rejected": records_rejected,
            "duplicates_removed": dup_count,
            "parquet_path": str(parquet_path),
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
