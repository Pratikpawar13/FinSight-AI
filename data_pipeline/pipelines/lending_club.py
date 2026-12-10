"""Chunked ETL pipeline for LendingClub 2014-2018 resolved loans (origination features only)."""

from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from data_pipeline.cleaning import (
    parse_emp_length_years,
    parse_percentage_or_float,
    parse_term_months,
)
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

LENDING_CLUB_FILE = "accepted_2007_to_2018Q4.csv"

# Strictly origination-time features + target status (no post-origination leakage columns)
ORIGINATION_COLS = [
    "id",
    "issue_d",
    "loan_amnt",
    "term",
    "int_rate",
    "installment",
    "grade",
    "sub_grade",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "purpose",
    "addr_state",
    "dti",
    "delinq_2yrs",
    "fico_range_low",
    "fico_range_high",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "application_type",
    "loan_status",
]

RESOLVED_GOOD = {"Fully Paid"}
RESOLVED_BAD = {"Charged Off", "Default"}
RESOLVED_STATUSES = RESOLVED_GOOD | RESOLVED_BAD


def run_lending_club_pipeline(
    session: Session,
    raw_dir: Path,
    processed_dir: Path,
    issue_year_min: int = 2014,
    issue_year_max: int = 2018,
    db_sample_size: int = 200_000,
    random_state: int = 42,
    load_to_db: bool = True,
) -> dict[str, Any]:
    """Stream, validate, filter, and sample LendingClub 2014-2018 resolved loans."""
    source_dataset = "lending_club"
    batch_id = make_batch_id(source_dataset)
    start_pipeline_run(session, batch_id, source_dataset)

    checks: list[QualityCheckResult] = []
    quarantined: list[dict[str, Any]] = []
    records_received = 0
    excluded_outside_scope = 0
    schema_validated = False

    try:
        csv_path = raw_dir / LENDING_CLUB_FILE
        if not csv_path.exists():
            raise FileNotFoundError(f"LendingClub raw file not found: {csv_path}")

        cleaned_chunks: list[pd.DataFrame] = []

        for chunk in pd.read_csv(
            csv_path,
            usecols=lambda c: c in set(ORIGINATION_COLS),
            chunksize=150_000,
            low_memory=False,
        ):
            if not schema_validated:
                checks.append(
                    validate_required_columns(chunk, ORIGINATION_COLS, source_dataset)
                )
                schema_validated = True

            records_received += len(chunk)

            # Quarantine footer/corrupt rows (e.g., 33 summary rows with null loan_status)
            bad_footer = (
                chunk["loan_status"].isna()
                | chunk["issue_d"].isna()
                | chunk["id"].isna()
            )
            chunk = quarantine_mask(
                chunk,
                bad_footer,
                "missing_loan_status_or_issue_date_footer",
                "lending_club_loans",
                quarantined,
            )

            # Parse issue_d chronologically and keep 2014-2018 resolved loans only
            issue_dt = pd.to_datetime(chunk["issue_d"], format="%b-%Y", errors="coerce")
            invalid_dt = issue_dt.isna()
            chunk = quarantine_mask(
                chunk,
                invalid_dt,
                "unparseable_issue_date",
                "lending_club_loans",
                quarantined,
            )
            issue_dt = pd.to_datetime(chunk["issue_d"], format="%b-%Y")
            in_window = issue_dt.dt.year.between(issue_year_min, issue_year_max)
            is_resolved = chunk["loan_status"].isin(RESOLVED_STATUSES)
            keep_mask = in_window & is_resolved
            excluded_outside_scope += int((~keep_mask).sum())

            sub = chunk.loc[keep_mask].copy()
            if sub.empty:
                continue

            sub["issue_date"] = issue_dt.loc[keep_mask].dt.date
            sub["issue_year"] = issue_dt.loc[keep_mask].dt.year.astype(int)
            sub["loan_amnt"] = pd.to_numeric(sub["loan_amnt"], errors="coerce")
            sub["annual_inc"] = pd.to_numeric(sub["annual_inc"], errors="coerce")
            sub["int_rate"] = parse_percentage_or_float(sub["int_rate"])
            sub["revol_util"] = parse_percentage_or_float(sub["revol_util"])
            sub["term_months"] = parse_term_months(sub["term"])
            sub["emp_length_years"] = parse_emp_length_years(sub["emp_length"])
            sub["fico_mid"] = (
                pd.to_numeric(sub["fico_range_low"], errors="coerce")
                + pd.to_numeric(sub["fico_range_high"], errors="coerce")
            ) / 2.0
            sub["is_default"] = sub["loan_status"].isin(RESOLVED_BAD).astype(int)

            # Quarantine invalid amounts/incomes
            bad_amounts = (
                sub["loan_amnt"].isna()
                | (sub["loan_amnt"] <= 0)
                | sub["annual_inc"].isna()
                | (sub["annual_inc"] < 0)
                | sub["term_months"].isna()
                | sub["int_rate"].isna()
            )
            sub = quarantine_mask(
                sub,
                bad_amounts,
                "invalid_origination_financial_values",
                "lending_club_loans",
                quarantined,
            )

            out_cols = [
                "id",
                "issue_date",
                "issue_year",
                "loan_amnt",
                "term_months",
                "int_rate",
                "installment",
                "grade",
                "sub_grade",
                "emp_length_years",
                "home_ownership",
                "annual_inc",
                "verification_status",
                "purpose",
                "addr_state",
                "dti",
                "delinq_2yrs",
                "fico_mid",
                "open_acc",
                "pub_rec",
                "revol_bal",
                "revol_util",
                "total_acc",
                "application_type",
                "loan_status",
                "is_default",
            ]
            sub = sub[out_cols].rename(columns={"id": "loan_id"})
            sub["loan_id"] = sub["loan_id"].astype(str)
            sub["term_months"] = sub["term_months"].astype(int)
            cleaned_chunks.append(sub)

        full_df = (
            pd.concat(cleaned_chunks, ignore_index=True)
            if cleaned_chunks
            else pd.DataFrame()
        )
        full_df = full_df.drop_duplicates(subset=["loan_id"], keep="first")

        out_dir = processed_dir / source_dataset
        out_dir.mkdir(parents=True, exist_ok=True)
        full_parquet = out_dir / "lending_club_2014_2018_clean.parquet"
        full_df.to_parquet(full_parquet, index=False)

        # Reproducible time-and-target-stratified sample for DB serving & rapid experimentation
        if len(full_df) > db_sample_size and db_sample_size > 0:
            frac = db_sample_size / len(full_df)
            sample_df = (
                full_df.groupby(["issue_year", "is_default"], group_keys=False)
                .sample(frac=frac, random_state=random_state)
                .reset_index(drop=True)
            )
        else:
            sample_df = full_df.copy()

        sample_parquet = out_dir / "lending_club_2014_2018_sample.parquet"
        sample_df.to_parquet(sample_parquet, index=False)

        if load_to_db and not sample_df.empty:
            db_df = sample_df.copy()
            db_df["batch_id"] = batch_id
            db_records = [
                {k: (None if pd.isna(v) else v) for k, v in rec.items()}
                for rec in db_df.to_dict(orient="records")
            ]
            bulk_upsert_ignore(
                session,
                models.LendingClubLoanModel,
                db_records,
                conflict_columns=["loan_id"],
            )

        checks.append(
            QualityCheckResult(
                check_name="lending_club_chronological_scope_filter",
                passed=True,
                affected_records=excluded_outside_scope,
                details={
                    "issue_year_range": f"{issue_year_min}-{issue_year_max}",
                    "resolved_rows_retained": len(full_df),
                    "db_sample_rows": len(sample_df),
                    "default_rate_full": round(float(full_df["is_default"].mean()), 4)
                    if not full_df.empty
                    else 0.0,
                    "note": "Post-origination leakage columns excluded; 2018 has right-censoring bias.",
                },
            )
        )

        records_rejected = len(quarantined)
        records_processed = len(full_df)

        write_quarantine_and_quality_files(
            processed_dir / "quality_reports",
            batch_id,
            source_dataset,
            checks,
            quarantined,
            {
                "records_received": records_received,
                "records_processed_full_clean": records_processed,
                "records_loaded_db_sample": len(sample_df),
                "records_excluded_outside_scope": excluded_outside_scope,
                "records_rejected_quarantined": records_rejected,
                "full_parquet": str(full_parquet),
                "sample_parquet": str(sample_parquet),
            },
        )
        save_quality_checks(session, batch_id, source_dataset, [c.to_dict() for c in checks])
        save_quarantined_rows(session, batch_id, source_dataset, "lending_club_loans", quarantined)
        finish_pipeline_run(
            session,
            batch_id,
            status="success",
            records_received=records_received,
            records_processed=records_processed,
            records_rejected=records_rejected,
        )
        return {
            "batch_id": batch_id,
            "source_dataset": source_dataset,
            "status": "success",
            "records_received": records_received,
            "records_processed": records_processed,
            "db_sample_rows": len(sample_df),
            "records_rejected": records_rejected,
            "full_parquet": str(full_parquet),
            "sample_parquet": str(sample_parquet),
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
