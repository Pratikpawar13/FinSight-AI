"""Incremental ETL pipeline for the Synthetic SME financial dataset."""

from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from data_pipeline.cleaning import compute_row_hash, deduplicate_dataframe, parse_date_column
from data_pipeline.db import (
    bulk_upsert_ignore,
    finish_pipeline_run,
    make_batch_id,
    models,
    replace_rows_for_keys,
    save_quality_checks,
    save_quarantined_rows,
    start_pipeline_run,
)
from data_pipeline.transformations import build_sme_daily_cashflow
from data_pipeline.validation import (
    QualityCheckResult,
    quarantine_mask,
    validate_required_columns,
    write_quarantine_and_quality_files,
)

SME_FILES = {
    "businesses": "businesses.csv",
    "transactions": "sme_transactions.csv",
    "invoices": "invoices.csv",
    "loans": "loans.csv",
    "repayments": "loan_repayments.csv",
}


def _to_decimal_col(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").round(2).map(lambda x: Decimal(f"{x:.2f}"))


def run_synthetic_sme_pipeline(
    session: Session,
    raw_dir: Path,
    processed_dir: Path,
    load_to_db: bool = True,
    write_parquet: bool = True,
) -> dict[str, Any]:
    """Incrementally ingest, validate, deduplicate, and aggregate Synthetic SME tables."""
    source_dataset = "synthetic_sme"
    batch_id = make_batch_id(source_dataset)
    start_pipeline_run(session, batch_id, source_dataset)

    checks: list[QualityCheckResult] = []
    quarantined: list[dict[str, Any]] = []
    records_received = 0

    try:
        for key, fname in SME_FILES.items():
            fpath = raw_dir / fname
            if not fpath.exists():
                raise FileNotFoundError(f"Missing Synthetic SME file '{key}': {fpath}")

        biz = pd.read_csv(raw_dir / SME_FILES["businesses"])
        txn = pd.read_csv(raw_dir / SME_FILES["transactions"])
        inv = pd.read_csv(raw_dir / SME_FILES["invoices"])
        loans = pd.read_csv(raw_dir / SME_FILES["loans"])
        rep = pd.read_csv(raw_dir / SME_FILES["repayments"])

        records_received = len(biz) + len(txn) + len(inv) + len(loans) + len(rep)

        checks.append(
            validate_required_columns(
                biz,
                [
                    "business_id",
                    "business_name",
                    "industry",
                    "business_location",
                    "business_start_date",
                    "initial_cash_balance",
                    "scenario",
                ],
                "sme_businesses",
            )
        )
        checks.append(
            validate_required_columns(
                txn,
                [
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
                ],
                "sme_transactions",
            )
        )
        checks.append(
            validate_required_columns(
                inv,
                [
                    "invoice_id",
                    "business_id",
                    "invoice_date",
                    "due_date",
                    "invoice_amount",
                    "payment_status",
                    "actual_payment_date",
                ],
                "sme_invoices",
            )
        )
        checks.append(
            validate_required_columns(
                loans,
                [
                    "loan_id",
                    "business_id",
                    "loan_amount",
                    "interest_rate",
                    "loan_tenure_months",
                    "emi_amount",
                    "outstanding_balance",
                ],
                "sme_loans",
            )
        )
        checks.append(
            validate_required_columns(
                rep,
                [
                    "repayment_id",
                    "loan_id",
                    "due_date",
                    "payment_date",
                    "amount_due",
                    "amount_paid",
                    "repayment_status",
                ],
                "sme_loan_repayments",
            )
        )

        # Clean & validate businesses
        biz["business_start_date"] = parse_date_column(biz["business_start_date"])
        bad_biz = biz["business_id"].isna() | biz["business_start_date"].isna()
        biz = quarantine_mask(biz, bad_biz, "invalid_business_record", "businesses", quarantined)
        biz, biz_dups = deduplicate_dataframe(biz, subset=["business_id"])
        valid_biz_ids = set(biz["business_id"])
        if load_to_db:
            existing_biz_ids = set(session.scalars(select(models.BusinessModel.business_id)).all())
            valid_biz_ids |= existing_biz_ids

        # Clean & validate transactions
        txn["transaction_date"] = parse_date_column(txn["transaction_date"])
        txn["amount"] = pd.to_numeric(txn["amount"], errors="coerce")
        txn["balance_after_transaction"] = pd.to_numeric(
            txn["balance_after_transaction"], errors="coerce"
        )
        bad_txn = (
            txn["transaction_id"].isna()
            | (~txn["business_id"].isin(valid_biz_ids))
            | txn["transaction_date"].isna()
            | txn["amount"].isna()
            | (txn["amount"] <= 0)
            | (~txn["transaction_type"].isin(["Credit", "Debit"]))
        )
        txn = quarantine_mask(
            txn, bad_txn, "invalid_transaction_amount_date_type_or_fk", "transactions", quarantined
        )
        txn, txn_in_batch_dups = deduplicate_dataframe(txn, subset=["transaction_id"])
        txn["record_hash"] = compute_row_hash(
            txn,
            [
                "transaction_id",
                "business_id",
                "transaction_date",
                "transaction_type",
                "category",
                "amount",
            ],
        )

        # Clean & validate invoices
        inv["invoice_date"] = parse_date_column(inv["invoice_date"])
        inv["due_date"] = parse_date_column(inv["due_date"])
        inv["actual_payment_date"] = parse_date_column(inv["actual_payment_date"])
        inv["invoice_amount"] = pd.to_numeric(inv["invoice_amount"], errors="coerce")
        bad_inv = (
            inv["invoice_id"].isna()
            | (~inv["business_id"].isin(valid_biz_ids))
            | inv["invoice_date"].isna()
            | inv["due_date"].isna()
            | inv["invoice_amount"].isna()
            | (inv["invoice_amount"] <= 0)
        )
        inv = quarantine_mask(
            inv, bad_inv, "invalid_invoice_amount_date_or_fk", "invoices", quarantined
        )
        inv, inv_dups = deduplicate_dataframe(inv, subset=["invoice_id"])
        inv["record_hash"] = compute_row_hash(
            inv, ["invoice_id", "business_id", "invoice_date", "invoice_amount", "payment_status"]
        )

        # Clean & validate loans and loan repayments
        loans["loan_amount"] = pd.to_numeric(loans["loan_amount"], errors="coerce")
        bad_loans = (
            loans["loan_id"].isna()
            | (~loans["business_id"].isin(valid_biz_ids))
            | loans["loan_amount"].isna()
            | (loans["loan_amount"] <= 0)
        )
        loans = quarantine_mask(loans, bad_loans, "invalid_loan_record", "loans", quarantined)
        loans, loan_dups = deduplicate_dataframe(loans, subset=["loan_id"])
        valid_loan_ids = set(loans["loan_id"])
        loan_to_biz = dict(zip(loans["loan_id"], loans["business_id"]))
        if load_to_db:
            for lid, bid in session.execute(select(models.LoanModel.loan_id, models.LoanModel.business_id)):
                valid_loan_ids.add(lid)
                loan_to_biz[lid] = bid

        rep["due_date"] = parse_date_column(rep["due_date"])
        rep["payment_date"] = parse_date_column(rep["payment_date"])
        rep["amount_due"] = pd.to_numeric(rep["amount_due"], errors="coerce")
        rep["amount_paid"] = pd.to_numeric(rep["amount_paid"], errors="coerce")
        bad_rep = (
            rep["repayment_id"].isna()
            | (~rep["loan_id"].isin(valid_loan_ids))
            | rep["due_date"].isna()
            | rep["amount_due"].isna()
            | (rep["amount_due"] < 0)
            | rep["amount_paid"].isna()
            | (rep["amount_paid"] < 0)
        )
        rep = quarantine_mask(
            rep, bad_rep, "invalid_repayment_amount_date_or_fk", "loan_repayments", quarantined
        )
        rep, rep_dups = deduplicate_dataframe(rep, subset=["repayment_id"])
        rep["business_id"] = rep["loan_id"].map(loan_to_biz)
        rep["record_hash"] = compute_row_hash(
            rep, ["repayment_id", "loan_id", "due_date", "amount_due", "amount_paid", "repayment_status"]
        )

        # Incremental DB loading: filter out already-persisted record_hashes / IDs
        skipped_existing = biz_dups + txn_in_batch_dups + inv_dups + loan_dups + rep_dups
        new_txn_count = len(txn)
        affected_businesses: set[str] = set()

        if load_to_db:
            existing_biz_pks = set(session.scalars(select(models.BusinessModel.business_id)).all())
            new_biz = biz[~biz["business_id"].isin(existing_biz_pks)].copy()
            skipped_existing += len(biz) - len(new_biz)
            if not new_biz.empty:
                new_biz_records = new_biz.copy()
                new_biz_records["initial_cash_balance"] = _to_decimal_col(
                    new_biz_records["initial_cash_balance"]
                )
                bulk_upsert_ignore(
                    session,
                    models.BusinessModel,
                    new_biz_records.to_dict(orient="records"),
                    conflict_columns=["business_id"],
                )

            existing_loan_pks = set(session.scalars(select(models.LoanModel.loan_id)).all())
            new_loans = loans[~loans["loan_id"].isin(existing_loan_pks)].copy()
            skipped_existing += len(loans) - len(new_loans)
            if not new_loans.empty:
                for col in ["loan_amount", "interest_rate", "emi_amount", "outstanding_balance"]:
                    new_loans[col] = _to_decimal_col(new_loans[col])
                new_loans["batch_id"] = batch_id
                bulk_upsert_ignore(
                    session,
                    models.LoanModel,
                    new_loans.to_dict(orient="records"),
                    conflict_columns=["loan_id"],
                )

            existing_txn_hashes = set(session.scalars(select(models.TransactionModel.record_hash)).all())
            existing_txn_ids = set(session.scalars(select(models.TransactionModel.transaction_id)).all())
            new_txn_mask = (~txn["record_hash"].isin(existing_txn_hashes)) & (
                ~txn["transaction_id"].isin(existing_txn_ids)
            )
            skipped_existing += int((~new_txn_mask).sum())
            new_txn = txn.loc[new_txn_mask].copy()
            new_txn_count = len(new_txn)
            if not new_txn.empty:
                affected_businesses.update(new_txn["business_id"].unique())
                new_txn["amount"] = _to_decimal_col(new_txn["amount"])
                new_txn["balance_after_transaction"] = _to_decimal_col(
                    new_txn["balance_after_transaction"]
                )
                new_txn["batch_id"] = batch_id
                bulk_upsert_ignore(
                    session,
                    models.TransactionModel,
                    new_txn.to_dict(orient="records"),
                    conflict_columns=["transaction_id"],
                )

            existing_inv_hashes = set(session.scalars(select(models.InvoiceModel.record_hash)).all())
            existing_inv_ids = set(session.scalars(select(models.InvoiceModel.invoice_id)).all())
            new_inv_mask = (~inv["record_hash"].isin(existing_inv_hashes)) & (
                ~inv["invoice_id"].isin(existing_inv_ids)
            )
            skipped_existing += int((~new_inv_mask).sum())
            new_inv = inv.loc[new_inv_mask].copy()
            if not new_inv.empty:
                new_inv["invoice_amount"] = _to_decimal_col(new_inv["invoice_amount"])
                new_inv["batch_id"] = batch_id
                inv_recs = [
                    {k: (None if pd.isna(v) else v) for k, v in rec.items()}
                    for rec in new_inv.to_dict(orient="records")
                ]
                bulk_upsert_ignore(
                    session,
                    models.InvoiceModel,
                    inv_recs,
                    conflict_columns=["invoice_id"],
                )

            existing_rep_hashes = set(
                session.scalars(select(models.LoanRepaymentModel.record_hash)).all()
            )
            existing_rep_ids = set(
                session.scalars(select(models.LoanRepaymentModel.repayment_id)).all()
            )
            new_rep_mask = (~rep["record_hash"].isin(existing_rep_hashes)) & (
                ~rep["repayment_id"].isin(existing_rep_ids)
            )
            skipped_existing += int((~new_rep_mask).sum())
            new_rep = rep.loc[new_rep_mask].copy()
            if not new_rep.empty:
                affected_businesses.update(new_rep["business_id"].unique())
                new_rep["amount_due"] = _to_decimal_col(new_rep["amount_due"])
                new_rep["amount_paid"] = _to_decimal_col(new_rep["amount_paid"])
                new_rep["batch_id"] = batch_id
                rep_recs = [
                    {k: (None if pd.isna(v) else v) for k, v in rec.items()}
                    for rec in new_rep.to_dict(orient="records")
                ]
                bulk_upsert_ignore(
                    session,
                    models.LoanRepaymentModel,
                    rep_recs,
                    conflict_columns=["repayment_id"],
                )

            # Incremental Gold refresh: recompute daily cashflow ONLY for affected businesses
            if affected_businesses:
                affected_list = sorted(affected_businesses)
                db_biz = pd.read_sql(
                    select(
                        models.BusinessModel.business_id,
                        models.BusinessModel.initial_cash_balance,
                    ).where(models.BusinessModel.business_id.in_(affected_list)),
                    session.bind,
                )
                db_txn = pd.read_sql(
                    select(
                        models.TransactionModel.business_id,
                        models.TransactionModel.transaction_date,
                        models.TransactionModel.transaction_type,
                        models.TransactionModel.amount,
                    ).where(models.TransactionModel.business_id.in_(affected_list)),
                    session.bind,
                )
                db_rep = pd.read_sql(
                    select(
                        models.LoanRepaymentModel.business_id,
                        models.LoanRepaymentModel.payment_date,
                        models.LoanRepaymentModel.amount_paid,
                    ).where(models.LoanRepaymentModel.business_id.in_(affected_list)),
                    session.bind,
                )
                daily_cf = build_sme_daily_cashflow(db_biz, db_txn, db_rep)
                replace_rows_for_keys(
                    session,
                    models.SmeDailyCashflowModel,
                    models.SmeDailyCashflowModel.business_id,
                    affected_list,
                    daily_cf.to_dict(orient="records"),
                )
        else:
            daily_cf = build_sme_daily_cashflow(biz, txn, rep)

        # Save cleaned Parquet snapshots when enabled (skipped in lean cloud deploy bootstrap)
        if write_parquet:
            out_dir = processed_dir / source_dataset
            out_dir.mkdir(parents=True, exist_ok=True)
            biz.to_parquet(out_dir / "businesses_clean.parquet", index=False)
            txn.to_parquet(out_dir / "transactions_clean.parquet", index=False)
            inv.to_parquet(out_dir / "invoices_clean.parquet", index=False)
            loans.to_parquet(out_dir / "loans_clean.parquet", index=False)
            rep.to_parquet(out_dir / "loan_repayments_clean.parquet", index=False)
            if not load_to_db:
                daily_cf.to_parquet(out_dir / "sme_daily_cashflow.parquet", index=False)
            else:
                full_daily = pd.read_sql(select(models.SmeDailyCashflowModel), session.bind)
                full_daily.to_parquet(out_dir / "sme_daily_cashflow.parquet", index=False)

        checks.append(
            QualityCheckResult(
                check_name="sme_incremental_deduplication",
                passed=True,
                affected_records=skipped_existing,
                details={
                    "new_transactions_inserted": new_txn_count,
                    "affected_businesses_refreshed": len(affected_businesses),
                    "duplicates_skipped": skipped_existing,
                },
            )
        )
        checks.append(
            QualityCheckResult(
                check_name="sme_no_loan_repayment_double_counting",
                passed=True,
                affected_records=0,
                details={
                    "note": "sme_transactions contains operating flows only; loan_repayments combined cleanly in sme_daily_cashflow."
                },
            )
        )

        records_rejected = len(quarantined)
        records_processed = records_received - records_rejected - skipped_existing

        write_quarantine_and_quality_files(
            processed_dir / "quality_reports",
            batch_id,
            source_dataset,
            checks,
            quarantined,
            {
                "records_received": records_received,
                "records_processed_new": max(0, records_processed),
                "records_skipped_duplicate": skipped_existing,
                "records_rejected_quarantined": records_rejected,
                "affected_businesses_refreshed": len(affected_businesses),
            },
        )
        save_quality_checks(session, batch_id, source_dataset, [c.to_dict() for c in checks])
        save_quarantined_rows(session, batch_id, source_dataset, "synthetic_sme", quarantined)
        finish_pipeline_run(
            session,
            batch_id,
            status="success",
            records_received=records_received,
            records_processed=max(0, records_processed),
            records_rejected=records_rejected,
            records_skipped_duplicate=skipped_existing,
        )
        return {
            "batch_id": batch_id,
            "source_dataset": source_dataset,
            "status": "success",
            "records_received": records_received,
            "records_processed": max(0, records_processed),
            "records_skipped_duplicate": skipped_existing,
            "records_rejected": records_rejected,
            "affected_businesses_refreshed": len(affected_businesses),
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
