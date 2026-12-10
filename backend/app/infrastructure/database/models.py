"""SQLAlchemy ORM models for operational data, analytics tables, ETL tracking, and ML registry."""

from datetime import date, datetime, timezone
from decimal import Decimal

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    Numeric,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.infrastructure.database.session import Base


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Data Engineering Pipeline Tracking & Quarantine
# ---------------------------------------------------------------------------


class PipelineRunModel(Base):
    """Tracks execution metadata and record counts for each ETL batch."""

    __tablename__ = "pipeline_runs"

    batch_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_dataset: Mapped[str] = mapped_column(String(64), index=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    status: Mapped[str] = mapped_column(String(32), index=True)
    records_received: Mapped[int] = mapped_column(Integer, default=0)
    records_processed: Mapped[int] = mapped_column(Integer, default=0)
    records_rejected: Mapped[int] = mapped_column(Integer, default=0)
    records_skipped_duplicate: Mapped[int] = mapped_column(Integer, default=0)
    error_details: Mapped[str | None] = mapped_column(Text, nullable=True)


class DataQualityReportModel(Base):
    """Stores individual validation and quality rule outcomes per pipeline batch."""

    __tablename__ = "data_quality_reports"

    report_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    batch_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("pipeline_runs.batch_id", ondelete="CASCADE"), index=True
    )
    source_dataset: Mapped[str] = mapped_column(String(64), index=True)
    check_name: Mapped[str] = mapped_column(String(128))
    passed: Mapped[bool] = mapped_column(Boolean)
    affected_records: Mapped[int] = mapped_column(Integer, default=0)
    details_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class QuarantinedRecordModel(Base):
    """Stores rejected invalid rows rather than silently discarding them."""

    __tablename__ = "quarantined_records"

    quarantine_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    batch_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("pipeline_runs.batch_id", ondelete="CASCADE"), index=True
    )
    source_dataset: Mapped[str] = mapped_column(String(64), index=True)
    table_name: Mapped[str] = mapped_column(String(64))
    raw_payload_json: Mapped[dict] = mapped_column(JSON)
    rejection_reason: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


# ---------------------------------------------------------------------------
# Synthetic SME Operational & Unified Daily Cash Flow Tables
# ---------------------------------------------------------------------------


class BusinessModel(Base):
    """SME business profile."""

    __tablename__ = "businesses"

    business_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    business_name: Mapped[str] = mapped_column(String(255))
    industry: Mapped[str] = mapped_column(String(100), index=True)
    business_location: Mapped[str] = mapped_column(String(150))
    business_start_date: Mapped[date] = mapped_column(Date)
    initial_cash_balance: Mapped[Decimal] = mapped_column(Numeric(16, 2))
    scenario: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class TransactionModel(Base):
    """Cleaned SME cash ledger transactions with deterministic record_hash for incremental dedup."""

    __tablename__ = "transactions"

    transaction_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    business_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("businesses.business_id", ondelete="CASCADE"), index=True
    )
    transaction_date: Mapped[date] = mapped_column(Date, index=True)
    description: Mapped[str] = mapped_column(Text)
    transaction_type: Mapped[str] = mapped_column(String(16))
    category: Mapped[str] = mapped_column(String(64), index=True)
    predicted_category: Mapped[str | None] = mapped_column(String(64), nullable=True)
    user_verified_category: Mapped[str | None] = mapped_column(String(64), nullable=True)
    amount: Mapped[Decimal] = mapped_column(Numeric(16, 2))
    payment_method: Mapped[str] = mapped_column(String(32))
    counterparty_id: Mapped[str] = mapped_column(String(64))
    balance_after_transaction: Mapped[Decimal] = mapped_column(Numeric(16, 2))
    record_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    batch_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("pipeline_runs.batch_id"), index=True
    )


class InvoiceModel(Base):
    """SME customer invoices and payment outcomes."""

    __tablename__ = "invoices"

    invoice_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    business_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("businesses.business_id", ondelete="CASCADE"), index=True
    )
    invoice_date: Mapped[date] = mapped_column(Date)
    due_date: Mapped[date] = mapped_column(Date, index=True)
    invoice_amount: Mapped[Decimal] = mapped_column(Numeric(16, 2))
    payment_status: Mapped[str] = mapped_column(String(32), index=True)
    actual_payment_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    record_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    batch_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("pipeline_runs.batch_id"), index=True
    )


class LoanModel(Base):
    """SME loan records."""

    __tablename__ = "loans"

    loan_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    business_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("businesses.business_id", ondelete="CASCADE"), index=True
    )
    loan_amount: Mapped[Decimal] = mapped_column(Numeric(16, 2))
    interest_rate: Mapped[Decimal] = mapped_column(Numeric(8, 4))
    loan_tenure_months: Mapped[int] = mapped_column(Integer)
    emi_amount: Mapped[Decimal] = mapped_column(Numeric(16, 2))
    outstanding_balance: Mapped[Decimal] = mapped_column(Numeric(16, 2))
    batch_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("pipeline_runs.batch_id"), index=True
    )


class LoanRepaymentModel(Base):
    """SME loan repayment records (stored separately from operating ledger to avoid double-counting)."""

    __tablename__ = "loan_repayments"

    repayment_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    loan_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("loans.loan_id", ondelete="CASCADE"), index=True
    )
    business_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("businesses.business_id", ondelete="CASCADE"), index=True
    )
    due_date: Mapped[date] = mapped_column(Date, index=True)
    payment_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    amount_due: Mapped[Decimal] = mapped_column(Numeric(16, 2))
    amount_paid: Mapped[Decimal] = mapped_column(Numeric(16, 2))
    repayment_status: Mapped[str] = mapped_column(String(32), index=True)
    record_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    batch_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("pipeline_runs.batch_id"), index=True
    )


class SmeDailyCashflowModel(Base):
    """Gold-layer daily unified cash flow combining operating transactions and loan repayments."""

    __tablename__ = "sme_daily_cashflow"

    business_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("businesses.business_id", ondelete="CASCADE"), primary_key=True
    )
    flow_date: Mapped[date] = mapped_column(Date, primary_key=True)
    operating_inflow: Mapped[Decimal] = mapped_column(Numeric(16, 2))
    operating_outflow: Mapped[Decimal] = mapped_column(Numeric(16, 2))
    loan_repayment_outflow: Mapped[Decimal] = mapped_column(Numeric(16, 2))
    net_cash_flow: Mapped[Decimal] = mapped_column(Numeric(16, 2))
    operating_closing_balance: Mapped[Decimal] = mapped_column(Numeric(16, 2))
    unified_closing_balance: Mapped[Decimal] = mapped_column(Numeric(16, 2))


# ---------------------------------------------------------------------------
# Public Benchmark & Data Engineering Warehouse Tables
# ---------------------------------------------------------------------------


class OlistSellerSummaryModel(Base):
    """Seller-level business warehouse table built from multi-table Olist joins."""

    __tablename__ = "olist_seller_summary"

    seller_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    seller_city: Mapped[str] = mapped_column(String(120))
    seller_state: Mapped[str] = mapped_column(String(16), index=True)
    total_orders: Mapped[int] = mapped_column(Integer)
    delivered_orders: Mapped[int] = mapped_column(Integer)
    total_gmv: Mapped[Decimal] = mapped_column(Numeric(16, 2))
    total_freight: Mapped[Decimal] = mapped_column(Numeric(16, 2))
    avg_review_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    late_delivery_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    first_order_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    last_order_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    batch_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("pipeline_runs.batch_id"), index=True
    )


class OlistMonthlySellerRevenueModel(Base):
    """Monthly seller-level order and revenue aggregates from Olist."""

    __tablename__ = "olist_monthly_seller_revenue"
    __table_args__ = (
        UniqueConstraint("seller_id", "year_month", name="uq_olist_seller_month"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    seller_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("olist_seller_summary.seller_id", ondelete="CASCADE"), index=True
    )
    year_month: Mapped[str] = mapped_column(String(7), index=True)
    order_count: Mapped[int] = mapped_column(Integer)
    item_revenue: Mapped[Decimal] = mapped_column(Numeric(16, 2))
    freight_value: Mapped[Decimal] = mapped_column(Numeric(16, 2))
    batch_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("pipeline_runs.batch_id"), index=True
    )


class UciCreditRecordModel(Base):
    """Cleaned UCI Default of Credit Card Clients benchmark records."""

    __tablename__ = "uci_credit_records"

    client_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    limit_bal: Mapped[int] = mapped_column(Integer)
    sex: Mapped[int] = mapped_column(Integer)
    education: Mapped[int] = mapped_column(Integer)
    marriage: Mapped[int] = mapped_column(Integer)
    age: Mapped[int] = mapped_column(Integer)
    pay_0: Mapped[int] = mapped_column(Integer)
    pay_2: Mapped[int] = mapped_column(Integer)
    pay_3: Mapped[int] = mapped_column(Integer)
    pay_4: Mapped[int] = mapped_column(Integer)
    pay_5: Mapped[int] = mapped_column(Integer)
    pay_6: Mapped[int] = mapped_column(Integer)
    bill_amt1: Mapped[int] = mapped_column(Integer)
    bill_amt2: Mapped[int] = mapped_column(Integer)
    bill_amt3: Mapped[int] = mapped_column(Integer)
    bill_amt4: Mapped[int] = mapped_column(Integer)
    bill_amt5: Mapped[int] = mapped_column(Integer)
    bill_amt6: Mapped[int] = mapped_column(Integer)
    pay_amt1: Mapped[int] = mapped_column(Integer)
    pay_amt2: Mapped[int] = mapped_column(Integer)
    pay_amt3: Mapped[int] = mapped_column(Integer)
    pay_amt4: Mapped[int] = mapped_column(Integer)
    pay_amt5: Mapped[int] = mapped_column(Integer)
    pay_amt6: Mapped[int] = mapped_column(Integer)
    default_next_month: Mapped[int] = mapped_column(Integer, index=True)
    batch_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("pipeline_runs.batch_id"), index=True
    )


class LendingClubLoanModel(Base):
    """Cleaned LendingClub 2014-2018 resolved loans (origination features only, no leakage)."""

    __tablename__ = "lending_club_loans"

    loan_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    issue_date: Mapped[date] = mapped_column(Date, index=True)
    issue_year: Mapped[int] = mapped_column(Integer, index=True)
    loan_amnt: Mapped[float] = mapped_column(Float)
    term_months: Mapped[int] = mapped_column(Integer)
    int_rate: Mapped[float] = mapped_column(Float)
    installment: Mapped[float] = mapped_column(Float)
    grade: Mapped[str] = mapped_column(String(8), index=True)
    sub_grade: Mapped[str] = mapped_column(String(8))
    emp_length_years: Mapped[float | None] = mapped_column(Float, nullable=True)
    home_ownership: Mapped[str] = mapped_column(String(32))
    annual_inc: Mapped[float] = mapped_column(Float)
    verification_status: Mapped[str] = mapped_column(String(64))
    purpose: Mapped[str] = mapped_column(String(64), index=True)
    addr_state: Mapped[str] = mapped_column(String(16))
    dti: Mapped[float | None] = mapped_column(Float, nullable=True)
    delinq_2yrs: Mapped[float | None] = mapped_column(Float, nullable=True)
    fico_mid: Mapped[float | None] = mapped_column(Float, nullable=True)
    open_acc: Mapped[float | None] = mapped_column(Float, nullable=True)
    pub_rec: Mapped[float | None] = mapped_column(Float, nullable=True)
    revol_bal: Mapped[float | None] = mapped_column(Float, nullable=True)
    revol_util: Mapped[float | None] = mapped_column(Float, nullable=True)
    total_acc: Mapped[float | None] = mapped_column(Float, nullable=True)
    application_type: Mapped[str] = mapped_column(String(32))
    loan_status: Mapped[str] = mapped_column(String(64))
    is_default: Mapped[int] = mapped_column(Integer, index=True)
    batch_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("pipeline_runs.batch_id"), index=True
    )


# ---------------------------------------------------------------------------
# ML Registry, Prediction Audit, Anomaly & Early Warning Tables
# ---------------------------------------------------------------------------


class ModelRegistryModel(Base):
    """Stores trained ML model versions, metrics, and artifact paths."""

    __tablename__ = "model_registry"

    model_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    module_name: Mapped[str] = mapped_column(String(64), index=True)
    model_name: Mapped[str] = mapped_column(String(64))
    version: Mapped[str] = mapped_column(String(32))
    dataset_source: Mapped[str] = mapped_column(String(64))
    metrics_json: Mapped[dict] = mapped_column(JSON, default=dict)
    artifact_path: Mapped[str] = mapped_column(String(255))
    is_active: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class CreditPredictionModel(Base):
    """Audit trail of credit risk predictions and SHAP factor contributions."""

    __tablename__ = "credit_predictions"

    prediction_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    business_id: Mapped[str | None] = mapped_column(
        String(32), ForeignKey("businesses.business_id", ondelete="SET NULL"), nullable=True
    )
    model_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("model_registry.model_id", ondelete="SET NULL"), nullable=True
    )
    dataset_schema: Mapped[str] = mapped_column(String(64))
    input_features_json: Mapped[dict] = mapped_column(JSON)
    probability_of_default: Mapped[float] = mapped_column(Float)
    risk_band: Mapped[str] = mapped_column(String(32))
    shap_factors_json: Mapped[list] = mapped_column(JSON, default=list)
    analyst_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class CashflowForecastModel(Base):
    """Persisted cash flow forecast points and scenario simulations."""

    __tablename__ = "cashflow_forecasts"

    forecast_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    business_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("businesses.business_id", ondelete="CASCADE"), index=True
    )
    model_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("model_registry.model_id", ondelete="SET NULL"), nullable=True
    )
    horizon_days: Mapped[int] = mapped_column(Integer)
    forecast_date: Mapped[date] = mapped_column(Date, index=True)
    predicted_inflow: Mapped[Decimal] = mapped_column(Numeric(16, 2))
    predicted_outflow: Mapped[Decimal] = mapped_column(Numeric(16, 2))
    predicted_balance: Mapped[Decimal] = mapped_column(Numeric(16, 2))
    lower_bound: Mapped[Decimal | None] = mapped_column(Numeric(16, 2), nullable=True)
    upper_bound: Mapped[Decimal | None] = mapped_column(Numeric(16, 2), nullable=True)
    is_scenario: Mapped[bool] = mapped_column(Boolean, default=False)
    scenario_params_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class AnomalyAlertModel(Base):
    """Flagged unusual transactions awaiting analyst review."""

    __tablename__ = "anomaly_alerts"

    anomaly_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("transactions.transaction_id", ondelete="CASCADE"), index=True
    )
    business_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("businesses.business_id", ondelete="CASCADE"), index=True
    )
    model_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("model_registry.model_id", ondelete="SET NULL"), nullable=True
    )
    anomaly_score: Mapped[float] = mapped_column(Float)
    reason_summary: Mapped[str] = mapped_column(Text)
    review_status: Mapped[str] = mapped_column(String(32), default="pending_review")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class EarlyWarningModel(Base):
    """Explainable financial stress warnings generated from indicators and forecasts."""

    __tablename__ = "early_warnings"

    warning_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    business_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("businesses.business_id", ondelete="CASCADE"), index=True
    )
    severity: Mapped[str] = mapped_column(String(32), index=True)
    warning_type: Mapped[str] = mapped_column(String(64))
    message: Mapped[str] = mapped_column(Text)
    evidence_json: Mapped[dict] = mapped_column(JSON, default=dict)
    is_acknowledged: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)
