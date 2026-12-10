"""Pure domain entities for FinSight AI financial operations (framework-independent)."""

from dataclasses import dataclass, field
from datetime import date
from typing import Any


@dataclass(frozen=True)
class BusinessProfile:
    """Core SME profile entity."""

    business_id: str
    business_name: str
    industry: str
    business_location: str
    business_start_date: date
    initial_cash_balance: float
    scenario: str = "User Created"


@dataclass(frozen=True)
class FinancialHealthSummary:
    """Aggregated financial health indicators for a business over a date window."""

    business_id: str
    business_name: str
    industry: str
    start_date: date
    end_date: date
    current_unified_balance: float
    current_operating_balance: float
    total_revenue: float
    total_operating_expenses: float
    total_loan_repayments: float
    net_cash_flow: float
    outstanding_receivables: float
    overdue_receivables: float
    upcoming_emi_amount: float
    avg_invoice_delay_days: float
    health_status: str
    daily_series: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class CreditRiskResult:
    """Decision-support credit risk estimate (never an automated loan decision)."""

    dataset_schema: str
    model_name: str
    model_version: str
    probability_of_default: float
    risk_band: str
    top_factors: list[dict[str, Any]]
    decision_support_notice: str = (
        "Decision support estimate only. Final lending decisions require human analyst review."
    )
