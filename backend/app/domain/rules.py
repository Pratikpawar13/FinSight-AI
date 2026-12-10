"""Pure domain business rules (zero dependency on FastAPI, SQLAlchemy, or ML libs)."""

from typing import Any


def classify_credit_risk_band(probability_of_default: float) -> str:
    """Map calibrated default probability into risk categories."""
    if probability_of_default < 0.15:
        return "Low"
    if probability_of_default < 0.30:
        return "Moderate"
    if probability_of_default < 0.50:
        return "High"
    return "Critical"


def determine_financial_health_status(
    current_balance: float,
    net_cash_flow: float,
    upcoming_emi: float,
    overdue_receivables: float,
    outstanding_receivables: float,
) -> str:
    """Determine transparent SME financial health status from measurable indicators."""
    if current_balance < 0:
        return "Critical"
    overdue_ratio = (
        overdue_receivables / outstanding_receivables
        if outstanding_receivables > 0
        else 0.0
    )
    if (upcoming_emi > 0 and current_balance < upcoming_emi * 1.5) or (
        net_cash_flow < 0 and overdue_ratio >= 0.4
    ):
        return "Watch"
    if net_cash_flow < 0 or overdue_ratio >= 0.25:
        return "Moderate"
    return "Healthy"


def evaluate_early_warning_rules(
    current_balance: float,
    predicted_30d_min_balance: float,
    recent_30d_revenue: float,
    prior_30d_revenue: float,
    recent_30d_expenses: float,
    prior_30d_expenses: float,
    upcoming_30d_emi: float,
    avg_invoice_delay_days: float,
    overdue_receivables: float,
    total_open_receivables: float,
    recent_anomaly_count: int = 0,
) -> list[dict[str, Any]]:
    """Transparent financial warning rules grounded in measurable business indicators."""
    warnings_out: list[dict[str, Any]] = []

    if current_balance < 0:
        warnings_out.append(
            {
                "warning_type": "NEGATIVE_CURRENT_CASH",
                "severity": "critical",
                "message": f"Current unified cash balance is negative (INR {current_balance:,.2f}).",
                "evidence": {"current_balance": round(current_balance, 2)},
            }
        )
    elif predicted_30d_min_balance < 0:
        warnings_out.append(
            {
                "warning_type": "PROJECTED_LIQUIDITY_SHORTAGE",
                "severity": "high",
                "message": f"Projected 30-day minimum balance falls to INR {predicted_30d_min_balance:,.2f}.",
                "evidence": {
                    "current_balance": round(current_balance, 2),
                    "predicted_30d_min_balance": round(predicted_30d_min_balance, 2),
                },
            }
        )

    if upcoming_30d_emi > 0 and current_balance < upcoming_30d_emi * 1.5:
        warnings_out.append(
            {
                "warning_type": "UPCOMING_REPAYMENT_PRESSURE",
                "severity": "high" if current_balance < upcoming_30d_emi else "medium",
                "message": (
                    f"Cash balance (INR {current_balance:,.2f}) provides tight coverage for "
                    f"upcoming EMI (INR {upcoming_30d_emi:,.2f})."
                ),
                "evidence": {
                    "current_balance": round(current_balance, 2),
                    "upcoming_30d_emi": round(upcoming_30d_emi, 2),
                },
            }
        )

    if prior_30d_revenue > 0:
        rev_change_pct = (recent_30d_revenue - prior_30d_revenue) / prior_30d_revenue * 100.0
        if rev_change_pct <= -15.0:
            warnings_out.append(
                {
                    "warning_type": "DECLINING_REVENUE",
                    "severity": "high" if rev_change_pct <= -30.0 else "medium",
                    "message": (
                        f"30-day revenue declined {abs(rev_change_pct):.1f}% "
                        f"(INR {prior_30d_revenue:,.0f} -> INR {recent_30d_revenue:,.0f})."
                    ),
                    "evidence": {
                        "recent_30d_revenue": round(recent_30d_revenue, 2),
                        "prior_30d_revenue": round(prior_30d_revenue, 2),
                        "change_pct": round(rev_change_pct, 2),
                    },
                }
            )

    if prior_30d_expenses > 0:
        exp_change_pct = (recent_30d_expenses - prior_30d_expenses) / prior_30d_expenses * 100.0
        if exp_change_pct >= 20.0:
            warnings_out.append(
                {
                    "warning_type": "RISING_EXPENSES",
                    "severity": "medium",
                    "message": (
                        f"30-day expenses rose {exp_change_pct:.1f}% "
                        f"(INR {prior_30d_expenses:,.0f} -> INR {recent_30d_expenses:,.0f})."
                    ),
                    "evidence": {
                        "recent_30d_expenses": round(recent_30d_expenses, 2),
                        "prior_30d_expenses": round(prior_30d_expenses, 2),
                        "change_pct": round(exp_change_pct, 2),
                    },
                }
            )

    if avg_invoice_delay_days >= 15.0 or (
        total_open_receivables > 0 and (overdue_receivables / total_open_receivables) >= 0.40
    ):
        overdue_ratio = (
            overdue_receivables / total_open_receivables * 100.0
            if total_open_receivables > 0
            else 0.0
        )
        warnings_out.append(
            {
                "warning_type": "DELAYED_CUSTOMER_PAYMENTS",
                "severity": "medium",
                "message": (
                    f"Customer payment delays average {avg_invoice_delay_days:.1f} days "
                    f"({overdue_ratio:.0f}% of open receivables overdue)."
                ),
                "evidence": {
                    "avg_invoice_delay_days": round(avg_invoice_delay_days, 2),
                    "overdue_receivables": round(overdue_receivables, 2),
                    "total_open_receivables": round(total_open_receivables, 2),
                },
            }
        )

    if recent_anomaly_count >= 2:
        warnings_out.append(
            {
                "warning_type": "UNUSUAL_TRANSACTION_ACTIVITY",
                "severity": "low",
                "message": (
                    f"{recent_anomaly_count} unusual transactions flagged in the last 30 days for review."
                ),
                "evidence": {"recent_anomaly_count": int(recent_anomaly_count)},
            }
        )

    return warnings_out
