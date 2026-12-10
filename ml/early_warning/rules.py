"""Rule-based Early Financial Warning engine grounded in measurable indicators."""

from typing import Any


def evaluate_business_warnings(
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
    """Evaluate transparent financial warning rules without using hidden scenario labels."""
    warnings_out: list[dict[str, Any]] = []

    # 1. Current or predicted liquidity shortage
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
                "message": (
                    f"Projected 30-day minimum cash balance falls to INR {predicted_30d_min_balance:,.2f}."
                ),
                "evidence": {
                    "current_balance": round(current_balance, 2),
                    "predicted_30d_min_balance": round(predicted_30d_min_balance, 2),
                },
            }
        )

    # 2. Upcoming EMI coverage pressure
    if upcoming_30d_emi > 0 and current_balance < upcoming_30d_emi * 1.5:
        warnings_out.append(
            {
                "warning_type": "UPCOMING_REPAYMENT_PRESSURE",
                "severity": "high" if current_balance < upcoming_30d_emi else "medium",
                "message": (
                    f"Cash balance (INR {current_balance:,.2f}) provides tight coverage for "
                    f"upcoming loan EMI obligation (INR {upcoming_30d_emi:,.2f})."
                ),
                "evidence": {
                    "current_balance": round(current_balance, 2),
                    "upcoming_30d_emi": round(upcoming_30d_emi, 2),
                },
            }
        )

    # 3. Revenue contraction >= 15% MoM
    if prior_30d_revenue > 0:
        rev_change_pct = (recent_30d_revenue - prior_30d_revenue) / prior_30d_revenue * 100.0
        if rev_change_pct <= -15.0:
            warnings_out.append(
                {
                    "warning_type": "DECLINING_REVENUE",
                    "severity": "high" if rev_change_pct <= -30.0 else "medium",
                    "message": (
                        f"30-day revenue fell {abs(rev_change_pct):.1f}% "
                        f"(INR {prior_30d_revenue:,.0f} -> INR {recent_30d_revenue:,.0f})."
                    ),
                    "evidence": {
                        "recent_30d_revenue": round(recent_30d_revenue, 2),
                        "prior_30d_revenue": round(prior_30d_revenue, 2),
                        "change_pct": round(rev_change_pct, 2),
                    },
                }
            )

    # 4. Increasing expenses >= 20% MoM
    if prior_30d_expenses > 0:
        exp_change_pct = (recent_30d_expenses - prior_30d_expenses) / prior_30d_expenses * 100.0
        if exp_change_pct >= 20.0:
            warnings_out.append(
                {
                    "warning_type": "RISING_EXPENSES",
                    "severity": "medium",
                    "message": (
                        f"30-day operating expenses rose {exp_change_pct:.1f}% "
                        f"(INR {prior_30d_expenses:,.0f} -> INR {recent_30d_expenses:,.0f})."
                    ),
                    "evidence": {
                        "recent_30d_expenses": round(recent_30d_expenses, 2),
                        "prior_30d_expenses": round(prior_30d_expenses, 2),
                        "change_pct": round(exp_change_pct, 2),
                    },
                }
            )

    # 5. Delayed customer payments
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

    # 6. Unusual transaction spike
    if recent_anomaly_count >= 2:
        warnings_out.append(
            {
                "warning_type": "UNUSUAL_TRANSACTION_ACTIVITY",
                "severity": "low",
                "message": f"{recent_anomaly_count} unusual transactions flagged in the last 30 days for review.",
                "evidence": {"recent_anomaly_count": int(recent_anomaly_count)},
            }
        )

    return warnings_out
