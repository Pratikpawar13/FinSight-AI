"""SQLAlchemy implementation of FinancialRepository."""

from datetime import date
from decimal import Decimal
from typing import Any

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.domain.entities.financial import BusinessProfile
from app.infrastructure.database import models


class SqlAlchemyFinancialRepository:
    """PostgreSQL repository for SME businesses, transactions, invoices, and loans."""

    def __init__(self, session: Session) -> None:
        self._db = session

    def list_businesses(self) -> list[dict[str, Any]]:
        """List all businesses with latest unified cash balance and active EMI."""
        businesses = self._db.scalars(
            select(models.BusinessModel).order_by(models.BusinessModel.business_id)
        ).all()

        latest_subq = (
            select(
                models.SmeDailyCashflowModel.business_id,
                func.max(models.SmeDailyCashflowModel.flow_date).label("max_date"),
            )
            .group_by(models.SmeDailyCashflowModel.business_id)
            .subquery()
        )
        latest_balances = {
            row.business_id: float(row.unified_closing_balance)
            for row in self._db.execute(
                select(
                    models.SmeDailyCashflowModel.business_id,
                    models.SmeDailyCashflowModel.unified_closing_balance,
                ).join(
                    latest_subq,
                    (models.SmeDailyCashflowModel.business_id == latest_subq.c.business_id)
                    & (models.SmeDailyCashflowModel.flow_date == latest_subq.c.max_date),
                )
            )
        }
        loans_by_biz = {
            row.business_id: float(row.emi_amount)
            for row in self._db.scalars(select(models.LoanModel)).all()
        }

        return [
            {
                "business_id": b.business_id,
                "business_name": b.business_name,
                "industry": b.industry,
                "business_location": b.business_location,
                "business_start_date": b.business_start_date.isoformat(),
                "initial_cash_balance": float(b.initial_cash_balance),
                "latest_unified_balance": latest_balances.get(
                    b.business_id, float(b.initial_cash_balance)
                ),
                "emi_amount": loans_by_biz.get(b.business_id, 0.0),
                "demo_scenario": b.scenario,
            }
            for b in businesses
        ]

    def get_business(self, business_id: str) -> BusinessProfile | None:
        row = self._db.get(models.BusinessModel, business_id)
        if row is None:
            return None
        return BusinessProfile(
            business_id=row.business_id,
            business_name=row.business_name,
            industry=row.industry,
            business_location=row.business_location,
            business_start_date=row.business_start_date,
            initial_cash_balance=float(row.initial_cash_balance),
            scenario=row.scenario,
        )

    def create_business(self, profile: BusinessProfile) -> BusinessProfile:
        if self._db.get(models.BusinessModel, profile.business_id) is not None:
            raise ValueError(f"Business '{profile.business_id}' already exists.")
        model = models.BusinessModel(
            business_id=profile.business_id,
            business_name=profile.business_name,
            industry=profile.industry,
            business_location=profile.business_location,
            business_start_date=profile.business_start_date,
            initial_cash_balance=Decimal(f"{profile.initial_cash_balance:.2f}"),
            scenario=profile.scenario,
        )
        self._db.add(model)
        self._db.commit()
        return profile

    def get_financial_health_data(
        self,
        business_id: str,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> dict[str, Any] | None:
        biz = self._db.get(models.BusinessModel, business_id)
        if biz is None:
            return None

        cf_stmt = (
            select(models.SmeDailyCashflowModel)
            .where(models.SmeDailyCashflowModel.business_id == business_id)
            .order_by(models.SmeDailyCashflowModel.flow_date)
        )
        if start_date is not None:
            cf_stmt = cf_stmt.where(models.SmeDailyCashflowModel.flow_date >= start_date)
        if end_date is not None:
            cf_stmt = cf_stmt.where(models.SmeDailyCashflowModel.flow_date <= end_date)
        cf_rows = self._db.scalars(cf_stmt).all()

        # Latest overall balance regardless of filter window, or within window end_date
        latest_stmt = (
            select(models.SmeDailyCashflowModel)
            .where(models.SmeDailyCashflowModel.business_id == business_id)
            .order_by(models.SmeDailyCashflowModel.flow_date.desc())
            .limit(1)
        )
        if end_date is not None:
            latest_stmt = latest_stmt.where(models.SmeDailyCashflowModel.flow_date <= end_date)
        latest_row = self._db.scalars(latest_stmt).first()

        current_unified = (
            float(latest_row.unified_closing_balance)
            if latest_row is not None
            else float(biz.initial_cash_balance)
        )
        current_operating = (
            float(latest_row.operating_closing_balance)
            if latest_row is not None
            else float(biz.initial_cash_balance)
        )
        ref_date = latest_row.flow_date if latest_row is not None else (end_date or date.today())

        total_rev = sum(float(r.operating_inflow) for r in cf_rows)
        total_exp = sum(float(r.operating_outflow) for r in cf_rows)
        total_repay = sum(float(r.loan_repayment_outflow) for r in cf_rows)
        net_cf = total_rev - total_exp - total_repay

        invoices = self._db.scalars(
            select(models.InvoiceModel).where(models.InvoiceModel.business_id == business_id)
        ).all()
        unpaid = [inv for inv in invoices if inv.payment_status == "Unpaid"]
        outstanding_rec = sum(float(inv.invoice_amount) for inv in unpaid)
        overdue_rec = sum(
            float(inv.invoice_amount) for inv in unpaid if inv.due_date < ref_date
        )
        delays = [
            max(0, (inv.actual_payment_date - inv.due_date).days)
            for inv in invoices
            if inv.actual_payment_date is not None
        ]
        avg_delay = sum(delays) / len(delays) if delays else 0.0

        loans = self._db.scalars(
            select(models.LoanModel).where(models.LoanModel.business_id == business_id)
        ).all()
        upcoming_emi = sum(float(l.emi_amount) for l in loans if float(l.outstanding_balance) > 0)

        return {
            "business": biz,
            "start_date": cf_rows[0].flow_date if cf_rows else (start_date or biz.business_start_date),
            "end_date": cf_rows[-1].flow_date if cf_rows else ref_date,
            "current_unified_balance": round(current_unified, 2),
            "current_operating_balance": round(current_operating, 2),
            "total_revenue": round(total_rev, 2),
            "total_operating_expenses": round(total_exp, 2),
            "total_loan_repayments": round(total_repay, 2),
            "net_cash_flow": round(net_cf, 2),
            "outstanding_receivables": round(outstanding_rec, 2),
            "overdue_receivables": round(overdue_rec, 2),
            "upcoming_emi_amount": round(upcoming_emi, 2),
            "avg_invoice_delay_days": round(avg_delay, 2),
            "loans": [
                {
                    "loan_id": l.loan_id,
                    "loan_amount": float(l.loan_amount),
                    "interest_rate": float(l.interest_rate),
                    "loan_tenure_months": l.loan_tenure_months,
                    "emi_amount": float(l.emi_amount),
                    "outstanding_balance": float(l.outstanding_balance),
                }
                for l in loans
            ],
            "daily_series": [
                {
                    "flow_date": r.flow_date.isoformat(),
                    "operating_inflow": float(r.operating_inflow),
                    "operating_outflow": float(r.operating_outflow),
                    "loan_repayment_outflow": float(r.loan_repayment_outflow),
                    "net_cash_flow": float(r.net_cash_flow),
                    "unified_closing_balance": float(r.unified_closing_balance),
                }
                for r in cf_rows
            ],
        }

    def get_daily_cashflow_history(self, business_id: str) -> list[dict[str, Any]]:
        rows = self._db.scalars(
            select(models.SmeDailyCashflowModel)
            .where(models.SmeDailyCashflowModel.business_id == business_id)
            .order_by(models.SmeDailyCashflowModel.flow_date)
        ).all()
        return [
            {
                "business_id": r.business_id,
                "flow_date": r.flow_date,
                "operating_inflow": float(r.operating_inflow),
                "operating_outflow": float(r.operating_outflow),
                "loan_repayment_outflow": float(r.loan_repayment_outflow),
                "total_outflow": float(r.operating_outflow) + float(r.loan_repayment_outflow),
                "net_cash_flow": float(r.net_cash_flow),
                "operating_closing_balance": float(r.operating_closing_balance),
                "unified_closing_balance": float(r.unified_closing_balance),
            }
            for r in rows
        ]

    def list_transactions(
        self,
        business_id: str,
        category: str | None = None,
        transaction_type: str | None = None,
        search: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        base = select(models.TransactionModel).where(
            models.TransactionModel.business_id == business_id
        )
        if category:
            base = base.where(models.TransactionModel.category == category)
        if transaction_type:
            base = base.where(models.TransactionModel.transaction_type == transaction_type)
        if search:
            like = f"%{search.strip()}%"
            base = base.where(
                or_(
                    models.TransactionModel.description.ilike(like),
                    models.TransactionModel.counterparty_id.ilike(like),
                    models.TransactionModel.transaction_id.ilike(like),
                )
            )

        total = int(
            self._db.scalar(select(func.count()).select_from(base.subquery())) or 0
        )
        rows = self._db.scalars(
            base.order_by(
                models.TransactionModel.transaction_date.desc(),
                models.TransactionModel.transaction_id.desc(),
            )
            .limit(limit)
            .offset(offset)
        ).all()

        items = [
            {
                "transaction_id": t.transaction_id,
                "business_id": t.business_id,
                "transaction_date": t.transaction_date.isoformat(),
                "description": t.description,
                "transaction_type": t.transaction_type,
                "category": t.category,
                "predicted_category": t.predicted_category,
                "user_verified_category": t.user_verified_category,
                "amount": float(t.amount),
                "payment_method": t.payment_method,
                "counterparty_id": t.counterparty_id,
                "balance_after_transaction": float(t.balance_after_transaction),
            }
            for t in rows
        ]
        return items, total

    def get_all_transactions_for_business(self, business_id: str) -> list[dict[str, Any]]:
        rows = self._db.scalars(
            select(models.TransactionModel)
            .where(models.TransactionModel.business_id == business_id)
            .order_by(
                models.TransactionModel.transaction_date,
                models.TransactionModel.transaction_id,
            )
        ).all()
        return [
            {
                "transaction_id": t.transaction_id,
                "business_id": t.business_id,
                "transaction_date": t.transaction_date.isoformat(),
                "description": t.description,
                "transaction_type": t.transaction_type,
                "category": t.category,
                "amount": float(t.amount),
                "payment_method": t.payment_method,
                "counterparty_id": t.counterparty_id,
            }
            for t in rows
        ]

    def update_transaction_verified_category(
        self, transaction_id: str, category: str
    ) -> dict[str, Any] | None:
        row = self._db.get(models.TransactionModel, transaction_id)
        if row is None:
            return None
        row.user_verified_category = category
        self._db.commit()
        return {
            "transaction_id": row.transaction_id,
            "category": row.category,
            "user_verified_category": row.user_verified_category,
        }
