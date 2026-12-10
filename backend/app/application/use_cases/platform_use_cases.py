"""Application use cases orchestrating FinSight AI business workflows."""

from datetime import date
from typing import Any

from app.domain.entities.financial import (
    BusinessProfile,
    CreditRiskResult,
    FinancialHealthSummary,
)
from app.domain.interfaces.repositories import AnalyticsRepository, FinancialRepository
from app.domain.rules import (
    classify_credit_risk_band,
    determine_financial_health_status,
    evaluate_early_warning_rules,
)


class ResourceNotFoundError(LookupError):
    """Raised when a requested business, batch, transaction, or alert does not exist."""


class ConflictError(ValueError):
    """Raised when creating an entity with an already-used identifier."""


class FinancialIntelligenceService:
    """Application service coordinating health, forecasting, risk, anomalies, and warnings."""

    def __init__(
        self,
        financial_repo: FinancialRepository,
        analytics_repo: AnalyticsRepository,
        ml_adapter: Any,
    ) -> None:
        self._fin = financial_repo
        self._ana = analytics_repo
        self._ml = ml_adapter

    def list_businesses(self) -> list[dict[str, Any]]:
        return self._fin.list_businesses()

    def create_business(self, payload: dict[str, Any]) -> BusinessProfile:
        profile = BusinessProfile(
            business_id=payload["business_id"],
            business_name=payload["business_name"],
            industry=payload["industry"],
            business_location=payload["business_location"],
            business_start_date=payload["business_start_date"],
            initial_cash_balance=payload["initial_cash_balance"],
            scenario="User Created",
        )
        try:
            return self._fin.create_business(profile)
        except ValueError as exc:
            raise ConflictError(str(exc)) from exc

    def get_financial_health(
        self,
        business_id: str,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> dict[str, Any]:
        data = self._fin.get_financial_health_data(business_id, start_date, end_date)
        if data is None:
            raise ResourceNotFoundError(f"Business '{business_id}' not found.")

        biz = data["business"]
        status = determine_financial_health_status(
            current_balance=data["current_unified_balance"],
            net_cash_flow=data["net_cash_flow"],
            upcoming_emi=data["upcoming_emi_amount"],
            overdue_receivables=data["overdue_receivables"],
            outstanding_receivables=data["outstanding_receivables"],
        )
        summary = FinancialHealthSummary(
            business_id=biz.business_id,
            business_name=biz.business_name,
            industry=biz.industry,
            start_date=data["start_date"],
            end_date=data["end_date"],
            current_unified_balance=data["current_unified_balance"],
            current_operating_balance=data["current_operating_balance"],
            total_revenue=data["total_revenue"],
            total_operating_expenses=data["total_operating_expenses"],
            total_loan_repayments=data["total_loan_repayments"],
            net_cash_flow=data["net_cash_flow"],
            outstanding_receivables=data["outstanding_receivables"],
            overdue_receivables=data["overdue_receivables"],
            upcoming_emi_amount=data["upcoming_emi_amount"],
            avg_invoice_delay_days=data["avg_invoice_delay_days"],
            health_status=status,
            daily_series=data["daily_series"],
        )
        return {
            "business_id": summary.business_id,
            "business_name": summary.business_name,
            "industry": summary.industry,
            "start_date": summary.start_date.isoformat(),
            "end_date": summary.end_date.isoformat(),
            "current_unified_balance": summary.current_unified_balance,
            "current_operating_balance": summary.current_operating_balance,
            "total_revenue": summary.total_revenue,
            "total_operating_expenses": summary.total_operating_expenses,
            "total_loan_repayments": summary.total_loan_repayments,
            "net_cash_flow": summary.net_cash_flow,
            "outstanding_receivables": summary.outstanding_receivables,
            "overdue_receivables": summary.overdue_receivables,
            "upcoming_emi_amount": summary.upcoming_emi_amount,
            "avg_invoice_delay_days": summary.avg_invoice_delay_days,
            "health_status": summary.health_status,
            "loans": data["loans"],
            "daily_series": summary.daily_series,
        }

    def predict_credit_risk(
        self,
        dataset_schema: str,
        features: dict[str, Any],
        business_id: str | None = None,
        analyst_notes: str | None = None,
    ) -> dict[str, Any]:
        if business_id is not None and self._fin.get_business(business_id) is None:
            raise ResourceNotFoundError(f"Business '{business_id}' not found.")

        pred = self._ml.predict_credit_risk(dataset_schema, features, top_k=5)
        prob = float(pred["probability_of_default"])
        risk_band = classify_credit_risk_band(prob)
        active_model = self._ana.get_active_model("credit_risk", dataset_schema)
        model_id = active_model["model_id"] if active_model else None
        model_version = active_model["version"] if active_model else "v1"

        saved = self._ana.save_credit_prediction(
            {
                "business_id": business_id,
                "model_id": model_id,
                "dataset_schema": dataset_schema,
                "input_features_json": features,
                "probability_of_default": prob,
                "risk_band": risk_band,
                "shap_factors_json": pred["top_factors"],
                "analyst_notes": analyst_notes,
            }
        )
        result = CreditRiskResult(
            dataset_schema=dataset_schema,
            model_name=pred["model_name"],
            model_version=model_version,
            probability_of_default=prob,
            risk_band=risk_band,
            top_factors=pred["top_factors"],
        )
        return {
            "prediction_id": saved["prediction_id"],
            "business_id": business_id,
            "dataset_schema": result.dataset_schema,
            "model_name": result.model_name,
            "model_version": result.model_version,
            "probability_of_default": result.probability_of_default,
            "risk_band": result.risk_band,
            "top_factors": result.top_factors,
            "decision_support_notice": result.decision_support_notice,
            "created_at": saved["created_at"],
        }

    def forecast_cashflow(self, business_id: str, horizon_days: int) -> dict[str, Any]:
        health = self._fin.get_financial_health_data(business_id)
        if health is None:
            raise ResourceNotFoundError(f"Business '{business_id}' not found.")

        history = self._fin.get_daily_cashflow_history(business_id)
        if not history:
            raise ValueError(
                f"Business '{business_id}' has no historical cash flow records to forecast from."
            )

        biz = health["business"]
        points = self._ml.forecast_cashflow(
            history_rows=history,
            horizon_days=horizon_days,
            industry=biz.industry,
            emi_amount=health["upcoming_emi_amount"],
            open_receivables=health["outstanding_receivables"],
            overdue_receivables=health["overdue_receivables"],
        )
        active_model = self._ana.get_active_model("cashflow", "synthetic_sme")
        self._ana.save_cashflow_forecast(
            business_id=business_id,
            model_id=active_model["model_id"] if active_model else None,
            horizon_days=horizon_days,
            points=points,
            is_scenario=False,
        )

        shortage_dates = [p["forecast_date"] for p in points if p["predicted_balance"] < 0]
        return {
            "business_id": business_id,
            "business_name": biz.business_name,
            "horizon_days": horizon_days,
            "opening_balance": health["current_unified_balance"],
            "ending_predicted_balance": points[-1]["predicted_balance"],
            "min_predicted_balance": min(p["predicted_balance"] for p in points),
            "liquidity_shortage_dates": shortage_dates,
            "points": points,
        }

    def simulate_scenario(
        self,
        business_id: str,
        horizon_days: int,
        delayed_customer_pct: float,
        delay_days: int,
        expense_increase_pct: float,
    ) -> dict[str, Any]:
        baseline = self.forecast_cashflow(business_id, horizon_days)
        sim = self._ml.simulate_scenario(
            baseline_forecast=baseline["points"],
            opening_balance=baseline["opening_balance"],
            delayed_customer_pct=delayed_customer_pct,
            delay_days=delay_days,
            expense_increase_pct=expense_increase_pct,
        )
        active_model = self._ana.get_active_model("cashflow", "synthetic_sme")
        self._ana.save_cashflow_forecast(
            business_id=business_id,
            model_id=active_model["model_id"] if active_model else None,
            horizon_days=horizon_days,
            points=sim["points"],
            is_scenario=True,
            scenario_params={
                "delayed_customer_pct": delayed_customer_pct,
                "delay_days": delay_days,
                "expense_increase_pct": expense_increase_pct,
            },
        )
        return {
            "business_id": business_id,
            "business_name": baseline["business_name"],
            "horizon_days": horizon_days,
            "opening_balance": baseline["opening_balance"],
            "summary": sim["summary"],
            "points": sim["points"],
        }

    def scan_business_anomalies(self, business_id: str) -> dict[str, Any]:
        if self._fin.get_business(business_id) is None:
            raise ResourceNotFoundError(f"Business '{business_id}' not found.")

        txns = self._fin.get_all_transactions_for_business(business_id)
        flagged = self._ml.score_anomalies(txns)
        active_model = self._ana.get_active_model("anomaly_detection", "synthetic_sme")
        saved = self._ana.replace_anomalies_for_business(
            business_id=business_id,
            model_id=active_model["model_id"] if active_model else None,
            anomalies=flagged,
        )
        return {
            "business_id": business_id,
            "transactions_scanned": len(txns),
            "anomalies_flagged": len(saved),
            "anomalies": saved,
        }

    def evaluate_business_warnings(self, business_id: str) -> dict[str, Any]:
        health = self._fin.get_financial_health_data(business_id)
        if health is None:
            raise ResourceNotFoundError(f"Business '{business_id}' not found.")

        series = health["daily_series"]
        recent_30 = series[-30:] if len(series) >= 30 else series
        prior_30 = series[-60:-30] if len(series) >= 60 else []

        recent_rev = sum(r["operating_inflow"] for r in recent_30)
        prior_rev = sum(r["operating_inflow"] for r in prior_30)
        recent_exp = sum(
            r["operating_outflow"] + r["loan_repayment_outflow"] for r in recent_30
        )
        prior_exp = sum(
            r["operating_outflow"] + r["loan_repayment_outflow"] for r in prior_30
        )

        # Predict 30-day minimum cash balance if history is present
        history = self._fin.get_daily_cashflow_history(business_id)
        if history:
            fc = self.forecast_cashflow(business_id, horizon_days=30)
            min_30d_balance = fc["min_predicted_balance"]
        else:
            min_30d_balance = health["current_unified_balance"]

        existing_anomalies = self._ana.list_anomalies(business_id)
        if not existing_anomalies and series:
            self.scan_business_anomalies(business_id)
            existing_anomalies = self._ana.list_anomalies(business_id)

        recent_anom_count = sum(
            1 for a in existing_anomalies if a["review_status"] != "legitimate"
        )

        warnings_list = evaluate_early_warning_rules(
            current_balance=health["current_unified_balance"],
            predicted_30d_min_balance=min_30d_balance,
            recent_30d_revenue=recent_rev,
            prior_30d_revenue=prior_rev,
            recent_30d_expenses=recent_exp,
            prior_30d_expenses=prior_exp,
            upcoming_30d_emi=health["upcoming_emi_amount"],
            avg_invoice_delay_days=health["avg_invoice_delay_days"],
            overdue_receivables=health["overdue_receivables"],
            total_open_receivables=health["outstanding_receivables"],
            recent_anomaly_count=recent_anom_count,
        )
        saved = self._ana.replace_warnings_for_business(business_id, warnings_list)
        return {
            "business_id": business_id,
            "warning_count": len(saved),
            "warnings": saved,
        }
