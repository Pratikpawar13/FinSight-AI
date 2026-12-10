"""SQLAlchemy implementation of AnalyticsRepository for ML & pipeline operations."""

from decimal import Decimal
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.infrastructure.database import models


class SqlAlchemyAnalyticsRepository:
    """PostgreSQL repository for predictions, forecasts, anomalies, warnings, and pipeline runs."""

    def __init__(self, session: Session) -> None:
        self._db = session

    def get_active_model(
        self, module_name: str, dataset_source: str | None = None
    ) -> dict[str, Any] | None:
        stmt = select(models.ModelRegistryModel).where(
            models.ModelRegistryModel.module_name == module_name,
            models.ModelRegistryModel.is_active.is_(True),
        )
        if dataset_source:
            stmt = stmt.where(models.ModelRegistryModel.dataset_source == dataset_source)
        row = self._db.scalars(stmt.order_by(models.ModelRegistryModel.model_id.desc())).first()
        if row is None:
            return None
        return self._serialize_model(row)

    def list_models(self) -> list[dict[str, Any]]:
        rows = self._db.scalars(
            select(models.ModelRegistryModel).order_by(models.ModelRegistryModel.model_id.desc())
        ).all()
        return [self._serialize_model(r) for r in rows]

    @staticmethod
    def _serialize_model(row: models.ModelRegistryModel) -> dict[str, Any]:
        return {
            "model_id": row.model_id,
            "module_name": row.module_name,
            "model_name": row.model_name,
            "version": row.version,
            "dataset_source": row.dataset_source,
            "metrics_json": row.metrics_json,
            "artifact_path": row.artifact_path,
            "is_active": row.is_active,
            "trained_at": row.trained_at.isoformat(),
        }

    def save_credit_prediction(self, record: dict[str, Any]) -> dict[str, Any]:
        row = models.CreditPredictionModel(
            business_id=record.get("business_id"),
            model_id=record.get("model_id"),
            dataset_schema=record["dataset_schema"],
            input_features_json=record["input_features_json"],
            probability_of_default=float(record["probability_of_default"]),
            risk_band=record["risk_band"],
            shap_factors_json=record["shap_factors_json"],
            analyst_notes=record.get("analyst_notes"),
        )
        self._db.add(row)
        self._db.commit()
        self._db.refresh(row)
        return {
            "prediction_id": row.prediction_id,
            "business_id": row.business_id,
            "model_id": row.model_id,
            "dataset_schema": row.dataset_schema,
            "probability_of_default": row.probability_of_default,
            "risk_band": row.risk_band,
            "shap_factors": row.shap_factors_json,
            "analyst_notes": row.analyst_notes,
            "created_at": row.created_at.isoformat(),
        }

    def list_credit_predictions(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._db.scalars(
            select(models.CreditPredictionModel)
            .order_by(models.CreditPredictionModel.prediction_id.desc())
            .limit(limit)
        ).all()
        return [
            {
                "prediction_id": r.prediction_id,
                "business_id": r.business_id,
                "model_id": r.model_id,
                "dataset_schema": r.dataset_schema,
                "probability_of_default": r.probability_of_default,
                "risk_band": r.risk_band,
                "shap_factors": r.shap_factors_json,
                "analyst_notes": r.analyst_notes,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ]

    def save_cashflow_forecast(
        self,
        business_id: str,
        model_id: int | None,
        horizon_days: int,
        points: list[dict[str, Any]],
        is_scenario: bool = False,
        scenario_params: dict[str, Any] | None = None,
    ) -> None:
        from datetime import date as dt_date

        # Replace previous baseline or scenario forecast for same (business_id, horizon, is_scenario)
        self._db.execute(
            delete(models.CashflowForecastModel).where(
                models.CashflowForecastModel.business_id == business_id,
                models.CashflowForecastModel.horizon_days == horizon_days,
                models.CashflowForecastModel.is_scenario.is_(is_scenario),
            )
        )
        for p in points:
            self._db.add(
                models.CashflowForecastModel(
                    business_id=business_id,
                    model_id=model_id,
                    horizon_days=horizon_days,
                    forecast_date=dt_date.fromisoformat(p["forecast_date"]),
                    predicted_inflow=Decimal(f"{float(p.get('predicted_inflow', p.get('scenario_inflow', 0.0))):.2f}"),
                    predicted_outflow=Decimal(f"{float(p.get('predicted_outflow', p.get('scenario_outflow', 0.0))):.2f}"),
                    predicted_balance=Decimal(f"{float(p.get('predicted_balance', p.get('scenario_balance', 0.0))):.2f}"),
                    lower_bound=(
                        Decimal(f"{float(p['lower_bound']):.2f}")
                        if p.get("lower_bound") is not None
                        else None
                    ),
                    upper_bound=(
                        Decimal(f"{float(p['upper_bound']):.2f}")
                        if p.get("upper_bound") is not None
                        else None
                    ),
                    is_scenario=is_scenario,
                    scenario_params_json=scenario_params,
                )
            )
        self._db.commit()

    def replace_anomalies_for_business(
        self, business_id: str, model_id: int | None, anomalies: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        self._db.execute(
            delete(models.AnomalyAlertModel).where(
                models.AnomalyAlertModel.business_id == business_id
            )
        )
        created: list[models.AnomalyAlertModel] = []
        for item in anomalies:
            row = models.AnomalyAlertModel(
                transaction_id=item["transaction_id"],
                business_id=business_id,
                model_id=model_id,
                anomaly_score=float(item["anomaly_score"]),
                reason_summary=item["reason_summary"],
                review_status="pending_review",
            )
            self._db.add(row)
            created.append(row)
        self._db.commit()
        return self.list_anomalies(business_id)

    def list_anomalies(self, business_id: str) -> list[dict[str, Any]]:
        rows = self._db.execute(
            select(models.AnomalyAlertModel, models.TransactionModel)
            .join(
                models.TransactionModel,
                models.AnomalyAlertModel.transaction_id == models.TransactionModel.transaction_id,
            )
            .where(models.AnomalyAlertModel.business_id == business_id)
            .order_by(models.AnomalyAlertModel.anomaly_score.desc())
        ).all()
        return [
            {
                "anomaly_id": a.anomaly_id,
                "transaction_id": a.transaction_id,
                "business_id": a.business_id,
                "transaction_date": t.transaction_date.isoformat(),
                "category": t.category,
                "amount": float(t.amount),
                "description": t.description,
                "counterparty_id": t.counterparty_id,
                "anomaly_score": a.anomaly_score,
                "reason_summary": a.reason_summary,
                "review_status": a.review_status,
                "created_at": a.created_at.isoformat(),
            }
            for a, t in rows
        ]

    def update_anomaly_review(
        self, anomaly_id: int, review_status: str
    ) -> dict[str, Any] | None:
        row = self._db.get(models.AnomalyAlertModel, anomaly_id)
        if row is None:
            return None
        row.review_status = review_status
        self._db.commit()
        return {
            "anomaly_id": row.anomaly_id,
            "transaction_id": row.transaction_id,
            "review_status": row.review_status,
        }

    def replace_warnings_for_business(
        self, business_id: str, warnings_list: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        self._db.execute(
            delete(models.EarlyWarningModel).where(
                models.EarlyWarningModel.business_id == business_id
            )
        )
        for item in warnings_list:
            self._db.add(
                models.EarlyWarningModel(
                    business_id=business_id,
                    severity=item["severity"],
                    warning_type=item["warning_type"],
                    message=item["message"],
                    evidence_json=item.get("evidence", {}),
                    is_acknowledged=False,
                )
            )
        self._db.commit()
        return self.list_warnings(business_id)

    def list_warnings(self, business_id: str) -> list[dict[str, Any]]:
        rows = self._db.scalars(
            select(models.EarlyWarningModel)
            .where(models.EarlyWarningModel.business_id == business_id)
            .order_by(models.EarlyWarningModel.warning_id)
        ).all()
        return [
            {
                "warning_id": w.warning_id,
                "business_id": w.business_id,
                "severity": w.severity,
                "warning_type": w.warning_type,
                "message": w.message,
                "evidence": w.evidence_json,
                "is_acknowledged": w.is_acknowledged,
                "created_at": w.created_at.isoformat(),
            }
            for w in rows
        ]

    def acknowledge_warning(
        self, warning_id: int, acknowledged: bool
    ) -> dict[str, Any] | None:
        row = self._db.get(models.EarlyWarningModel, warning_id)
        if row is None:
            return None
        row.is_acknowledged = acknowledged
        self._db.commit()
        return {
            "warning_id": row.warning_id,
            "is_acknowledged": row.is_acknowledged,
        }

    def list_pipeline_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._db.scalars(
            select(models.PipelineRunModel)
            .order_by(models.PipelineRunModel.started_at.desc())
            .limit(limit)
        ).all()
        return [
            {
                "batch_id": r.batch_id,
                "source_dataset": r.source_dataset,
                "started_at": r.started_at.isoformat(),
                "finished_at": r.finished_at.isoformat() if r.finished_at else None,
                "status": r.status,
                "records_received": r.records_received,
                "records_processed": r.records_processed,
                "records_rejected": r.records_rejected,
                "records_skipped_duplicate": r.records_skipped_duplicate,
                "error_details": r.error_details,
            }
            for r in rows
        ]

    def get_quality_report(self, batch_id: str) -> dict[str, Any] | None:
        run = self._db.get(models.PipelineRunModel, batch_id)
        if run is None:
            return None
        checks = self._db.scalars(
            select(models.DataQualityReportModel).where(
                models.DataQualityReportModel.batch_id == batch_id
            )
        ).all()
        quarantine_rows = self._db.scalars(
            select(models.QuarantinedRecordModel)
            .where(models.QuarantinedRecordModel.batch_id == batch_id)
            .limit(20)
        ).all()
        return {
            "batch_id": run.batch_id,
            "source_dataset": run.source_dataset,
            "status": run.status,
            "started_at": run.started_at.isoformat(),
            "finished_at": run.finished_at.isoformat() if run.finished_at else None,
            "records_received": run.records_received,
            "records_processed": run.records_processed,
            "records_rejected": run.records_rejected,
            "records_skipped_duplicate": run.records_skipped_duplicate,
            "checks": [
                {
                    "check_name": c.check_name,
                    "passed": c.passed,
                    "affected_records": c.affected_records,
                    "details": c.details_json,
                }
                for c in checks
            ],
            "quarantine_sample": [
                {
                    "table_name": q.table_name,
                    "rejection_reason": q.rejection_reason,
                    "raw_payload": q.raw_payload_json,
                }
                for q in quarantine_rows
            ],
        }

    def get_latest_quality_report(self, source_dataset: str) -> dict[str, Any] | None:
        run = self._db.scalars(
            select(models.PipelineRunModel)
            .where(models.PipelineRunModel.source_dataset == source_dataset)
            .order_by(models.PipelineRunModel.started_at.desc())
            .limit(1)
        ).first()
        if run is None:
            return None
        return self.get_quality_report(run.batch_id)

    def list_top_olist_sellers(self, limit: int = 25) -> list[dict[str, Any]]:
        rows = self._db.scalars(
            select(models.OlistSellerSummaryModel)
            .order_by(models.OlistSellerSummaryModel.total_gmv.desc())
            .limit(limit)
        ).all()
        return [
            {
                "seller_id": s.seller_id,
                "seller_city": s.seller_city,
                "seller_state": s.seller_state,
                "total_orders": s.total_orders,
                "delivered_orders": s.delivered_orders,
                "total_gmv": float(s.total_gmv),
                "total_freight": float(s.total_freight),
                "avg_review_score": s.avg_review_score,
                "late_delivery_rate": s.late_delivery_rate,
            }
            for s in rows
        ]
