"""Pydantic request and response schemas for /api/v1 FinSight AI endpoints."""

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field


class BusinessCreateRequest(BaseModel):
    business_id: str = Field(..., min_length=3, max_length=32, pattern=r"^[A-Za-z0-9_-]+$")
    business_name: str = Field(..., min_length=2, max_length=255)
    industry: str = Field(..., min_length=2, max_length=100)
    business_location: str = Field(..., min_length=2, max_length=150)
    business_start_date: date
    initial_cash_balance: float = Field(..., ge=0.0)


class BusinessResponse(BaseModel):
    business_id: str
    business_name: str
    industry: str
    business_location: str
    business_start_date: date
    initial_cash_balance: float


class CreditRiskPredictRequest(BaseModel):
    dataset_schema: Literal["lending_club", "uci_credit_default"] = "lending_club"
    business_id: str | None = None
    analyst_notes: str | None = Field(default=None, max_length=1000)
    features: dict[str, Any] = Field(..., min_length=1)


class CashflowForecastRequest(BaseModel):
    business_id: str = Field(..., min_length=1, max_length=32)
    horizon_days: Literal[7, 30, 90] = 30


class CashflowScenarioRequest(BaseModel):
    business_id: str = Field(..., min_length=1, max_length=32)
    horizon_days: Literal[7, 30, 90] = 30
    delayed_customer_pct: float = Field(default=20.0, ge=0.0, le=100.0)
    delay_days: int = Field(default=15, ge=0, le=90)
    expense_increase_pct: float = Field(default=0.0, ge=-50.0, le=200.0)


class TransactionCategorizeRequest(BaseModel):
    descriptions: list[str] = Field(..., min_length=1, max_length=100)


class TransactionVerifyCategoryRequest(BaseModel):
    category: str = Field(..., min_length=2, max_length=64)


class AnomalyReviewRequest(BaseModel):
    review_status: Literal["pending_review", "legitimate", "suspicious"]


class WarningAcknowledgeRequest(BaseModel):
    is_acknowledged: bool = True
