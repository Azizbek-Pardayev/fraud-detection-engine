"""Pydantic v2 request and response schemas for the Fraud Detection API."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    """Incoming card authorization event payload."""

    tx_id: str = Field(..., min_length=1, max_length=64, examples=["tx_live_0001"])
    user_id: str = Field(..., min_length=1, max_length=64, examples=["usr_000123"])
    merchant_id: str = Field(..., min_length=1, max_length=64, examples=["mrc_00456"])
    merchant_category: str = Field(
        ..., min_length=1, max_length=64, examples=["electronics"]
    )
    device_id: str = Field(..., min_length=1, max_length=64, examples=["dev_000123_0"])
    country: str = Field(..., min_length=2, max_length=8, examples=["US"])
    lat: float = Field(..., ge=-90.0, le=90.0, examples=[40.7128])
    lon: float = Field(..., ge=-180.0, le=180.0, examples=[-74.0060])
    amount: float = Field(..., gt=0.0, le=1_000_000.0, examples=[149.99])
    event_ts: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        examples=["2025-03-01T14:22:10Z"],
    )

    @field_validator("country")
    @classmethod
    def normalize_country(cls, v: str) -> str:
        return v.strip().upper()

    @field_validator("merchant_category")
    @classmethod
    def normalize_category(cls, v: str) -> str:
        return v.strip().lower()

    @field_validator("event_ts")
    @classmethod
    def ensure_utc_timezone(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            return v.replace(tzinfo=timezone.utc)
        return v.astimezone(timezone.utc)


class PredictResponse(BaseModel):
    """Real-time scoring response returned synchronously within <100 ms SLA."""

    tx_id: str
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    decision: Literal["approve", "review", "block"]
    latency_ms: float = Field(..., ge=0.0)
    reasons: List[str]


class HealthResponse(BaseModel):
    """Service readiness and dependency connectivity status."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str
    inference_backend: str
    redis_connected: bool
    postgres_connected: bool


class ShapFeatureItem(BaseModel):
    """Single SHAP contributor entry stored for compliance inspection."""

    feature: str
    value: float
    shap_value: float
    direction: Literal["increases_risk", "decreases_risk"]


class ExplanationResponse(BaseModel):
    """Full compliance explanation payload for a previously scored transaction."""

    tx_id: str
    user_id: str
    amount: float
    fraud_probability: float
    decision: Literal["approve", "review", "block"]
    model_version: str
    reasons: List[str]
    compliance_note: str
    llm_polished_note: Optional[str] = None
    polished_at: Optional[datetime] = None
    top_shap_features: List[Dict[str, Any]]
    created_at: datetime
