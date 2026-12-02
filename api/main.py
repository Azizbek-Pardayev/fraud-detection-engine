"""FastAPI application for real-time bank card fraud scoring and compliance explainability."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator, List, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import select, text
from sqlalchemy.orm import Session, sessionmaker

from api.dependencies import ServiceContainer, build_service_container
from api.logging_config import configure_logging
from api.metrics import (
    PREDICTION_ERRORS_TOTAL,
    PREDICTION_FRAUD_PROBABILITY,
    PREDICTION_LATENCY_MS,
    PREDICTION_REQUESTS_TOTAL,
)
from api.schemas import (
    ExplanationResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)
from config.settings import get_settings
from db.models import Explanation, Prediction
from explainability.reason_templates import (
    ComplianceExplanation,
    build_compliance_explanation,
)
from features.schemas import TransactionEvent
from models.metrics import classify_decision

logger = logging.getLogger(__name__)


def _persist_prediction_and_explanation(
    session_factory: sessionmaker[Session],
    payload: PredictRequest,
    fraud_probability: float,
    decision: str,
    threshold_used: float,
    model_version: str,
    latency_ms: float,
    explanation: ComplianceExplanation,
) -> None:
    """Persist scored prediction and compliance explanation in PostgreSQL."""
    session = session_factory()
    try:
        existing = session.get(Prediction, payload.tx_id)
        if existing is None:
            pred_row = Prediction(
                tx_id=payload.tx_id,
                user_id=payload.user_id,
                merchant_id=payload.merchant_id,
                amount=float(payload.amount),
                fraud_probability=float(fraud_probability),
                decision=decision,
                threshold_used=float(threshold_used),
                model_version=model_version,
                latency_ms=float(latency_ms),
            )
            expl_row = Explanation(
                tx_id=payload.tx_id,
                top_shap_features=explanation.top_shap_features,
                reasons=explanation.reasons,
                compliance_note=explanation.compliance_note,
            )
            session.add(pred_row)
            session.flush()  # predictions avval yozilsin (FK tartibi uchun)
            session.add(expl_row)
            session.commit()
    except Exception as exc:
        session.rollback()
        PREDICTION_ERRORS_TOTAL.labels(stage="postgres_persist").inc()
        logger.error(
            "Failed to persist prediction for tx_id=%s: %s",
            payload.tx_id,
            exc,
            extra={"tx_id": payload.tx_id},
        )
    finally:
        session.close()


def get_container(request: Request) -> ServiceContainer:
    """Resolve the initialized ServiceContainer from FastAPI app state."""
    container: Optional[ServiceContainer] = getattr(request.app.state, "container", None)
    if container is None:
        raise HTTPException(status_code=503, detail="Service container not initialized")
    return container


def create_app(container_override: Optional[ServiceContainer] = None) -> FastAPI:
    """Build configured FastAPI instance with lifespan-managed ML & store singletons."""
    settings = get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncGenerator[None, None]:
        if container_override is not None:
            app_instance.state.container = container_override
            yield
            return

        container = build_service_container(settings=settings)
        app_instance.state.container = container
        logger.info(
            "Fraud Detection API started | version=%s | backend=%s",
            container.model_bundle.metadata.model_version,
            container.model_bundle.active_backend,
        )
        try:
            yield
        finally:
            container.close()
            logger.info("Fraud Detection API shutdown complete.")

    application = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        description="Real-Time Bank Card Fraud Detection & Compliance Explainability Engine",
        lifespan=lifespan,
    )

    @application.post("/predict", response_model=PredictResponse)
    def predict(
        payload: PredictRequest,
        background_tasks: BackgroundTasks,
        container: ServiceContainer = Depends(get_container),
    ) -> PredictResponse:
        """Score a card transaction in real time, update Redis state, and audit asynchronously."""
        t_start = time.perf_counter()

        event = TransactionEvent(
            tx_id=payload.tx_id,
            user_id=payload.user_id,
            merchant_id=payload.merchant_id,
            merchant_category=payload.merchant_category,
            device_id=payload.device_id,
            country=payload.country,
            lat=payload.lat,
            lon=payload.lon,
            amount=payload.amount,
            event_ts=payload.event_ts,
        )

        try:
            feature_vec = container.feature_store.compute_features(event)
        except Exception as exc:
            PREDICTION_ERRORS_TOTAL.labels(stage="redis_features").inc()
            logger.exception("Redis feature extraction failed for tx_id=%s", payload.tx_id)
            raise HTTPException(
                status_code=503, detail=f"Feature store unavailable: {exc}"
            ) from exc

        feature_array = feature_vec.to_numpy()
        fraud_prob = float(
            min(1.0, max(0.0, container.model_bundle.predict_single(feature_array)))
        )

        meta = container.model_bundle.metadata
        decision = classify_decision(
            fraud_probability=fraud_prob,
            threshold_block=meta.threshold_block,
            threshold_review=meta.threshold_review,
        )

        # Compute SHAP top-5 & compliance template reasons on flagged transactions;
        # keep approve path ultra-fast while still auditing a concise summary.
        if decision in {"review", "block"}:
            contributions = container.shap_explainer.explain_single(
                feature_array, top_k=5
            )
            explanation = build_compliance_explanation(
                contributions=contributions,
                feature_values=feature_vec.to_dict(),
                decision=decision,
                fraud_probability=fraud_prob,
            )
        else:
            explanation = ComplianceExplanation(
                reasons=[],
                compliance_note=(
                    f"Decision=APPROVE (P(fraud)={fraud_prob:.2%}). "
                    "Transaction matched normal cardholder baseline."
                ),
                top_shap_features=[],
            )

        # Update Redis causal state immediately after scoring so rapid bursts are visible
        # to subsequent transactions arriving milliseconds later.
        try:
            container.feature_store.update_state(event)
        except Exception as exc:
            PREDICTION_ERRORS_TOTAL.labels(stage="redis_update").inc()
            logger.warning("Redis state update failed for tx_id=%s: %s", payload.tx_id, exc)

        latency_ms = (time.perf_counter() - t_start) * 1000.0

        PREDICTION_REQUESTS_TOTAL.labels(decision=decision).inc()
        PREDICTION_LATENCY_MS.observe(latency_ms)
        PREDICTION_FRAUD_PROBABILITY.observe(fraud_prob)

        logger.info(
            "Transaction scored",
            extra={
                "tx_id": payload.tx_id,
                "user_id": payload.user_id,
                "decision": decision,
                "fraud_probability": round(fraud_prob, 6),
                "latency_ms": round(latency_ms, 3),
            },
        )

        background_tasks.add_task(
            _persist_prediction_and_explanation,
            session_factory=container.session_factory,
            payload=payload,
            fraud_probability=fraud_prob,
            decision=decision,
            threshold_used=meta.threshold_block,
            model_version=meta.model_version,
            latency_ms=latency_ms,
            explanation=explanation,
        )

        if decision in {"review", "block"} and container.llm_polisher.enabled:
            background_tasks.add_task(
                container.llm_polisher.polish_and_persist,
                tx_id=payload.tx_id,
                decision=decision,
                fraud_probability=fraud_prob,
                reasons=explanation.reasons,
                raw_note=explanation.compliance_note,
                session_factory=container.session_factory,
            )

        return PredictResponse(
            tx_id=payload.tx_id,
            fraud_probability=round(fraud_prob, 6),
            decision=decision,
            latency_ms=round(latency_ms, 3),
            reasons=explanation.reasons,
        )

    @application.get("/explanation/{tx_id}", response_model=ExplanationResponse)
    def get_explanation(
        tx_id: str,
        container: ServiceContainer = Depends(get_container),
    ) -> ExplanationResponse:
        """Fetch stored SHAP attribution and compliance note for a scored transaction."""
        session = container.session_factory()
        try:
            stmt = (
                select(Prediction, Explanation)
                .join(Explanation, Prediction.tx_id == Explanation.tx_id)
                .where(Prediction.tx_id == tx_id)
            )
            row = session.execute(stmt).first()
            if row is None:
                raise HTTPException(
                    status_code=404, detail=f"Explanation not found for tx_id={tx_id}"
                )
            pred, expl = row
            return ExplanationResponse(
                tx_id=pred.tx_id,
                user_id=pred.user_id,
                amount=pred.amount,
                fraud_probability=pred.fraud_probability,
                decision=pred.decision,  # type: ignore[arg-type]
                model_version=pred.model_version,
                reasons=list(expl.reasons),
                compliance_note=expl.compliance_note,
                llm_polished_note=expl.llm_polished_note,
                polished_at=expl.polished_at,
                top_shap_features=list(expl.top_shap_features),
                created_at=pred.created_at,
            )
        finally:
            session.close()

    @application.get("/health", response_model=HealthResponse)
    def health(
        container: ServiceContainer = Depends(get_container),
    ) -> HealthResponse:
        """Check model readiness plus Redis and PostgreSQL connectivity."""
        redis_ok = False
        try:
            redis_ok = bool(container.redis_client.ping())
        except Exception:
            redis_ok = False

        postgres_ok = False
        session = container.session_factory()
        try:
            session.execute(text("SELECT 1"))
            postgres_ok = True
        except Exception:
            postgres_ok = False
        finally:
            session.close()

        status = "ok" if (redis_ok and postgres_ok) else "degraded"
        return HealthResponse(
            status=status,
            model_loaded=True,
            model_version=container.model_bundle.metadata.model_version,
            inference_backend=container.model_bundle.active_backend,
            redis_connected=redis_ok,
            postgres_connected=postgres_ok,
        )

    @application.get("/metrics")
    async def metrics() -> Response:
        """Expose Prometheus metrics in OpenMetrics/text exposition format."""
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return application


app = create_app()
