"""Startup dependency container managing model, SHAP, Redis, Postgres, and LLM polisher."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from redis import ConnectionPool, Redis
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from api.metrics import MODEL_LOADED_INFO, MODEL_THRESHOLD_GAUGE
from config.settings import Settings, get_settings
from db.models import create_db_engine, get_session_factory, init_schema
from explainability.llm_polisher import AsyncCompliancePolisher
from explainability.shap_explainer import FraudShapExplainer
from features.online import RedisFeatureStore
from models.artifacts import ModelBundle, load_model_bundle


@dataclass
class ServiceContainer:
    """Singleton runtime resources initialized once during FastAPI lifespan."""

    settings: Settings
    model_bundle: ModelBundle
    shap_explainer: FraudShapExplainer
    redis_client: Redis
    feature_store: RedisFeatureStore
    db_engine: Engine
    session_factory: sessionmaker[Session]
    llm_polisher: AsyncCompliancePolisher

    def close(self) -> None:
        """Cleanly dispose connection pools on application shutdown."""
        try:
            self.redis_client.close()
        except Exception:
            pass
        try:
            self.db_engine.dispose()
        except Exception:
            pass


def build_service_container(
    settings: Optional[Settings] = None,
    redis_client: Optional[Redis] = None,
    db_engine: Optional[Engine] = None,
    model_bundle: Optional[ModelBundle] = None,
) -> ServiceContainer:
    """Construct and wire all runtime dependencies for API serving."""
    cfg = settings or get_settings()

    bundle = model_bundle or load_model_bundle(
        artifact_dir=cfg.model_artifact_dir,
        version=cfg.model_version,
        use_onnx=cfg.use_onnx,
    )
    shap_explainer = FraudShapExplainer(
        model=bundle.model,
        feature_columns=bundle.metadata.feature_columns,
    )

    if redis_client is None:
        pool = ConnectionPool.from_url(
            cfg.redis_url,
            max_connections=64,
            socket_connect_timeout=1.5,
            socket_timeout=1.5,
            decode_responses=False,
        )
        r_client = Redis(connection_pool=pool)
    else:
        r_client = redis_client

    feature_store = RedisFeatureStore(
        redis_client=r_client,
        tx_ttl_seconds=cfg.redis_tx_ttl_seconds,
        impossible_speed_kmh=cfg.impossible_travel_speed_kmh,
    )

    engine = db_engine or create_db_engine(cfg.database_url)
    init_schema(engine)
    session_factory = get_session_factory(engine)

    polisher = AsyncCompliancePolisher(
        enabled=cfg.llm_polish_enabled,
        api_key=cfg.llm_api_key or None,
        model=cfg.llm_model,
        timeout_seconds=cfg.llm_timeout_seconds,
    )

    MODEL_THRESHOLD_GAUGE.labels(band="block").set(bundle.metadata.threshold_block)
    MODEL_THRESHOLD_GAUGE.labels(band="review").set(bundle.metadata.threshold_review)
    MODEL_LOADED_INFO.labels(
        version=bundle.metadata.model_version,
        backend=bundle.active_backend,
    ).set(1)

    return ServiceContainer(
        settings=cfg,
        model_bundle=bundle,
        shap_explainer=shap_explainer,
        redis_client=r_client,
        feature_store=feature_store,
        db_engine=engine,
        session_factory=session_factory,
        llm_polisher=polisher,
    )
