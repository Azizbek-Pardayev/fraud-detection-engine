"""Shared pytest fixtures: fakeredis, in-memory SQLite, and trained LightGBM test bundle."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Generator

import fakeredis
import lightgbm as lgb
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from api.dependencies import ServiceContainer
from api.main import create_app
from config.settings import Settings
from db.models import get_session_factory, init_schema
from explainability.llm_polisher import AsyncCompliancePolisher
from explainability.shap_explainer import FraudShapExplainer
from features.online import RedisFeatureStore
from features.schemas import FEATURE_COLUMNS
from models.artifacts import ModelBundle, ModelMetadata


@pytest.fixture()
def fake_redis() -> fakeredis.FakeRedis:
    """Return an isolated in-memory Redis server for feature store & API tests."""
    return fakeredis.FakeRedis(decode_responses=False)


@pytest.fixture()
def trained_test_bundle() -> ModelBundle:
    """Train a tiny deterministic LightGBM classifier on canonical feature vectors."""
    rng = np.random.default_rng(7)
    n_features = len(FEATURE_COLUMNS)

    # Normal baseline transactions
    X_legit = rng.normal(loc=0.0, scale=0.5, size=(120, n_features))
    X_legit[:, 0] = rng.uniform(10.0, 120.0, size=120)  # amount
    X_legit[:, 7] = rng.uniform(0.5, 1.8, size=120)     # amount_to_user_avg_ratio
    X_legit[:, 11] = 0.0                                # impossible_travel_flag

    # Clear fraudulent transactions (high amount spike + burst + impossible travel + new device)
    X_fraud = rng.normal(loc=0.2, scale=0.5, size=(40, n_features))
    X_fraud[:, 0] = rng.uniform(900.0, 4000.0, size=40)
    X_fraud[:, 1] = rng.integers(3, 8, size=40)         # tx_count_10m
    X_fraud[:, 7] = rng.uniform(8.0, 25.0, size=40)     # amount_to_user_avg_ratio
    X_fraud[:, 8] = rng.uniform(6.0, 20.0, size=40)     # amount_zscore
    X_fraud[:, 9] = rng.uniform(1500.0, 8000.0, size=40)
    X_fraud[:, 10] = rng.uniform(2000.0, 15000.0, size=40)
    X_fraud[:, 11] = 1.0                                # impossible_travel_flag
    X_fraud[:, 13] = 1.0                                # is_new_device
    X_fraud[:, 14] = 1.0                                # is_new_country

    X = np.vstack([X_legit, X_fraud])
    y = np.concatenate([np.zeros(120, dtype=np.int8), np.ones(40, dtype=np.int8)])

    model = lgb.LGBMClassifier(
        n_estimators=25,
        learning_rate=0.1,
        num_leaves=7,
        min_child_samples=5,
        random_state=7,
        verbose=-1,
    )
    model.fit(X, y)

    metadata = ModelMetadata(
        model_version="v_test",
        model_type="lightgbm",
        feature_columns=list(FEATURE_COLUMNS),
        threshold_block=0.70,
        threshold_review=0.35,
        threshold_f2=0.65,
        threshold_cost=0.70,
        onnx_enabled=False,
        metrics={"pr_auc": 0.99},
        created_at_utc=datetime.now(timezone.utc).isoformat(),
    )
    return ModelBundle(model=model, metadata=metadata, onnx_session=None)


@pytest.fixture()
def api_client(
    fake_redis: fakeredis.FakeRedis,
    trained_test_bundle: ModelBundle,
    tmp_path: Path,
) -> Generator[TestClient, None, None]:
    """Create a FastAPI TestClient wired to fakeredis and an in-memory SQLite database."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_schema(engine)
    session_factory = get_session_factory(engine)

    settings = Settings(
        app_env="test",
        model_artifact_dir=tmp_path,
        model_version="v_test",
        use_onnx=False,
        llm_polish_enabled=False,
    )
    container = ServiceContainer(
        settings=settings,
        model_bundle=trained_test_bundle,
        shap_explainer=FraudShapExplainer(
            model=trained_test_bundle.model,
            feature_columns=FEATURE_COLUMNS,
        ),
        redis_client=fake_redis,
        feature_store=RedisFeatureStore(
            redis_client=fake_redis,
            tx_ttl_seconds=90_000,
            impossible_speed_kmh=800.0,
        ),
        db_engine=engine,
        session_factory=session_factory,
        llm_polisher=AsyncCompliancePolisher(enabled=False, api_key=None),
    )

    app = create_app(container_override=container)
    with TestClient(app) as client:
        yield client
    engine.dispose()
