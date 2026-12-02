"""Shared feature engineering package used identically in offline training and online serving."""

from features.geo import compute_travel_metrics, haversine_km
from features.offline import compute_offline_features, load_and_compute_from_postgres
from features.online import RedisFeatureStore
from features.parity import ParityReport, verify_offline_online_parity
from features.schemas import (
    DEFAULT_USER_AVG_AMOUNT,
    DEFAULT_USER_STD_AMOUNT,
    FEATURE_COLUMNS,
    MERCHANT_CATEGORY_TO_ID,
    WINDOW_1H_SEC,
    WINDOW_10M_SEC,
    WINDOW_24H_SEC,
    FeatureVector,
    TransactionEvent,
    encode_merchant_category,
)

__all__ = [
    "DEFAULT_USER_AVG_AMOUNT",
    "DEFAULT_USER_STD_AMOUNT",
    "FEATURE_COLUMNS",
    "MERCHANT_CATEGORY_TO_ID",
    "WINDOW_1H_SEC",
    "WINDOW_10M_SEC",
    "WINDOW_24H_SEC",
    "FeatureVector",
    "ParityReport",
    "RedisFeatureStore",
    "TransactionEvent",
    "compute_offline_features",
    "compute_travel_metrics",
    "encode_merchant_category",
    "haversine_km",
    "load_and_compute_from_postgres",
    "verify_offline_online_parity",
]
