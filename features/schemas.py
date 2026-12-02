"""Canonical feature definitions, category encodings, and event schemas.

Keeping the feature list, ordering, and category mapping in a single module
prevents training-serving skew between offline pipelines and online inference.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Dict, List, Tuple

import numpy as np

# Rolling time window sizes in seconds
WINDOW_10M_SEC: int = 600
WINDOW_1H_SEC: int = 3_600
WINDOW_24H_SEC: int = 86_400

# Cold-start priors used identically offline and online when a user has 0 prior transactions
DEFAULT_USER_AVG_AMOUNT: float = 65.0
DEFAULT_USER_STD_AMOUNT: float = 35.0

# Canonical merchant category encoding (covers both synthetic and PaySim categories)
MERCHANT_CATEGORY_TO_ID: Dict[str, int] = {
    "unknown": 0,
    "grocery": 1,
    "restaurant": 2,
    "gas_station": 3,
    "online_retail": 4,
    "travel": 5,
    "electronics": 6,
    "luxury": 7,
    "digital_goods": 8,
    "gaming": 9,
    "atm_cash": 10,
    "payment": 11,
    "transfer": 12,
    "cash_out": 13,
    "debit": 14,
    "cash_in": 15,
}

# Ordered feature names expected by LightGBM, CatBoost, ONNX, and SHAP
FEATURE_COLUMNS: Tuple[str, ...] = (
    "amount",
    "tx_count_10m",
    "tx_sum_10m",
    "tx_count_1h",
    "tx_sum_1h",
    "tx_count_24h",
    "tx_sum_24h",
    "amount_to_user_avg_ratio",
    "amount_zscore",
    "distance_from_prev_km",
    "speed_kmh",
    "impossible_travel_flag",
    "is_new_merchant",
    "is_new_device",
    "is_new_country",
    "hour_of_day",
    "merchant_category_code",
    "time_since_last_tx_sec",
)


def encode_merchant_category(category: str) -> int:
    """Map a merchant category string to a deterministic integer ID."""
    return MERCHANT_CATEGORY_TO_ID.get(category.strip().lower(), 0)


@dataclass(frozen=True)
class TransactionEvent:
    """Normalized transaction event consumed by both offline and online feature extractors."""

    tx_id: str
    user_id: str
    merchant_id: str
    merchant_category: str
    device_id: str
    country: str
    lat: float
    lon: float
    amount: float
    event_ts: datetime

    @property
    def epoch_seconds(self) -> float:
        """Return UTC Unix timestamp in seconds."""
        dt = (
            self.event_ts.replace(tzinfo=timezone.utc)
            if self.event_ts.tzinfo is None
            else self.event_ts.astimezone(timezone.utc)
        )
        return dt.timestamp()

    @property
    def utc_hour(self) -> int:
        """Return UTC hour of day in [0, 23]."""
        dt = (
            self.event_ts.replace(tzinfo=timezone.utc)
            if self.event_ts.tzinfo is None
            else self.event_ts.astimezone(timezone.utc)
        )
        return dt.hour


@dataclass(frozen=True)
class FeatureVector:
    """Strongly typed feature vector aligned with FEATURE_COLUMNS."""

    amount: float
    tx_count_10m: float
    tx_sum_10m: float
    tx_count_1h: float
    tx_sum_1h: float
    tx_count_24h: float
    tx_sum_24h: float
    amount_to_user_avg_ratio: float
    amount_zscore: float
    distance_from_prev_km: float
    speed_kmh: float
    impossible_travel_flag: float
    is_new_merchant: float
    is_new_device: float
    is_new_country: float
    hour_of_day: float
    merchant_category_code: float
    time_since_last_tx_sec: float

    def to_dict(self) -> Dict[str, float]:
        """Return feature mapping keyed by FEATURE_COLUMNS."""
        return asdict(self)

    def to_list(self) -> List[float]:
        """Return feature values ordered identically to FEATURE_COLUMNS."""
        data = asdict(self)
        return [float(data[col]) for col in FEATURE_COLUMNS]

    def to_numpy(self, dtype: np.dtype = np.float32) -> np.ndarray:
        """Return a 2D shape (1, n_features) NumPy array ready for model inference."""
        return np.asarray([self.to_list()], dtype=dtype)
