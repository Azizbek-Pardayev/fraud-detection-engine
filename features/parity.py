"""Verification helper proving offline and online feature computation match."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd
from redis import Redis

from features.offline import compute_offline_features
from features.online import RedisFeatureStore
from features.schemas import FEATURE_COLUMNS, TransactionEvent


@dataclass(frozen=True)
class ParityReport:
    """Summary of offline-vs-online feature parity verification."""

    n_transactions: int
    max_abs_diff: float
    mismatched_columns: List[str]
    passed: bool


def dataframe_to_events(df: pd.DataFrame) -> List[TransactionEvent]:
    """Convert an ordered transaction DataFrame into TransactionEvent instances."""
    ordered = df.copy()
    ordered["event_ts"] = pd.to_datetime(ordered["event_ts"], utc=True)
    ordered = ordered.sort_values(["event_ts", "tx_id"], kind="mergesort").reset_index(
        drop=True
    )

    events: List[TransactionEvent] = []
    for row in ordered.itertuples(index=False):
        events.append(
            TransactionEvent(
                tx_id=str(row.tx_id),
                user_id=str(row.user_id),
                merchant_id=str(row.merchant_id),
                merchant_category=str(row.merchant_category),
                device_id=str(row.device_id),
                country=str(row.country),
                lat=float(row.lat),
                lon=float(row.lon),
                amount=float(row.amount),
                event_ts=row.event_ts.to_pydatetime(),
            )
        )
    return events


def verify_offline_online_parity(
    transactions_df: pd.DataFrame,
    redis_client: Redis,
    impossible_speed_kmh: float = 800.0,
    atol: float = 1e-6,
) -> ParityReport:
    """Compare offline pandas features against online Redis features row-by-row."""
    offline_df = compute_offline_features(
        transactions_df, impossible_speed_kmh=impossible_speed_kmh
    )

    store = RedisFeatureStore(
        redis_client=redis_client,
        impossible_speed_kmh=impossible_speed_kmh,
    )
    events = dataframe_to_events(transactions_df)
    online_rows = [vec.to_dict() for _, vec in store.compute_batch_sequential(events)]
    online_df = pd.DataFrame(online_rows)

    max_abs_diff = 0.0
    mismatched_columns: List[str] = []

    for col in FEATURE_COLUMNS:
        off_vals = offline_df[col].to_numpy(dtype=np.float64)
        on_vals = online_df[col].to_numpy(dtype=np.float64)
        col_diff = float(np.max(np.abs(off_vals - on_vals))) if len(off_vals) else 0.0
        max_abs_diff = max(max_abs_diff, col_diff)
        if not np.allclose(off_vals, on_vals, rtol=1e-6, atol=atol):
            mismatched_columns.append(col)

    return ParityReport(
        n_transactions=len(offline_df),
        max_abs_diff=max_abs_diff,
        mismatched_columns=mismatched_columns,
        passed=len(mismatched_columns) == 0,
    )
