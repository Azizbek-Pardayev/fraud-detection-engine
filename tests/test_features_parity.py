"""Tests verifying offline-vs-online feature parity, geo logic, and chronological splits."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import fakeredis
import pandas as pd

from data.generator import SyntheticDataGenerator
from features.geo import compute_travel_metrics, haversine_km
from features.offline import compute_offline_features
from features.parity import verify_offline_online_parity


def test_haversine_and_impossible_travel() -> None:
    """NYC to London in 10 minutes (~5,570 km -> ~33,420 km/h) must flag impossible travel."""
    dist = haversine_km(40.7128, -74.0060, 51.5074, -0.1278)
    assert 5_500.0 < dist < 5_650.0

    travel = compute_travel_metrics(
        prev_lat=40.7128,
        prev_lon=-74.0060,
        prev_ts=1_700_000_000.0,
        curr_lat=51.5074,
        curr_lon=-0.1278,
        curr_ts=1_700_000_600.0,  # 10 minutes later
        impossible_speed_kmh=800.0,
    )
    assert travel.impossible_travel_flag == 1
    assert travel.speed_kmh > 30_000.0
    assert travel.time_since_last_tx_sec == 600.0


def test_offline_and_online_features_match_exactly(
    fake_redis: fakeredis.FakeRedis,
) -> None:
    """Prove shared features/offline.py and features/online.py produce identical values."""
    generator = SyntheticDataGenerator(
        n_rows=300,
        fraud_rate=0.05,
        n_users=15,
        n_merchants=20,
        horizon_days=3,
        seed=123,
    )
    dataset = generator.generate()

    report = verify_offline_online_parity(
        transactions_df=dataset.transactions,
        redis_client=fake_redis,
        impossible_speed_kmh=800.0,
        atol=1e-6,
    )
    assert report.passed, (
        f"Feature parity mismatch in columns={report.mismatched_columns}, "
        f"max_abs_diff={report.max_abs_diff}"
    )
    assert report.max_abs_diff < 1e-6


def test_rolling_windows_are_strictly_causal_no_leakage() -> None:
    """Earlier transactions must never see future amounts or future entities."""
    base = datetime(2025, 2, 1, 12, 0, 0, tzinfo=timezone.utc)
    df = pd.DataFrame(
        [
            {
                "tx_id": "t1",
                "user_id": "u1",
                "merchant_id": "m1",
                "merchant_category": "grocery",
                "device_id": "d1",
                "country": "US",
                "lat": 40.7128,
                "lon": -74.0060,
                "amount": 50.0,
                "event_ts": base,
            },
            {
                "tx_id": "t2",
                "user_id": "u1",
                "merchant_id": "m1",
                "merchant_category": "grocery",
                "device_id": "d1",
                "country": "US",
                "lat": 40.7128,
                "lon": -74.0060,
                "amount": 100.0,
                "event_ts": base + timedelta(minutes=5),
            },
            {
                "tx_id": "t3",
                "user_id": "u1",
                "merchant_id": "m2",
                "merchant_category": "electronics",
                "device_id": "d2",
                "country": "GB",
                "lat": 51.5074,
                "lon": -0.1278,
                "amount": 1500.0,
                "event_ts": base + timedelta(minutes=20),
            },
        ]
    )

    featured = compute_offline_features(df, impossible_speed_kmh=800.0)

    # First transaction has zero prior history
    assert featured.loc[0, "tx_count_10m"] == 0.0
    assert featured.loc[0, "time_since_last_tx_sec"] == -1.0
    assert featured.loc[0, "is_new_merchant"] == 1.0

    # Second transaction (5 min later) sees t1 in 10m window and same merchant/device/country
    assert featured.loc[1, "tx_count_10m"] == 1.0
    assert featured.loc[1, "tx_sum_10m"] == 50.0
    assert featured.loc[1, "is_new_merchant"] == 0.0
    assert featured.loc[1, "is_new_device"] == 0.0

    # Third transaction (20 min after t1, 15 min after t2) has 0 in 10m, 2 in 1h, impossible travel
    assert featured.loc[2, "tx_count_10m"] == 0.0
    assert featured.loc[2, "tx_count_1h"] == 2.0
    assert featured.loc[2, "tx_sum_1h"] == 150.0
    assert featured.loc[2, "impossible_travel_flag"] == 1.0
    assert featured.loc[2, "is_new_country"] == 1.0


def test_chronological_split_has_no_temporal_overlap() -> None:
    """Train must strictly precede val, and val must strictly precede test."""
    dataset = SyntheticDataGenerator(n_rows=1_000, fraud_rate=0.01, seed=99).generate()
    tx = dataset.transactions

    train_max = tx.loc[tx["split_group"] == "train", "event_ts"].max()
    val_min = tx.loc[tx["split_group"] == "val", "event_ts"].min()
    val_max = tx.loc[tx["split_group"] == "val", "event_ts"].max()
    test_min = tx.loc[tx["split_group"] == "test", "event_ts"].min()

    assert train_max < val_min
    assert val_max < test_min
