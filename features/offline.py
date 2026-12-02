"""Point-in-time leak-free offline feature engineering using causal per-user windows."""

from __future__ import annotations

import math
from collections import deque
from typing import Deque, Optional, Set, Tuple

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text

from features.geo import compute_travel_metrics
from features.schemas import (
    DEFAULT_USER_AVG_AMOUNT,
    DEFAULT_USER_STD_AMOUNT,
    FEATURE_COLUMNS,
    WINDOW_1H_SEC,
    WINDOW_10M_SEC,
    WINDOW_24H_SEC,
    encode_merchant_category,
)


def compute_user_reference_stats(
    prior_count: int, prior_mean: float, prior_m2: float
) -> Tuple[float, float]:
    """Compute causal (mean, std) from Welford accumulators without future leakage."""
    if prior_count == 0:
        return DEFAULT_USER_AVG_AMOUNT, DEFAULT_USER_STD_AMOUNT
    if prior_count == 1:
        return prior_mean, max(0.5 * prior_mean, 1.0)
    variance = max(prior_m2 / (prior_count - 1), 0.0)
    return prior_mean, max(math.sqrt(variance), 1.0)


def compute_offline_features(
    df: pd.DataFrame,
    impossible_speed_kmh: float = 800.0,
) -> pd.DataFrame:
    """Compute all canonical features in strict point-in-time chronological order.

    Input DataFrame must contain:
      tx_id, user_id, merchant_id, merchant_category, device_id,
      country, lat, lon, amount, event_ts
    Optional passthrough columns (is_fraud, split_group, fraud_pattern) are preserved.
    """
    required = {
        "tx_id",
        "user_id",
        "merchant_id",
        "merchant_category",
        "device_id",
        "country",
        "lat",
        "lon",
        "amount",
        "event_ts",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input DataFrame missing required columns: {sorted(missing)}")

    if df.empty:
        empty_out = df.copy()
        for col in FEATURE_COLUMNS:
            empty_out[col] = pd.Series(dtype="float64")
        return empty_out

    # Sort globally by (event_ts, tx_id) so ties break identically to sequential serving.
    ordered = df.copy()
    ordered["event_ts"] = pd.to_datetime(ordered["event_ts"], utc=True)
    ordered = ordered.sort_values(["event_ts", "tx_id"], kind="mergesort").reset_index(
        drop=True
    )

    n = len(ordered)
    epochs = ordered["event_ts"].astype("int64").to_numpy() / 1e9
    hours = ordered["event_ts"].dt.hour.to_numpy(dtype=np.float64)
    amounts = ordered["amount"].to_numpy(dtype=np.float64)
    lats = ordered["lat"].to_numpy(dtype=np.float64)
    lons = ordered["lon"].to_numpy(dtype=np.float64)
    user_ids = ordered["user_id"].to_numpy()
    merchant_ids = ordered["merchant_id"].to_numpy()
    device_ids = ordered["device_id"].to_numpy()
    countries = ordered["country"].to_numpy()
    cat_codes = np.array(
        [encode_merchant_category(str(c)) for c in ordered["merchant_category"]],
        dtype=np.float64,
    )

    # Preallocate feature arrays for fast single-pass population
    tx_count_10m = np.zeros(n, dtype=np.float64)
    tx_sum_10m = np.zeros(n, dtype=np.float64)
    tx_count_1h = np.zeros(n, dtype=np.float64)
    tx_sum_1h = np.zeros(n, dtype=np.float64)
    tx_count_24h = np.zeros(n, dtype=np.float64)
    tx_sum_24h = np.zeros(n, dtype=np.float64)
    amount_ratio = np.zeros(n, dtype=np.float64)
    amount_zscore = np.zeros(n, dtype=np.float64)
    distance_km = np.zeros(n, dtype=np.float64)
    speed_kmh_arr = np.zeros(n, dtype=np.float64)
    impossible_flag = np.zeros(n, dtype=np.float64)
    is_new_merchant = np.zeros(n, dtype=np.float64)
    is_new_device = np.zeros(n, dtype=np.float64)
    is_new_country = np.zeros(n, dtype=np.float64)
    time_since_last = np.zeros(n, dtype=np.float64)

    # Group indices by user while preserving chronological order within each user
    user_groups = ordered.groupby("user_id", sort=False).indices

    for _, idx_array in user_groups.items():
        # Sliding deques store (epoch_sec, amount) strictly for events < current row
        q_10m: Deque[Tuple[float, float]] = deque()
        q_1h: Deque[Tuple[float, float]] = deque()
        q_24h: Deque[Tuple[float, float]] = deque()
        sum_10m = 0.0
        sum_1h = 0.0
        sum_24h = 0.0

        seen_merchants: Set[str] = set()
        seen_devices: Set[str] = set()
        seen_countries: Set[str] = set()

        prior_count = 0
        prior_mean = 0.0
        prior_m2 = 0.0

        prev_ts: Optional[float] = None
        prev_lat: Optional[float] = None
        prev_lon: Optional[float] = None

        for idx in idx_array:
            ts = float(epochs[idx])
            amt = float(amounts[idx])
            lat = float(lats[idx])
            lon = float(lons[idx])
            mrc = str(merchant_ids[idx])
            dev = str(device_ids[idx])
            cntry = str(countries[idx])

            # Evict events outside each rolling horizon [ts - window, ts]
            cutoff_10m = ts - WINDOW_10M_SEC
            while q_10m and q_10m[0][0] < cutoff_10m:
                _, old_amt = q_10m.popleft()
                sum_10m -= old_amt

            cutoff_1h = ts - WINDOW_1H_SEC
            while q_1h and q_1h[0][0] < cutoff_1h:
                _, old_amt = q_1h.popleft()
                sum_1h -= old_amt

            cutoff_24h = ts - WINDOW_24H_SEC
            while q_24h and q_24h[0][0] < cutoff_24h:
                _, old_amt = q_24h.popleft()
                sum_24h -= old_amt

            tx_count_10m[idx] = float(len(q_10m))
            tx_sum_10m[idx] = max(sum_10m, 0.0)
            tx_count_1h[idx] = float(len(q_1h))
            tx_sum_1h[idx] = max(sum_1h, 0.0)
            tx_count_24h[idx] = float(len(q_24h))
            tx_sum_24h[idx] = max(sum_24h, 0.0)

            ref_avg, ref_std = compute_user_reference_stats(
                prior_count, prior_mean, prior_m2
            )
            amount_ratio[idx] = amt / max(ref_avg, 1.0)
            amount_zscore[idx] = (amt - ref_avg) / max(ref_std, 1.0)

            travel = compute_travel_metrics(
                prev_lat=prev_lat,
                prev_lon=prev_lon,
                prev_ts=prev_ts,
                curr_lat=lat,
                curr_lon=lon,
                curr_ts=ts,
                impossible_speed_kmh=impossible_speed_kmh,
            )
            time_since_last[idx] = travel.time_since_last_tx_sec
            distance_km[idx] = travel.distance_from_prev_km
            speed_kmh_arr[idx] = travel.speed_kmh
            impossible_flag[idx] = float(travel.impossible_travel_flag)

            is_new_merchant[idx] = 0.0 if mrc in seen_merchants else 1.0
            is_new_device[idx] = 0.0 if dev in seen_devices else 1.0
            is_new_country[idx] = 0.0 if cntry in seen_countries else 1.0

            # Post-scoring causal state update for subsequent transactions of this user
            q_10m.append((ts, amt))
            sum_10m += amt
            q_1h.append((ts, amt))
            sum_1h += amt
            q_24h.append((ts, amt))
            sum_24h += amt

            seen_merchants.add(mrc)
            seen_devices.add(dev)
            seen_countries.add(cntry)

            prior_count += 1
            delta = amt - prior_mean
            prior_mean += delta / prior_count
            delta2 = amt - prior_mean
            prior_m2 += delta * delta2

            prev_ts = ts
            prev_lat = lat
            prev_lon = lon

    ordered["amount"] = amounts
    ordered["tx_count_10m"] = tx_count_10m
    ordered["tx_sum_10m"] = tx_sum_10m
    ordered["tx_count_1h"] = tx_count_1h
    ordered["tx_sum_1h"] = tx_sum_1h
    ordered["tx_count_24h"] = tx_count_24h
    ordered["tx_sum_24h"] = tx_sum_24h
    ordered["amount_to_user_avg_ratio"] = amount_ratio
    ordered["amount_zscore"] = amount_zscore
    ordered["distance_from_prev_km"] = distance_km
    ordered["speed_kmh"] = speed_kmh_arr
    ordered["impossible_travel_flag"] = impossible_flag
    ordered["is_new_merchant"] = is_new_merchant
    ordered["is_new_device"] = is_new_device
    ordered["is_new_country"] = is_new_country
    ordered["hour_of_day"] = hours
    ordered["merchant_category_code"] = cat_codes
    ordered["time_since_last_tx_sec"] = time_since_last
    return ordered


def load_and_compute_from_postgres(
    engine: Engine,
    split_group: Optional[str] = None,
    impossible_speed_kmh: float = 800.0,
) -> pd.DataFrame:
    """Load full ordered transaction history from PostgreSQL, compute causal features,
    and optionally filter down to a specific split AFTER feature computation so
    val/test rows inherit exact historical context from train rows.
    """
    query = text(
        """
        SELECT
            tx_id,
            user_id,
            merchant_id,
            merchant_category,
            device_id,
            country,
            lat,
            lon,
            amount,
            event_ts,
            is_fraud,
            fraud_pattern,
            split_group
        FROM transactions
        ORDER BY event_ts ASC, tx_id ASC
        """
    )
    raw_df = pd.read_sql_query(query, con=engine)
    featured_df = compute_offline_features(
        raw_df, impossible_speed_kmh=impossible_speed_kmh
    )
    if split_group is not None:
        return featured_df[featured_df["split_group"] == split_group].reset_index(
            drop=True
        )
    return featured_df
