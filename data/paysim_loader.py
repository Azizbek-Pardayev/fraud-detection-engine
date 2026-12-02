"""Alternative loader mapping the Kaggle PaySim CSV dataset to the unified schema."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from data.generator import COUNTRY_HUBS, GeneratedDataset, assign_chronological_splits


def _deterministic_hub_index(identifier: str, n_hubs: int) -> int:
    digest = hashlib.blake2b(identifier.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big") % n_hubs


def load_paysim_dataset(
    csv_path: Path,
    max_rows: Optional[int] = None,
    start_ts: datetime = datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> GeneratedDataset:
    """Load a PaySim CSV file and map it to users, merchants, and transactions.

    PaySim columns expected:
      step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig,
      nameDest, oldbalanceDest, newbalanceDest, isFraud, isFlaggedFraud
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"PaySim CSV not found at {csv_path}")

    raw = pd.read_csv(csv_path, nrows=max_rows)
    required_cols = {"step", "type", "amount", "nameOrig", "nameDest", "isFraud"}
    missing = required_cols - set(raw.columns)
    if missing:
        raise ValueError(f"PaySim CSV is missing required columns: {sorted(missing)}")

    raw = raw[raw["amount"] > 0].copy().reset_index(drop=True)
    n = len(raw)

    # Convert hourly PaySim `step` into monotonic timestamps with deterministic sub-hour offsets.
    base_epoch = int(start_ts.timestamp())
    sub_hour_seconds = (np.arange(n, dtype=np.int64) * 37) % 3600
    epochs = base_epoch + raw["step"].to_numpy(dtype=np.int64) * 3600 + sub_hour_seconds

    # Build deterministic user profiles from nameOrig
    unique_users = raw["nameOrig"].astype(str).unique()
    hubs = np.array(COUNTRY_HUBS, dtype=object)
    user_hub_idx = np.array(
        [_deterministic_hub_index(u, len(COUNTRY_HUBS)) for u in unique_users],
        dtype=np.int64,
    )
    user_stats = (
        raw.groupby("nameOrig")["amount"]
        .agg(["mean", "std"])
        .reindex(unique_users)
        .fillna({"mean": 50.0, "std": 25.0})
    )
    users_df = pd.DataFrame(
        {
            "user_id": unique_users,
            "home_country": [hubs[idx, 0] for idx in user_hub_idx],
            "home_lat": [float(hubs[idx, 1]) for idx in user_hub_idx],
            "home_lon": [float(hubs[idx, 2]) for idx in user_hub_idx],
            "avg_amount": np.clip(user_stats["mean"].to_numpy(dtype=np.float64), 1.0, 1e6),
            "std_amount": np.clip(user_stats["std"].to_numpy(dtype=np.float64), 1.0, 1e6),
            "primary_device_id": [f"dev_{u}" for u in unique_users],
        }
    )

    # Build deterministic merchant profiles from nameDest
    merchant_meta = raw.groupby("nameDest", as_index=False)["type"].first()
    unique_merchants = merchant_meta["nameDest"].astype(str).to_numpy()
    m_hub_idx = np.array(
        [_deterministic_hub_index(m, len(COUNTRY_HUBS)) for m in unique_merchants],
        dtype=np.int64,
    )
    merchants_df = pd.DataFrame(
        {
            "merchant_id": unique_merchants,
            "category": merchant_meta["type"].astype(str).str.lower().to_numpy(),
            "country": [hubs[idx, 0] for idx in m_hub_idx],
            "lat": [float(hubs[idx, 1]) for idx in m_hub_idx],
            "lon": [float(hubs[idx, 2]) for idx in m_hub_idx],
            "risk_tier": np.where(
                merchant_meta["type"].isin(["TRANSFER", "CASH_OUT"]), 4, 2
            ),
        }
    )

    merchant_geo = merchants_df.set_index("merchant_id")[["country", "lat", "lon"]]
    tx_m_geo = merchant_geo.loc[raw["nameDest"].astype(str)].reset_index(drop=True)

    # Fraudulent PaySim transactions simulate compromised/new devices
    is_fraud = raw["isFraud"].to_numpy(dtype=np.int16)
    device_ids = np.where(
        is_fraud == 1,
        np.char.add("dev_compromised_", np.arange(n).astype(str)),
        np.char.add("dev_", raw["nameOrig"].astype(str).to_numpy()),
    )

    tx_df = pd.DataFrame(
        {
            "tx_id": [f"paysim_{i:09d}" for i in range(n)],
            "user_id": raw["nameOrig"].astype(str),
            "merchant_id": raw["nameDest"].astype(str),
            "merchant_category": raw["type"].astype(str).str.lower(),
            "device_id": device_ids,
            "country": tx_m_geo["country"].to_numpy(),
            "lat": tx_m_geo["lat"].to_numpy(dtype=np.float64),
            "lon": tx_m_geo["lon"].to_numpy(dtype=np.float64),
            "amount": np.round(raw["amount"].to_numpy(dtype=np.float64), 2),
            "event_ts": pd.to_datetime(epochs, unit="s", utc=True),
            "is_fraud": is_fraud,
            "fraud_pattern": np.where(
                is_fraud == 1,
                raw["type"].astype(str).str.lower(),
                None,
            ),
            "source": np.full(n, "paysim", dtype=object),
        }
    )

    return GeneratedDataset(
        users=users_df,
        merchants=merchants_df,
        transactions=assign_chronological_splits(
            tx_df, train_ratio=train_ratio, val_ratio=val_ratio
        ),
    )
