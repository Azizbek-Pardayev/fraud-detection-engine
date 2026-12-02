"""Vectorized synthetic bank card transaction generator (~1M rows, 0.2% fraud).

Generates realistic users, merchants, and card transactions containing five
injected fraud patterns:
1. velocity_burst: rapid bursts of 4-8 transactions within minutes.
2. amount_spike: extreme transaction amount (6x-25x user average).
3. impossible_travel: transaction thousands of km away minutes after prior tx.
4. new_device_country: unseen device + foreign high-risk country + new merchant.
5. night_time_spike: late-night (01:00-04:30 UTC) elevated-amount activity.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Tuple

import numpy as np
import pandas as pd

# Representative country hubs (country_code, lat, lon, population_weight)
COUNTRY_HUBS: Tuple[Tuple[str, float, float, float], ...] = (
    ("US", 40.7128, -74.0060, 0.32),
    ("GB", 51.5074, -0.1278, 0.14),
    ("DE", 52.5200, 13.4050, 0.12),
    ("FR", 48.8566, 2.3522, 0.10),
    ("CA", 43.6532, -79.3832, 0.08),
    ("SG", 1.3521, 103.8198, 0.07),
    ("JP", 35.6762, 139.6503, 0.06),
    ("AU", -33.8688, 151.2093, 0.05),
    ("BR", -23.5505, -46.6333, 0.03),
    ("NG", 6.5244, 3.3792, 0.03),
)

MERCHANT_CATEGORIES: Tuple[str, ...] = (
    "grocery",
    "restaurant",
    "gas_station",
    "online_retail",
    "travel",
    "electronics",
    "luxury",
    "digital_goods",
    "gaming",
    "atm_cash",
)

HIGH_RISK_CATEGORIES: Tuple[str, ...] = (
    "electronics",
    "luxury",
    "digital_goods",
    "gaming",
)

# Diurnal probability distribution over 24 UTC hours (daytime active, quiet overnight)
HOURLY_PROBS = np.array(
    [
        0.015, 0.010, 0.008, 0.007, 0.008, 0.014,
        0.028, 0.045, 0.058, 0.065, 0.068, 0.070,
        0.072, 0.068, 0.064, 0.062, 0.063, 0.066,
        0.065, 0.058, 0.048, 0.038, 0.028, 0.022,
    ],
    dtype=np.float64,
)
HOURLY_PROBS /= HOURLY_PROBS.sum()


@dataclass(frozen=True)
class GeneratedDataset:
    """Container for generated relational tables with strict chronological splits."""

    users: pd.DataFrame
    merchants: pd.DataFrame
    transactions: pd.DataFrame


def assign_chronological_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> pd.DataFrame:
    """Assign strict time-ordered train/val/test split labels with zero leakage.

    Rows are sorted by event_ts ascending prior to splitting so that every
    training row precedes every validation row, and every validation row
    precedes every test row.
    """
    if not 0.0 < train_ratio < 1.0 or not 0.0 < val_ratio < 1.0:
        raise ValueError("train_ratio and val_ratio must be in (0, 1)")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be strictly less than 1.0")

    ordered = df.sort_values(["event_ts", "tx_id"], kind="mergesort").reset_index(drop=True)
    n = len(ordered)
    train_end_idx = int(n * train_ratio)
    val_end_idx = int(n * (train_ratio + val_ratio))

    # Align split boundaries to timestamps so identical timestamps never straddle splits.
    train_cutoff_ts = ordered.loc[min(train_end_idx, n - 1), "event_ts"]
    val_cutoff_ts = ordered.loc[min(val_end_idx, n - 1), "event_ts"]

    splits = np.full(n, "test", dtype=object)
    splits[ordered["event_ts"] < val_cutoff_ts] = "val"
    splits[ordered["event_ts"] < train_cutoff_ts] = "train"
    ordered["split_group"] = splits
    return ordered


class SyntheticDataGenerator:
    """Vectorized generator producing realistic imbalanced card fraud datasets."""

    def __init__(
        self,
        n_rows: int = 1_000_000,
        fraud_rate: float = 0.002,
        n_users: int = 25_000,
        n_merchants: int = 5_000,
        horizon_days: int = 60,
        start_ts: datetime = datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
        seed: int = 42,
    ) -> None:
        if n_rows < 10:
            raise ValueError("n_rows must be at least 10 to form usable chronological splits")
        if not 0.0 < fraud_rate < 0.5:
            raise ValueError("fraud_rate must be in (0, 0.5)")
        if horizon_days <= 0:
            raise ValueError("horizon_days must be positive")
        self.n_rows = n_rows
        self.fraud_rate = fraud_rate
        self.n_users = min(n_users, max(100, n_rows // 10))
        self.n_merchants = min(n_merchants, max(50, n_rows // 25))
        self.horizon_days = horizon_days
        self.start_ts = start_ts
        self.rng = np.random.default_rng(seed)

    def _generate_users(self) -> pd.DataFrame:
        codes = np.array([c[0] for c in COUNTRY_HUBS])
        lats = np.array([c[1] for c in COUNTRY_HUBS])
        lons = np.array([c[2] for c in COUNTRY_HUBS])
        weights = np.array([c[3] for c in COUNTRY_HUBS])
        weights /= weights.sum()

        hub_idx = self.rng.choice(len(COUNTRY_HUBS), size=self.n_users, p=weights)
        home_lat = lats[hub_idx] + self.rng.normal(0.0, 0.25, size=self.n_users)
        home_lon = lons[hub_idx] + self.rng.normal(0.0, 0.25, size=self.n_users)

        # Log-normal user average spend ($20 to ~$250 typical)
        avg_amount = np.clip(
            np.exp(self.rng.normal(np.log(65.0), 0.55, size=self.n_users)),
            10.0,
            600.0,
        )
        std_amount = np.clip(avg_amount * self.rng.uniform(0.35, 0.70, size=self.n_users), 5.0, 400.0)

        user_ids = [f"usr_{i:06d}" for i in range(self.n_users)]
        primary_devices = [f"dev_{i:06d}_0" for i in range(self.n_users)]

        return pd.DataFrame(
            {
                "user_id": user_ids,
                "home_country": codes[hub_idx],
                "home_lat": np.round(home_lat, 6),
                "home_lon": np.round(home_lon, 6),
                "avg_amount": np.round(avg_amount, 2),
                "std_amount": np.round(std_amount, 2),
                "primary_device_id": primary_devices,
            }
        )

    def _generate_merchants(self) -> pd.DataFrame:
        codes = np.array([c[0] for c in COUNTRY_HUBS])
        lats = np.array([c[1] for c in COUNTRY_HUBS])
        lons = np.array([c[2] for c in COUNTRY_HUBS])
        weights = np.array([c[3] for c in COUNTRY_HUBS])
        weights /= weights.sum()

        hub_idx = self.rng.choice(len(COUNTRY_HUBS), size=self.n_merchants, p=weights)
        categories = self.rng.choice(MERCHANT_CATEGORIES, size=self.n_merchants)
        high_risk_mask = np.isin(categories, HIGH_RISK_CATEGORIES)
        risk_tier = np.where(
            high_risk_mask,
            self.rng.integers(3, 6, size=self.n_merchants),
            self.rng.integers(1, 3, size=self.n_merchants),
        )

        return pd.DataFrame(
            {
                "merchant_id": [f"mrc_{i:05d}" for i in range(self.n_merchants)],
                "category": categories,
                "country": codes[hub_idx],
                "lat": np.round(lats[hub_idx] + self.rng.normal(0.0, 0.30, size=self.n_merchants), 6),
                "lon": np.round(lons[hub_idx] + self.rng.normal(0.0, 0.30, size=self.n_merchants), 6),
                "risk_tier": risk_tier,
            }
        )

    def _build_country_lookup(
        self, merchants: pd.DataFrame
    ) -> Dict[str, np.ndarray]:
        """Group merchant indices by country for O(1) domestic vs foreign sampling."""
        lookup: Dict[str, np.ndarray] = {}
        for country, idx in merchants.groupby("country").groups.items():
            lookup[str(country)] = np.asarray(list(idx), dtype=np.int64)
        return lookup

    def generate(
        self, train_ratio: float = 0.70, val_ratio: float = 0.15
    ) -> GeneratedDataset:
        """Generate users, merchants, and chronologically split transactions."""
        users = self._generate_users()
        merchants = self._generate_merchants()
        country_merchants = self._build_country_lookup(merchants)

        n_fraud_target = max(1, int(round(self.n_rows * self.fraud_rate)))
        n_legit = self.n_rows - n_fraud_target

        # --- 1. Vectorized legitimate transactions ---
        user_idx = self.rng.integers(0, self.n_users, size=n_legit)
        u_country = users["home_country"].to_numpy()[user_idx]
        u_lat = users["home_lat"].to_numpy()[user_idx]
        u_lon = users["home_lon"].to_numpy()[user_idx]
        u_avg = users["avg_amount"].to_numpy()[user_idx]
        u_std = users["std_amount"].to_numpy()[user_idx]

        # 96% domestic merchants, 4% occasional legitimate international merchants
        merchant_idx = self.rng.integers(0, self.n_merchants, size=n_legit)
        domestic_mask = self.rng.random(n_legit) < 0.96
        for country_code, m_pool in country_merchants.items():
            c_mask = domestic_mask & (u_country == country_code)
            count = int(c_mask.sum())
            if count > 0 and len(m_pool) > 0:
                merchant_idx[c_mask] = self.rng.choice(m_pool, size=count)

        # 95% primary device, 5% known secondary device
        secondary_mask = self.rng.random(n_legit) >= 0.95
        device_ids = np.where(
            secondary_mask,
            np.char.add(
                np.char.add("dev_", np.char.zfill(user_idx.astype(str), 6)),
                "_1",
            ),
            users["primary_device_id"].to_numpy()[user_idx],
        )

        # Timestamps across horizon_days using diurnal hour distribution
        day_offsets = self.rng.integers(0, self.horizon_days, size=n_legit)
        hours = self.rng.choice(24, size=n_legit, p=HOURLY_PROBS)
        minutes_secs = self.rng.integers(0, 3600, size=n_legit)
        base_epoch = int(self.start_ts.timestamp())
        legit_epochs = (
            base_epoch + day_offsets * 86_400 + hours * 3_600 + minutes_secs
        ).astype(np.int64)

        # Legitimate amounts centered near user average with positive skew
        legit_amounts = np.clip(
            u_avg + self.rng.normal(0.0, 0.65, size=n_legit) * u_std,
            1.50,
            15_000.0,
        )

        # Geo: domestic transactions cluster around user's home city; international use merchant geo
        m_country = merchants["country"].to_numpy()[merchant_idx]
        m_lat = merchants["lat"].to_numpy()[merchant_idx]
        m_lon = merchants["lon"].to_numpy()[merchant_idx]
        same_country = m_country == u_country
        legit_lat = np.where(
            same_country,
            u_lat + self.rng.normal(0.0, 0.08, size=n_legit),
            m_lat,
        )
        legit_lon = np.where(
            same_country,
            u_lon + self.rng.normal(0.0, 0.08, size=n_legit),
            m_lon,
        )

        legit_df = pd.DataFrame(
            {
                "tx_id": [f"tx_{i:09d}" for i in range(n_legit)],
                "user_id": users["user_id"].to_numpy()[user_idx],
                "merchant_id": merchants["merchant_id"].to_numpy()[merchant_idx],
                "merchant_category": merchants["category"].to_numpy()[merchant_idx],
                "device_id": device_ids,
                "country": m_country,
                "lat": np.round(legit_lat, 6),
                "lon": np.round(legit_lon, 6),
                "amount": np.round(legit_amounts, 2),
                "event_ts": pd.to_datetime(legit_epochs, unit="s", utc=True),
                "is_fraud": np.zeros(n_legit, dtype=np.int16),
                "fraud_pattern": np.full(n_legit, None, dtype=object),
                "source": np.full(n_legit, "synthetic", dtype=object),
            }
        )

        # --- 2. Inject five realistic fraud patterns ---
        fraud_df = self._generate_fraud_events(
            n_fraud=n_fraud_target,
            start_tx_idx=n_legit,
            users=users,
            merchants=merchants,
            legit_df=legit_df,
        )

        combined = pd.concat([legit_df, fraud_df], ignore_index=True)
        # Trim or keep exact n_rows if velocity burst rounding varied by <= 5 rows
        if len(combined) > self.n_rows:
            combined = combined.iloc[: self.n_rows].copy()

        return GeneratedDataset(
            users=users,
            merchants=merchants,
            transactions=assign_chronological_splits(
                combined, train_ratio=train_ratio, val_ratio=val_ratio
            ),
        )

    def _generate_fraud_events(
        self,
        n_fraud: int,
        start_tx_idx: int,
        users: pd.DataFrame,
        merchants: pd.DataFrame,
        legit_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Create fraud events anchored to real user histories for realistic signals."""
        # Sample anchor legitimate rows so impossible_travel & velocity bursts have prior context.
        anchor_indices = self.rng.choice(len(legit_df), size=n_fraud, replace=False)
        anchors = legit_df.iloc[anchor_indices].reset_index(drop=True)

        user_lookup = users.set_index("user_id")
        high_risk_merchants = merchants[
            merchants["category"].isin(HIGH_RISK_CATEGORIES)
        ].reset_index(drop=True)
        if high_risk_merchants.empty:
            high_risk_merchants = merchants

        rows = []
        tx_counter = start_tx_idx
        i = 0

        # Allocate roughly equal shares across the 5 fraud patterns
        pattern_cycle = [
            "velocity_burst",
            "amount_spike",
            "impossible_travel",
            "new_device_country",
            "night_time_spike",
        ]

        while len(rows) < n_fraud:
            pattern = pattern_cycle[i % len(pattern_cycle)]
            anchor = anchors.iloc[i % len(anchors)]
            u_row = user_lookup.loc[anchor["user_id"]]
            u_avg = float(u_row["avg_amount"])
            anchor_ts = int(anchor["event_ts"].timestamp())
            i += 1

            if pattern == "velocity_burst":
                burst_len = min(int(self.rng.integers(4, 7)), n_fraud - len(rows))
                m_row = high_risk_merchants.iloc[
                    int(self.rng.integers(0, len(high_risk_merchants)))
                ]
                burst_device = f"dev_fraud_{tx_counter}"
                for step in range(burst_len):
                    delta_s = int(self.rng.integers(30, 90)) * (step + 1)
                    rows.append(
                        {
                            "tx_id": f"tx_{tx_counter:09d}",
                            "user_id": anchor["user_id"],
                            "merchant_id": m_row["merchant_id"],
                            "merchant_category": m_row["category"],
                            "device_id": burst_device,
                            "country": m_row["country"],
                            "lat": float(m_row["lat"]),
                            "lon": float(m_row["lon"]),
                            "amount": round(u_avg * float(self.rng.uniform(2.5, 6.0)), 2),
                            "event_ts": pd.to_datetime(
                                anchor_ts + delta_s, unit="s", utc=True
                            ),
                            "is_fraud": 1,
                            "fraud_pattern": "velocity_burst",
                            "source": "synthetic",
                        }
                    )
                    tx_counter += 1
                continue

            if pattern == "amount_spike":
                m_row = high_risk_merchants.iloc[
                    int(self.rng.integers(0, len(high_risk_merchants)))
                ]
                rows.append(
                    {
                        "tx_id": f"tx_{tx_counter:09d}",
                        "user_id": anchor["user_id"],
                        "merchant_id": m_row["merchant_id"],
                        "merchant_category": m_row["category"],
                        "device_id": f"dev_fraud_{tx_counter}",
                        "country": str(u_row["home_country"]),
                        "lat": float(u_row["home_lat"]) + float(self.rng.normal(0.0, 0.05)),
                        "lon": float(u_row["home_lon"]) + float(self.rng.normal(0.0, 0.05)),
                        "amount": round(u_avg * float(self.rng.uniform(8.0, 24.0)), 2),
                        "event_ts": pd.to_datetime(
                            anchor_ts + int(self.rng.integers(300, 3600)),
                            unit="s",
                            utc=True,
                        ),
                        "is_fraud": 1,
                        "fraud_pattern": "amount_spike",
                        "source": "synthetic",
                    }
                )
                tx_counter += 1
                continue

            if pattern == "impossible_travel":
                # Pick a merchant in a distant country (> 2,500 km away) within 4-20 minutes.
                foreign = merchants[merchants["country"] != u_row["home_country"]]
                m_row = foreign.iloc[int(self.rng.integers(0, len(foreign)))]
                delta_s = int(self.rng.integers(240, 1200))
                rows.append(
                    {
                        "tx_id": f"tx_{tx_counter:09d}",
                        "user_id": anchor["user_id"],
                        "merchant_id": m_row["merchant_id"],
                        "merchant_category": m_row["category"],
                        "device_id": f"dev_fraud_{tx_counter}",
                        "country": m_row["country"],
                        "lat": float(m_row["lat"]),
                        "lon": float(m_row["lon"]),
                        "amount": round(u_avg * float(self.rng.uniform(3.0, 10.0)), 2),
                        "event_ts": pd.to_datetime(
                            anchor_ts + delta_s, unit="s", utc=True
                        ),
                        "is_fraud": 1,
                        "fraud_pattern": "impossible_travel",
                        "source": "synthetic",
                    }
                )
                tx_counter += 1
                continue

            if pattern == "new_device_country":
                foreign = high_risk_merchants[
                    high_risk_merchants["country"] != u_row["home_country"]
                ]
                if foreign.empty:
                    foreign = merchants[merchants["country"] != u_row["home_country"]]
                m_row = foreign.iloc[int(self.rng.integers(0, len(foreign)))]
                rows.append(
                    {
                        "tx_id": f"tx_{tx_counter:09d}",
                        "user_id": anchor["user_id"],
                        "merchant_id": m_row["merchant_id"],
                        "merchant_category": m_row["category"],
                        "device_id": f"dev_new_compromised_{tx_counter}",
                        "country": m_row["country"],
                        "lat": float(m_row["lat"]),
                        "lon": float(m_row["lon"]),
                        "amount": round(u_avg * float(self.rng.uniform(4.0, 12.0)), 2),
                        "event_ts": pd.to_datetime(
                            anchor_ts + int(self.rng.integers(1800, 14400)),
                            unit="s",
                            utc=True,
                        ),
                        "is_fraud": 1,
                        "fraud_pattern": "new_device_country",
                        "source": "synthetic",
                    }
                )
                tx_counter += 1
                continue

            # night_time_spike: 01:00 - 04:30 UTC
            m_row = high_risk_merchants.iloc[
                int(self.rng.integers(0, len(high_risk_merchants)))
            ]
            day_base = anchor_ts - (anchor_ts % 86_400) + 86_400
            night_offset = int(self.rng.integers(3_600, 16_200))
            rows.append(
                {
                    "tx_id": f"tx_{tx_counter:09d}",
                    "user_id": anchor["user_id"],
                    "merchant_id": m_row["merchant_id"],
                    "merchant_category": m_row["category"],
                    "device_id": f"dev_night_{tx_counter}",
                    "country": m_row["country"],
                    "lat": float(m_row["lat"]),
                    "lon": float(m_row["lon"]),
                    "amount": round(u_avg * float(self.rng.uniform(5.0, 14.0)), 2),
                    "event_ts": pd.to_datetime(
                        day_base + night_offset, unit="s", utc=True
                    ),
                    "is_fraud": 1,
                    "fraud_pattern": "night_time_spike",
                    "source": "synthetic",
                }
            )
            tx_counter += 1

        return pd.DataFrame(rows)
