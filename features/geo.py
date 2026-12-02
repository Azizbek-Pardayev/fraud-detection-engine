"""Geospatial distance and impossible-travel calculation utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

EARTH_RADIUS_KM: float = 6371.0088
MIN_IMPOSSIBLE_TRAVEL_DISTANCE_KM: float = 50.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two WGS84 coordinates."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    sin_dphi = math.sin(d_phi * 0.5)
    sin_dlam = math.sin(d_lambda * 0.5)
    a = sin_dphi * sin_dphi + math.cos(phi1) * math.cos(phi2) * sin_dlam * sin_dlam
    # Clamp numerical overshoot slightly above 1.0 on antipodal points.
    a = min(1.0, max(0.0, a))
    return 2.0 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


@dataclass(frozen=True)
class TravelMetrics:
    """Point-in-time travel telemetry relative to the user's previous transaction."""

    time_since_last_tx_sec: float
    distance_from_prev_km: float
    speed_kmh: float
    impossible_travel_flag: int


def compute_travel_metrics(
    prev_lat: Optional[float],
    prev_lon: Optional[float],
    prev_ts: Optional[float],
    curr_lat: float,
    curr_lon: float,
    curr_ts: float,
    impossible_speed_kmh: float = 800.0,
) -> TravelMetrics:
    """Compute distance, implied travel speed, and impossible travel flag.

    Returns time_since_last_tx_sec = -1.0 when the user has no prior transaction.
    Requires distance > 50 km before flagging impossible travel so benign GPS
    jitter across consecutive quick taps does not cause false alarms.
    """
    if prev_lat is None or prev_lon is None or prev_ts is None:
        return TravelMetrics(
            time_since_last_tx_sec=-1.0,
            distance_from_prev_km=0.0,
            speed_kmh=0.0,
            impossible_travel_flag=0,
        )

    dt_sec = max(float(curr_ts - prev_ts), 0.0)
    dist_km = haversine_km(prev_lat, prev_lon, curr_lat, curr_lon)
    if dist_km < 1e-6:
        speed_kmh = 0.0
    else:
        effective_hours = max(dt_sec, 1.0) / 3600.0
        speed_kmh = dist_km / effective_hours

    impossible_flag = int(
        dist_km > MIN_IMPOSSIBLE_TRAVEL_DISTANCE_KM and speed_kmh > impossible_speed_kmh
    )
    return TravelMetrics(
        time_since_last_tx_sec=dt_sec,
        distance_from_prev_km=dist_km,
        speed_kmh=speed_kmh,
        impossible_travel_flag=impossible_flag,
    )
