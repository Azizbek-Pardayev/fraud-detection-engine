"""Locust load test for benchmarking /predict latency (p50/p95/p99) under card traffic."""

from __future__ import annotations

import logging
import random
import uuid
from datetime import datetime, timezone

from locust import HttpUser, between, events, task

logger = logging.getLogger(__name__)

COUNTRIES = [
    ("US", 40.7128, -74.0060),
    ("GB", 51.5074, -0.1278),
    ("DE", 52.5200, 13.4050),
    ("SG", 1.3521, 103.8198),
]
CATEGORIES = ["grocery", "restaurant", "online_retail", "electronics", "luxury", "travel"]


class CardTrafficUser(HttpUser):
    """Simulates concurrent payment gateway authorization scoring requests."""

    wait_time = between(0.01, 0.05)

    def on_start(self) -> None:
        self.user_pool = [f"usr_load_{i:04d}" for i in range(500)]

    @task(19)
    def score_normal_transaction(self) -> None:
        """95% traffic: routine domestic card authorizations."""
        uid = random.choice(self.user_pool)
        country, lat, lon = COUNTRIES[hash(uid) % len(COUNTRIES)]
        payload = {
            "tx_id": f"tx_load_{uuid.uuid4().hex[:16]}",
            "user_id": uid,
            "merchant_id": f"mrc_{random.randint(1, 250):05d}",
            "merchant_category": random.choice(["grocery", "restaurant", "gas_station"]),
            "device_id": f"dev_{uid}_0",
            "country": country,
            "lat": lat + random.uniform(-0.05, 0.05),
            "lon": lon + random.uniform(-0.05, 0.05),
            "amount": round(random.uniform(8.0, 140.0), 2),
            "event_ts": datetime.now(timezone.utc).isoformat(),
        }
        with self.client.post("/predict", json=payload, catch_response=True) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}: {resp.text}")
            else:
                body = resp.json()
                if body.get("decision") not in {"approve", "review", "block"}:
                    resp.failure(f"Invalid decision payload: {body}")

    @task(1)
    def score_suspicious_spike(self) -> None:
        """5% traffic: high-amount foreign transaction from an unseen device."""
        uid = random.choice(self.user_pool)
        country, lat, lon = random.choice(COUNTRIES)
        payload = {
            "tx_id": f"tx_spike_{uuid.uuid4().hex[:16]}",
            "user_id": uid,
            "merchant_id": f"mrc_high_{random.randint(1, 50):03d}",
            "merchant_category": random.choice(["electronics", "luxury", "digital_goods"]),
            "device_id": f"dev_unseen_{random.randint(1000, 9999)}",
            "country": country,
            "lat": lat,
            "lon": lon,
            "amount": round(random.uniform(950.0, 4500.0), 2),
            "event_ts": datetime.now(timezone.utc).isoformat(),
        }
        with self.client.post("/predict", json=payload, catch_response=True) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}: {resp.text}")


@events.quitting.add_listener
def log_latency_summary(environment, **kwargs) -> None:
    """Print p50/p95/p99 latency summary when Locust finishes."""
    stats = environment.stats.get("/predict", "POST")
    if stats is None or stats.num_requests == 0:
        return
    p50 = stats.get_response_time_percentile(0.50)
    p95 = stats.get_response_time_percentile(0.95)
    p99 = stats.get_response_time_percentile(0.99)
    logger.info(
        "Locust /predict Summary | requests=%d | failures=%d | p50=%.1f ms | p95=%.1f ms | p99=%.1f ms | rps=%.1f",
        stats.num_requests,
        stats.num_failures,
        p50,
        p95,
        p99,
        stats.total_rps,
    )
