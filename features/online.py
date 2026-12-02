"""Low-latency Redis online feature store using pipelined sorted sets and hashes."""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

from redis import Redis

from features.geo import compute_travel_metrics
from features.offline import compute_user_reference_stats
from features.schemas import (
    WINDOW_1H_SEC,
    WINDOW_10M_SEC,
    WINDOW_24H_SEC,
    FeatureVector,
    TransactionEvent,
    encode_merchant_category,
)


class RedisFeatureStore:
    """Pipelined Redis feature store aligned 1:1 with features/offline.py.

    Per-user Redis keys:
      - user:{id}:tx         (ZSET)   score=epoch_sec, member="{tx_id}|{amount}"
      - user:{id}:stats      (HASH)   tx_count, amount_mean, amount_m2, last_ts, last_lat, last_lon
      - user:{id}:merchants  (SET)    seen merchant_ids
      - user:{id}:devices    (SET)    seen device_ids
      - user:{id}:countries  (SET)    seen country codes
    """

    def __init__(
        self,
        redis_client: Redis,
        tx_ttl_seconds: int = 90_000,
        impossible_speed_kmh: float = 800.0,
    ) -> None:
        self.redis = redis_client
        self.tx_ttl_seconds = tx_ttl_seconds
        self.impossible_speed_kmh = impossible_speed_kmh

    @staticmethod
    def _tx_key(user_id: str) -> str:
        return f"user:{user_id}:tx"

    @staticmethod
    def _stats_key(user_id: str) -> str:
        return f"user:{user_id}:stats"

    @staticmethod
    def _merchants_key(user_id: str) -> str:
        return f"user:{user_id}:merchants"

    @staticmethod
    def _devices_key(user_id: str) -> str:
        return f"user:{user_id}:devices"

    @staticmethod
    def _countries_key(user_id: str) -> str:
        return f"user:{user_id}:countries"

    @staticmethod
    def _decode_str(val: Any) -> str:
        if isinstance(val, bytes):
            return val.decode("utf-8")
        return str(val)

    def _parse_zset_member(self, member: Any) -> float:
        text = self._decode_str(member)
        _, amount_str = text.rsplit("|", 1)
        return float(amount_str)

    def compute_features(self, event: TransactionEvent) -> FeatureVector:
        """Fetch user state in a single Redis pipeline and compute exact FeatureVector."""
        ts = event.epoch_seconds
        min_24h = ts - WINDOW_24H_SEC

        pipe = self.redis.pipeline(transaction=False)
        pipe.zrangebyscore(
            self._tx_key(event.user_id), min=min_24h, max=ts, withscores=True
        )
        pipe.hgetall(self._stats_key(event.user_id))
        pipe.sismember(self._merchants_key(event.user_id), event.merchant_id)
        pipe.sismember(self._devices_key(event.user_id), event.device_id)
        pipe.sismember(self._countries_key(event.user_id), event.country)

        tx_entries, raw_stats, seen_merchant, seen_device, seen_country = pipe.execute()

        # Compute 10m, 1h, and 24h rolling windows from the single 24h ZRANGEBYSCORE result
        cnt_10m = 0
        sum_10m = 0.0
        cnt_1h = 0
        sum_1h = 0.0
        cnt_24h = 0
        sum_24h = 0.0

        cutoff_10m = ts - WINDOW_10M_SEC
        cutoff_1h = ts - WINDOW_1H_SEC

        for member, score in tx_entries:
            amt = self._parse_zset_member(member)
            entry_ts = float(score)
            cnt_24h += 1
            sum_24h += amt
            if entry_ts >= cutoff_1h:
                cnt_1h += 1
                sum_1h += amt
            if entry_ts >= cutoff_10m:
                cnt_10m += 1
                sum_10m += amt

        stats = {self._decode_str(k): self._decode_str(v) for k, v in raw_stats.items()}
        prior_count = int(stats.get("tx_count", 0))
        prior_mean = float(stats.get("amount_mean", 0.0))
        prior_m2 = float(stats.get("amount_m2", 0.0))

        ref_avg, ref_std = compute_user_reference_stats(
            prior_count, prior_mean, prior_m2
        )
        amount_ratio = event.amount / max(ref_avg, 1.0)
        amount_zscore = (event.amount - ref_avg) / max(ref_std, 1.0)

        prev_ts: Optional[float] = (
            float(stats["last_ts"]) if "last_ts" in stats else None
        )
        prev_lat: Optional[float] = (
            float(stats["last_lat"]) if "last_lat" in stats else None
        )
        prev_lon: Optional[float] = (
            float(stats["last_lon"]) if "last_lon" in stats else None
        )

        travel = compute_travel_metrics(
            prev_lat=prev_lat,
            prev_lon=prev_lon,
            prev_ts=prev_ts,
            curr_lat=event.lat,
            curr_lon=event.lon,
            curr_ts=ts,
            impossible_speed_kmh=self.impossible_speed_kmh,
        )

        return FeatureVector(
            amount=float(event.amount),
            tx_count_10m=float(cnt_10m),
            tx_sum_10m=float(sum_10m),
            tx_count_1h=float(cnt_1h),
            tx_sum_1h=float(sum_1h),
            tx_count_24h=float(cnt_24h),
            tx_sum_24h=float(sum_24h),
            amount_to_user_avg_ratio=float(amount_ratio),
            amount_zscore=float(amount_zscore),
            distance_from_prev_km=float(travel.distance_from_prev_km),
            speed_kmh=float(travel.speed_kmh),
            impossible_travel_flag=float(travel.impossible_travel_flag),
            is_new_merchant=0.0 if bool(seen_merchant) else 1.0,
            is_new_device=0.0 if bool(seen_device) else 1.0,
            is_new_country=0.0 if bool(seen_country) else 1.0,
            hour_of_day=float(event.utc_hour),
            merchant_category_code=float(
                encode_merchant_category(event.merchant_category)
            ),
            time_since_last_tx_sec=float(travel.time_since_last_tx_sec),
        )

    def update_state(self, event: TransactionEvent) -> None:
        """Persist post-scoring transaction state into Redis using a single pipeline."""
        ts = event.epoch_seconds
        stats_key = self._stats_key(event.user_id)
        tx_key = self._tx_key(event.user_id)

        raw_stats = self.redis.hgetall(stats_key)
        stats = {self._decode_str(k): self._decode_str(v) for k, v in raw_stats.items()}

        prior_count = int(stats.get("tx_count", 0))
        prior_mean = float(stats.get("amount_mean", 0.0))
        prior_m2 = float(stats.get("amount_m2", 0.0))

        new_count = prior_count + 1
        delta = event.amount - prior_mean
        new_mean = prior_mean + delta / new_count
        delta2 = event.amount - new_mean
        new_m2 = prior_m2 + delta * delta2

        member = f"{event.tx_id}|{event.amount:.8f}"
        prune_before = ts - WINDOW_24H_SEC - 60.0

        pipe = self.redis.pipeline(transaction=False)
        pipe.zadd(tx_key, {member: ts})
        pipe.zremrangebyscore(tx_key, "-inf", prune_before)
        pipe.expire(tx_key, self.tx_ttl_seconds)
        pipe.hset(
            stats_key,
            mapping={
                "tx_count": str(new_count),
                "amount_mean": repr(new_mean),
                "amount_m2": repr(new_m2),
                "last_ts": repr(ts),
                "last_lat": repr(event.lat),
                "last_lon": repr(event.lon),
            },
        )
        pipe.sadd(self._merchants_key(event.user_id), event.merchant_id)
        pipe.sadd(self._devices_key(event.user_id), event.device_id)
        pipe.sadd(self._countries_key(event.user_id), event.country)
        pipe.execute()

    def compute_and_update(self, event: TransactionEvent) -> FeatureVector:
        """Score-time helper: compute features first, then update Redis state."""
        features = self.compute_features(event)
        self.update_state(event)
        return features

    def compute_batch_sequential(
        self, events: List[TransactionEvent]
    ) -> List[Tuple[str, FeatureVector]]:
        """Replay an ordered sequence of events against Redis and collect feature vectors."""
        results: List[Tuple[str, FeatureVector]] = []
        for event in events:
            vec = self.compute_and_update(event)
            results.append((event.tx_id, vec))
        return results
