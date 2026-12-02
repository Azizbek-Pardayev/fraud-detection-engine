"""Prometheus instrumentation metrics for real-time fraud scoring."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

PREDICTION_REQUESTS_TOTAL = Counter(
    "fraud_prediction_requests_total",
    "Total fraud scoring requests grouped by decision outcome.",
    labelnames=["decision"],
)

PREDICTION_LATENCY_MS = Histogram(
    "fraud_prediction_latency_ms",
    "End-to-end synchronous /predict scoring latency in milliseconds.",
    buckets=(1.0, 2.5, 5.0, 10.0, 15.0, 25.0, 50.0, 75.0, 100.0, 250.0, 500.0),
)

PREDICTION_FRAUD_PROBABILITY = Histogram(
    "fraud_prediction_probability",
    "Distribution of predicted fraud probabilities.",
    buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0),
)

PREDICTION_ERRORS_TOTAL = Counter(
    "fraud_prediction_errors_total",
    "Total errors encountered during prediction or persistence.",
    labelnames=["stage"],
)

MODEL_THRESHOLD_GAUGE = Gauge(
    "fraud_model_threshold",
    "Active decision thresholds loaded in memory.",
    labelnames=["band"],
)

MODEL_LOADED_INFO = Gauge(
    "fraud_model_loaded",
    "1 when the fraud detection model bundle is loaded and ready.",
    labelnames=["version", "backend"],
)
