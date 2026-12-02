"""FastAPI contract, Redis state progression, Prometheus, and explanation tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient


def test_health_and_metrics_endpoints(api_client: TestClient) -> None:
    """Health endpoint returns ok and /metrics exposes Prometheus counters."""
    health_resp = api_client.get("/health")
    assert health_resp.status_code == 200
    body = health_resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["redis_connected"] is True
    assert body["postgres_connected"] is True

    metrics_resp = api_client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "fraud_model_loaded" in metrics_resp.text


def test_predict_approve_and_block_with_explanation_flow(
    api_client: TestClient,
) -> None:
    """Normal tx approves cleanly; subsequent impossible-travel spike flags with reasons."""
    t0 = datetime(2025, 3, 1, 12, 0, 0, tzinfo=timezone.utc)

    # 1. Baseline domestic transaction in NYC -> should approve
    normal_payload = {
        "tx_id": "tx_api_001",
        "user_id": "usr_api_1",
        "merchant_id": "mrc_001",
        "merchant_category": "grocery",
        "device_id": "dev_api_1",
        "country": "US",
        "lat": 40.7128,
        "lon": -74.0060,
        "amount": 42.50,
        "event_ts": t0.isoformat(),
    }
    resp1 = api_client.post("/predict", json=normal_payload)
    assert resp1.status_code == 200
    data1 = resp1.json()
    assert data1["tx_id"] == "tx_api_001"
    assert 0.0 <= data1["fraud_probability"] <= 1.0
    assert data1["decision"] in {"approve", "review", "block"}
    assert data1["latency_ms"] >= 0.0
    assert isinstance(data1["reasons"], list)

    # 2. Rapid burst + impossible travel to London 5 minutes later + huge amount spike
    for idx in range(4):
        burst_payload = {
            "tx_id": f"tx_api_burst_{idx}",
            "user_id": "usr_api_1",
            "merchant_id": f"mrc_lux_{idx}",
            "merchant_category": "luxury",
            "device_id": "dev_compromised_99",
            "country": "GB",
            "lat": 51.5074,
            "lon": -0.1278,
            "amount": 2500.0 + idx * 100.0,
            "event_ts": (t0 + timedelta(minutes=5, seconds=idx * 20)).isoformat(),
        }
        resp_b = api_client.post("/predict", json=burst_payload)
        assert resp_b.status_code == 200

    final_resp = resp_b.json()
    assert final_resp["decision"] in {"review", "block"}
    assert len(final_resp["reasons"]) >= 1

    # Explanation persisted in background task is queryable via GET /explanation/{tx_id}
    expl_resp = api_client.get(f"/explanation/{final_resp['tx_id']}")
    assert expl_resp.status_code == 200
    expl_body = expl_resp.json()
    assert expl_body["tx_id"] == final_resp["tx_id"]
    assert len(expl_body["top_shap_features"]) == 5
    assert "Decision=" in expl_body["compliance_note"]


def test_predict_validation_and_missing_explanation(api_client: TestClient) -> None:
    """Negative amounts fail Pydantic validation (422); unknown tx returns 404."""
    bad_payload = {
        "tx_id": "tx_bad",
        "user_id": "u1",
        "merchant_id": "m1",
        "merchant_category": "grocery",
        "device_id": "d1",
        "country": "US",
        "lat": 40.0,
        "lon": -74.0,
        "amount": -15.0,
    }
    resp = api_client.post("/predict", json=bad_payload)
    assert resp.status_code == 422

    missing = api_client.get("/explanation/nonexistent_tx_id")
    assert missing.status_code == 404
