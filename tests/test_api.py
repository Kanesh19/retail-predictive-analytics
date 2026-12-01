from fastapi.testclient import TestClient
from retail_ml.api import app

client = TestClient(app)


def test_health_endpoint_shape():
    response = client.get("/health")
    assert response.status_code == 200
    assert "models" in response.json()


def test_forecast_rejects_invalid_horizon():
    response = client.post("/v1/forecast", json={"store_id": "S01", "horizon_days": 99})
    assert response.status_code == 422


def test_churn_rejects_invalid_threshold():
    response = client.post("/v1/churn/score", json={"recency_days": 5, "orders_90d": 1, "orders_365d": 2,
        "customer_tenure_days": 100, "avg_days_between_orders": 20, "threshold": 2})
    assert response.status_code == 422


def test_anomaly_rejects_negative_amount():
    response = client.post("/v1/anomalies/score", json={"transaction_id": "TX1", "amount": -10})
    assert response.status_code == 422
