"""Integration tests for FastAPI scoring endpoints."""

import numpy as np
from fastapi.testclient import TestClient

from src.api import _state, app


class _DummyModel:
    def predict_proba(self, X):
        # Return deterministic [p_non_default, p_default] probabilities
        return np.array([[0.82, 0.18]] * len(X))


def test_health_endpoint() -> None:
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_predict_endpoint_with_loaded_model() -> None:
    _state["model"] = _DummyModel()
    _state["threshold"] = 0.25
    _state["model_name"] = "dummy"

    client = TestClient(app)
    payload = {
        "credit_limit": 50000.0,
        "age": 34,
        "utilization_ratio": 0.42,
        "months_past_due": 0,
        "payment_to_bill_ratio": 0.85,
        "num_late_payments_6m": 0,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["default_probability"] == 0.18
    assert body["decision"] == "approve"
    assert body["risk_tier"] == "medium"
