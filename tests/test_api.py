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
    _state["threshold"] = 0.39
    _state["model_name"] = "dummy"
    _state["track"] = "constrained"

    client = TestClient(app)
    payload = {
        "LIMIT_BAL": 50000.0,
        "SEX": 2,
        "EDUCATION": 2,
        "MARRIAGE": 1,
        "AGE": 34,
        "PAY_0": 0,
        "PAY_2": 0,
        "PAY_3": 0,
        "PAY_4": 0,
        "PAY_5": 0,
        "PAY_6": 0,
        "BILL_AMT1": 21000.0,
        "BILL_AMT2": 20000.0,
        "BILL_AMT3": 18000.0,
        "BILL_AMT4": 15000.0,
        "BILL_AMT5": 12000.0,
        "BILL_AMT6": 10000.0,
        "PAY_AMT1": 17000.0,
        "PAY_AMT2": 2000.0,
        "PAY_AMT3": 2000.0,
        "PAY_AMT4": 2000.0,
        "PAY_AMT5": 2000.0,
        "PAY_AMT6": 2000.0,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["default_probability"] == 0.18
    assert body["decision"] == "approve"
    assert body["risk_tier"] == "low"
    assert isinstance(body["reason_codes"], list)
