"""Integration tests for FastAPI scoring endpoints and reason code extraction."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.api import _extract_reason_codes, _state, app
from src.config import CONSTRAINED_FEATURES
from src.features import build_features
from src.woe import WoEEncoder


class _DummyModel:
    def predict_proba(self, X):
        # Return deterministic [p_non_default, p_default] probabilities
        return np.array([[0.82, 0.18]] * len(X))


def _valid_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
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
    payload.update(overrides)
    return payload


def _synthetic_training_data() -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(42)
    rows = []
    y = []
    for i in range(120):
        high_risk = i >= 60
        rows.append(
            _valid_payload(
                LIMIT_BAL=20000.0 if high_risk else 200000.0,
                EDUCATION=int(rng.choice([1, 2, 3, 4])),
                PAY_0=2 if high_risk else -1,
                PAY_2=2 if high_risk else -1,
                BILL_AMT1=19000.0 if high_risk else 5000.0,
                BILL_AMT2=19000.0 if high_risk else 5000.0,
                PAY_AMT1=500.0 if high_risk else 5000.0,
            )
        )
        y.append(1 if high_risk else 0)
    return build_features(pd.DataFrame(rows), track="constrained"), np.array(y)


def test_health_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(_state, "model", None)
    monkeypatch.setitem(_state, "model_name", "unloaded")
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert resp.json()["model_loaded"] == "false"


def test_predict_returns_503_when_model_unloaded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(_state, "model", None)
    client = TestClient(app)
    resp = client.post("/predict", json=_valid_payload())
    assert resp.status_code == 503


def test_predict_returns_422_on_invalid_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(_state, "model", _DummyModel())
    client = TestClient(app)
    resp = client.post("/predict", json=_valid_payload(LIMIT_BAL=-100.0))
    assert resp.status_code == 422


def test_predict_endpoint_with_loaded_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(_state, "model", _DummyModel())
    monkeypatch.setitem(_state, "threshold", 0.39)
    monkeypatch.setitem(_state, "model_name", "dummy")
    monkeypatch.setitem(_state, "track", "constrained")

    client = TestClient(app)
    resp = client.post("/predict", json=_valid_payload())
    assert resp.status_code == 200
    body = resp.json()
    assert body["default_probability"] == 0.18
    assert body["decision"] == "approve"
    assert body["risk_tier"] == "low"
    assert isinstance(body["reason_codes"], list)


def test_extract_reason_codes_for_all_constrained_model_families() -> None:
    X, y = _synthetic_training_data()
    high_risk_x = build_features(
        pd.DataFrame(
            [
                _valid_payload(
                    LIMIT_BAL=20000.0,
                    EDUCATION=2,
                    PAY_0=2,
                    PAY_2=2,
                    BILL_AMT1=19000.0,
                    BILL_AMT2=19000.0,
                    PAY_AMT1=500.0,
                )
            ]
        ),
        track="constrained",
    )
    low_risk_x = build_features(
        pd.DataFrame(
            [
                _valid_payload(
                    LIMIT_BAL=200000.0,
                    EDUCATION=1,
                    PAY_0=-1,
                    PAY_2=-1,
                    BILL_AMT1=5000.0,
                    BILL_AMT2=5000.0,
                    PAY_AMT1=5000.0,
                )
            ]
        ),
        track="constrained",
    )

    # 1. WoE + Logistic Regression
    woe_pipe = Pipeline([("woe", WoEEncoder(min_iv=0.0)), ("clf", LogisticRegression(max_iter=500))]).fit(X, y)
    woe_reasons = _extract_reason_codes(woe_pipe, high_risk_x)
    assert len(woe_reasons) >= 1
    assert all("impact=+" in r for r in woe_reasons)

    # 2. Scaled + OneHot + Logistic Regression
    cat_cols = ["education_clean"]
    num_cols = [c for c in CONSTRAINED_FEATURES if c not in cat_cols]
    prep = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
        ]
    )
    scaled_pipe = Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=500))]).fit(X, y)
    scaled_reasons = _extract_reason_codes(scaled_pipe, high_risk_x)
    assert len(scaled_reasons) >= 1
    assert all("education_clean_" not in r for r in scaled_reasons)

    # 3. Decision Tree: high-risk gets positive risk_delta drivers; low-risk gets no risk-increasing splits
    tree_pipe = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("clf", DecisionTreeClassifier(max_depth=3, random_state=42))]
    ).fit(X, y)
    tree_high_reasons = _extract_reason_codes(tree_pipe, high_risk_x)
    tree_low_reasons = _extract_reason_codes(tree_pipe, low_risk_x)
    assert len(tree_high_reasons) >= 1
    assert all("risk_delta=+" in r for r in tree_high_reasons)
    assert tree_low_reasons == []
