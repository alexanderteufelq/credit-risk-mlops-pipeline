"""FastAPI service for real-time credit risk scoring with auditable reason codes."""

import json
from contextlib import asynccontextmanager

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import METADATA_PATH, MODEL_PATH
from src.features import TrackType, build_features

_state: dict[str, object] = {
    "model": None,
    "threshold": 0.5,
    "model_name": "unloaded",
    "track": "constrained",
}

_REASON_LABELS: dict[str, str] = {
    "curr_delay": "Recent payment delinquency (PAY_0)",
    "max_delay_6m": "Peak delinquency severity over last 6 months",
    "n_delayed_months_6m": "Late payment count over last 6 months",
    "util_mean_6m": "Average credit utilization over last 6 months",
    "high_utilization_flag": "Average utilization >= 80% of credit limit",
    "pay_to_bill_sept": "Payment coverage relative to prior bill",
    "no_prior_bill_flag": "No positive prior bill statement",
    "log_limit_bal": "Credit limit tier",
    "n_zero_mov_6m": "Zero-movement inactivity count over 6 months",
    "all_zero_mov_6m": "Zero bill and payment activity for all 6 months",
    "n_min_pay_6m": "Minimum-payment count over 6 months",
    "all_6m_min_pay": "Consistent minimum payments across all 6 months",
    "n_paid_full_6m": "Full-payment count over 6 months",
    "is_pay0_minus2": "No payment due status in most recent month",
    "is_pay0_minus1": "Paid-in-full status in most recent month",
    "education_clean": "Education tier",
    "education_clean_2": "Education tier (university)",
    "education_clean_3": "Education tier (high school)",
    "education_clean_4": "Education tier (other)",
}


def _resolve_label(feature_name: str) -> str:
    """Map an internal or one-hot feature name to a human-readable reason label."""
    if feature_name in _REASON_LABELS:
        return _REASON_LABELS[feature_name]
    if feature_name.startswith("education_clean_"):
        return f"Education tier (code {feature_name.rsplit('_', 1)[-1]})"
    return feature_name


def _extract_reason_codes(model: object, features: pd.DataFrame, top_k: int = 3) -> list[str]:
    """Return top auditable risk-increasing drivers for a single scored applicant."""
    named_steps = getattr(model, "named_steps", None)
    if not named_steps or "clf" not in named_steps:
        return []

    clf = named_steps["clf"]
    if hasattr(clf, "coef_"):
        if "woe" in named_steps:
            transformed = named_steps["woe"].transform(features)
            names = list(transformed.columns)
            vals = transformed.iloc[0].to_numpy(dtype=float)
        elif "prep" in named_steps:
            vals = np.asarray(named_steps["prep"].transform(features))[0]
            names = [str(n).split("__", 1)[-1] for n in named_steps["prep"].get_feature_names_out()]
        else:
            vals = features.iloc[0].to_numpy(dtype=float)
            names = list(features.columns)

        contribs = vals * clf.coef_[0]
        ranked = sorted(zip(names, contribs), key=lambda x: x[1], reverse=True)
        return [
            f"{_resolve_label(name)} (impact={score:+.2f})"
            for name, score in ranked[:top_k]
            if score > 0
        ]

    if hasattr(clf, "decision_path"):
        X_imp = named_steps["imputer"].transform(features) if "imputer" in named_steps else features.to_numpy()
        node_indicator = clf.decision_path(X_imp)
        node_indices = list(node_indicator.indices[node_indicator.indptr[0] : node_indicator.indptr[1]])
        tree = clf.tree_
        cols = list(features.columns)

        def _node_risk(node_id: int) -> float:
            counts = tree.value[node_id][0]
            total = float(np.sum(counts))
            return float(counts[1] / total) if total > 0 else 0.0

        risk_drivers: list[tuple[float, str]] = []
        for idx in range(len(node_indices) - 1):
            parent_id = int(node_indices[idx])
            child_id = int(node_indices[idx + 1])
            feat_idx = int(tree.feature[parent_id])
            if feat_idx < 0:
                continue
            risk_delta = _node_risk(child_id) - _node_risk(parent_id)
            if risk_delta <= 0:
                continue
            feat_name = cols[feat_idx]
            thresh = float(tree.threshold[parent_id])
            val = float(np.asarray(X_imp)[0, feat_idx])
            op = "<=" if val <= thresh else ">"
            label = _resolve_label(feat_name)
            risk_drivers.append(
                (risk_delta, f"{label} ({feat_name}={val:.2f} {op} {thresh:.2f}, risk_delta={risk_delta:+.2f})")
            )

        risk_drivers.sort(key=lambda item: item[0], reverse=True)
        return [desc for _, desc in risk_drivers[:top_k]]

    return []


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load persisted model and cost-optimal threshold on startup."""
    if MODEL_PATH.exists():
        _state["model"] = joblib.load(MODEL_PATH)
    if METADATA_PATH.exists():
        meta = json.loads(METADATA_PATH.read_text())
        _state["threshold"] = float(meta.get("optimal_threshold", 0.5))
        _state["model_name"] = str(meta.get("model_name", "unknown"))
        _state["track"] = str(meta.get("track", "constrained"))
    yield


app = FastAPI(title="Credit Risk Scoring API", version="0.2.0", lifespan=lifespan)


class ApplicantFeatures(BaseModel):
    LIMIT_BAL: float = Field(..., gt=0, description="Approved credit limit (NT dollars)")
    SEX: int = Field(2, ge=1, le=2, description="Gender (excluded from constrained model)")
    EDUCATION: int = Field(..., ge=0, le=6, description="Education level code")
    MARRIAGE: int = Field(2, ge=0, le=3, description="Marital status (excluded from constrained model)")
    AGE: int = Field(..., ge=18, le=100, description="Applicant age (excluded from constrained model)")
    PAY_0: int = Field(..., ge=-2, le=9)
    PAY_2: int = Field(..., ge=-2, le=9)
    PAY_3: int = Field(..., ge=-2, le=9)
    PAY_4: int = Field(..., ge=-2, le=9)
    PAY_5: int = Field(..., ge=-2, le=9)
    PAY_6: int = Field(..., ge=-2, le=9)
    BILL_AMT1: float
    BILL_AMT2: float
    BILL_AMT3: float
    BILL_AMT4: float
    BILL_AMT5: float
    BILL_AMT6: float
    PAY_AMT1: float = Field(..., ge=0)
    PAY_AMT2: float = Field(..., ge=0)
    PAY_AMT3: float = Field(..., ge=0)
    PAY_AMT4: float = Field(..., ge=0)
    PAY_AMT5: float = Field(..., ge=0)
    PAY_AMT6: float = Field(..., ge=0)


class PredictionResponse(BaseModel):
    default_probability: float
    risk_tier: str
    decision: str
    threshold_used: float
    reason_codes: list[str]


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness and model readiness endpoint."""
    return {
        "status": "ok",
        "model_loaded": str(_state["model"] is not None).lower(),
        "model_name": str(_state["model_name"]),
        "track": str(_state["track"]),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: ApplicantFeatures) -> PredictionResponse:
    """Score a single applicant and return probability, decision, and reason codes."""
    model = _state["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="Model artifact not loaded. Run training first.")

    df = pd.DataFrame([payload.model_dump()])
    track: TrackType = str(_state["track"])  # type: ignore[assignment]
    features = build_features(df, track=track)
    prob = float(model.predict_proba(features)[0, 1])
    threshold = float(_state["threshold"])

    risk_tier = "high" if prob >= threshold else ("medium" if prob >= threshold * 0.6 else "low")
    decision = "reject" if prob >= threshold else "approve"
    reason_codes = _extract_reason_codes(model, features)

    return PredictionResponse(
        default_probability=round(prob, 4),
        risk_tier=risk_tier,
        decision=decision,
        threshold_used=threshold,
        reason_codes=reason_codes,
    )
