"""FastAPI service for real-time credit risk scoring."""

import json
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import METADATA_PATH, MODEL_PATH
from src.features import build_features

_state: dict[str, object] = {"model": None, "threshold": 0.5, "model_name": "unloaded"}


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load persisted model and cost-optimal threshold on startup."""
    if MODEL_PATH.exists():
        _state["model"] = joblib.load(MODEL_PATH)
    if METADATA_PATH.exists():
        meta = json.loads(METADATA_PATH.read_text())
        _state["threshold"] = float(meta.get("optimal_threshold", 0.5))
        _state["model_name"] = str(meta.get("model_name", "unknown"))
    yield


app = FastAPI(title="Credit Risk Scoring API", version="0.1.0", lifespan=lifespan)


class ApplicantFeatures(BaseModel):
    credit_limit: float = Field(..., gt=0, description="Approved credit limit")
    age: int = Field(..., ge=18, le=100, description="Applicant age in years")
    utilization_ratio: float = Field(..., ge=0.0, description="Current balance / credit limit")
    months_past_due: int = Field(..., ge=0, description="Months past due on recent bills")
    payment_to_bill_ratio: float = Field(..., ge=0.0, description="Recent payment / billed amount")
    num_late_payments_6m: int = Field(..., ge=0, description="Late payments in the last 6 months")


class PredictionResponse(BaseModel):
    default_probability: float
    risk_tier: str
    decision: str
    threshold_used: float


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness and model readiness endpoint."""
    return {
        "status": "ok",
        "model_loaded": str(_state["model"] is not None).lower(),
        "model_name": str(_state["model_name"]),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: ApplicantFeatures) -> PredictionResponse:
    """Score a single applicant and return probability, risk tier, and decision."""
    model = _state["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="Model artifact not loaded. Run training first.")

    df = pd.DataFrame([payload.model_dump()])
    features = build_features(df)
    prob = float(model.predict_proba(features)[0, 1])
    threshold = float(_state["threshold"])

    risk_tier = "high" if prob >= threshold else ("medium" if prob >= threshold * 0.6 else "low")
    decision = "reject" if prob >= threshold else "approve"

    return PredictionResponse(
        default_probability=round(prob, 4),
        risk_tier=risk_tier,
        decision=decision,
        threshold_used=threshold,
    )
