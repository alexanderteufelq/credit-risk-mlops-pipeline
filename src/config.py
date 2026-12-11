"""Centralized configuration for paths, features, and business cost assumptions."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
MODEL_PATH = MODELS_DIR / "credit_risk_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

RAW_FEATURES = [
    "credit_limit",
    "age",
    "utilization_ratio",
    "months_past_due",
    "payment_to_bill_ratio",
    "num_late_payments_6m",
]

ENGINEERED_FEATURES = [
    "log_credit_limit",
    "high_utilization_flag",
    "delinquency_severity",
]

ALL_FEATURES = RAW_FEATURES + ENGINEERED_FEATURES
TARGET_COL = "default"

# Asymmetric business costs (relative units):
# Approving a defaulter (FN) costs 5x more than rejecting a good customer (FP).
COST_FALSE_NEGATIVE = 5.0
COST_FALSE_POSITIVE = 1.0

RANDOM_STATE = 42
MLFLOW_EXPERIMENT_NAME = "credit-risk-scoring"
