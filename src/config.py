"""Centralized configuration for paths, features, and business cost assumptions."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DATA_FILE = DATA_DIR / "UCI_Credit_Card.csv"
PROCESSED_DIR = DATA_DIR / "processed"
TRAIN_DATA_FILE = PROCESSED_DIR / "train.parquet"
TEST_DATA_FILE = PROCESSED_DIR / "test.parquet"
MODELS_DIR = ROOT_DIR / "models"
CONSTRAINED_MODEL_PATH = MODELS_DIR / "constrained_model.joblib"
CONSTRAINED_METADATA_PATH = MODELS_DIR / "constrained_metadata.json"
UNCONSTRAINED_MODEL_PATH = MODELS_DIR / "unconstrained_model.joblib"
UNCONSTRAINED_METADATA_PATH = MODELS_DIR / "unconstrained_metadata.json"

# Default serving artifact points to the compliant constrained model
MODEL_PATH = CONSTRAINED_MODEL_PATH
METADATA_PATH = CONSTRAINED_METADATA_PATH

ID_COL = "ID"
TARGET_COL = "default.payment.next.month"

PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]

RAW_UCI_FEATURES = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    *PAY_COLS,
    *BILL_COLS,
    *PAY_AMT_COLS,
]

# Common engineered features shared across both modeling tracks
ENGINEERED_FEATURES = [
    "log_limit_bal",
    "util_mean_6m",
    "high_utilization_flag",
    "pay_to_bill_sept",
    "no_prior_bill_flag",
    "curr_delay",
    "is_pay0_minus2",
    "is_pay0_minus1",
    "max_delay_6m",
    "n_delayed_months_6m",
    "n_paid_full_6m",
    "n_min_pay_6m",
    "all_6m_min_pay",
    "n_zero_mov_6m",
    "all_zero_mov_6m",
    "education_clean",
]

# Track 1: Constrained explainable model (16 features)
# Excludes SEX, AGE, MARRIAGE, raw PAY_0..PAY_6, and util_sept (|r|=0.91 with util_mean_6m,
# which inverted util_mean_6m's coefficient sign in Logistic Regression and worsened CV cost).
CONSTRAINED_FEATURES = ENGINEERED_FEATURES

# Track 2: Unconstrained benchmark (21 features; trees handle collinearity and non-linearities)
UNCONSTRAINED_FEATURES = [
    "SEX",
    "AGE",
    "marriage_clean",
    "PAY_0",
    "util_sept",
    *ENGINEERED_FEATURES,
]

# Features monitored for data drift and fairness (includes AGE for post-hoc monitoring)
MONITOR_FEATURES = [
    "LIMIT_BAL",
    "AGE",
    "PAY_0",
    "BILL_AMT1",
    "PAY_AMT1",
]

# Asymmetric business costs (relative units):
# Approving a defaulter (FN) costs 5x more than rejecting a good customer (FP).
COST_FALSE_NEGATIVE = 5.0
COST_FALSE_POSITIVE = 1.0

RANDOM_STATE = 42
MLFLOW_EXPERIMENT_NAME = "credit-risk-scoring"
