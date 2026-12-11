"""Reproducible feature engineering shared between training and serving."""

import numpy as np
import pandas as pd

from src.config import ALL_FEATURES, RAW_FEATURES


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Validate required columns and compute deterministic domain features."""
    missing = set(RAW_FEATURES) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required input columns: {sorted(missing)}")

    out = df[RAW_FEATURES].copy()

    # Log-transform skewed credit limits to stabilize linear baseline models
    out["log_credit_limit"] = np.log1p(np.clip(out["credit_limit"], a_min=0, a_max=None))
    out["high_utilization_flag"] = (out["utilization_ratio"] >= 0.80).astype(int)
    out["delinquency_severity"] = (
        out["months_past_due"] * 2.0 + out["num_late_payments_6m"]
    )

    return out[ALL_FEATURES]
