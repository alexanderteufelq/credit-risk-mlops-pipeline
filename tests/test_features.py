"""Unit tests for deterministic feature engineering."""

import pandas as pd
import pytest

from src.config import ALL_FEATURES
from src.features import build_features


def test_build_features_outputs_expected_columns() -> None:
    df = pd.DataFrame(
        [
            {
                "credit_limit": 20000.0,
                "age": 35,
                "utilization_ratio": 0.85,
                "months_past_due": 2,
                "payment_to_bill_ratio": 0.5,
                "num_late_payments_6m": 1,
            }
        ]
    )
    out = build_features(df)

    assert list(out.columns) == ALL_FEATURES
    assert out.loc[0, "high_utilization_flag"] == 1
    assert out.loc[0, "delinquency_severity"] == 5.0


def test_build_features_raises_on_missing_column() -> None:
    df = pd.DataFrame([{"credit_limit": 10000.0}])
    with pytest.raises(ValueError, match="Missing required input columns"):
        build_features(df)
