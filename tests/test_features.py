"""Unit tests for deterministic UCI credit-risk feature engineering."""

import pandas as pd
import pytest

from src.config import CONSTRAINED_FEATURES, UNCONSTRAINED_FEATURES
from src.features import build_features, deduplicate_records


def _sample_row(**overrides: object) -> dict[str, object]:
    """Create a valid raw UCI applicant record with optional overrides."""
    base: dict[str, object] = {
        "ID": 1,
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
        "BILL_AMT1": 45000.0,
        "BILL_AMT2": 40000.0,
        "BILL_AMT3": 40000.0,
        "BILL_AMT4": 40000.0,
        "BILL_AMT5": 40000.0,
        "BILL_AMT6": 40000.0,
        "PAY_AMT1": 20000.0,
        "PAY_AMT2": 2000.0,
        "PAY_AMT3": 2000.0,
        "PAY_AMT4": 2000.0,
        "PAY_AMT5": 2000.0,
        "PAY_AMT6": 2000.0,
    }
    base.update(overrides)
    return base


def test_build_features_constrained_excludes_protected_and_raw_pay() -> None:
    df = pd.DataFrame([_sample_row(EDUCATION=5, MARRIAGE=0)])
    out = build_features(df, track="constrained")

    assert list(out.columns) == CONSTRAINED_FEATURES
    for forbidden in ("SEX", "AGE", "MARRIAGE", "marriage_clean", "PAY_0", "PAY_2", "util_sept"):
        assert forbidden not in out.columns

    assert out.loc[0, "education_clean"] == 4
    assert out.loc[0, "high_utilization_flag"] == 1
    assert out.loc[0, "pay_to_bill_sept"] == pytest.approx(0.5)
    assert out.loc[0, "no_prior_bill_flag"] == 0
    assert out.loc[0, "all_6m_min_pay"] == 1
    assert out.loc[0, "curr_delay"] == 0


def test_build_features_unconstrained_includes_benchmark_columns() -> None:
    df = pd.DataFrame([_sample_row(MARRIAGE=0, PAY_0=2, PAY_2=1)])
    out = build_features(df, track="unconstrained")

    assert list(out.columns) == UNCONSTRAINED_FEATURES
    assert out.loc[0, "SEX"] == 2
    assert out.loc[0, "AGE"] == 34
    assert out.loc[0, "marriage_clean"] == 3
    assert out.loc[0, "PAY_0"] == 2
    assert out.loc[0, "max_delay_6m"] == 2
    assert out.loc[0, "n_delayed_months_6m"] == 2


def test_build_features_handles_zero_and_negative_bill_edge_cases() -> None:
    df = pd.DataFrame(
        [
            _sample_row(
                PAY_0=-2,
                PAY_2=-2,
                PAY_3=-2,
                PAY_4=-2,
                PAY_5=-2,
                PAY_6=-2,
                BILL_AMT1=-500.0,
                BILL_AMT2=0.0,
                BILL_AMT3=0.0,
                BILL_AMT4=0.0,
                BILL_AMT5=0.0,
                BILL_AMT6=0.0,
                PAY_AMT1=0.0,
                PAY_AMT2=0.0,
                PAY_AMT3=0.0,
                PAY_AMT4=0.0,
                PAY_AMT5=0.0,
                PAY_AMT6=0.0,
            )
        ]
    )
    out = build_features(df, track="constrained")
    out_unc = build_features(df, track="unconstrained")

    assert out_unc.loc[0, "util_sept"] == 0.0
    assert out.loc[0, "util_mean_6m"] == 0.0
    assert out.loc[0, "no_prior_bill_flag"] == 1
    assert out.loc[0, "pay_to_bill_sept"] == 1.0
    assert out.loc[0, "is_pay0_minus2"] == 1
    assert out.loc[0, "n_zero_mov_6m"] == 5


def test_deduplicate_records_drops_functional_duplicates() -> None:
    row1 = _sample_row(ID=1)
    row2 = _sample_row(ID=2)
    df = pd.DataFrame([row1, row2])
    deduped = deduplicate_records(df)
    assert len(deduped) == 1
    assert deduped.loc[0, "ID"] == 1


def test_build_features_raises_on_missing_column_or_invalid_track() -> None:
    df = pd.DataFrame([{"LIMIT_BAL": 10000.0}])
    with pytest.raises(ValueError, match="Missing required input columns"):
        build_features(df)

    valid_df = pd.DataFrame([_sample_row()])
    with pytest.raises(ValueError, match="Unknown track"):
        build_features(valid_df, track="invalid")  # type: ignore[arg-type]
