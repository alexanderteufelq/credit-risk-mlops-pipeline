"""Unit tests for PSI/KS drift detection and post-hoc fairness monitoring."""

import numpy as np
import pandas as pd

from src.monitor import check_drift, check_fairness, compute_psi


def test_compute_psi_identical_vs_shifted_and_out_of_range() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(loc=50.0, scale=10.0, size=2000)
    same = rng.normal(loc=50.0, scale=10.0, size=2000)
    shifted = rng.normal(loc=85.0, scale=10.0, size=2000)
    extreme_oob = np.full(500, 1000.0)

    assert compute_psi(ref, same) < 0.05
    assert compute_psi(ref, shifted) > 0.25
    # Out-of-range values must land in the top bin rather than being dropped
    assert compute_psi(ref, extreme_oob) > 0.25
    assert compute_psi(np.array([]), ref) == 0.0


def test_check_drift_flags_shifted_feature() -> None:
    rng = np.random.default_rng(7)
    ref_df = pd.DataFrame({"stable": rng.normal(0, 1, 1000), "drifted": rng.normal(0, 1, 1000)})
    cur_df = pd.DataFrame({"stable": rng.normal(0, 1, 1000), "drifted": rng.normal(3, 1, 1000)})

    report = check_drift(ref_df, cur_df, features=["stable", "drifted"]).set_index("feature")
    assert report.loc["stable", "status"] == "OK"
    assert report.loc["drifted", "status"] == "ALERT"


def test_check_fairness_computes_disparate_impact_and_alerts() -> None:
    df = pd.DataFrame(
        {
            "SEX": [1, 1, 1, 1, 2, 2, 2, 2],
            "AGE": [22, 24, 30, 32, 22, 30, 40, 50],
        }
    )
    # Group SEX=1 has 25% approval (1/4), SEX=2 has 100% approval (4/4) -> DI = 0.25 < 0.80 -> ALERT
    y_prob = np.array([0.8, 0.8, 0.8, 0.1, 0.1, 0.1, 0.1, 0.1])
    y_true = np.array([1, 1, 0, 0, 0, 0, 0, 0])

    report = check_fairness(df, y_prob, threshold=0.5, y_true=y_true)
    sex_rows = report[report["attribute"] == "SEX"].set_index("group")
    assert sex_rows.loc["female", "approval_rate"] == 1.0
    assert sex_rows.loc["female", "disparate_impact"] == 1.0
    assert sex_rows.loc["female", "status"] == "OK"
    assert sex_rows.loc["male", "approval_rate"] == 0.25
    assert sex_rows.loc["male", "disparate_impact"] == 0.25
    assert sex_rows.loc["male", "status"] == "ALERT"
    assert "actual_default_rate" in report.columns
