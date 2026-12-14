"""Reproducible feature engineering shared between training and serving."""

from typing import Literal

import numpy as np
import pandas as pd

from src.config import (
    BILL_COLS,
    CONSTRAINED_FEATURES,
    ID_COL,
    PAY_COLS,
    RAW_UCI_FEATURES,
    UNCONSTRAINED_FEATURES,
)

TrackType = Literal["constrained", "unconstrained"]

_TRACK_FEATURES: dict[str, list[str]] = {
    "constrained": CONSTRAINED_FEATURES,
    "unconstrained": UNCONSTRAINED_FEATURES,
}


def deduplicate_records(df: pd.DataFrame) -> pd.DataFrame:
    """Drop functional duplicate rows (all columns except ID) before splitting."""
    subset = [col for col in df.columns if col != ID_COL]
    return df.drop_duplicates(subset=subset, keep="first").reset_index(drop=True)


def build_features(df: pd.DataFrame, track: TrackType = "constrained") -> pd.DataFrame:
    """Validate raw UCI columns and compute deterministic features for the selected modeling track."""
    if track not in _TRACK_FEATURES:
        raise ValueError(f"Unknown track '{track}'. Expected one of: {sorted(_TRACK_FEATURES)}")

    missing = set(RAW_UCI_FEATURES) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required input columns: {sorted(missing)}")

    out = pd.DataFrame(index=df.index)

    # Consolidate undocumented categorical codes identified in EDA
    out["education_clean"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    out["marriage_clean"] = df["MARRIAGE"].replace({0: 3})

    # Pass through benchmark-only raw columns when needed
    out["SEX"] = df["SEX"]
    out["AGE"] = df["AGE"]
    out["PAY_0"] = df["PAY_0"]

    # Relational & credit capacity features (clip utilization >= 0 for negative/overpayment balances)
    safe_limit = np.clip(df["LIMIT_BAL"].to_numpy(dtype=float), a_min=1.0, a_max=None)
    out["log_limit_bal"] = np.log1p(np.clip(df["LIMIT_BAL"].to_numpy(dtype=float), a_min=0.0, a_max=None))
    out["util_sept"] = np.clip(df["BILL_AMT1"].to_numpy(dtype=float) / safe_limit, a_min=0.0, a_max=None)
    out["util_mean_6m"] = np.clip(df[BILL_COLS].mean(axis=1).to_numpy(dtype=float) / safe_limit, a_min=0.0, a_max=None)
    out["high_utilization_flag"] = (out["util_mean_6m"] >= 0.80).astype(int)

    # Payment-to-bill coverage: PAY_AMT1 against prior month statement BILL_AMT2
    has_prior_bill = df["BILL_AMT2"] > 0
    out["no_prior_bill_flag"] = (~has_prior_bill).astype(int)
    raw_pay_ratio = np.divide(
        df["PAY_AMT1"].to_numpy(dtype=float),
        df["BILL_AMT2"].to_numpy(dtype=float),
        out=np.ones(len(df), dtype=float),
        where=has_prior_bill.to_numpy(),
    )
    out["pay_to_bill_sept"] = np.clip(raw_pay_ratio, a_min=0.0, a_max=2.0)

    # Non-linear encoding for PAY_0 (separating non-delinquent states -2/-1/0 from severity)
    out["curr_delay"] = np.maximum(0, df["PAY_0"])
    out["is_pay0_minus2"] = (df["PAY_0"] == -2).astype(int)
    out["is_pay0_minus1"] = (df["PAY_0"] == -1).astype(int)

    # 6-month delinquency & repayment behavior summaries (replacing raw PAY_2..PAY_6)
    pay_df = df[PAY_COLS]
    out["max_delay_6m"] = np.maximum(0, pay_df.max(axis=1))
    out["n_delayed_months_6m"] = (pay_df >= 1).sum(axis=1)
    out["n_paid_full_6m"] = (pay_df == -1).sum(axis=1)
    out["n_min_pay_6m"] = (pay_df == 0).sum(axis=1)
    out["all_6m_min_pay"] = (out["n_min_pay_6m"] == 6).astype(int)

    # 6-month zero-movement inactivity (BILL_AMT_i == 0 and PAY_AMT_i == 0)
    zero_mov_count = sum(
        ((df[f"BILL_AMT{i}"] == 0) & (df[f"PAY_AMT{i}"] == 0)).astype(int) for i in range(1, 7)
    )
    out["n_zero_mov_6m"] = zero_mov_count
    out["all_zero_mov_6m"] = (zero_mov_count == 6).astype(int)

    return out[_TRACK_FEATURES[track]]
