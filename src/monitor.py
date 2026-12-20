"""Data drift and post-hoc fairness monitoring using PSI, KS test, and disparate impact."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import (
    METADATA_PATH,
    MODEL_PATH,
    MONITOR_FEATURES,
    TARGET_COL,
    TEST_DATA_FILE,
    TRAIN_DATA_FILE,
)
from src.features import build_features

_SEX_LABELS = {1: "male", 2: "female"}
_AGE_BINS = [0, 25, 35, 45, 55, 120]
_AGE_LABELS = ["18-25", "26-35", "36-45", "46-55", "56+"]


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index between reference and current feature arrays."""
    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    quantiles = np.linspace(0, 100, bins + 1)
    bin_edges = np.unique(np.percentile(expected, quantiles))
    if len(bin_edges) < 2:
        return 0.0

    # Extend outer bin edges to capture out-of-range production values instead of dropping them
    bin_edges = bin_edges.astype(float)
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    expected_counts, _ = np.histogram(expected, bins=bin_edges)
    actual_counts, _ = np.histogram(actual, bins=bin_edges)

    # Smooth zero-count bins to avoid division by zero
    expected_pct = np.clip(expected_counts / len(expected), 1e-4, None)
    actual_pct = np.clip(actual_counts / len(actual), 1e-4, None)

    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(psi)


def check_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    features: list[str] = MONITOR_FEATURES,
) -> pd.DataFrame:
    """Evaluate PSI and two-sample KS test for each monitored input feature."""
    rows = []
    for col in features:
        ref_vals = reference_df[col].dropna().to_numpy(dtype=float)
        cur_vals = current_df[col].dropna().to_numpy(dtype=float)
        psi = compute_psi(ref_vals, cur_vals)
        _, ks_pvalue = ks_2samp(ref_vals, cur_vals)
        status = "ALERT" if psi >= 0.25 else ("WARN" if psi >= 0.10 else "OK")
        rows.append(
            {
                "feature": col,
                "psi": round(psi, 4),
                "ks_pvalue": round(float(ks_pvalue), 4),
                "status": status,
            }
        )
    return pd.DataFrame(rows)


def check_fairness(
    df: pd.DataFrame,
    y_prob: np.ndarray,
    threshold: float,
    y_true: np.ndarray | None = None,
    di_threshold: float = 0.80,
) -> pd.DataFrame:
    """Evaluate post-hoc approval rates and disparate impact across SEX and AGE groups."""
    y_pred = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)
    approved = (y_pred == 0).astype(int)

    groups: dict[str, pd.Series] = {}
    if "SEX" in df.columns:
        groups["SEX"] = df["SEX"].map(_SEX_LABELS).fillna(df["SEX"].astype(str))
    if "AGE" in df.columns:
        groups["AGE"] = pd.cut(df["AGE"], bins=_AGE_BINS, labels=_AGE_LABELS, right=True).astype(str)

    rows = []
    for attr, series in groups.items():
        group_stats = []
        for grp_val in sorted(series.unique()):
            mask = (series == grp_val).to_numpy()
            n_grp = int(mask.sum())
            if n_grp == 0:
                continue
            approval_rate = float(approved[mask].mean())
            default_rate = float(y_true[mask].mean()) if y_true is not None else np.nan
            group_stats.append((grp_val, n_grp, approval_rate, default_rate))

        max_approval = max((s[2] for s in group_stats), default=0.0)
        for grp_val, n_grp, approval_rate, default_rate in group_stats:
            di = (approval_rate / max_approval) if max_approval > 0 else 1.0
            row: dict[str, object] = {
                "attribute": attr,
                "group": grp_val,
                "n": n_grp,
                "approval_rate": round(approval_rate, 4),
                "disparate_impact": round(di, 4),
                "status": "ALERT" if di < di_threshold else "OK",
            }
            if y_true is not None:
                row["actual_default_rate"] = round(default_rate, 4)
            rows.append(row)

    return pd.DataFrame(rows)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run data drift and post-hoc fairness monitoring.")
    parser.add_argument("--reference", type=Path, default=TRAIN_DATA_FILE, help="Reference parquet path.")
    parser.add_argument("--current", type=Path, default=TEST_DATA_FILE, help="Current parquet path.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if not args.reference.exists() or not args.current.exists():
        raise FileNotFoundError(
            f"Prepared parquet files not found ({args.reference}, {args.current}). "
            "Run 'python -m src.prepare' first."
        )

    ref = pd.read_parquet(args.reference)
    cur = pd.read_parquet(args.current)
    print("=== Data Drift Check (PSI & KS) ===")
    print(check_drift(ref, cur).to_string(index=False))

    if MODEL_PATH.exists() and METADATA_PATH.exists():
        model = joblib.load(MODEL_PATH)
        meta = json.loads(METADATA_PATH.read_text())
        threshold = float(meta.get("optimal_threshold", 0.5))
        track = str(meta.get("track", "constrained"))
        X_cur = build_features(cur, track=track)  # type: ignore[arg-type]
        probs = model.predict_proba(X_cur)[:, 1]
        y_cur = cur[TARGET_COL].to_numpy() if TARGET_COL in cur.columns else None
        print(f"\n=== Post-Hoc Fairness Check ({meta.get('model_name', 'model')} @ threshold={threshold}) ===")
        print(check_fairness(cur, probs, threshold=threshold, y_true=y_cur).to_string(index=False))
