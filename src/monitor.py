"""Simple data drift monitoring using Population Stability Index (PSI) and KS test."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import RAW_FEATURES


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index between reference and current feature arrays."""
    quantiles = np.linspace(0, 100, bins + 1)
    bin_edges = np.unique(np.percentile(expected, quantiles))
    if len(bin_edges) < 2:
        return 0.0

    expected_counts, _ = np.histogram(expected, bins=bin_edges)
    actual_counts, _ = np.histogram(actual, bins=bin_edges)

    # Smooth zero-count bins to avoid division by zero
    expected_pct = np.clip(expected_counts / len(expected), 1e-4, None)
    actual_pct = np.clip(actual_counts / len(actual), 1e-4, None)

    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(psi)


def check_drift(reference_df: pd.DataFrame, current_df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate PSI and two-sample KS test for each raw input feature."""
    rows = []
    for col in RAW_FEATURES:
        ref_vals = reference_df[col].dropna().to_numpy()
        cur_vals = current_df[col].dropna().to_numpy()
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


if __name__ == "__main__":
    from src.train import load_or_generate_data

    ref = load_or_generate_data(n_samples=3000)
    # Simulate moderate drift on utilization_ratio
    cur = load_or_generate_data(n_samples=1000)
    cur["utilization_ratio"] = np.clip(cur["utilization_ratio"] + 0.25, 0.0, 1.5)
    print(check_drift(ref, cur).to_string(index=False))
