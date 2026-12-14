"""Weight of Evidence (WoE) and Information Value (IV) transformer for credit scorecards."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class WoEEncoder(BaseEstimator, TransformerMixin):
    """Fit leak-free quantile/categorical WoE mappings and filter features by IV."""

    def __init__(self, n_bins: int = 5, min_iv: float = 0.02, smoothing: float = 0.5) -> None:
        self.n_bins = n_bins
        self.min_iv = min_iv
        self.smoothing = smoothing

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> "WoEEncoder":
        """Learn bin edges, WoE lookup tables, and Information Value per feature."""
        X_df = pd.DataFrame(X).copy()
        y_arr = np.asarray(y, dtype=int)

        total_bad = float((y_arr == 1).sum())
        total_good = float((y_arr == 0).sum())

        self.bin_edges_: dict[str, np.ndarray] = {}
        self.woe_maps_: dict[str, dict[object, float]] = {}
        self.iv_scores_: dict[str, float] = {}

        for col in X_df.columns:
            series = X_df[col]
            binned, edges = self._discretize_fit(series)
            if edges is not None:
                self.bin_edges_[col] = edges

            woe_map, iv = self._compute_woe_and_iv(binned, y_arr, total_bad, total_good)
            self.woe_maps_[col] = woe_map
            self.iv_scores_[col] = iv

        selected = [col for col, iv in self.iv_scores_.items() if iv >= self.min_iv]
        self.selected_features_ = selected if selected else list(X_df.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform features into numeric WoE values using fitted mappings."""
        X_df = pd.DataFrame(X)
        out = pd.DataFrame(index=X_df.index)

        for col in self.selected_features_:
            series = X_df[col]
            if col in self.bin_edges_:
                binned = pd.cut(series.astype(float), bins=self.bin_edges_[col], include_lowest=True)
                keys = binned.astype(object).fillna("__MISSING__")
            else:
                keys = series.astype(object).fillna("__MISSING__")

            woe_map = self.woe_maps_[col]
            out[col] = keys.map(lambda k: woe_map.get(k, 0.0)).astype(float)

        return out

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        """Return selected feature names after IV filtering."""
        return np.asarray(self.selected_features_, dtype=object)

    def _discretize_fit(self, series: pd.Series) -> tuple[pd.Series, np.ndarray | None]:
        """Bin continuous columns by quantiles; keep low-cardinality columns discrete."""
        non_null = series.dropna()
        if pd.api.types.is_numeric_dtype(series) and non_null.nunique() > self.n_bins:
            quantiles = np.linspace(0.0, 1.0, self.n_bins + 1)
            edges = np.unique(np.quantile(non_null.to_numpy(dtype=float), quantiles))
            if len(edges) >= 3:
                edges[0] = -np.inf
                edges[-1] = np.inf
                binned = pd.cut(series.astype(float), bins=edges, include_lowest=True)
                return binned.astype(object).fillna("__MISSING__"), edges

        return series.astype(object).fillna("__MISSING__"), None

    def _compute_woe_and_iv(
        self,
        binned: pd.Series,
        y: np.ndarray,
        total_bad: float,
        total_good: float,
    ) -> tuple[dict[object, float], float]:
        """Compute smoothed WoE = ln(p_bad / p_good) per bin and total IV."""
        stats = pd.DataFrame({"bin": binned, "y": y}).groupby("bin", observed=False)["y"].agg(
            total="count",
            bad="sum",
        )
        stats["good"] = stats["total"] - stats["bad"]

        n_groups = max(len(stats), 1)
        denom_bad = total_bad + self.smoothing * n_groups
        denom_good = total_good + self.smoothing * n_groups

        p_bad = (stats["bad"] + self.smoothing) / denom_bad
        p_good = (stats["good"] + self.smoothing) / denom_good

        woe = np.log(p_bad / p_good)
        iv = float(((p_bad - p_good) * woe).sum())
        woe_map = {idx: float(val) for idx, val in woe.items()}
        return woe_map, iv
