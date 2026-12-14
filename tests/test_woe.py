"""Unit tests for WoE/IV encoder."""

import numpy as np
import pandas as pd

from src.woe import WoEEncoder


def test_woe_encoder_computes_iv_and_filters_weak_features() -> None:
    rng = np.random.default_rng(42)
    n = 400
    strong = np.concatenate([np.zeros(200), np.ones(200)])
    noise = rng.integers(0, 2, size=n)
    y = np.concatenate([rng.binomial(1, 0.05, 200), rng.binomial(1, 0.85, 200)])

    X = pd.DataFrame({"strong": strong, "noise": noise})
    enc = WoEEncoder(n_bins=5, min_iv=0.05).fit(X, y)

    assert enc.iv_scores_["strong"] > 1.0
    assert enc.iv_scores_["noise"] < 0.05
    assert enc.selected_features_ == ["strong"]

    X_out = enc.transform(X)
    assert list(X_out.columns) == ["strong"]
    assert X_out.loc[0, "strong"] < X_out.loc[399, "strong"]


def test_woe_encoder_handles_unseen_categories_and_continuous_bins() -> None:
    X_train = pd.DataFrame(
        {
            "cat": ["a", "a", "b", "b", "a", "b"],
            "cont": [1.0, 2.0, 10.0, 20.0, 3.0, 30.0],
        }
    )
    y_train = np.array([0, 0, 1, 1, 0, 1])

    enc = WoEEncoder(n_bins=3, min_iv=0.0).fit(X_train, y_train)
    X_test = pd.DataFrame({"cat": ["unseen_cat", None], "cont": [500.0, -10.0]})
    out = enc.transform(X_test)

    assert out.loc[0, "cat"] == 0.0
    assert out.loc[1, "cat"] == 0.0
    assert np.isfinite(out.to_numpy()).all()
