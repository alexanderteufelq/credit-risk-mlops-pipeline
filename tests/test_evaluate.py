"""Unit tests for credit risk evaluation metrics and cost-based threshold optimization."""

import numpy as np
import pytest

from src.evaluate import (
    compute_expected_cost,
    compute_ks_statistic,
    compute_lift_at_k,
    evaluate_at_threshold,
    evaluate_predictions,
    find_optimal_threshold,
)


def test_compute_expected_cost_asymmetric_penalties() -> None:
    y_true = np.array([0, 0, 1, 1])
    # At threshold 0.5: preds = [0, 1, 0, 1] -> 1 FP (cost 1) + 1 FN (cost 5) = 6 / 4 * 1000 = 1500
    y_prob = np.array([0.1, 0.6, 0.4, 0.9])
    cost = compute_expected_cost(y_true, y_prob, threshold=0.5, fn_cost=5.0, fp_cost=1.0)
    assert cost == pytest.approx(1500.0)


def test_find_optimal_threshold_prefers_lower_cutoff_under_high_fn_cost() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_prob = np.array([0.05, 0.10, 0.15, 0.30, 0.25, 0.80])
    opt_thresh, opt_cost = find_optimal_threshold(y_true, y_prob, fn_cost=5.0, fp_cost=1.0)
    # Catching the defaulter at 0.25 costs 1 FP (1/6*1000) vs missing it for 1 FN (5/6*1000)
    assert opt_thresh <= 0.25
    assert opt_cost == pytest.approx(1000.0 / 6.0)


def test_ks_statistic_and_lift_perfect_separation() -> None:
    y_true = np.array([0] * 80 + [1] * 20)
    y_prob = np.concatenate([np.linspace(0.01, 0.2, 80), np.linspace(0.8, 0.99, 20)])

    assert compute_ks_statistic(y_true, y_prob) == pytest.approx(1.0)
    # Top 10% (10 samples) are all defaults -> rate 1.0 / base_rate 0.2 = 5.0
    assert compute_lift_at_k(y_true, y_prob, top_pct=0.10) == pytest.approx(5.0)
    assert compute_lift_at_k(np.zeros(10, dtype=int), np.linspace(0.1, 0.9, 10), top_pct=0.10) == 0.0


def test_evaluate_predictions_returns_complete_metric_set() -> None:
    y_true = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.05, 0.10, 0.12, 0.20, 0.25, 0.35, 0.45, 0.65, 0.80, 0.95])

    metrics = evaluate_predictions(y_true, y_prob)
    expected_keys = {
        "roc_auc",
        "pr_auc",
        "ks_stat",
        "lift_5",
        "lift_10",
        "precision",
        "recall",
        "approval_rate",
        "expected_cost_per_1k",
        "optimal_threshold",
    }
    assert expected_keys.issubset(metrics.keys())
    assert metrics["roc_auc"] == 1.0
    assert 0.0 <= metrics["approval_rate"] <= 1.0

    fixed = evaluate_at_threshold(y_true, y_prob, threshold=0.40)
    assert fixed["precision"] == 1.0
    assert fixed["recall"] == 1.0
