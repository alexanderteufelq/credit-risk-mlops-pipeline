"""Model evaluation metrics, credit risk separation stats, and cost-optimal threshold tuning."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE


def compute_expected_cost(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    fn_cost: float = COST_FALSE_NEGATIVE,
    fp_cost: float = COST_FALSE_POSITIVE,
) -> float:
    """Compute average expected business cost per 1,000 scored applicants."""
    y_pred = (y_prob >= threshold).astype(int)
    _, fp, fn, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_cost = fn * fn_cost + fp * fp_cost
    return float((total_cost / len(y_true)) * 1000.0)


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fn_cost: float = COST_FALSE_NEGATIVE,
    fp_cost: float = COST_FALSE_POSITIVE,
) -> tuple[float, float]:
    """Grid-search probability threshold that minimizes expected credit loss."""
    thresholds = np.linspace(0.05, 0.95, 91)
    costs = [
        compute_expected_cost(y_true, y_prob, t, fn_cost=fn_cost, fp_cost=fp_cost)
        for t in thresholds
    ]
    best_idx = int(np.argmin(costs))
    return float(thresholds[best_idx]), float(costs[best_idx])


def compute_ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Kolmogorov-Smirnov (KS) separation statistic: max(TPR - FPR)."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def compute_lift_at_k(y_true: np.ndarray, y_prob: np.ndarray, top_pct: float) -> float:
    """Compute Lift in the highest-risk top_pct fraction of applicants."""
    base_rate = float(np.mean(y_true))
    if base_rate == 0.0:
        return 0.0
    k = max(1, int(np.floor(len(y_true) * top_pct)))
    top_idx = np.argsort(y_prob)[::-1][:k]
    top_rate = float(np.mean(y_true[top_idx]))
    return float(top_rate / base_rate)


def evaluate_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float]:
    """Compute ranking, separation, lift, and thresholded classification/cost metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "ks_stat": round(compute_ks_statistic(y_true, y_prob), 4),
        "lift_5": round(compute_lift_at_k(y_true, y_prob, 0.05), 4),
        "lift_10": round(compute_lift_at_k(y_true, y_prob, 0.10), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "approval_rate": round(float(np.mean(y_pred == 0)), 4),
        "expected_cost_per_1k": round(compute_expected_cost(y_true, y_prob, threshold), 2),
    }


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Find cost-optimal threshold and return full evaluation metrics."""
    opt_threshold, _ = find_optimal_threshold(y_true, y_prob)
    metrics = evaluate_at_threshold(y_true, y_prob, opt_threshold)
    metrics["optimal_threshold"] = round(opt_threshold, 3)
    return metrics
