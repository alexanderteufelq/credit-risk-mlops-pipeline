"""Model evaluation metrics and business-cost threshold optimization."""

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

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


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Return ranking metrics (ROC-AUC, PR-AUC) and cost-optimal threshold."""
    opt_threshold, min_cost = find_optimal_threshold(y_true, y_prob)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "optimal_threshold": round(opt_threshold, 3),
        "expected_cost_per_1k": round(min_cost, 2),
    }
