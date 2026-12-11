"""Training pipeline comparing Logistic Regression baseline vs LightGBM with MLflow tracking."""

import json
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    DATA_DIR,
    METADATA_PATH,
    MLFLOW_EXPERIMENT_NAME,
    MODEL_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    TARGET_COL,
)
from src.evaluate import evaluate_predictions
from src.features import build_features


def load_or_generate_data(n_samples: int = 5000) -> pd.DataFrame:
    """Load dataset from data/credit_data.csv or generate synthetic credit risk data."""
    csv_path = DATA_DIR / "credit_data.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)

    rng = np.random.default_rng(RANDOM_STATE)
    credit_limit = rng.lognormal(mean=10.5, sigma=0.7, size=n_samples)
    age = rng.integers(21, 70, size=n_samples)
    utilization_ratio = np.clip(rng.beta(2.0, 3.5, size=n_samples), 0.0, 1.5)
    months_past_due = rng.choice([0, 1, 2, 3, 6], size=n_samples, p=[0.72, 0.12, 0.08, 0.05, 0.03])
    payment_to_bill_ratio = np.clip(rng.normal(0.75, 0.3, size=n_samples), 0.0, 2.0)
    num_late_payments_6m = rng.poisson(lam=0.4, size=n_samples)

    # Latent default log-odds driven by delinquency and high credit utilization
    logits = (
        -2.6
        + 1.6 * utilization_ratio
        + 0.75 * months_past_due
        + 0.45 * num_late_payments_6m
        - 0.9 * payment_to_bill_ratio
        - 0.015 * (age - 35)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    default = rng.binomial(1, probs)

    return pd.DataFrame(
        {
            "credit_limit": credit_limit,
            "age": age,
            "utilization_ratio": utilization_ratio,
            "months_past_due": months_past_due,
            "payment_to_bill_ratio": payment_to_bill_ratio,
            "num_late_payments_6m": num_late_payments_6m,
            TARGET_COL: default,
        }
    )


def build_candidates() -> dict[str, Pipeline]:
    """Define candidate pipelines to benchmark."""
    baseline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    lgbm = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                LGBMClassifier(
                    n_estimators=200,
                    learning_rate=0.05,
                    num_leaves=31,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    verbose=-1,
                ),
            ),
        ]
    )
    return {"logistic_baseline": baseline, "lightgbm": lgbm}


def train() -> None:
    """Run stratified CV, log experiments to MLflow, and persist the best model."""
    df = load_or_generate_data()
    X = build_features(df)
    y = df[TARGET_COL].to_numpy()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    best_name = ""
    best_pipeline = None
    best_metrics: dict[str, float] = {}
    best_cost = float("inf")

    for name, pipeline in build_candidates().items():
        with mlflow.start_run(run_name=name):
            oof_probs = cross_val_predict(pipeline, X, y, cv=cv, method="predict_proba")[:, 1]
            metrics = evaluate_predictions(y, oof_probs)

            mlflow.log_params({"model_type": name, "n_samples": len(df), "default_rate": float(y.mean())})
            mlflow.log_metrics(metrics)

            pipeline.fit(X, y)
            mlflow.sklearn.log_model(pipeline, artifact_path="model")

            print(f"[{name}] {metrics}")

            if metrics["expected_cost_per_1k"] < best_cost:
                best_cost = metrics["expected_cost_per_1k"]
                best_name = name
                best_pipeline = pipeline
                best_metrics = metrics

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)

    metadata = {
        "model_name": best_name,
        "optimal_threshold": best_metrics["optimal_threshold"],
        "metrics": best_metrics,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))
    print(f"Saved best model ({best_name}) to {MODEL_PATH}")


if __name__ == "__main__":
    train()
