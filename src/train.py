"""Training pipeline comparing constrained Logistic Regression vs unconstrained LightGBM."""

import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CONSTRAINED_FEATURES,
    DATA_FILE,
    METADATA_PATH,
    MLFLOW_EXPERIMENT_NAME,
    MODEL_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    TARGET_COL,
)
from src.evaluate import compute_expected_cost, evaluate_predictions
from src.features import TrackType, build_features, deduplicate_records


def load_data(data_path: Path = DATA_FILE) -> pd.DataFrame:
    """Load raw UCI dataset and drop functional duplicates before splitting."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")
    raw = pd.read_csv(data_path)
    return deduplicate_records(raw)


def split_train_test(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split preserving the positive default ratio."""
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[TARGET_COL],
        random_state=random_state,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def build_candidates() -> dict[str, tuple[TrackType, Pipeline]]:
    """Define constrained explainable and unconstrained benchmark pipelines."""
    cat_cols = ["education_clean"]
    num_cols = [c for c in CONSTRAINED_FEATURES if c not in cat_cols]

    constrained_prep = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                num_cols,
            ),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore"),
                cat_cols,
            ),
        ]
    )
    constrained_logistic = Pipeline(
        [
            ("prep", constrained_prep),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )

    unconstrained_lgbm = Pipeline(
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

    return {
        "constrained_logistic": ("constrained", constrained_logistic),
        "unconstrained_lgbm": ("unconstrained", unconstrained_lgbm),
    }


def train() -> None:
    """Run stratified split, 5-fold CV on train, held-out test evaluation, and MLflow logging."""
    df = load_data()
    train_df, test_df = split_train_test(df, test_size=0.2, random_state=RANDOM_STATE)

    y_train = train_df[TARGET_COL].to_numpy()
    y_test = test_df[TARGET_COL].to_numpy()
    print(
        f"Train: {len(train_df):,} rows (default={y_train.mean() * 100:.2f}%) | "
        f"Test: {len(test_df):,} rows (default={y_test.mean() * 100:.2f}%)"
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    best_name = ""
    best_track: TrackType = "constrained"
    best_pipeline = None
    best_metrics: dict[str, float] = {}
    best_cost = float("inf")

    for name, (track, pipeline) in build_candidates().items():
        X_train = build_features(train_df, track=track)
        X_test = build_features(test_df, track=track)

        with mlflow.start_run(run_name=name):
            oof_probs = cross_val_predict(pipeline, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
            cv_metrics = evaluate_predictions(y_train, oof_probs)

            pipeline.fit(X_train, y_train)
            test_probs = pipeline.predict_proba(X_test)[:, 1]
            threshold = cv_metrics["optimal_threshold"]
            test_metrics = {
                "test_roc_auc": float(roc_auc_score(y_test, test_probs)),
                "test_pr_auc": float(average_precision_score(y_test, test_probs)),
                "test_expected_cost_per_1k": round(compute_expected_cost(y_test, test_probs, threshold), 2),
            }

            mlflow.log_params(
                {
                    "model_type": name,
                    "track": track,
                    "n_train": len(train_df),
                    "n_test": len(test_df),
                    "train_default_rate": float(y_train.mean()),
                    "test_default_rate": float(y_test.mean()),
                }
            )
            mlflow.log_metrics({**cv_metrics, **test_metrics})
            mlflow.sklearn.log_model(pipeline, name="model", serialization_format="cloudpickle")

            print(f"[{name} | track={track}] CV={cv_metrics} | Test={test_metrics}")

            if test_metrics["test_expected_cost_per_1k"] < best_cost:
                best_cost = test_metrics["test_expected_cost_per_1k"]
                best_name = name
                best_track = track
                best_pipeline = pipeline
                best_metrics = {**cv_metrics, **test_metrics}

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)

    metadata = {
        "model_name": best_name,
        "track": best_track,
        "optimal_threshold": best_metrics["optimal_threshold"],
        "metrics": best_metrics,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))
    print(f"Saved best model ({best_name}) to {MODEL_PATH}")


if __name__ == "__main__":
    train()
