"""Training pipeline comparing constrained Logistic Regression vs unconstrained LightGBM."""

import argparse
import json

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CONSTRAINED_FEATURES,
    CONSTRAINED_METADATA_PATH,
    CONSTRAINED_MODEL_PATH,
    MLFLOW_EXPERIMENT_NAME,
    MODELS_DIR,
    RANDOM_STATE,
    TARGET_COL,
    TEST_DATA_FILE,
    TRAIN_DATA_FILE,
    UNCONSTRAINED_METADATA_PATH,
    UNCONSTRAINED_MODEL_PATH,
)
from src.evaluate import compute_expected_cost, evaluate_predictions
from src.features import TrackType, build_features

_TRACK_ARTIFACTS = {
    "constrained": (CONSTRAINED_MODEL_PATH, CONSTRAINED_METADATA_PATH),
    "unconstrained": (UNCONSTRAINED_MODEL_PATH, UNCONSTRAINED_METADATA_PATH),
}


def load_prepared_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load persisted stratified train/test parquet splits."""
    if not TRAIN_DATA_FILE.exists() or not TEST_DATA_FILE.exists():
        raise FileNotFoundError(
            f"Prepared splits not found ({TRAIN_DATA_FILE}, {TEST_DATA_FILE}). "
            "Run 'python -m src.prepare' first."
        )
    return pd.read_parquet(TRAIN_DATA_FILE), pd.read_parquet(TEST_DATA_FILE)


def build_candidates() -> dict[str, tuple[TrackType, Pipeline, dict[str, list[object]], int]]:
    """Define constrained explainable and unconstrained benchmark pipelines with search spaces."""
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
    logistic_space: dict[str, list[object]] = {
        "clf__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
    }

    unconstrained_lgbm = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                LGBMClassifier(
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    subsample_freq=1,
                    n_jobs=1,
                    verbose=-1,
                ),
            ),
        ]
    )
    lgbm_space: dict[str, list[object]] = {
        "clf__n_estimators": [150, 250, 400],
        "clf__learning_rate": [0.02, 0.05, 0.08],
        "clf__num_leaves": [15, 31, 63],
        "clf__min_child_samples": [20, 50, 100],
        "clf__subsample": [0.7, 0.85, 1.0],
        "clf__colsample_bytree": [0.7, 0.85, 1.0],
    }

    return {
        "constrained_logistic": ("constrained", constrained_logistic, logistic_space, 7),
        "unconstrained_lgbm": ("unconstrained", unconstrained_lgbm, lgbm_space, 15),
    }


def train(selected_track: str = "all") -> None:
    """Run 5-fold CV tuning on train parquet, held-out test evaluation, and MLflow logging."""
    train_df, test_df = load_prepared_splits()

    y_train = train_df[TARGET_COL].to_numpy()
    y_test = test_df[TARGET_COL].to_numpy()
    print(
        f"Train: {len(train_df):,} rows (default={y_train.mean() * 100:.2f}%) | "
        f"Test: {len(test_df):,} rows (default={y_test.mean() * 100:.2f}%)"
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    candidates = {
        name: cfg
        for name, cfg in build_candidates().items()
        if selected_track == "all" or cfg[0] == selected_track
    }
    if not candidates:
        raise ValueError(f"Unknown track '{selected_track}'. Expected 'constrained', 'unconstrained', or 'all'.")

    for name, (track, pipeline, param_space, n_iter) in candidates.items():
        X_train = build_features(train_df, track=track)
        X_test = build_features(test_df, track=track)

        with mlflow.start_run(run_name=name):
            search = RandomizedSearchCV(
                estimator=pipeline,
                param_distributions=param_space,
                n_iter=n_iter,
                scoring="roc_auc",
                cv=cv,
                n_jobs=-1,
                random_state=RANDOM_STATE,
                refit=True,
            )
            search.fit(X_train, y_train)
            best_candidate = search.best_estimator_

            oof_probs = cross_val_predict(best_candidate, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
            cv_metrics = evaluate_predictions(y_train, oof_probs)

            test_probs = best_candidate.predict_proba(X_test)[:, 1]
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
                    **search.best_params_,
                }
            )
            all_metrics = {**cv_metrics, **test_metrics}
            mlflow.log_metrics(all_metrics)
            mlflow.sklearn.log_model(best_candidate, name="model", serialization_format="cloudpickle")

            model_path, metadata_path = _TRACK_ARTIFACTS[track]
            joblib.dump(best_candidate, model_path)
            metadata = {
                "model_name": name,
                "track": track,
                "optimal_threshold": cv_metrics["optimal_threshold"],
                "best_params": search.best_params_,
                "metrics": all_metrics,
            }
            metadata_path.write_text(json.dumps(metadata, indent=2))
            print(f"[{name} | track={track}] best_params={search.best_params_} | CV={cv_metrics} | Test={test_metrics}")
            print(f"Saved {track} model to {model_path}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train credit risk scoring models.")
    parser.add_argument(
        "--track",
        choices=["constrained", "unconstrained", "all"],
        default="all",
        help="Which modeling track to train (default: all).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    train(selected_track=args.track)
