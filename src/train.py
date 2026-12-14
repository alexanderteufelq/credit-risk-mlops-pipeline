"""Training pipeline comparing constrained explainable models vs unconstrained benchmarks."""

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
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import (
    CONSTRAINED_FEATURES,
    CONSTRAINED_METADATA_PATH,
    CONSTRAINED_MODEL_PATH,
    COST_FALSE_NEGATIVE,
    COST_FALSE_POSITIVE,
    MLFLOW_EXPERIMENT_NAME,
    MODELS_DIR,
    RANDOM_STATE,
    TARGET_COL,
    TEST_DATA_FILE,
    TRAIN_DATA_FILE,
    UNCONSTRAINED_METADATA_PATH,
    UNCONSTRAINED_MODEL_PATH,
)
from src.evaluate import evaluate_at_threshold, evaluate_predictions
from src.features import TrackType, build_features
from src.woe import WoEEncoder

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


def build_candidates(
    scale_pos_weight: float = 1.0,
) -> dict[str, tuple[TrackType, Pipeline, dict[str, list[object]], int]]:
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
    constrained_logistic_scaled = Pipeline(
        [
            ("prep", constrained_prep),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    logistic_scaled_space: dict[str, list[object]] = {
        "clf__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
    }

    constrained_logistic_woe = Pipeline(
        [
            ("woe", WoEEncoder()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    logistic_woe_space: dict[str, list[object]] = {
        "woe__n_bins": [4, 5, 6],
        "woe__min_iv": [0.01, 0.02, 0.05],
        "clf__C": [0.05, 0.1, 0.5, 1.0, 5.0],
    }

    constrained_decision_tree = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE)),
        ]
    )
    decision_tree_space: dict[str, list[object]] = {
        "clf__max_depth": [3, 4, 5, 6],
        "clf__min_samples_leaf": [50, 100, 200, 400],
        "clf__criterion": ["gini", "entropy"],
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

    unconstrained_xgb = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                XGBClassifier(
                    scale_pos_weight=scale_pos_weight,
                    eval_metric="logloss",
                    n_jobs=1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    xgb_space: dict[str, list[object]] = {
        "clf__n_estimators": [150, 250, 400],
        "clf__learning_rate": [0.02, 0.05, 0.08],
        "clf__max_depth": [3, 4, 5, 6],
        "clf__min_child_weight": [5, 15, 30],
        "clf__subsample": [0.7, 0.85, 1.0],
        "clf__colsample_bytree": [0.7, 0.85, 1.0],
    }

    return {
        "constrained_logistic_scaled": ("constrained", constrained_logistic_scaled, logistic_scaled_space, 7),
        "constrained_logistic_woe": ("constrained", constrained_logistic_woe, logistic_woe_space, 12),
        "constrained_decision_tree": ("constrained", constrained_decision_tree, decision_tree_space, 12),
        "unconstrained_lgbm": ("unconstrained", unconstrained_lgbm, lgbm_space, 15),
        "unconstrained_xgb": ("unconstrained", unconstrained_xgb, xgb_space, 15),
    }


def _extract_feature_audit(
    pipeline: Pipeline,
    input_features: list[str],
) -> dict[str, object]:
    """Extract selected feature names, weights/importances, and optional WoE IV scores."""
    if "woe" in pipeline.named_steps:
        woe_step = pipeline.named_steps["woe"]
        model_features = list(woe_step.selected_features_)
        iv_scores = {k: round(v, 4) for k, v in woe_step.iv_scores_.items()}
    elif "prep" in pipeline.named_steps:
        model_features = [str(f) for f in pipeline.named_steps["prep"].get_feature_names_out()]
        iv_scores = None
    else:
        model_features = list(input_features)
        iv_scores = None

    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "coef_"):
        raw_weights = clf.coef_[0]
    elif hasattr(clf, "feature_importances_"):
        raw_weights = clf.feature_importances_
    else:
        raw_weights = []

    feature_weights = {
        feat: round(float(val), 6)
        for feat, val in sorted(zip(model_features, raw_weights), key=lambda x: abs(x[1]), reverse=True)
    }
    audit: dict[str, object] = {
        "n_features": len(model_features),
        "features_used": model_features,
        "feature_weights": feature_weights,
    }
    if iv_scores is not None:
        audit["iv_scores"] = iv_scores
    return audit


def train(selected_track: str = "all") -> None:
    """Run 5-fold CV tuning on train parquet, held-out test evaluation, and MLflow logging."""
    train_df, test_df = load_prepared_splits()

    y_train = train_df[TARGET_COL].to_numpy()
    y_test = test_df[TARGET_COL].to_numpy()
    scale_pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    print(
        f"Train: {len(train_df):,} rows (default={y_train.mean() * 100:.2f}%) | "
        f"Test: {len(test_df):,} rows (default={y_test.mean() * 100:.2f}%)"
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    candidates = {
        name: cfg
        for name, cfg in build_candidates(scale_pos_weight=scale_pos_weight).items()
        if selected_track == "all" or cfg[0] == selected_track
    }
    if not candidates:
        raise ValueError(f"Unknown track '{selected_track}'. Expected 'constrained', 'unconstrained', or 'all'.")

    best_by_track: dict[str, tuple[float, str, Pipeline, dict[str, object], dict[str, float]]] = {}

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
            raw_test_metrics = evaluate_at_threshold(y_test, test_probs, threshold)
            test_metrics = {f"test_{k}": v for k, v in raw_test_metrics.items()}

            audit = _extract_feature_audit(best_candidate, list(X_train.columns))
            features_str = ", ".join(audit["features_used"])  # type: ignore[arg-type]

            mlflow.log_params(
                {
                    "model_type": name,
                    "track": track,
                    "n_train": len(train_df),
                    "n_test": len(test_df),
                    "train_default_rate": round(float(y_train.mean()), 4),
                    "test_default_rate": round(float(y_test.mean()), 4),
                    "cost_fn": COST_FALSE_NEGATIVE,
                    "cost_fp": COST_FALSE_POSITIVE,
                    "n_features": audit["n_features"],
                    "features_used": features_str,
                    **search.best_params_,
                }
            )
            all_metrics = {**cv_metrics, **test_metrics}
            mlflow.log_metrics(all_metrics)
            mlflow.log_dict(audit, "feature_audit.json")
            mlflow.sklearn.log_model(best_candidate, name="model", serialization_format="cloudpickle")

            print(f"[{name} | track={track}] best_params={search.best_params_} | CV={cv_metrics} | Test={test_metrics}")

            cv_cost = cv_metrics["expected_cost_per_1k"]
            if track not in best_by_track or cv_cost < best_by_track[track][0]:
                best_by_track[track] = (cv_cost, name, best_candidate, search.best_params_, all_metrics)

    for track, (_, best_name, best_model, best_params, best_metrics) in best_by_track.items():
        model_path, metadata_path = _TRACK_ARTIFACTS[track]
        joblib.dump(best_model, model_path)
        metadata = {
            "model_name": best_name,
            "track": track,
            "optimal_threshold": best_metrics["optimal_threshold"],
            "best_params": best_params,
            "metrics": best_metrics,
        }
        metadata_path.write_text(json.dumps(metadata, indent=2))
        print(f"Saved best {track} model ({best_name}) to {model_path}")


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
