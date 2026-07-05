"""Train and compare two models on the Iris dataset, then persist the best one.

Pipeline for each model:
    StandardScaler -> Classifier

Both candidate pipelines are cross-validated; the one with the higher mean
accuracy is refit on the full training split and saved to ``models/model.joblib``
together with metadata used by the API.

Run with:
    python -m src.train
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Repository-root-relative locations so the script works from any CWD.
ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
MODEL_PATH = MODELS_DIR / "model.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"

RANDOM_STATE = 42


def build_candidates() -> Dict[str, Pipeline]:
    """Return the named candidate pipelines to compare."""
    return {
        "random_forest": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200, random_state=RANDOM_STATE
                    ),
                ),
            ]
        ),
        "logistic_regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                ),
            ]
        ),
    }


def train() -> None:
    """Train candidates, select the best by CV accuracy, and persist it."""
    dataset = load_iris()
    X, y = dataset.data, dataset.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    results: Dict[str, float] = {}
    best_name: str | None = None
    best_pipeline: Pipeline | None = None
    best_cv_score = -1.0

    for name, pipeline in build_candidates().items():
        cv_score = float(
            cross_val_score(pipeline, X_train, y_train, cv=5, scoring="accuracy").mean()
        )
        results[name] = cv_score
        print(f"{name}: mean CV accuracy = {cv_score:.4f}")
        if cv_score > best_cv_score:
            best_cv_score, best_name, best_pipeline = cv_score, name, pipeline

    assert best_pipeline is not None and best_name is not None

    # Refit the winner on the full training split and score on the hold-out set.
    best_pipeline.fit(X_train, y_train)
    test_accuracy = float(best_pipeline.score(X_test, y_test))
    print(f"\nBest model: {best_name} (test accuracy = {test_accuracy:.4f})")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)

    metadata = {
        "best_model": best_name,
        "cv_scores": results,
        "test_accuracy": test_accuracy,
        "feature_names": list(dataset.feature_names),
        "target_names": list(dataset.target_names),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Saved model to    {MODEL_PATH}")
    print(f"Saved metadata to {METADATA_PATH}")


if __name__ == "__main__":
    train()
