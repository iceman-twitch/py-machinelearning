"""Evaluate the persisted model on a fresh Iris hold-out split.

Prints a classification report and confusion matrix. Requires that
``python -m src.train`` has been run first.

Run with:
    python -m src.evaluate
"""
from __future__ import annotations

import joblib
from sklearn.datasets import load_iris
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from src.train import MODEL_PATH, RANDOM_STATE


def evaluate() -> None:
    """Load the saved model and report metrics on a hold-out split."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No model at {MODEL_PATH}. Run `python -m src.train` first."
        )

    model = joblib.load(MODEL_PATH)
    dataset = load_iris()
    X, y = dataset.data, dataset.target

    # Same split/seed as training so the hold-out set is genuinely unseen.
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    y_pred = model.predict(X_test)

    print("Classification report:\n")
    print(classification_report(y_test, y_pred, target_names=dataset.target_names))
    print("Confusion matrix:\n")
    print(confusion_matrix(y_test, y_pred))


if __name__ == "__main__":
    evaluate()
