from __future__ import annotations

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def classification_metrics(targets, predictions) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "precision_macro": float(precision_score(targets, predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(targets, predictions, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(targets, predictions, average="macro", zero_division=0)),
    }
