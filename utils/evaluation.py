"""
evaluation.py
-------------
Helper functions for evaluating and comparing classification models.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score


def evaluate_model(model, X_test, y_test, average="weighted"):
    """
    Compute the core classification metrics for a fitted model on a
    held-out test set. Returns a dict of metric_name -> value.
    """
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average=average, zero_division=0),
        "recall": recall_score(y_test, y_pred, average=average, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, average=average, zero_division=0),
    }

    # ROC-AUC (multi-class one-vs-rest) — only if predict_proba is available
    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_test)
            metrics["roc_auc"] = roc_auc_score(
                y_test, y_proba, multi_class="ovr", average=average
            )
        except Exception:
            metrics["roc_auc"] = np.nan
    else:
        metrics["roc_auc"] = np.nan

    return metrics


def get_confusion_matrix(model, X_test, y_test):
    y_pred = model.predict(X_test)
    return confusion_matrix(y_test, y_pred)


def get_classification_report(model, X_test, y_test, target_names=None):
    y_pred = model.predict(X_test)
    return classification_report(y_test, y_pred, target_names=target_names, zero_division=0)


def cross_validate_model(model, X, y, cv=5, scoring="f1_weighted"):
    """Returns mean and std of cross-validation scores."""
    scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)
    return scores.mean(), scores.std()


def build_comparison_table(results: dict) -> pd.DataFrame:
    """
    results: dict of {model_name: metrics_dict}
    Returns a tidy DataFrame sorted by F1 score (descending).
    """
    df = pd.DataFrame(results).T
    df = df.sort_values(by="f1_score", ascending=False)
    return df.round(4)


def select_best_model(results: dict, primary_metric="f1_score"):
    """
    Picks the model name with the highest value for the primary metric.
    """
    best_name = max(results, key=lambda name: results[name][primary_metric])
    return best_name, results[best_name]
