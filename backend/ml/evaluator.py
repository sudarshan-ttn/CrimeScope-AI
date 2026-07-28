"""Model evaluation metrics and visualisation data."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import learning_curve

from backend.utils.logging_utils import get_logger

logger = get_logger(__name__)


def _predict_proba(model: Any, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        return 1 / (1 + np.exp(-scores))
    return model.predict(X).astype(float)


def evaluate_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    X_train: Optional[pd.DataFrame] = None,
    y_train: Optional[pd.Series] = None,
    compute_curves: bool = True,
) -> Dict[str, Any]:
    """Compute comprehensive classification metrics."""
    y_pred = model.predict(X_test)
    y_prob = _predict_proba(model, X_test)

    metrics: Dict[str, Any] = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob))
        if y_test.nunique() > 1
        else 0.0,
        "pr_auc": float(average_precision_score(y_test, y_prob))
        if y_test.nunique() > 1
        else 0.0,
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(
            y_test, y_pred, zero_division=0, output_dict=True
        ),
    }

    if compute_curves and y_test.nunique() > 1:
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        metrics["roc_curve"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
        metrics["pr_curve"] = {"precision": prec.tolist(), "recall": rec.tolist()}

        try:
            prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=8)
            metrics["calibration_curve"] = {
                "prob_true": prob_true.tolist(),
                "prob_pred": prob_pred.tolist(),
            }
        except Exception:  # noqa: BLE001
            metrics["calibration_curve"] = None

    # Feature importance
    metrics["feature_importance"] = extract_feature_importance(
        model, list(X_test.columns)
    )

    # Permutation importance (lightweight subsample)
    try:
        sample_n = min(2000, len(X_test))
        Xs = X_test.sample(n=sample_n, random_state=42)
        ys = y_test.loc[Xs.index]
        perm = permutation_importance(
            model, Xs, ys, n_repeats=3, random_state=42, scoring="roc_auc", n_jobs=-1
        )
        metrics["permutation_importance"] = {
            f: float(v)
            for f, v in sorted(
                zip(X_test.columns, perm.importances_mean),
                key=lambda t: t[1],
                reverse=True,
            )
        }
    except Exception as exc:  # noqa: BLE001
        logger.warning("Permutation importance failed: %s", exc)
        metrics["permutation_importance"] = {}

    if X_train is not None and y_train is not None and compute_curves:
        try:
            train_sizes, train_scores, val_scores = learning_curve(
                model,
                X_train,
                y_train,
                cv=3,
                scoring="roc_auc",
                train_sizes=np.linspace(0.2, 1.0, 4),
                n_jobs=-1,
            )
            metrics["learning_curve"] = {
                "train_sizes": train_sizes.tolist(),
                "train_scores_mean": train_scores.mean(axis=1).tolist(),
                "val_scores_mean": val_scores.mean(axis=1).tolist(),
            }
        except Exception as exc:  # noqa: BLE001
            logger.warning("Learning curve failed: %s", exc)

    return metrics


def extract_feature_importance(
    model: Any, feature_names: List[str]
) -> Dict[str, float]:
    """Extract feature importances from tree/linear models inside a pipeline."""
    clf = model
    if hasattr(model, "named_steps"):
        clf = model.named_steps.get("clf", model)

    importances: Optional[np.ndarray] = None
    if hasattr(clf, "feature_importances_"):
        importances = np.asarray(clf.feature_importances_)
    elif hasattr(clf, "coef_"):
        importances = np.abs(np.asarray(clf.coef_)).ravel()

    if importances is None or len(importances) != len(feature_names):
        return {}

    pairs = sorted(
        zip(feature_names, importances.tolist()), key=lambda t: t[1], reverse=True
    )
    total = sum(v for _, v in pairs) or 1.0
    return {k: float(v / total) for k, v in pairs}


def compare_models(all_metrics: Dict[str, Dict[str, Any]], metric: str = "roc_auc") -> pd.DataFrame:
    """Build a comparison leaderboard dataframe."""
    rows = []
    for name, m in all_metrics.items():
        rows.append(
            {
                "model": name,
                "accuracy": m.get("accuracy"),
                "precision": m.get("precision"),
                "recall": m.get("recall"),
                "f1_score": m.get("f1_score"),
                "roc_auc": m.get("roc_auc"),
                "pr_auc": m.get("pr_auc"),
            }
        )
    board = pd.DataFrame(rows)
    if not board.empty and metric in board.columns:
        board = board.sort_values(metric, ascending=False).reset_index(drop=True)
    return board


def select_best_model(
    all_metrics: Dict[str, Dict[str, Any]], metric: str = "roc_auc"
) -> str:
    """Return the name of the best-scoring model."""
    best_name = max(all_metrics.keys(), key=lambda n: all_metrics[n].get(metric, 0.0))
    return best_name
