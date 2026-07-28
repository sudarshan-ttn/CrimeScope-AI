"""Model training, hyperparameter search, and selection."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from backend.config import get_config
from backend.utils.logging_utils import get_logger

logger = get_logger(__name__)


def _optional_imports():
    models = {}
    try:
        from xgboost import XGBClassifier

        models["xgboost"] = XGBClassifier
    except Exception as exc:  # ImportError or missing OpenMP runtime
        logger.warning("XGBoost not available: %s", exc)
    try:
        from lightgbm import LGBMClassifier

        models["lightgbm"] = LGBMClassifier
    except Exception as exc:
        logger.warning("LightGBM not available: %s", exc)
    try:
        from catboost import CatBoostClassifier

        models["catboost"] = CatBoostClassifier
    except Exception as exc:
        logger.warning("CatBoost not available: %s", exc)
    return models


def build_model_zoo(random_seed: int = 42) -> Dict[str, Any]:
    """Instantiate candidate classifiers."""
    boosters = _optional_imports()
    zoo: Dict[str, Any] = {
        "logistic_regression": LogisticRegression(
            max_iter=1000, random_state=random_seed, class_weight="balanced"
        ),
        "decision_tree": DecisionTreeClassifier(
            random_state=random_seed, class_weight="balanced", max_depth=8
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            random_state=random_seed,
            class_weight="balanced",
            n_jobs=-1,
            max_depth=12,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            random_state=random_seed, max_depth=4, n_estimators=100
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=100,
            random_state=random_seed,
            class_weight="balanced",
            n_jobs=-1,
            max_depth=12,
        ),
    }
    if "xgboost" in boosters:
        zoo["xgboost"] = boosters["xgboost"](
            n_estimators=150,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=random_seed,
            eval_metric="logloss",
            n_jobs=-1,
        )
    if "lightgbm" in boosters:
        zoo["lightgbm"] = boosters["lightgbm"](
            n_estimators=150,
            max_depth=6,
            learning_rate=0.08,
            random_state=random_seed,
            class_weight="balanced",
            n_jobs=-1,
            verbose=-1,
        )
    if "catboost" in boosters:
        zoo["catboost"] = boosters["catboost"](
            iterations=150,
            depth=6,
            learning_rate=0.08,
            random_seed=random_seed,
            verbose=0,
            auto_class_weights="Balanced",
        )
    return zoo


PARAM_GRIDS: Dict[str, Dict[str, List[Any]]] = {
    "logistic_regression": {
        "clf__C": [0.1, 1.0, 10.0],
        "clf__penalty": ["l2"],
    },
    "decision_tree": {
        "clf__max_depth": [4, 8, 12, None],
        "clf__min_samples_leaf": [1, 5, 10],
    },
    "random_forest": {
        "clf__n_estimators": [50, 100, 200],
        "clf__max_depth": [8, 12, 16],
        "clf__min_samples_leaf": [1, 2, 4],
    },
    "gradient_boosting": {
        "clf__n_estimators": [50, 100, 150],
        "clf__max_depth": [2, 3, 4],
        "clf__learning_rate": [0.05, 0.1],
    },
    "extra_trees": {
        "clf__n_estimators": [50, 100, 200],
        "clf__max_depth": [8, 12, 16],
    },
    "xgboost": {
        "clf__n_estimators": [100, 150, 200],
        "clf__max_depth": [3, 5, 7],
        "clf__learning_rate": [0.05, 0.08, 0.1],
    },
    "lightgbm": {
        "clf__n_estimators": [100, 150, 200],
        "clf__max_depth": [4, 6, 8],
        "clf__learning_rate": [0.05, 0.08, 0.1],
    },
    "catboost": {
        "clf__iterations": [100, 150, 200],
        "clf__depth": [4, 6, 8],
        "clf__learning_rate": [0.05, 0.08, 0.1],
    },
}


def _make_pipeline(estimator: Any, scale: bool = False) -> Pipeline:
    steps = []
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("clf", estimator))
    return Pipeline(steps)


def train_single_model(
    name: str,
    estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    search: str = "none",
    n_iter: int = 10,
    cv_folds: int = 3,
    scoring: str = "roc_auc",
    random_seed: int = 42,
) -> Tuple[Any, Dict[str, Any], float]:
    """Train one model with optional hyperparameter search."""
    scale = name == "logistic_regression"
    pipe = _make_pipeline(estimator, scale=scale)
    start = time.time()
    best_params: Dict[str, Any] = {}
    best_cv_score: Optional[float] = None

    param_grid = PARAM_GRIDS.get(name, {})
    if search != "none" and param_grid:
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_seed)
        if search == "grid":
            searcher = GridSearchCV(
                pipe, param_grid, cv=cv, scoring=scoring, n_jobs=-1, refit=True
            )
        else:
            searcher = RandomizedSearchCV(
                pipe,
                param_grid,
                n_iter=min(n_iter, 12),
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
                random_state=random_seed,
                refit=True,
            )
        searcher.fit(X_train, y_train)
        model = searcher.best_estimator_
        best_params = searcher.best_params_
        best_cv_score = float(searcher.best_score_)
    else:
        model = pipe
        model.fit(X_train, y_train)

    elapsed = time.time() - start
    meta = {
        "best_params": best_params,
        "best_cv_score": best_cv_score,
        "training_time_seconds": elapsed,
    }
    logger.info(
        "Trained %-22s in %.1fs  cv=%s",
        name,
        elapsed,
        f"{best_cv_score:.4f}" if best_cv_score is not None else "n/a",
    )
    return model, meta, elapsed


def train_all_models(
    X: pd.DataFrame,
    y: pd.Series,
    model_names: Optional[List[str]] = None,
    search: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Train all configured models and return artifacts.

    Returns dict with keys: models, metas, X_train, X_test, y_train, y_test, feature_names
    """
    cfg = get_config()
    seed = cfg.training.random_seed
    search = search if search is not None else cfg.training.hyperparameter_search
    names = model_names or cfg.training.models

    # Cap rows for demo speed
    max_rows = cfg.training.max_training_rows
    if len(X) > max_rows:
        logger.info("Subsampling training data: %s → %s", len(X), max_rows)
        X = X.sample(n=max_rows, random_state=seed)
        y = y.loc[X.index]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg.training.test_size,
        random_state=seed,
        stratify=y if y.nunique() > 1 else None,
    )

    zoo = build_model_zoo(seed)
    trained: Dict[str, Any] = {}
    metas: Dict[str, Dict[str, Any]] = {}

    for name in names:
        if name not in zoo:
            logger.warning("Skipping unknown/unavailable model: %s", name)
            continue
        try:
            model, meta, _ = train_single_model(
                name,
                zoo[name],
                X_train,
                y_train,
                search=search,
                n_iter=cfg.training.n_iter,
                cv_folds=cfg.training.cv_folds,
                scoring=cfg.training.metric,
                random_seed=seed,
            )
            trained[name] = model
            metas[name] = meta
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed training %s: %s", name, exc)

    return {
        "models": trained,
        "metas": metas,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": list(X.columns),
    }
