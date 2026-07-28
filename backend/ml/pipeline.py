"""End-to-end ML training pipeline orchestrator."""

from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd

from backend.config import get_config
from backend.database.models import ModelMetric, TrainingHistory
from backend.database.session import session_scope
from backend.ml.cleaner import clean_crimes
from backend.ml.data_loader import load_raw_crimes, validate_columns
from backend.ml.evaluator import compare_models, evaluate_model, select_best_model
from backend.ml.explainer import compute_shap_values, top_global_factors
from backend.ml.feature_engineering import (
    add_crime_type_flags,
    add_spatial_features,
    add_time_features,
    build_weekly_grid_features,
    get_xy,
)
from backend.ml.trainer import train_all_models
from backend.utils.helpers import ensure_dir, save_json
from backend.utils.logging_utils import get_logger

logger = get_logger(__name__)


def run_training_pipeline(
    grid_size_meters: Optional[int] = None,
    hotspot_threshold: Optional[int] = None,
    max_rows: Optional[int] = None,
    hyperparameter_search: Optional[str] = None,
    models: Optional[List[str]] = None,
    data_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Execute the full classical ML training pipeline.

    Returns a summary dict suitable for API responses.
    """
    cfg = get_config()
    run_id = str(uuid.uuid4())[:8]
    started = datetime.utcnow()
    logger.info("=== Training run %s started ===", run_id)

    # Optionally override grid config for this run
    if grid_size_meters:
        cfg.grid.size_meters = grid_size_meters
    if hotspot_threshold:
        cfg.grid.hotspot_threshold = hotspot_threshold

    # 1. Load & clean
    raw = load_raw_crimes(path=data_path, nrows=max_rows)
    raw = validate_columns(raw)
    cleaned = clean_crimes(raw)

    # Persist cleaned sample
    processed_dir = ensure_dir(cfg.data.processed_path)
    cleaned_path = Path(processed_dir) / "cleaned_crimes.csv"
    cleaned.to_csv(cleaned_path, index=False)

    # 2. Feature engineering
    enriched = add_time_features(cleaned)
    enriched = add_spatial_features(enriched)
    enriched = add_crime_type_flags(enriched)
    features = build_weekly_grid_features(
        enriched, hotspot_threshold=cfg.grid.hotspot_threshold
    )
    features_path = Path(processed_dir) / "weekly_grid_features.csv"
    features.to_csv(features_path, index=False)

    X, y = get_xy(features)
    if y.nunique() < 2 or float(y.mean()) < 0.02 or float(y.mean()) > 0.98:
        # Ensure usable class balance for demo / sparse datasets
        logger.warning(
            "Degenerate hotspot labels (rate=%.2f%%) – recalibrating threshold",
            100 * float(y.mean()) if len(y) else 0.0,
        )
        features = _ensure_binary_target(features, cfg.grid.hotspot_threshold)
        X, y = get_xy(features)
        logger.info("Recalibrated hotspot rate=%.2f%%", 100 * float(y.mean()))

    # 3. Train
    train_result = train_all_models(
        X,
        y,
        model_names=models,
        search=hyperparameter_search,
    )
    trained = train_result["models"]
    metas = train_result["metas"]
    X_train = train_result["X_train"]
    X_test = train_result["X_test"]
    y_train = train_result["y_train"]
    y_test = train_result["y_test"]
    feature_names = train_result["feature_names"]

    if not trained:
        raise RuntimeError("No models were trained successfully.")

    # 4. Evaluate
    all_metrics: Dict[str, Dict[str, Any]] = {}
    for name, model in trained.items():
        metrics = evaluate_model(
            model,
            X_test,
            y_test,
            X_train=X_train,
            y_train=y_train,
            compute_curves=(name == list(trained.keys())[0]),  # curves for first; rest lighter
        )
        # Always compute core curves for leaderboard models (cheap)
        if "roc_curve" not in metrics:
            metrics.update(
                evaluate_model(model, X_test, y_test, compute_curves=True)
            )
        metrics["best_params"] = metas.get(name, {}).get("best_params", {})
        metrics["training_time_seconds"] = metas.get(name, {}).get(
            "training_time_seconds"
        )
        metrics["best_cv_score"] = metas.get(name, {}).get("best_cv_score")
        all_metrics[name] = metrics

    board = compare_models(all_metrics, metric=cfg.training.metric)
    best_name = select_best_model(all_metrics, metric=cfg.training.metric)
    best_model = trained[best_name]
    best_score = float(all_metrics[best_name].get(cfg.training.metric, 0.0))

    # 5. SHAP for best model
    shap_summary = compute_shap_values(best_model, X_test, max_samples=300)
    global_factors = top_global_factors(shap_summary)

    # 6. Persist artifacts
    ensure_dir(cfg.model.artifact_dir)
    artifact = {
        "model": best_model,
        "model_name": best_name,
        "feature_names": feature_names,
        "threshold": cfg.grid.hotspot_threshold,
        "grid_size_meters": cfg.grid.size_meters,
    }
    joblib.dump(artifact, cfg.model.best_model_path)

    # Save all models for comparison reload
    for name, model in trained.items():
        joblib.dump(
            {"model": model, "model_name": name, "feature_names": feature_names},
            Path(cfg.model.artifact_dir) / f"{name}.joblib",
        )

    metrics_payload = {
        "run_id": run_id,
        "best_model": best_name,
        "best_score": best_score,
        "metric": cfg.training.metric,
        "leaderboard": board.to_dict(orient="records"),
        "models": {
            k: {
                "accuracy": v.get("accuracy"),
                "precision": v.get("precision"),
                "recall": v.get("recall"),
                "f1_score": v.get("f1_score"),
                "roc_auc": v.get("roc_auc"),
                "pr_auc": v.get("pr_auc"),
                "confusion_matrix": v.get("confusion_matrix"),
                "feature_importance": v.get("feature_importance"),
                "permutation_importance": v.get("permutation_importance"),
                "roc_curve": v.get("roc_curve"),
                "pr_curve": v.get("pr_curve"),
                "calibration_curve": v.get("calibration_curve"),
                "learning_curve": v.get("learning_curve"),
                "best_params": v.get("best_params"),
                "training_time_seconds": v.get("training_time_seconds"),
                "best_cv_score": v.get("best_cv_score"),
            }
            for k, v in all_metrics.items()
        },
        "shap_global": global_factors,
        "n_samples": int(len(X)),
        "n_features": int(len(feature_names)),
        "hotspot_rate": float(y.mean()),
    }
    save_json(metrics_payload, cfg.model.metrics_path)
    save_json({"features": feature_names}, cfg.model.feature_names_path)

    finished = datetime.utcnow()

    # 7. Persist to DB
    try:
        with session_scope() as session:
            session.add(
                TrainingHistory(
                    run_id=run_id,
                    status="completed",
                    n_samples=len(X),
                    n_features=len(feature_names),
                    best_model=best_name,
                    best_score=best_score,
                    metrics_summary={
                        "leaderboard": board.to_dict(orient="records"),
                    },
                    config_snapshot={
                        "grid_size": cfg.grid.size_meters,
                        "threshold": cfg.grid.hotspot_threshold,
                        "search": hyperparameter_search
                        or cfg.training.hyperparameter_search,
                    },
                    started_at=started,
                    finished_at=finished,
                )
            )
            for name, m in all_metrics.items():
                session.add(
                    ModelMetric(
                        model_name=name,
                        accuracy=m.get("accuracy"),
                        precision=m.get("precision"),
                        recall=m.get("recall"),
                        f1_score=m.get("f1_score"),
                        roc_auc=m.get("roc_auc"),
                        pr_auc=m.get("pr_auc"),
                        best_params=m.get("best_params"),
                        training_time_seconds=m.get("training_time_seconds"),
                        is_best=(name == best_name),
                    )
                )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not persist training history to DB: %s", exc)

    # Invalidate predictor cache
    from backend.ml import predictor as pred_mod

    pred_mod._predictor = None

    logger.info(
        "=== Training run %s complete | best=%s score=%.4f ===",
        run_id,
        best_name,
        best_score,
    )
    return {
        "run_id": run_id,
        "status": "completed",
        "best_model": best_name,
        "best_score": best_score,
        "metrics": metrics_payload,
        "message": f"Training complete. Best model: {best_name} ({cfg.training.metric}={best_score:.4f})",
    }


def _ensure_binary_target(features: pd.DataFrame, threshold: int) -> pd.DataFrame:
    """Relabel hotspots using a percentile cut when the configured threshold is too strict/loose."""
    out = features.copy()
    base = out["next_week_crimes"] if "next_week_crimes" in out.columns else out["crime_count"]
    # Target ~20% hotspot rate for stable classical ML demos
    cut = float(base.quantile(0.80))
    if cut <= 0:
        cut = max(float(base.median()), 1.0)
    out["hotspot"] = (base >= cut).astype(int)
    if out["hotspot"].nunique() < 2:
        # Force top 20% as positive class by rank
        n_pos = max(1, int(0.2 * len(out)))
        ranked = base.rank(method="first", ascending=False)
        out["hotspot"] = (ranked <= n_pos).astype(int)
    logger.info(
        "Adaptive hotspot cut=%.2f (was threshold=%s) → rate=%.2f%%",
        cut,
        threshold,
        100 * out["hotspot"].mean(),
    )
    return out
