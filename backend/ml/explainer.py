"""SHAP-based explainable AI helpers."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.utils.logging_utils import get_logger

logger = get_logger(__name__)

FEATURE_LABELS: Dict[str, str] = {
    "crimes_last_week": "High crimes last week",
    "crimes_last_2w": "Crimes two weeks ago",
    "crimes_last_4w": "Crimes four weeks ago",
    "rolling_mean_4w": "4-week moving average",
    "rolling_sum_4w": "4-week rolling crime count",
    "crime_growth_rate": "Crime growth rate",
    "prev_hotspot": "Historical hotspot",
    "prev_week_rank": "Previous week rank",
    "area_crime_trend": "Area crime trend",
    "prev_arrest_rate": "Historical arrest rate",
    "prev_domestic_ratio": "Domestic crime ratio",
    "prev_violent_ratio": "Violent crime ratio",
    "prev_crime_density": "Previous crime density",
    "crime_diversity_index": "Crime diversity index",
    "crime_frequency_index": "Crime frequency index",
    "crime_density": "Crime density",
    "arrest_rate": "Arrest rate",
    "domestic_ratio": "Domestic crime share",
    "violent_ratio": "Violent crime share",
    "property_ratio": "Property crime share",
    "weekend_ratio": "Weekend crime share",
    "night_ratio": "Night-time crime share",
    "unique_types": "Unique crime categories",
    "avg_hour": "Average crime hour",
    "dist_to_center_m": "Distance from city centre",
    "grid_row": "Grid row",
    "grid_col": "Grid column",
    "community_area": "Community area",
    "district": "Police district",
    "ward": "Ward",
    "beat": "Beat",
    "latitude": "Latitude",
    "longitude": "Longitude",
    "week_month": "Month",
    "week_quarter": "Quarter",
    "week_number": "Week number",
}


def human_label(feature: str) -> str:
    return FEATURE_LABELS.get(feature, feature.replace("_", " ").title())


def _unwrap_estimator(model: Any) -> Any:
    if hasattr(model, "named_steps"):
        return model.named_steps.get("clf", model)
    return model


def compute_shap_values(
    model: Any,
    X: pd.DataFrame,
    max_samples: int = 500,
) -> Dict[str, Any]:
    """
    Compute SHAP values for a trained model.

    Falls back to feature-importance-weighted contributions if SHAP fails.
    """
    try:
        import shap
    except ImportError:
        logger.warning("SHAP not installed – using fallback explanations")
        return _fallback_explanation(model, X)

    sample = X.sample(n=min(max_samples, len(X)), random_state=42) if len(X) else X
    estimator = _unwrap_estimator(model)

    try:
        # Tree models
        if type(estimator).__name__ in {
            "RandomForestClassifier",
            "ExtraTreesClassifier",
            "GradientBoostingClassifier",
            "DecisionTreeClassifier",
            "XGBClassifier",
            "LGBMClassifier",
            "CatBoostClassifier",
        }:
            explainer = shap.TreeExplainer(estimator)
            # If pipeline has scaler, transform first
            Xs = sample
            if hasattr(model, "named_steps") and "scaler" in model.named_steps:
                Xs = pd.DataFrame(
                    model.named_steps["scaler"].transform(sample),
                    columns=sample.columns,
                    index=sample.index,
                )
            shap_values = explainer.shap_values(Xs)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
            base_value = explainer.expected_value
            if isinstance(base_value, (list, np.ndarray)):
                base_value = float(np.asarray(base_value).ravel()[-1])
            mean_abs = np.abs(shap_values).mean(axis=0)
            return {
                "base_value": float(base_value),
                "mean_abs_shap": {
                    f: float(v) for f, v in zip(sample.columns, mean_abs)
                },
                "sample_shap": {
                    f: float(shap_values[0][i]) for i, f in enumerate(sample.columns)
                },
                "feature_names": list(sample.columns),
            }

        # Kernel / linear fallback for logistic regression etc.
        background = shap.sample(sample, min(50, len(sample)))
        predict_fn = model.predict_proba

        def _prob(data):
            return predict_fn(pd.DataFrame(data, columns=sample.columns))[:, 1]

        explainer = shap.KernelExplainer(_prob, background)
        sv = explainer.shap_values(sample.iloc[:20], nsamples=100)
        mean_abs = np.abs(sv).mean(axis=0)
        return {
            "base_value": float(explainer.expected_value),
            "mean_abs_shap": {f: float(v) for f, v in zip(sample.columns, mean_abs)},
            "sample_shap": {
                f: float(sv[0][i]) for i, f in enumerate(sample.columns)
            },
            "feature_names": list(sample.columns),
        }
    except Exception as exc:  # noqa: BLE001
        logger.warning("SHAP computation failed (%s) – using fallback", exc)
        return _fallback_explanation(model, X)


def explain_instance(
    model: Any,
    instance: pd.DataFrame,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Explain a single prediction with top contributing factors."""
    shap_data = compute_shap_values(model, instance, max_samples=1)
    sample_shap = shap_data.get("sample_shap", {})
    ranked = sorted(sample_shap.items(), key=lambda t: abs(t[1]), reverse=True)[:top_k]

    factors = []
    for feat, val in ranked:
        factors.append(
            {
                "feature": feat,
                "contribution": float(val),
                "direction": "increases_risk" if val > 0 else "decreases_risk",
                "human_label": human_label(feat),
            }
        )

    return {
        "base_value": shap_data.get("base_value", 0.0),
        "shap_values": sample_shap,
        "top_factors": factors,
    }


def _fallback_explanation(model: Any, X: pd.DataFrame) -> Dict[str, Any]:
    """Importance-weighted pseudo-explanation when SHAP is unavailable."""
    from backend.ml.evaluator import extract_feature_importance

    imp = extract_feature_importance(model, list(X.columns))
    if not imp:
        imp = {c: 1.0 / len(X.columns) for c in X.columns}

    row = X.iloc[0]
    # Signed contribution ~ importance * z-score direction
    means = X.mean()
    stds = X.std().replace(0, 1)
    sample_shap = {}
    for f, w in imp.items():
        z = float((row[f] - means[f]) / stds[f]) if f in row.index else 0.0
        sample_shap[f] = float(w * z)

    mean_abs = {f: abs(v) for f, v in sample_shap.items()}
    return {
        "base_value": 0.5,
        "mean_abs_shap": mean_abs,
        "sample_shap": sample_shap,
        "feature_names": list(X.columns),
    }


def top_global_factors(shap_summary: Dict[str, Any], top_k: int = 15) -> List[Dict[str, Any]]:
    """Rank global mean |SHAP| values."""
    mean_abs = shap_summary.get("mean_abs_shap", {})
    ranked = sorted(mean_abs.items(), key=lambda t: t[1], reverse=True)[:top_k]
    return [
        {"feature": f, "importance": v, "human_label": human_label(f)}
        for f, v in ranked
    ]
