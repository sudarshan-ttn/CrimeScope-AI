"""Prediction service for hotspot probability."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from backend.config import get_config
from backend.ml.explainer import explain_instance
from backend.ml.feature_engineering import FEATURE_COLUMNS
from backend.utils.geo_utils import latlon_to_grid
from backend.utils.helpers import recommendations_for_probability, risk_level_from_probability
from backend.utils.logging_utils import get_logger

logger = get_logger(__name__)


class HotspotPredictor:
    """Load persisted model and score hotspot probability."""

    def __init__(self) -> None:
        self.model = None
        self.feature_names: List[str] = []
        self.model_name: str = "unknown"
        self.metrics: Dict[str, Any] = {}
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded and self.model is not None

    def load(self) -> bool:
        cfg = get_config()
        model_path = Path(cfg.model.best_model_path)
        features_path = Path(cfg.model.feature_names_path)
        metrics_path = Path(cfg.model.metrics_path)

        if not model_path.exists():
            logger.warning("No trained model found at %s", model_path)
            self._loaded = False
            return False

        artifact = joblib.load(model_path)
        if isinstance(artifact, dict):
            self.model = artifact.get("model")
            self.model_name = artifact.get("model_name", "best_model")
            self.feature_names = artifact.get("feature_names", FEATURE_COLUMNS)
        else:
            self.model = artifact
            self.model_name = "best_model"
            self.feature_names = FEATURE_COLUMNS

        if features_path.exists():
            import json

            with features_path.open() as fh:
                data = json.load(fh)
                self.feature_names = data.get("features", self.feature_names)

        if metrics_path.exists():
            import json

            with metrics_path.open() as fh:
                self.metrics = json.load(fh)

        self._loaded = True
        logger.info("Loaded model '%s' with %s features", self.model_name, len(self.feature_names))
        return True

    def _build_feature_row(self, payload: Dict[str, Any]) -> pd.DataFrame:
        cfg = get_config()
        bounds = cfg.data.bounds
        lat = float(payload["latitude"])
        lon = float(payload["longitude"])
        row_i, col_i, grid_id = latlon_to_grid(
            lat,
            lon,
            bounds["lat_min"],
            bounds["lon_min"],
            float(cfg.grid.size_meters),
        )

        center = cfg.data.chicago_center
        from backend.utils.geo_utils import haversine_meters

        dist = haversine_meters(lat, lon, center["lat"], center["lon"])
        dt = payload.get("date") or datetime.utcnow()
        if isinstance(dt, str):
            dt = pd.to_datetime(dt)
        if pd.isna(dt):
            dt = datetime.utcnow()
        if hasattr(dt, "to_pydatetime"):
            dt = dt.to_pydatetime()

        hour_val = payload.get("hour")
        if hour_val is None:
            hour_val = getattr(dt, "hour", 12)

        defaults = {
            "crimes_last_week": payload.get("crimes_last_week", 5.0),
            "crimes_last_2w": float(payload.get("crimes_last_week", 5.0) or 5.0) * 0.9,
            "crimes_last_4w": float(payload.get("crimes_last_week", 5.0) or 5.0) * 0.85,
            "rolling_mean_4w": float(payload.get("crimes_last_week", 5.0) or 5.0),
            "rolling_sum_4w": float(payload.get("crimes_last_week", 5.0) or 5.0) * 4,
            "crime_growth_rate": 0.05,
            "prev_hotspot": 1.0 if float(payload.get("crimes_last_week") or 5) >= cfg.grid.hotspot_threshold else 0.0,
            "prev_week_rank": 0.5,
            "area_crime_trend": 0.1,
            "prev_arrest_rate": float(payload.get("arrest_rate") or 0.2),
            "prev_domestic_ratio": float(payload.get("domestic_ratio") or 0.15),
            "prev_violent_ratio": float(payload.get("violent_ratio") or 0.25),
            "prev_crime_density": float(
                payload.get("crime_density") or payload.get("crimes_last_week") or 5.0
            ),
            "crime_diversity_index": 0.4,
            "crime_frequency_index": 1.0,
            "crime_density": float(
                payload.get("crime_density") or payload.get("crimes_last_week") or 5.0
            ),
            "arrest_rate": float(payload.get("arrest_rate") or 0.2),
            "domestic_ratio": float(payload.get("domestic_ratio") or 0.15),
            "violent_ratio": float(payload.get("violent_ratio") or 0.25),
            "property_ratio": 0.4,
            "weekend_ratio": 0.3,
            "night_ratio": 0.35,
            "unique_types": 4.0,
            "avg_hour": float(hour_val),
            "dist_to_center_m": dist,
            "grid_row": float(row_i),
            "grid_col": float(col_i),
            "community_area": float(payload.get("community_area") if payload.get("community_area") is not None else -1),
            "district": float(payload.get("district") if payload.get("district") is not None else -1),
            "ward": -1.0,
            "beat": -1.0,
            "latitude": lat,
            "longitude": lon,
            "week_month": float(dt.month),
            "week_quarter": float((dt.month - 1) // 3 + 1),
            "week_number": float(dt.isocalendar()[1]),
        }

        # Allow explicit feature overrides
        for k in FEATURE_COLUMNS:
            if k in payload and payload[k] is not None:
                defaults[k] = float(payload[k])

        row = {f: defaults.get(f, 0.0) for f in self.feature_names}
        frame = pd.DataFrame([row])
        frame = frame.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        frame.attrs["grid_id"] = grid_id
        return frame

    def predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self.is_loaded:
            loaded = self.load()
            if not loaded:
                return self._heuristic_predict(payload)

        X = self._build_feature_row(payload)
        grid_id = X.attrs.get("grid_id", "unknown")

        if hasattr(self.model, "predict_proba"):
            prob = float(self.model.predict_proba(X)[0, 1])
        else:
            prob = float(self.model.predict(X)[0])

        risk = risk_level_from_probability(prob)
        explanation = explain_instance(self.model, X, top_k=5)
        confidence = float(min(0.99, abs(prob - 0.5) * 2))

        return {
            "grid_id": grid_id,
            "latitude": float(payload["latitude"]),
            "longitude": float(payload["longitude"]),
            "probability": prob,
            "confidence": confidence,
            "risk_level": risk["label"],
            "risk_color": risk["color"],
            "is_hotspot": prob >= 0.5,
            "model_name": self.model_name,
            "explanation": explanation["top_factors"],
            "recommendations": recommendations_for_probability(prob),
            "prediction_date": payload.get("date") or datetime.utcnow(),
            "shap": explanation,
        }

    def _heuristic_predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Fallback scoring when no model artifact exists."""
        cfg = get_config()
        crimes = float(payload.get("crimes_last_week") or 5)
        density = float(payload.get("crime_density") or crimes)
        violent = float(payload.get("violent_ratio") or 0.25)
        arrest = float(payload.get("arrest_rate") or 0.2)
        score = (
            0.35 * min(crimes / max(cfg.grid.hotspot_threshold, 1), 2.0) / 2.0
            + 0.25 * min(density / 15.0, 1.0)
            + 0.25 * violent
            + 0.15 * (1.0 - arrest)
        )
        prob = float(np.clip(score, 0.05, 0.95))
        risk = risk_level_from_probability(prob)
        bounds = cfg.data.bounds
        _, _, grid_id = latlon_to_grid(
            float(payload["latitude"]),
            float(payload["longitude"]),
            bounds["lat_min"],
            bounds["lon_min"],
            float(cfg.grid.size_meters),
        )
        factors = [
            {
                "feature": "crimes_last_week",
                "contribution": crimes / 20.0,
                "direction": "increases_risk",
                "human_label": "High crimes last week",
            },
            {
                "feature": "violent_ratio",
                "contribution": violent,
                "direction": "increases_risk",
                "human_label": "Violent crime share",
            },
            {
                "feature": "arrest_rate",
                "contribution": -(1 - arrest),
                "direction": "decreases_risk" if arrest > 0.3 else "increases_risk",
                "human_label": "Historical arrest rate",
            },
        ]
        return {
            "grid_id": grid_id,
            "latitude": float(payload["latitude"]),
            "longitude": float(payload["longitude"]),
            "probability": prob,
            "confidence": float(min(0.99, abs(prob - 0.5) * 2)),
            "risk_level": risk["label"],
            "risk_color": risk["color"],
            "is_hotspot": prob >= 0.5,
            "model_name": "heuristic_fallback",
            "explanation": factors,
            "recommendations": recommendations_for_probability(prob),
            "prediction_date": payload.get("date") or datetime.utcnow(),
            "shap": {"base_value": 0.5, "shap_values": {}, "top_factors": factors},
        }


# Singleton
_predictor: Optional[HotspotPredictor] = None


def get_predictor() -> HotspotPredictor:
    global _predictor
    if _predictor is None:
        _predictor = HotspotPredictor()
        _predictor.load()
    return _predictor
