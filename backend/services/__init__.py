"""Business service layer."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from backend.config import get_config
from backend.database.models import PredictionRecord
from backend.database.session import session_scope
from backend.ml.cleaner import clean_crimes
from backend.ml.data_loader import load_raw_crimes
from backend.ml.feature_engineering import add_spatial_features, add_time_features
from backend.ml.hotspot_generator import current_hotspots
from backend.ml.pipeline import run_training_pipeline
from backend.ml.predictor import get_predictor
from backend.utils.helpers import ensure_dir, load_json, save_json
from backend.utils.logging_utils import get_logger

logger = get_logger(__name__)

_crimes_cache: Optional[pd.DataFrame] = None


def get_crimes_df(force_reload: bool = False) -> pd.DataFrame:
    """Load and cache cleaned crimes dataframe."""
    global _crimes_cache
    if _crimes_cache is not None and not force_reload:
        return _crimes_cache
    cfg = get_config()
    processed = Path(cfg.data.processed_path) / "cleaned_crimes.csv"
    try:
        if processed.exists():
            df = pd.read_csv(processed, parse_dates=["Date"], low_memory=False)
        else:
            df = clean_crimes(load_raw_crimes())
            ensure_dir(cfg.data.processed_path)
            df.to_csv(processed, index=False)
        if "grid_id" not in df.columns:
            df = add_spatial_features(df)
        if "hour" not in df.columns:
            df = add_time_features(df)
        _crimes_cache = df
        return df
    except FileNotFoundError:
        logger.warning("No crime data available")
        return pd.DataFrame()


class TrainingService:
    @staticmethod
    def train(**kwargs: Any) -> Dict[str, Any]:
        return run_training_pipeline(**kwargs)


class PredictionService:
    @staticmethod
    def predict(payload: Dict[str, Any], persist: bool = True) -> Dict[str, Any]:
        predictor = get_predictor()
        result = predictor.predict(payload)
        if persist:
            try:
                with session_scope() as session:
                    session.add(
                        PredictionRecord(
                            grid_id=result["grid_id"],
                            latitude=result["latitude"],
                            longitude=result["longitude"],
                            community_area=payload.get("community_area"),
                            district=payload.get("district"),
                            prediction_date=result["prediction_date"]
                            if isinstance(result["prediction_date"], datetime)
                            else datetime.utcnow(),
                            probability=result["probability"],
                            risk_level=result["risk_level"],
                            is_hotspot=result["is_hotspot"],
                            explanation=result["explanation"],
                            recommendations=result["recommendations"],
                            model_name=result["model_name"],
                        )
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to persist prediction: %s", exc)
        return result


class ModelService:
    @staticmethod
    def list_models() -> Dict[str, Any]:
        cfg = get_config()
        metrics = load_json(cfg.model.metrics_path, default={})
        models_data = metrics.get("models", {})
        items = []
        for name, m in models_data.items():
            items.append(
                {
                    "name": name,
                    "is_best": name == metrics.get("best_model"),
                    "metrics": {
                        "accuracy": m.get("accuracy", 0),
                        "precision": m.get("precision", 0),
                        "recall": m.get("recall", 0),
                        "f1_score": m.get("f1_score", 0),
                        "roc_auc": m.get("roc_auc", 0),
                        "pr_auc": m.get("pr_auc", 0),
                    },
                    "best_params": m.get("best_params") or {},
                    "training_time_seconds": m.get("training_time_seconds"),
                }
            )
        items.sort(key=lambda x: x["metrics"].get("roc_auc", 0), reverse=True)
        return {"models": items, "best_model": metrics.get("best_model")}

    @staticmethod
    def get_metrics() -> Dict[str, Any]:
        cfg = get_config()
        return load_json(cfg.model.metrics_path, default={})

    @staticmethod
    def feature_importance() -> Dict[str, Any]:
        metrics = ModelService.get_metrics()
        best = metrics.get("best_model")
        if not best:
            return {"model_name": "none", "features": []}
        imp = metrics.get("models", {}).get(best, {}).get("feature_importance", {})
        features = [
            {"feature": k, "importance": v}
            for k, v in sorted(imp.items(), key=lambda t: t[1], reverse=True)
        ]
        return {"model_name": best, "features": features}


class HotspotService:
    @staticmethod
    def list_hotspots(
        threshold: Optional[float] = None,
        limit: int = 100,
    ) -> Dict[str, Any]:
        cfg = get_config()
        df = get_crimes_df()
        if df.empty:
            return {"count": 0, "threshold": threshold or 0.5, "hotspots": []}

        thr_count = cfg.grid.hotspot_threshold
        hot = current_hotspots(df, lookback_days=7, threshold=thr_count)
        predictor = get_predictor()

        items = []
        for _, row in hot.head(limit).iterrows():
            pred = predictor.predict(
                {
                    "latitude": float(row["latitude"]),
                    "longitude": float(row["longitude"]),
                    "crimes_last_week": float(row["crime_count"]),
                    "crime_density": float(row["crime_count"]),
                }
            )
            if threshold and pred["probability"] < threshold:
                continue
            items.append(
                {
                    "grid_id": row["grid_id"],
                    "latitude": float(row["latitude"]),
                    "longitude": float(row["longitude"]),
                    "probability": pred["probability"],
                    "risk_level": pred["risk_level"],
                    "crime_count": int(row["crime_count"]),
                }
            )
        items.sort(key=lambda x: x["probability"], reverse=True)
        return {
            "count": len(items),
            "threshold": threshold or 0.5,
            "hotspots": items,
        }


class CrimeService:
    @staticmethod
    def list_crimes(
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        primary_type: Optional[str] = None,
        district: Optional[int] = None,
        community_area: Optional[int] = None,
        limit: int = 100,
    ) -> Dict[str, Any]:
        df = get_crimes_df()
        if df.empty:
            return {"count": 0, "crimes": []}

        filtered = df
        if start_date is not None:
            filtered = filtered[filtered["Date"] >= pd.Timestamp(start_date)]
        if end_date is not None:
            filtered = filtered[filtered["Date"] <= pd.Timestamp(end_date)]
        if primary_type:
            filtered = filtered[
                filtered["Primary Type"].str.upper() == primary_type.upper()
            ]
        if district is not None:
            filtered = filtered[filtered["District"] == district]
        if community_area is not None:
            filtered = filtered[filtered["Community Area"] == community_area]

        filtered = filtered.sort_values("Date", ascending=False).head(limit)
        crimes = []
        for _, r in filtered.iterrows():
            crimes.append(
                {
                    "case_number": r.get("Case Number"),
                    "date": r.get("Date"),
                    "primary_type": r.get("Primary Type"),
                    "description": r.get("Description"),
                    "location_description": r.get("Location Description"),
                    "arrest": bool(r.get("Arrest")),
                    "domestic": bool(r.get("Domestic")),
                    "beat": int(r["Beat"]) if pd.notna(r.get("Beat")) else None,
                    "district": int(r["District"]) if pd.notna(r.get("District")) else None,
                    "ward": int(r["Ward"]) if pd.notna(r.get("Ward")) else None,
                    "community_area": int(r["Community Area"])
                    if pd.notna(r.get("Community Area"))
                    else None,
                    "latitude": float(r["Latitude"]) if pd.notna(r.get("Latitude")) else None,
                    "longitude": float(r["Longitude"]) if pd.notna(r.get("Longitude")) else None,
                    "year": int(r["Year"]) if pd.notna(r.get("Year")) else None,
                }
            )
        return {"count": len(crimes), "crimes": crimes}


class StatisticsService:
    @staticmethod
    def compute() -> Dict[str, Any]:
        df = get_crimes_df()
        if df.empty:
            return {
                "total_crimes": 0,
                "hotspots": 0,
                "safest_area": None,
                "most_dangerous_area": None,
                "average_daily_crimes": 0.0,
                "crime_growth": 0.0,
                "arrest_rate": 0.0,
                "domestic_crime_pct": 0.0,
                "top_crime_types": {},
                "by_district": {},
                "by_hour": {},
            }

        total = len(df)
        days = max((df["Date"].max() - df["Date"].min()).days, 1)
        avg_daily = total / days

        # Growth: last 30d vs previous 30d
        max_d = df["Date"].max()
        last = df[df["Date"] >= max_d - pd.Timedelta(days=30)]
        prev = df[
            (df["Date"] >= max_d - pd.Timedelta(days=60))
            & (df["Date"] < max_d - pd.Timedelta(days=30))
        ]
        growth = (
            (len(last) - len(prev)) / max(len(prev), 1) * 100
        )

        area_counts = df.groupby("Community Area").size()
        safest = str(int(area_counts.idxmin())) if len(area_counts) else None
        dangerous = str(int(area_counts.idxmax())) if len(area_counts) else None

        hot = current_hotspots(df) if "grid_id" in df.columns or True else pd.DataFrame()

        top_types = df["Primary Type"].value_counts().head(10).to_dict()
        by_district = (
            df.groupby("District").size().sort_values(ascending=False).head(15).to_dict()
        )
        by_hour = (
            df["hour"].value_counts().sort_index().to_dict()
            if "hour" in df.columns
            else {}
        )

        return {
            "total_crimes": int(total),
            "hotspots": int(len(hot)),
            "safest_area": f"Community Area {safest}" if safest else None,
            "most_dangerous_area": f"Community Area {dangerous}" if dangerous else None,
            "average_daily_crimes": round(float(avg_daily), 2),
            "crime_growth": round(float(growth), 2),
            "arrest_rate": round(float(df["Arrest"].mean() * 100), 2),
            "domestic_crime_pct": round(float(df["Domestic"].mean() * 100), 2),
            "top_crime_types": {str(k): int(v) for k, v in top_types.items()},
            "by_district": {str(k): int(v) for k, v in by_district.items()},
            "by_hour": {str(k): int(v) for k, v in by_hour.items()},
        }


class ExportService:
    @staticmethod
    def export_predictions(fmt: str = "csv") -> Dict[str, Any]:
        cfg = get_config()
        out_dir = ensure_dir(Path(cfg.data.processed_path) / "exports")
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        path = out_dir / f"predictions_{ts}.{fmt}"

        rows = []
        try:
            with session_scope() as session:
                records = session.query(PredictionRecord).order_by(
                    PredictionRecord.created_at.desc()
                ).limit(5000).all()
                for r in records:
                    rows.append(
                        {
                            "grid_id": r.grid_id,
                            "latitude": r.latitude,
                            "longitude": r.longitude,
                            "probability": r.probability,
                            "risk_level": r.risk_level,
                            "is_hotspot": r.is_hotspot,
                            "model_name": r.model_name,
                            "prediction_date": r.prediction_date,
                        }
                    )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Export from DB failed: %s", exc)

        if not rows:
            # Export current hotspots as proxy
            hot = HotspotService.list_hotspots(limit=500)
            rows = hot["hotspots"]

        df = pd.DataFrame(rows)
        if fmt == "json":
            df.to_json(path, orient="records", indent=2)
        else:
            df.to_csv(path, index=False)
        return {
            "format": fmt,
            "path": str(path),
            "rows": len(df),
            "message": f"Exported {len(df)} rows to {path}",
        }


class ConfigService:
    @staticmethod
    def get() -> Dict[str, Any]:
        cfg = get_config()
        return {
            "grid_size_meters": cfg.grid.size_meters,
            "hotspot_threshold": cfg.grid.hotspot_threshold,
            "prediction_window_days": cfg.grid.prediction_window_days,
            "map_style": cfg.frontend.map_style,
            "metric": cfg.training.metric,
            "random_seed": cfg.training.random_seed,
        }

    @staticmethod
    def update(payload: Dict[str, Any]) -> Dict[str, Any]:
        cfg = get_config()
        if payload.get("grid_size_meters"):
            cfg.grid.size_meters = payload["grid_size_meters"]
        if payload.get("hotspot_threshold"):
            cfg.grid.hotspot_threshold = payload["hotspot_threshold"]
        if payload.get("prediction_window_days"):
            cfg.grid.prediction_window_days = payload["prediction_window_days"]
        if payload.get("map_style"):
            cfg.frontend.map_style = payload["map_style"]
        # Persist overrides
        overrides_path = Path(cfg.data.processed_path) / "runtime_config.json"
        ensure_dir(overrides_path.parent)
        save_json(ConfigService.get(), overrides_path)
        return ConfigService.get()
