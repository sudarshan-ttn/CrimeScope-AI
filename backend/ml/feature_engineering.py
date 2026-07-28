"""Feature engineering for crime hotspot prediction."""

from __future__ import annotations

from typing import List, Optional, Tuple

import holidays
import numpy as np
import pandas as pd

from backend.config import get_config
from backend.utils.constants import PROPERTY_CRIMES, SEASON_MAP, VIOLENT_CRIMES
from backend.utils.geo_utils import assign_grid_ids, haversine_vectorized
from backend.utils.logging_utils import get_logger

logger = get_logger(__name__)


def add_time_features(df: pd.DataFrame, date_col: str = "Date") -> pd.DataFrame:
    """Add calendar and time-of-day features."""
    out = df.copy()
    dt = out[date_col]
    out["hour"] = dt.dt.hour
    out["minute"] = dt.dt.minute
    out["day"] = dt.dt.day
    out["day_of_week"] = dt.dt.dayofweek
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["month"] = dt.dt.month
    out["quarter"] = dt.dt.quarter
    out["season"] = out["month"].map(SEASON_MAP)
    out["week_number"] = dt.dt.isocalendar().week.astype(int)
    out["year"] = dt.dt.year

    us_holidays = holidays.country_holidays("US", years=range(2001, 2031))
    out["is_holiday"] = dt.dt.date.map(lambda d: int(d in us_holidays))
    out["is_working_day"] = (
        (out["is_weekend"] == 0) & (out["is_holiday"] == 0)
    ).astype(int)

    out["is_night"] = ((out["hour"] >= 22) | (out["hour"] < 5)).astype(int)
    out["is_morning"] = ((out["hour"] >= 5) & (out["hour"] < 12)).astype(int)
    out["is_afternoon"] = ((out["hour"] >= 12) & (out["hour"] < 17)).astype(int)
    out["is_evening"] = ((out["hour"] >= 17) & (out["hour"] < 22)).astype(int)
    out["is_rush_hour"] = (
        ((out["hour"] >= 7) & (out["hour"] <= 9))
        | ((out["hour"] >= 16) & (out["hour"] <= 19))
    ).astype(int)
    return out


def add_spatial_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add distance-to-centre and grid identifiers."""
    cfg = get_config()
    center = cfg.data.chicago_center
    bounds = cfg.data.bounds
    out = assign_grid_ids(
        df,
        lat_min=bounds["lat_min"],
        lon_min=bounds["lon_min"],
        grid_size_m=float(cfg.grid.size_meters),
    )
    out["dist_to_center_m"] = haversine_vectorized(
        out["Latitude"].values,
        out["Longitude"].values,
        center["lat"],
        center["lon"],
    )
    return out


def add_crime_type_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Flag violent / property crimes."""
    out = df.copy()
    out["is_violent"] = out["Primary Type"].isin(VIOLENT_CRIMES).astype(int)
    out["is_property"] = out["Primary Type"].isin(PROPERTY_CRIMES).astype(int)
    return out


def build_weekly_grid_features(
    crimes: pd.DataFrame,
    hotspot_threshold: Optional[int] = None,
) -> pd.DataFrame:
    """
    Aggregate crimes into grid × week panels and engineer rich features.

    Target: hotspot = 1 if crimes in the *next* week exceed threshold.
    """
    cfg = get_config()
    threshold = hotspot_threshold or cfg.grid.hotspot_threshold
    logger.info("Building weekly grid features (threshold=%s)…", threshold)

    df = crimes.copy()
    if "grid_id" not in df.columns:
        df = add_spatial_features(df)
    if "hour" not in df.columns:
        df = add_time_features(df)
    if "is_violent" not in df.columns:
        df = add_crime_type_flags(df)

    df["week_start"] = df["Date"].dt.to_period("W-MON").dt.start_time

    # Base aggregation
    agg = (
        df.groupby(["grid_id", "week_start"], as_index=False)
        .agg(
            crime_count=("Case Number", "count"),
            arrest_count=("Arrest", "sum"),
            domestic_count=("Domestic", "sum"),
            violent_count=("is_violent", "sum"),
            property_count=("is_property", "sum"),
            unique_types=("Primary Type", "nunique"),
            most_common_crime=("Primary Type", lambda s: s.mode().iloc[0] if len(s) else "UNKNOWN"),
            avg_hour=("hour", "mean"),
            weekend_crimes=("is_weekend", "sum"),
            night_crimes=("is_night", "sum"),
            latitude=("Latitude", "mean"),
            longitude=("Longitude", "mean"),
            community_area=("Community Area", "median"),
            district=("District", "median"),
            ward=("Ward", "median"),
            beat=("Beat", "median"),
            dist_to_center_m=("dist_to_center_m", "mean"),
            grid_row=("grid_row", "first"),
            grid_col=("grid_col", "first"),
        )
    )

    agg = agg.sort_values(["grid_id", "week_start"]).reset_index(drop=True)

    # Historical / rolling features within each grid
    g = agg.groupby("grid_id", group_keys=False)

    agg["crimes_last_week"] = g["crime_count"].shift(1)
    agg["crimes_last_2w"] = g["crime_count"].shift(2)
    agg["crimes_last_4w"] = g["crime_count"].shift(4)
    agg["rolling_mean_4w"] = g["crime_count"].transform(
        lambda s: s.shift(1).rolling(4, min_periods=1).mean()
    )
    agg["rolling_sum_4w"] = g["crime_count"].transform(
        lambda s: s.shift(1).rolling(4, min_periods=1).sum()
    )
    agg["crime_growth_rate"] = (
        (agg["crimes_last_week"] - agg["crimes_last_2w"])
        / (agg["crimes_last_2w"] + 1)
    )
    agg["prev_hotspot"] = (agg["crimes_last_week"] >= threshold).astype(float)
    agg["prev_week_rank"] = g["crimes_last_week"].rank(method="average", pct=True)
    agg["area_crime_trend"] = g["crime_count"].transform(
        lambda s: s.shift(1).rolling(4, min_periods=2).apply(
            lambda x: np.polyfit(np.arange(len(x)), x, 1)[0] if len(x) >= 2 else 0.0,
            raw=True,
        )
    )

    # Ratios
    agg["arrest_rate"] = agg["arrest_count"] / (agg["crime_count"] + 1e-6)
    agg["domestic_ratio"] = agg["domestic_count"] / (agg["crime_count"] + 1e-6)
    agg["violent_ratio"] = agg["violent_count"] / (agg["crime_count"] + 1e-6)
    agg["property_ratio"] = agg["property_count"] / (agg["crime_count"] + 1e-6)
    agg["weekend_ratio"] = agg["weekend_crimes"] / (agg["crime_count"] + 1e-6)
    agg["night_ratio"] = agg["night_crimes"] / (agg["crime_count"] + 1e-6)

    # Diversity / frequency indices
    agg["crime_diversity_index"] = agg["unique_types"] / (agg["crime_count"] + 1e-6)
    city_mean = agg["crime_count"].mean()
    agg["crime_frequency_index"] = agg["crime_count"] / (city_mean + 1e-6)
    agg["crime_density"] = agg["crime_count"]  # per grid-week; grid size fixed

    # Lagged ratios
    for col in ("arrest_rate", "domestic_ratio", "violent_ratio", "crime_density"):
        agg[f"prev_{col}"] = g[col].shift(1)

    # Target: hotspot next week
    agg["next_week_crimes"] = g["crime_count"].shift(-1)
    agg["hotspot"] = (agg["next_week_crimes"] >= threshold).astype(int)

    # Time features for week
    agg["week_month"] = agg["week_start"].dt.month
    agg["week_quarter"] = agg["week_start"].dt.quarter
    agg["week_number"] = agg["week_start"].dt.isocalendar().week.astype(int)
    agg["week_year"] = agg["week_start"].dt.year

    # Drop rows without history or future label
    feature_df = agg.dropna(subset=["crimes_last_week", "hotspot"]).copy()
    feature_df = feature_df.replace([np.inf, -np.inf], np.nan)
    feature_df = feature_df.fillna(0)

    logger.info(
        "Feature matrix: %s rows, hotspot rate=%.2f%%",
        len(feature_df),
        100 * feature_df["hotspot"].mean(),
    )
    return feature_df


FEATURE_COLUMNS: List[str] = [
    "crimes_last_week",
    "crimes_last_2w",
    "crimes_last_4w",
    "rolling_mean_4w",
    "rolling_sum_4w",
    "crime_growth_rate",
    "prev_hotspot",
    "prev_week_rank",
    "area_crime_trend",
    "prev_arrest_rate",
    "prev_domestic_ratio",
    "prev_violent_ratio",
    "prev_crime_density",
    "crime_diversity_index",
    "crime_frequency_index",
    "crime_density",
    "arrest_rate",
    "domestic_ratio",
    "violent_ratio",
    "property_ratio",
    "weekend_ratio",
    "night_ratio",
    "unique_types",
    "avg_hour",
    "dist_to_center_m",
    "grid_row",
    "grid_col",
    "community_area",
    "district",
    "ward",
    "beat",
    "latitude",
    "longitude",
    "week_month",
    "week_quarter",
    "week_number",
]


def get_xy(
    feature_df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Extract model matrix X and target y."""
    cols = feature_cols or FEATURE_COLUMNS
    available = [c for c in cols if c in feature_df.columns]
    X = feature_df[available].astype(float)
    y = feature_df["hotspot"].astype(int)
    return X, y
