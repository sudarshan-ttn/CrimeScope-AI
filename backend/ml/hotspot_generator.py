"""Grid-based hotspot generation utilities."""

from __future__ import annotations

from typing import Optional

import pandas as pd

from backend.config import get_config
from backend.ml.feature_engineering import add_spatial_features, add_time_features
from backend.utils.geo_utils import grid_center
from backend.utils.logging_utils import get_logger

logger = get_logger(__name__)


def generate_hotspot_labels(
    crimes: pd.DataFrame,
    grid_size_meters: Optional[int] = None,
    threshold: Optional[int] = None,
) -> pd.DataFrame:
    """
    Label each grid-week as hotspot / non-hotspot.

    Returns a dataframe with grid_id, week_start, crime_count, hotspot.
    """
    cfg = get_config()
    size = grid_size_meters or cfg.grid.size_meters
    thr = threshold or cfg.grid.hotspot_threshold

    df = crimes.copy()
    # Temporarily override grid size via config mutation is avoided;
    # re-assign grids with requested size.
    bounds = cfg.data.bounds
    from backend.utils.geo_utils import assign_grid_ids

    df = assign_grid_ids(
        df,
        lat_min=bounds["lat_min"],
        lon_min=bounds["lon_min"],
        grid_size_m=float(size),
    )
    df["week_start"] = df["Date"].dt.to_period("W-MON").dt.start_time

    weekly = (
        df.groupby(["grid_id", "week_start", "grid_row", "grid_col"], as_index=False)
        .size()
        .rename(columns={"size": "crime_count"})
    )
    weekly["hotspot"] = (weekly["crime_count"] >= thr).astype(int)

    centers = weekly.apply(
        lambda r: grid_center(
            int(r["grid_row"]),
            int(r["grid_col"]),
            bounds["lat_min"],
            bounds["lon_min"],
            float(size),
        ),
        axis=1,
    )
    weekly["latitude"] = centers.map(lambda t: t[0])
    weekly["longitude"] = centers.map(lambda t: t[1])

    logger.info(
        "Hotspot labels: %s grid-weeks, %s hotspots (%.1f%%)",
        len(weekly),
        weekly["hotspot"].sum(),
        100 * weekly["hotspot"].mean(),
    )
    return weekly


def current_hotspots(
    crimes: pd.DataFrame,
    lookback_days: int = 7,
    threshold: Optional[int] = None,
) -> pd.DataFrame:
    """Return grids that are hotspots in the most recent lookback window."""
    cfg = get_config()
    thr = threshold or cfg.grid.hotspot_threshold
    df = add_spatial_features(crimes) if "grid_id" not in crimes.columns else crimes.copy()
    max_date = df["Date"].max()
    window = df[df["Date"] >= (max_date - pd.Timedelta(days=lookback_days))]
    counts = (
        window.groupby(["grid_id", "grid_row", "grid_col"], as_index=False)
        .size()
        .rename(columns={"size": "crime_count"})
    )
    hot = counts[counts["crime_count"] >= thr].copy()
    bounds = cfg.data.bounds
    centers = hot.apply(
        lambda r: grid_center(
            int(r["grid_row"]),
            int(r["grid_col"]),
            bounds["lat_min"],
            bounds["lon_min"],
            float(cfg.grid.size_meters),
        ),
        axis=1,
    )
    hot["latitude"] = centers.map(lambda t: t[0])
    hot["longitude"] = centers.map(lambda t: t[1])
    return hot.sort_values("crime_count", ascending=False).reset_index(drop=True)
