"""CrimeScope AI – Geospatial helpers."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import pandas as pd


EARTH_RADIUS_M = 6_371_000.0


def haversine_meters(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> float:
    """Great-circle distance between two WGS84 points in metres."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    )
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def haversine_vectorized(
    lat1: np.ndarray,
    lon1: np.ndarray,
    lat2: float,
    lon2: float,
) -> np.ndarray:
    """Vectorised haversine distance to a fixed point (metres)."""
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = (
        np.sin(dphi / 2) ** 2
        + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
    )
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


def latlon_to_grid(
    lat: float,
    lon: float,
    lat_min: float,
    lon_min: float,
    grid_size_m: float = 500.0,
) -> Tuple[int, int, str]:
    """Map a lat/lon to a grid cell index and ID."""
    # Approximate metres per degree at Chicago latitude
    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * math.cos(math.radians(lat_min))

    row = int((lat - lat_min) * m_per_deg_lat / grid_size_m)
    col = int((lon - lon_min) * m_per_deg_lon / grid_size_m)
    grid_id = f"G_{row}_{col}"
    return row, col, grid_id


def assign_grid_ids(
    df: pd.DataFrame,
    lat_col: str = "Latitude",
    lon_col: str = "Longitude",
    lat_min: float = 41.64,
    lon_min: float = -87.94,
    grid_size_m: float = 500.0,
) -> pd.DataFrame:
    """Assign grid row, col, and ID columns to a dataframe."""
    out = df.copy()
    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * math.cos(math.radians(lat_min))

    out["grid_row"] = (
        (out[lat_col] - lat_min) * m_per_deg_lat / grid_size_m
    ).astype(int)
    out["grid_col"] = (
        (out[lon_col] - lon_min) * m_per_deg_lon / grid_size_m
    ).astype(int)
    out["grid_id"] = (
        "G_" + out["grid_row"].astype(str) + "_" + out["grid_col"].astype(str)
    )
    return out


def grid_center(
    row: int,
    col: int,
    lat_min: float,
    lon_min: float,
    grid_size_m: float = 500.0,
) -> Tuple[float, float]:
    """Return approximate centre lat/lon of a grid cell."""
    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * math.cos(math.radians(lat_min))
    lat = lat_min + (row + 0.5) * grid_size_m / m_per_deg_lat
    lon = lon_min + (col + 0.5) * grid_size_m / m_per_deg_lon
    return lat, lon
