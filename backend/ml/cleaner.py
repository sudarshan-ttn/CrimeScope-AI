"""Data cleaning pipeline."""

from __future__ import annotations

import pandas as pd

from backend.config import get_config
from backend.utils.logging_utils import get_logger

logger = get_logger(__name__)


def clean_crimes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean Chicago crime records.

    - Drop duplicates
    - Parse dates
    - Handle missing coordinates / categories
    - Remove out-of-bounds locations
    - Standardise categorical values
    """
    cfg = get_config()
    bounds = cfg.data.bounds
    out = df.copy()
    initial = len(out)

    # Column standardisation
    out.columns = [c.strip() for c in out.columns]

    # Dates
    for col in ("Date", "Updated On"):
        if col in out.columns:
            out[col] = pd.to_datetime(out[col], errors="coerce")

    # Drop rows without usable date
    out = out.dropna(subset=["Date"])

    # Coordinates
    out["Latitude"] = pd.to_numeric(out.get("Latitude"), errors="coerce")
    out["Longitude"] = pd.to_numeric(out.get("Longitude"), errors="coerce")
    out = out.dropna(subset=["Latitude", "Longitude"])
    out = out[
        (out["Latitude"] >= bounds["lat_min"])
        & (out["Latitude"] <= bounds["lat_max"])
        & (out["Longitude"] >= bounds["lon_min"])
        & (out["Longitude"] <= bounds["lon_max"])
    ]

    # Numeric categoricals
    for col in ("Beat", "District", "Ward", "Community Area", "Year"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    # Booleans
    for col in ("Arrest", "Domestic"):
        if col in out.columns:
            out[col] = (
                out[col]
                .astype(str)
                .str.lower()
                .map({"true": True, "false": False, "1": True, "0": False, "yes": True, "no": False})
                .fillna(False)
                .astype(bool)
            )

    # Categories – fill missing, uppercase
    for col in ("Primary Type", "Description", "Location Description"):
        if col in out.columns:
            out[col] = (
                out[col]
                .astype(str)
                .str.strip()
                .str.upper()
                .replace({"NAN": "UNKNOWN", "NONE": "UNKNOWN", "": "UNKNOWN"})
                .fillna("UNKNOWN")
            )

    # Year from date if missing
    if "Year" in out.columns:
        out["Year"] = out["Year"].fillna(out["Date"].dt.year).astype(int)
    else:
        out["Year"] = out["Date"].dt.year

    # Remove impossible years
    out = out[(out["Year"] >= 2001) & (out["Year"] <= 2030)]

    # Deduplicate
    if "Case Number" in out.columns:
        out = out.drop_duplicates(subset=["Case Number"], keep="first")
    else:
        out = out.drop_duplicates()

    # Fill remaining spatial categoricals with mode / -1
    for col in ("Beat", "District", "Ward", "Community Area"):
        if col in out.columns:
            out[col] = out[col].fillna(-1).astype(int)

    out = out.reset_index(drop=True)
    logger.info(
        "Cleaning complete: %s → %s rows (removed %s)",
        initial,
        len(out),
        initial - len(out),
    )
    return out
