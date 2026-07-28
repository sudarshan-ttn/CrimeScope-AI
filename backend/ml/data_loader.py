"""Data loading utilities for Chicago Crime Dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import requests
from tqdm import tqdm

from backend.config import get_config
from backend.utils.constants import REQUIRED_COLUMNS
from backend.utils.helpers import ensure_dir
from backend.utils.logging_utils import get_logger

logger = get_logger(__name__)


def download_chicago_crimes(
    output_path: Optional[str] = None,
    limit: Optional[int] = None,
) -> Path:
    """
    Download Chicago Crime data from the Socrata open data portal.

    Uses paging to respect API limits.
    """
    cfg = get_config()
    out = Path(output_path or cfg.data.raw_path)
    ensure_dir(out.parent)
    limit = limit or cfg.data.download_limit
    base_url = cfg.data.download_url
    page_size = 50000
    frames = []
    offset = 0

    logger.info("Downloading Chicago Crime data (limit=%s)…", limit)
    with tqdm(total=limit, desc="Downloading") as pbar:
        while offset < limit:
            chunk = min(page_size, limit - offset)
            params = {
                "$limit": chunk,
                "$offset": offset,
                "$order": "Date DESC",
                "$where": "latitude IS NOT NULL AND longitude IS NOT NULL",
            }
            resp = requests.get(base_url, params=params, timeout=120)
            resp.raise_for_status()
            # Socrata CSV endpoint returns CSV; JSON resource returns JSON
            content_type = resp.headers.get("Content-Type", "")
            if "json" in content_type:
                data = resp.json()
                if not data:
                    break
                df = pd.DataFrame(data)
            else:
                from io import StringIO

                df = pd.read_csv(StringIO(resp.text))
                if df.empty:
                    break

            frames.append(df)
            n = len(df)
            pbar.update(n)
            offset += n
            if n < chunk:
                break

    if not frames:
        raise RuntimeError("No data downloaded from Chicago Crime API.")

    result = pd.concat(frames, ignore_index=True)
    result = _normalise_column_names(result)
    result.to_csv(out, index=False)
    logger.info("Saved %s rows to %s", len(result), out)
    return out


def _normalise_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Map Socrata snake_case fields to display column names."""
    mapping = {
        "case_number": "Case Number",
        "date": "Date",
        "primary_type": "Primary Type",
        "description": "Description",
        "location_description": "Location Description",
        "arrest": "Arrest",
        "domestic": "Domestic",
        "beat": "Beat",
        "district": "District",
        "ward": "Ward",
        "community_area": "Community Area",
        "latitude": "Latitude",
        "longitude": "Longitude",
        "year": "Year",
        "updated_on": "Updated On",
    }
    rename = {k: v for k, v in mapping.items() if k in df.columns}
    if rename:
        df = df.rename(columns=rename)
    return df


def load_raw_crimes(
    path: Optional[str] = None,
    nrows: Optional[int] = None,
) -> pd.DataFrame:
    """Load raw crime CSV from disk."""
    cfg = get_config()
    path = path or cfg.data.raw_path
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Crime data not found at {p}. "
            "Run `python scripts/download_data.py` or "
            "`python scripts/generate_sample_data.py`."
        )
    nrows = nrows if nrows is not None else cfg.data.sample_rows
    logger.info("Loading crime data from %s (nrows=%s)", p, nrows)
    df = pd.read_csv(p, nrows=nrows, low_memory=False)
    df = _normalise_column_names(df)
    logger.info("Loaded %s rows, %s columns", len(df), len(df.columns))
    return df


def validate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure required columns exist; create placeholders if missing."""
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            logger.warning("Missing column %s – filling with NaN", col)
            df[col] = pd.NA
    return df
