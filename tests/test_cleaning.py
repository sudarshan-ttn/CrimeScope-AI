"""Unit tests for data cleaning and geo utilities."""

from __future__ import annotations

import pandas as pd
import pytest

from backend.ml.cleaner import clean_crimes
from backend.utils.geo_utils import assign_grid_ids, haversine_meters, latlon_to_grid
from backend.utils.helpers import recommendations_for_probability, risk_level_from_probability


def test_haversine_zero():
    assert haversine_meters(41.88, -87.63, 41.88, -87.63) == pytest.approx(0.0, abs=1e-6)


def test_latlon_to_grid():
    row, col, gid = latlon_to_grid(41.88, -87.63, 41.64, -87.94, 500)
    assert isinstance(row, int)
    assert isinstance(col, int)
    assert gid.startswith("G_")


def test_assign_grid_ids():
    df = pd.DataFrame({"Latitude": [41.88, 41.90], "Longitude": [-87.63, -87.65]})
    out = assign_grid_ids(df)
    assert "grid_id" in out.columns
    assert len(out) == 2


def test_clean_crimes_removes_bad_coords():
    df = pd.DataFrame(
        {
            "Case Number": ["A", "B", "C"],
            "Date": ["01/01/2024 12:00:00 PM", "01/02/2024 01:00:00 PM", "bad"],
            "Primary Type": ["THEFT", "BATTERY", "THEFT"],
            "Description": ["x", "y", "z"],
            "Location Description": ["STREET", None, "STREET"],
            "Arrest": [True, False, False],
            "Domestic": [False, True, False],
            "Beat": [100, 200, 300],
            "District": [1, 2, 3],
            "Ward": [1, 2, 3],
            "Community Area": [8, 9, 10],
            "Latitude": [41.88, 999.0, 41.90],
            "Longitude": [-87.63, -87.65, -87.70],
            "Year": [2024, 2024, 2024],
            "Updated On": ["01/01/2024 12:00:00 PM"] * 3,
        }
    )
    cleaned = clean_crimes(df)
    assert len(cleaned) == 1
    assert cleaned.iloc[0]["Case Number"] == "A"


def test_risk_levels():
    assert risk_level_from_probability(0.1)["key"] == "low"
    assert risk_level_from_probability(0.9)["key"] == "critical"
    assert len(recommendations_for_probability(0.9)) >= 3
