"""ML pipeline tests with synthetic miniature data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backend.ml.feature_engineering import (
    add_crime_type_flags,
    add_spatial_features,
    add_time_features,
    build_weekly_grid_features,
    get_xy,
)
from backend.ml.hotspot_generator import generate_hotspot_labels
from backend.ml.trainer import build_model_zoo, train_all_models


def _mini_crimes(n: int = 800) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    start = pd.Timestamp("2024-01-01")
    rows = []
    for i in range(n):
        rows.append(
            {
                "Case Number": f"T{i}",
                "Date": start + pd.Timedelta(days=int(rng.integers(0, 120)), hours=int(rng.integers(0, 24))),
                "Primary Type": rng.choice(["THEFT", "BATTERY", "ASSAULT", "BURGLARY"]),
                "Description": "TEST",
                "Location Description": "STREET",
                "Arrest": bool(rng.random() < 0.2),
                "Domestic": bool(rng.random() < 0.1),
                "Beat": int(rng.integers(100, 500)),
                "District": int(rng.integers(1, 10)),
                "Ward": int(rng.integers(1, 20)),
                "Community Area": int(rng.integers(1, 30)),
                "Latitude": float(rng.uniform(41.75, 41.95)),
                "Longitude": float(rng.uniform(-87.75, -87.55)),
                "Year": 2024,
                "Updated On": start,
            }
        )
    return pd.DataFrame(rows)


def test_feature_engineering_pipeline():
    df = _mini_crimes()
    df = add_time_features(df)
    df = add_spatial_features(df)
    df = add_crime_type_flags(df)
    assert "hour" in df.columns
    assert "grid_id" in df.columns
    assert "is_violent" in df.columns

    features = build_weekly_grid_features(df, hotspot_threshold=3)
    assert "hotspot" in features.columns
    X, y = get_xy(features)
    assert len(X) == len(y)
    assert X.shape[1] > 10


def test_hotspot_labels():
    df = _mini_crimes()
    labels = generate_hotspot_labels(df, grid_size_meters=500, threshold=2)
    assert {"grid_id", "crime_count", "hotspot"}.issubset(labels.columns)


def test_train_small_models():
    df = _mini_crimes(1200)
    df = add_time_features(df)
    df = add_spatial_features(df)
    df = add_crime_type_flags(df)
    features = build_weekly_grid_features(df, hotspot_threshold=3)
    # Ensure binary labels for tiny synthetic sets
    from backend.ml.pipeline import _ensure_binary_target

    features = _ensure_binary_target(features, 3)
    X, y = get_xy(features)
    assert y.nunique() == 2
    result = train_all_models(
        X,
        y,
        model_names=["logistic_regression", "decision_tree", "random_forest"],
        search="none",
    )
    assert len(result["models"]) >= 2
    assert len(result["X_test"]) > 0


def test_model_zoo_contains_basics():
    zoo = build_model_zoo(42)
    assert "random_forest" in zoo
    assert "logistic_regression" in zoo
