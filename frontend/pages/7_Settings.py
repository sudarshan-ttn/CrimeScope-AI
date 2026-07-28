"""Settings page."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import get_config
from frontend.components.api_client import api_get, api_post, inject_sidebar_brand, load_css
from frontend.components.ui import hero, section_header

st.set_page_config(page_title="Settings | CrimeScope AI", page_icon="⚙️", layout="wide")
load_css()
inject_sidebar_brand()

hero(
    "Settings",
    "Configure grid size, hotspot threshold, prediction window, and trigger model training.",
    badges=["config.yaml", "Runtime"],
)

cfg = get_config()
section_header("Hotspot configuration")

c1, c2, c3 = st.columns(3)
grid_size = c1.slider("Grid size (metres)", 200, 1500, int(cfg.grid.size_meters), 50)
threshold = c2.slider("Hotspot threshold (crimes/week)", 3, 40, int(cfg.grid.hotspot_threshold))
window = c3.slider("Prediction window (days)", 1, 28, int(cfg.grid.prediction_window_days))

map_style = st.selectbox(
    "Map style",
    ["carto-positron", "open-street-map", "carto-darkmatter"],
    index=0,
)

if st.button("Apply configuration"):
    cfg.grid.size_meters = grid_size
    cfg.grid.hotspot_threshold = threshold
    cfg.grid.prediction_window_days = window
    cfg.frontend.map_style = map_style
    # Persist to runtime file via service
    try:
        from backend.services import ConfigService

        updated = ConfigService.update(
            {
                "grid_size_meters": grid_size,
                "hotspot_threshold": threshold,
                "prediction_window_days": window,
                "map_style": map_style,
            }
        )
        st.success(f"Updated: {updated}")
    except Exception as exc:
        st.error(str(exc))

st.markdown("---")
section_header("Train models")
max_rows = st.number_input("Max training rows", 5000, 200000, 30000, 5000)
search = st.selectbox("Hyperparameter search", ["randomized", "grid", "none"])
models = st.multiselect(
    "Models",
    [
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "gradient_boosting",
        "extra_trees",
        "xgboost",
        "lightgbm",
        "catboost",
    ],
    default=[
        "logistic_regression",
        "random_forest",
        "xgboost",
        "lightgbm",
        "catboost",
    ],
)

if st.button("Start training", type="primary"):
    payload = {
        "grid_size_meters": grid_size,
        "hotspot_threshold": threshold,
        "max_rows": int(max_rows),
        "hyperparameter_search": search,
        "models": models,
    }
    with st.spinner("Training in progress…"):
        result = api_post("/train", payload, timeout=900)
        if isinstance(result, dict) and result.get("_error"):
            from backend.ml.pipeline import run_training_pipeline

            result = run_training_pipeline(**{k: v for k, v in payload.items() if v is not None})
        if result.get("status") == "completed":
            st.success(result.get("message"))
            st.json(
                {
                    "run_id": result.get("run_id"),
                    "best_model": result.get("best_model"),
                    "best_score": result.get("best_score"),
                }
            )
        else:
            st.error(result)

st.markdown("---")
section_header("Current config.yaml")
with open(ROOT / "config.yaml") as fh:
    st.code(fh.read(), language="yaml")
