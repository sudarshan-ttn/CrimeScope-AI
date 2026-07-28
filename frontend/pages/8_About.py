"""About page."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import get_config
from frontend.components.api_client import inject_sidebar_brand, load_css
from frontend.components.ui import hero, section_header

st.set_page_config(page_title="About | CrimeScope AI", page_icon="ℹ️", layout="wide")
load_css()
inject_sidebar_brand()

cfg = get_config()
hero(
    cfg.project.name,
    cfg.project.description,
    badges=[f"v{cfg.project.version}", "Classical ML", "Chicago Open Data"],
)

section_header("Project overview")
st.markdown(
    """
**CrimeScope AI** is an end-to-end classical machine learning platform that predicts whether
a geographical grid cell in Chicago is likely to become a **crime hotspot** in a future time window.

Unlike incident-level classifiers, this system aggregates crimes into spatial grids, engineers
rich temporal and historical features, trains multiple scikit-learn / boosting models, and
explains every prediction with **SHAP**.

### Architecture
- **Backend:** FastAPI + SQLAlchemy + SQLite  
- **ML:** Pandas, scikit-learn, XGBoost, LightGBM, CatBoost, SHAP  
- **Frontend:** Streamlit + Plotly + Folium + PyDeck  
- **Ops:** Docker, Makefile, pytest  

### Key capabilities
- Grid-based hotspot labelling (configurable size & threshold)
- Multi-model training with Grid/Randomized search
- Explainable predictions with recommended police actions
- Rich geospatial and temporal analytics dashboard

### Dataset
[Chicago Crime Dataset](https://data.cityofchicago.org/Public-Safety/Crimes-2001-to-Present/ijzp-q8t2)
via the City of Chicago open data portal.

### Disclaimer
This project is intended for **educational and portfolio demonstration** purposes.
It is not an operational policing tool.
"""
)

section_header("Tech stack")
st.code(
    "Python · FastAPI · Streamlit · scikit-learn · XGBoost · LightGBM · CatBoost\n"
    "SHAP · Plotly · Folium · PyDeck · SQLAlchemy · SQLite · Docker",
    language="text",
)
