"""Prediction page – score hotspot probability for a location."""

from __future__ import annotations

import sys
from datetime import date, datetime, time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frontend.components.api_client import api_post, inject_sidebar_brand, load_css
from frontend.components.ui import (
    explanation_list,
    hero,
    recommendation_list,
    risk_badge,
    section_header,
)

st.set_page_config(page_title="Prediction | CrimeScope AI", page_icon="🎯", layout="wide")
load_css()
inject_sidebar_brand()

hero(
    "Hotspot Prediction",
    "Select a location and context to estimate hotspot probability for the next time window.",
    badges=["SHAP", "Risk Scoring", "Recommendations"],
)

col_l, col_r = st.columns([1, 1.2])

with col_l:
    section_header("Input parameters")
    lat = st.number_input("Latitude", value=41.8781, format="%.6f")
    lon = st.number_input("Longitude", value=-87.6298, format="%.6f")
    pred_date = st.date_input("Date", value=date.today())
    pred_time = st.time_input("Time", value=time(18, 0))
    community = st.number_input("Community Area", min_value=-1, max_value=77, value=32)
    district = st.number_input("District", min_value=-1, max_value=25, value=1)
    st.markdown("**Recent crime statistics**")
    crimes_week = st.slider("Crimes last week (grid)", 0, 50, 12)
    crime_density = st.slider("Crime density", 0.0, 50.0, float(crimes_week))
    arrest_rate = st.slider("Arrest rate", 0.0, 1.0, 0.22)
    domestic_ratio = st.slider("Domestic ratio", 0.0, 1.0, 0.15)
    violent_ratio = st.slider("Violent crime ratio", 0.0, 1.0, 0.28)
    conf_thresh = st.slider("Display confidence threshold", 0.0, 1.0, 0.5)
    run = st.button("Run Prediction", use_container_width=True)

with col_r:
    section_header("Prediction result")
    if run:
        payload = {
            "latitude": lat,
            "longitude": lon,
            "date": datetime.combine(pred_date, pred_time).isoformat(),
            "hour": pred_time.hour,
            "community_area": int(community),
            "district": int(district),
            "crimes_last_week": float(crimes_week),
            "crime_density": float(crime_density),
            "arrest_rate": float(arrest_rate),
            "domestic_ratio": float(domestic_ratio),
            "violent_ratio": float(violent_ratio),
        }
        with st.spinner("Scoring hotspot probability…"):
            # Prefer API; fall back to local predictor
            result = api_post("/predict", payload)
            if isinstance(result, dict) and result.get("_error"):
                from backend.services import PredictionService

                result = PredictionService.predict(payload, persist=False)

        if result.get("probability", 0) < conf_thresh and not result.get("is_hotspot"):
            st.info(
                f"Probability {result.get('probability', 0):.1%} is below the confidence "
                f"threshold ({conf_thresh:.0%}). Still showing full explanation."
            )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Probability", f"{result.get('probability', 0):.1%}")
        m2.metric("Confidence", f"{result.get('confidence', 0):.1%}")
        with m3:
            st.caption("Risk level")
            risk_badge(result.get("risk_level", "Moderate"))
        m4.metric("Grid", result.get("grid_id", "—"))

        st.progress(min(1.0, float(result.get("probability", 0))))
        st.caption(f"Model: `{result.get('model_name')}`")

        st.markdown("#### Why this prediction?")
        explanation_list(result.get("explanation") or [])

        st.markdown("#### Recommended police actions")
        recommendation_list(result.get("recommendations") or [])
    else:
        st.info("Configure inputs on the left and click **Run Prediction**.")
