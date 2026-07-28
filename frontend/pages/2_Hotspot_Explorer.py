"""Hotspot Explorer – geographic visualisations."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
from streamlit_folium import st_folium

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frontend.components.api_client import cached_hotspots, inject_sidebar_brand, load_css
from frontend.components.maps import (
    cluster_map,
    crime_heatmap,
    grid_overlay_map,
    hotspot_map,
    pydeck_hex_layer,
)
from frontend.components.ui import hero, section_header

st.set_page_config(page_title="Hotspot Explorer | CrimeScope AI", page_icon="🗺️", layout="wide")
load_css()
inject_sidebar_brand()

hero(
    "Hotspot Explorer",
    "Interactive Chicago maps for crime density, predicted hotspots, clusters, and grid overlays.",
    badges=["Folium", "PyDeck", "Heatmaps"],
)

# Load data
@st.cache_data(ttl=180, show_spinner=True)
def _load_crimes(sample: int = 8000):
    from backend.services import get_crimes_df

    df = get_crimes_df()
    if df.empty:
        return df
    if len(df) > sample:
        return df.sample(sample, random_state=42)
    return df


df = _load_crimes()
hot = cached_hotspots(150)
hotspots = hot.get("hotspots") if isinstance(hot, dict) and "hotspots" in hot else []

if not hotspots:
    try:
        from backend.services import HotspotService

        hotspots = HotspotService.list_hotspots(limit=150).get("hotspots", [])
    except Exception:
        hotspots = []

c1, c2, c3 = st.columns(3)
grid_size = c1.slider("Grid size (m)", 250, 1000, 500, 50)
threshold = c2.slider("Hotspot threshold (crimes/week)", 3, 30, 10)
zoom = c3.slider("Map zoom", 9, 14, 11)
crime_types = sorted(df["Primary Type"].dropna().unique().tolist()) if not df.empty else []
selected_types = st.multiselect("Filter crime types", crime_types, default=crime_types[:8] if crime_types else [])
if selected_types and not df.empty:
    df = df[df["Primary Type"].isin(selected_types)]

tabs = st.tabs(
    [
        "Predicted Hotspots",
        "Crime Heatmap",
        "Cluster Map",
        "Hexbin (PyDeck)",
        "Grid Overlay",
    ]
)

with tabs[0]:
    section_header("Predicted hotspot map", "Colour encodes risk level; radius encodes probability.")
    if hotspots:
        m = hotspot_map(hotspots, zoom=zoom)
        st_folium(m, width=None, height=560, returned_objects=[])
        st.dataframe(hotspots[:50], use_container_width=True)
    else:
        st.warning("No hotspot data yet. Generate sample data and train a model.")

with tabs[1]:
    section_header("Crime density heatmap")
    if not df.empty:
        m = crime_heatmap(df, zoom=zoom)
        st_folium(m, width=None, height=560, returned_objects=[])
    else:
        st.warning("No crime data loaded.")

with tabs[2]:
    section_header("Marker clustering")
    if not df.empty:
        m = cluster_map(df)
        st_folium(m, width=None, height=560, returned_objects=[])

with tabs[3]:
    section_header("3D hexbin aggregation")
    if not df.empty:
        try:
            deck = pydeck_hex_layer(df)
            st.pydeck_chart(deck)
        except Exception as exc:
            st.error(f"PyDeck unavailable: {exc}")

with tabs[4]:
    section_header("Grid overlay", f"Approximate {grid_size}m cells (threshold={threshold}).")
    if hotspots:
        m = grid_overlay_map(hotspots, grid_size_hint=grid_size / 111320)
        st_folium(m, width=None, height=560, returned_objects=[])
