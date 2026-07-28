"""Map visualisation helpers (Folium / PyDeck)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import folium
import pandas as pd
from folium.plugins import HeatMap, MarkerCluster


CHICAGO_CENTER = [41.8781, -87.6298]


def base_map(zoom: int = 11, tiles: str = "CartoDB positron") -> folium.Map:
    return folium.Map(location=CHICAGO_CENTER, zoom_start=zoom, tiles=tiles)


def crime_heatmap(
    df: pd.DataFrame,
    lat_col: str = "Latitude",
    lon_col: str = "Longitude",
    zoom: int = 11,
) -> folium.Map:
    m = base_map(zoom=zoom)
    pts = df[[lat_col, lon_col]].dropna().values.tolist()
    if pts:
        HeatMap(pts, radius=12, blur=18, max_zoom=14).add_to(m)
    return m


def hotspot_map(
    hotspots: List[Dict[str, Any]],
    zoom: int = 11,
) -> folium.Map:
    m = base_map(zoom=zoom)
    color_map = {
        "Low": "green",
        "Moderate": "orange",
        "High": "darkorange",
        "Critical": "red",
    }
    for h in hotspots:
        color = color_map.get(h.get("risk_level", "Moderate"), "blue")
        folium.CircleMarker(
            location=[h["latitude"], h["longitude"]],
            radius=6 + 10 * float(h.get("probability", 0.5)),
            color=color,
            fill=True,
            fill_opacity=0.7,
            popup=folium.Popup(
                f"<b>{h.get('grid_id')}</b><br>"
                f"P={h.get('probability', 0):.2%}<br>"
                f"Risk={h.get('risk_level')}<br>"
                f"Crimes={h.get('crime_count', '—')}",
                max_width=220,
            ),
        ).add_to(m)
    return m


def cluster_map(
    df: pd.DataFrame,
    lat_col: str = "Latitude",
    lon_col: str = "Longitude",
    popup_col: Optional[str] = "Primary Type",
    sample: int = 2000,
) -> folium.Map:
    m = base_map()
    cluster = MarkerCluster().add_to(m)
    sample_df = df.dropna(subset=[lat_col, lon_col])
    if len(sample_df) > sample:
        sample_df = sample_df.sample(sample, random_state=42)
    for _, row in sample_df.iterrows():
        popup = str(row[popup_col]) if popup_col and popup_col in row else ""
        folium.Marker(
            location=[row[lat_col], row[lon_col]],
            popup=popup,
            icon=folium.Icon(color="cadetblue", icon="info-sign"),
        ).add_to(cluster)
    return m


def grid_overlay_map(
    hotspots: List[Dict[str, Any]],
    grid_size_hint: float = 0.0045,
) -> folium.Map:
    """Draw approximate grid rectangles for hotspot cells."""
    m = base_map()
    for h in hotspots:
        lat, lon = h["latitude"], h["longitude"]
        half = grid_size_hint / 2
        bounds = [
            [lat - half, lon - half],
            [lat + half, lon + half],
        ]
        prob = float(h.get("probability", 0.5))
        color = "#ef4444" if prob >= 0.75 else "#f97316" if prob >= 0.55 else "#eab308"
        folium.Rectangle(
            bounds=bounds,
            color=color,
            fill=True,
            fill_opacity=0.25 + 0.4 * prob,
            popup=f"{h.get('grid_id')}: {prob:.1%}",
        ).add_to(m)
    return m


def pydeck_hex_layer(df: pd.DataFrame, lat_col: str = "Latitude", lon_col: str = "Longitude"):
    """Return a pydeck Deck object for hexagon aggregation."""
    import pydeck as pdk

    data = df[[lon_col, lat_col]].dropna().rename(columns={lon_col: "lon", lat_col: "lat"})
    if len(data) > 15000:
        data = data.sample(15000, random_state=42)
    layer = pdk.Layer(
        "HexagonLayer",
        data=data,
        get_position="[lon, lat]",
        radius=180,
        elevation_scale=4,
        elevation_range=[0, 1000],
        pickable=True,
        extruded=True,
    )
    view = pdk.ViewState(latitude=41.8781, longitude=-87.6298, zoom=10, pitch=40)
    return pdk.Deck(
        layers=[layer],
        initial_view_state=view,
        tooltip={"text": "Count: {elevationValue}"},
        map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
    )
