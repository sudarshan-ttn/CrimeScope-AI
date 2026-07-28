"""Historical analysis – neighbourhood / district comparisons over time."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frontend.components.api_client import inject_sidebar_brand, load_css
from frontend.components.charts import bar_chart, line_chart, apply_layout
from frontend.components.ui import hero, section_header
import plotly.express as px

st.set_page_config(page_title="Historical Analysis | CrimeScope AI", page_icon="📜", layout="wide")
load_css()
inject_sidebar_brand()

hero(
    "Historical Analysis",
    "Track which areas are becoming more dangerous and compare communities, districts, wards, and beats.",
    badges=["Trends", "Comparisons", "Growth"],
)


@st.cache_data(ttl=180)
def load_df():
    from backend.services import get_crimes_df

    return get_crimes_df()


df = load_df()
if df.empty:
    st.warning("No data available. Run `make generate-sample` first.")
    st.stop()

min_d, max_d = df["Date"].min().date(), df["Date"].max().date()
start, end = st.slider(
    "Date range",
    min_value=min_d,
    max_value=max_d,
    value=(min_d, max_d),
)
mask = (df["Date"].dt.date >= start) & (df["Date"].dt.date <= end)
view = df.loc[mask]

geo_level = st.selectbox("Geography level", ["Community Area", "District", "Ward", "Beat"])
top_n = st.slider("Top N areas", 5, 25, 12)

counts = view.groupby(geo_level).size().sort_values(ascending=False).head(top_n)
c1, c2 = st.columns(2)
with c1:
    section_header(f"Top {geo_level}s by volume")
    st.plotly_chart(
        bar_chart([str(i) for i in counts.index], counts.values.tolist(), title=f"Crimes by {geo_level}"),
        use_container_width=True,
    )

# Growth: first half vs second half of selected range
mid = start + (end - start) / 2
first = view[view["Date"].dt.date <= mid].groupby(geo_level).size()
second = view[view["Date"].dt.date > mid].groupby(geo_level).size()
growth = ((second - first) / first.replace(0, 1) * 100).dropna().sort_values(ascending=False).head(top_n)

with c2:
    section_header("Areas becoming more dangerous", "Growth % between first and second half of range.")
    st.plotly_chart(
        bar_chart(
            [str(i) for i in growth.index],
            growth.values.tolist(),
            title="Crime growth %",
            color="#c2410c",
        ),
        use_container_width=True,
    )

section_header("Monthly trajectory by area")
areas = st.multiselect(
    "Select areas to compare",
    options=sorted(view[geo_level].dropna().unique().tolist()),
    default=list(counts.index[:5]),
)
if areas:
    sub = view[view[geo_level].isin(areas)].copy()
    sub["month"] = sub["Date"].dt.to_period("M").astype(str)
    monthly = sub.groupby(["month", geo_level]).size().reset_index(name="crimes")
    fig = px.line(monthly, x="month", y="crimes", color=geo_level, markers=True)
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#152033"),
        title="Monthly crimes",
    )
    st.plotly_chart(fig, use_container_width=True)

# Crime type dominance per neighbourhood
section_header("Dominant crime types by neighbourhood")
area = st.selectbox("Inspect area", options=sorted(view[geo_level].dropna().unique().tolist()))
area_df = view[view[geo_level] == area]
type_counts = area_df["Primary Type"].value_counts().head(10)
st.plotly_chart(
    bar_chart(type_counts.index.tolist(), type_counts.values.tolist(), title=f"Top crimes – {geo_level} {area}"),
    use_container_width=True,
)
