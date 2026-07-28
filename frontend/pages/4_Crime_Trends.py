"""Crime Trends – temporal analytics."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frontend.components.api_client import inject_sidebar_brand, load_css
from frontend.components.charts import (
    bar_chart,
    hourly_heatmap,
    pie_chart,
    radar_chart,
    sunburst_from_counts,
    treemap_from_counts,
)
from frontend.components.ui import hero, section_header

st.set_page_config(page_title="Crime Trends | CrimeScope AI", page_icon="📈", layout="wide")
load_css()
inject_sidebar_brand()

hero(
    "Crime Trends",
    "Hourly, daily, weekly, seasonal, holiday, and category dynamics across Chicago.",
    badges=["Temporal", "Categories", "Interactive"],
)


@st.cache_data(ttl=180)
def load_df():
    from backend.services import get_crimes_df

    return get_crimes_df()


df = load_df()
if df.empty:
    st.warning("No data available.")
    st.stop()

if "hour" not in df.columns:
    from backend.ml.feature_engineering import add_time_features

    df = add_time_features(df)

tabs = st.tabs(
    [
        "Time Series",
        "Hour × Weekday",
        "Categories",
        "Weekend & Holiday",
        "Advanced Charts",
    ]
)

with tabs[0]:
    grain = st.selectbox("Aggregation", ["Hourly", "Daily", "Weekly", "Monthly", "Yearly"])
    rules = {
        "Hourly": "h",
        "Daily": "D",
        "Weekly": "W",
        "Monthly": "ME",
        "Yearly": "YE",
    }
    ts = df.set_index("Date").resample(rules[grain]).size()
    fig = px.area(x=ts.index, y=ts.values, title=f"{grain} crime volume")
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#152033"))
    fig.update_traces(line_color="#0b7ea4", fillcolor="rgba(11,126,164,0.18)")
    st.plotly_chart(fig, use_container_width=True)

    if "season" in df.columns:
        season_counts = df["season"].value_counts()
        st.plotly_chart(
            bar_chart(season_counts.index.tolist(), season_counts.values.tolist(), title="Seasonal distribution", color="#0f8a5f"),
            use_container_width=True,
        )

with tabs[1]:
    section_header("When does crime peak?")
    st.plotly_chart(hourly_heatmap(df), use_container_width=True)
    hour_counts = df["hour"].value_counts().sort_index()
    st.plotly_chart(
        bar_chart([str(i) for i in hour_counts.index], hour_counts.values.tolist(), title="Crimes by hour"),
        use_container_width=True,
    )

with tabs[2]:
    top = df["Primary Type"].value_counts().head(20)
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            bar_chart(top.index.tolist(), top.values.tolist(), title="Top 20 crime types"),
            use_container_width=True,
        )
    with c2:
        st.plotly_chart(
            pie_chart(top.head(8).index.tolist(), top.head(8).values.tolist(), title="Share of top categories"),
            use_container_width=True,
        )
    st.plotly_chart(
        treemap_from_counts(top.index.tolist(), top.values.tolist(), title="Crime type treemap"),
        use_container_width=True,
    )

    # Sunburst: District → Primary Type
    sample = df.dropna(subset=["District", "Primary Type"]).copy()
    sample["District"] = sample["District"].astype(int).astype(str)
    top_types = set(top.head(6).index)
    sample = sample[sample["Primary Type"].isin(top_types)]
    sun = (
        sample.groupby(["District", "Primary Type"])
        .size()
        .reset_index(name="count")
        .head(200)
    )
    if not sun.empty:
        st.plotly_chart(
            sunburst_from_counts(sun, ["District", "Primary Type"], "count", "District → Crime Type"),
            use_container_width=True,
        )

with tabs[3]:
    c1, c2 = st.columns(2)
    weekend = df.groupby("is_weekend").size()
    labels = ["Weekday", "Weekend"]
    vals = [int(weekend.get(0, 0)), int(weekend.get(1, 0))]
    with c1:
        st.plotly_chart(pie_chart(labels, vals, "Weekend vs Weekday"), use_container_width=True)
    if "is_holiday" in df.columns:
        hol = df.groupby("is_holiday").size()
        with c2:
            st.plotly_chart(
                pie_chart(
                    ["Normal day", "Holiday"],
                    [int(hol.get(0, 0)), int(hol.get(1, 0))],
                    "Holiday vs Normal",
                ),
                use_container_width=True,
            )

with tabs[4]:
    # Radar of dayparts
    parts = {
        "Night": int(df["is_night"].sum()) if "is_night" in df.columns else 0,
        "Morning": int(df["is_morning"].sum()) if "is_morning" in df.columns else 0,
        "Afternoon": int(df["is_afternoon"].sum()) if "is_afternoon" in df.columns else 0,
        "Evening": int(df["is_evening"].sum()) if "is_evening" in df.columns else 0,
        "Rush Hour": int(df["is_rush_hour"].sum()) if "is_rush_hour" in df.columns else 0,
    }
    st.plotly_chart(
        radar_chart(list(parts.keys()), list(parts.values()), "Daypart intensity"),
        use_container_width=True,
    )

    # Stacked monthly by top types
    df2 = df.copy()
    df2["month"] = df2["Date"].dt.to_period("M").astype(str)
    top5 = df2["Primary Type"].value_counts().head(5).index
    stacked = (
        df2[df2["Primary Type"].isin(top5)]
        .groupby(["month", "Primary Type"])
        .size()
        .reset_index(name="count")
    )
    fig = px.bar(stacked, x="month", y="count", color="Primary Type", title="Stacked monthly – top 5 types")
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#152033"))
    st.plotly_chart(fig, use_container_width=True)

    # Pareto
    vc = df["Primary Type"].value_counts()
    cum = (vc.cumsum() / vc.sum() * 100).values
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_trace(go.Bar(x=vc.index[:15], y=vc.values[:15], name="Count", marker_color="#0b7ea4"))
    fig.add_trace(
        go.Scatter(
            x=vc.index[:15],
            y=cum[:15],
            name="Cumulative %",
            yaxis="y2",
            line=dict(color="#b45309", width=2),
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#152033"),
        title="Pareto – crime categories",
        yaxis2=dict(overlaying="y", side="right", range=[0, 100], title="%"),
    )
    st.plotly_chart(fig, use_container_width=True)
