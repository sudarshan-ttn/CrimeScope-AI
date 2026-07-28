"""EDA Studio – exploratory data analysis visuals."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frontend.components.api_client import inject_sidebar_brand, load_css
from frontend.components.charts import bar_chart, correlation_heatmap
from frontend.components.ui import hero, section_header

st.set_page_config(page_title="EDA | CrimeScope AI", page_icon="🔬", layout="wide")
load_css()
inject_sidebar_brand()

hero(
    "EDA Studio",
    "Distributions, missingness, correlations, outliers, and spatial summaries.",
    badges=["Pandas", "Plotly", "Quality Checks"],
)


@st.cache_data(ttl=180)
def load_df():
    from backend.services import get_crimes_df

    return get_crimes_df()


df = load_df()
if df.empty:
    st.warning("No data available. Generate sample data first.")
    st.stop()

section_header("Dataset overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Columns", len(df.columns))
c3.metric("Date span", f"{(df['Date'].max() - df['Date'].min()).days} days")
c4.metric("Memory", f"{df.memory_usage(deep=True).sum() / 1e6:.1f} MB")

with st.expander("Column dtypes & sample", expanded=False):
    st.write(df.dtypes.astype(str))
    st.dataframe(df.head(50), use_container_width=True)

tabs = st.tabs(["Missing Values", "Distributions", "Correlation", "Outliers", "Spatial"])

with tabs[0]:
    miss = df.isna().mean().sort_values(ascending=False) * 100
    miss = miss[miss > 0]
    if miss.empty:
        st.success("No missing values in the loaded frame.")
    else:
        st.plotly_chart(
            bar_chart(miss.index.tolist(), miss.values.tolist(), title="Missing % by column", color="#fbbf24"),
            use_container_width=True,
        )
    # Missingness heatmap sample
    sample = df.sample(min(500, len(df)), random_state=42)
    heat = sample.isna().astype(int)
    fig = px.imshow(heat.T, aspect="auto", color_continuous_scale="Oranges", title="Missing value heatmap (sample)")
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#152033"))
    st.plotly_chart(fig, use_container_width=True)

with tabs[1]:
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_col = st.selectbox("Categorical column", ["Primary Type", "Location Description", "District", "Community Area"])
    vc = df[cat_col].astype(str).value_counts().head(15)
    st.plotly_chart(bar_chart(vc.index.tolist(), vc.values.tolist(), title=f"Distribution – {cat_col}"), use_container_width=True)

    if num_cols:
        ncol = st.selectbox("Numeric column", num_cols)
        fig = px.histogram(df, x=ncol, nbins=40, title=f"Histogram – {ncol}")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#152033"))
        st.plotly_chart(fig, use_container_width=True)

        if "Primary Type" in df.columns:
            top_types = df["Primary Type"].value_counts().head(6).index
            sub = df[df["Primary Type"].isin(top_types)]
            fig = px.box(sub, x="Primary Type", y=ncol, title=f"Box plot – {ncol} by type")
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#152033"))
            st.plotly_chart(fig, use_container_width=True)

            fig = px.violin(sub, x="Primary Type", y=ncol, box=True, title=f"Violin – {ncol}")
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#152033"))
            st.plotly_chart(fig, use_container_width=True)

with tabs[2]:
    num = df.select_dtypes(include=[np.number])
    # Limit columns for readability
    prefer = [c for c in ["Latitude", "Longitude", "Beat", "District", "Ward", "Community Area", "Year", "hour", "day_of_week"] if c in num.columns]
    if len(prefer) < 2:
        prefer = num.columns[:8].tolist()
    st.plotly_chart(correlation_heatmap(num[prefer]), use_container_width=True)

with tabs[3]:
    if "Latitude" in df.columns:
        fig = px.scatter(
            df.sample(min(3000, len(df)), random_state=42),
            x="Longitude",
            y="Latitude",
            color="Primary Type" if "Primary Type" in df.columns else None,
            title="Spatial scatter (outlier / extent check)",
            opacity=0.5,
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#152033"))
        st.plotly_chart(fig, use_container_width=True)

with tabs[4]:
    for level in ["District", "Community Area", "Ward"]:
        if level in df.columns:
            top = df.groupby(level).size().sort_values(ascending=False).head(15)
            st.plotly_chart(
                bar_chart([str(i) for i in top.index], top.values.tolist(), title=f"Crimes by {level}"),
                use_container_width=True,
            )
