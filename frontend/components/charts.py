"""Plotly chart helpers."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Source Sans 3, sans-serif", color="#152033"),
    margin=dict(l=40, r=20, t=50, b=40),
    colorway=["#0b7ea4", "#0f8a5f", "#b45309", "#c2410c", "#0369a1", "#0e7490", "#15803d"],
)


def apply_layout(fig: go.Figure, title: str = "") -> go.Figure:
    fig.update_layout(**PLOTLY_LAYOUT, title=title)
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.12)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.12)", zeroline=False)
    return fig


def bar_chart(labels: List[str], values: List[float], title: str = "", color: str = "#0b7ea4") -> go.Figure:
    fig = go.Figure(go.Bar(x=labels, y=values, marker_color=color))
    return apply_layout(fig, title)


def line_chart(x, y, title: str = "", name: str = "value") -> go.Figure:
    fig = go.Figure(go.Scatter(x=list(x), y=list(y), mode="lines+markers", name=name, line=dict(color="#0b7ea4", width=2)))
    return apply_layout(fig, title)


def pie_chart(labels: List[str], values: List[float], title: str = "") -> go.Figure:
    fig = go.Figure(go.Pie(labels=labels, values=values, hole=0.45))
    return apply_layout(fig, title)


def heatmap(z, x, y, title: str = "") -> go.Figure:
    fig = go.Figure(data=go.Heatmap(z=z, x=x, y=y, colorscale="Tealgrn"))
    return apply_layout(fig, title)


def roc_curve_fig(fpr, tpr, auc: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC (AUC={auc:.3f})", line=dict(color="#0b7ea4", width=3)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line=dict(dash="dash", color="#94a3b8")))
    return apply_layout(fig, "ROC Curve")


def pr_curve_fig(precision, recall, ap: float) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=recall,
            y=precision,
            mode="lines",
            name=f"PR (AP={ap:.3f})",
            line=dict(color="#0f8a5f", width=3),
            fill="tozeroy",
            fillcolor="rgba(15,138,95,0.12)",
        )
    )
    return apply_layout(fig, "Precision–Recall Curve")


def confusion_matrix_fig(cm: List[List[int]]) -> go.Figure:
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=["Pred 0", "Pred 1"],
            y=["Actual 0", "Actual 1"],
            colorscale="Blues",
            text=cm,
            texttemplate="%{text}",
            showscale=False,
        )
    )
    return apply_layout(fig, "Confusion Matrix")


def feature_importance_fig(features: Dict[str, float], top_n: int = 15) -> go.Figure:
    items = sorted(features.items(), key=lambda t: t[1], reverse=True)[:top_n]
    items = list(reversed(items))
    fig = go.Figure(
        go.Bar(
            x=[v for _, v in items],
            y=[k for k, _ in items],
            orientation="h",
            marker_color="#0b7ea4",
        )
    )
    return apply_layout(fig, "Feature Importance")


def model_leaderboard_fig(rows: List[Dict[str, Any]], metric: str = "roc_auc") -> go.Figure:
    df = pd.DataFrame(rows)
    if df.empty:
        return apply_layout(go.Figure(), "Model Leaderboard")
    df = df.sort_values(metric, ascending=True)
    fig = go.Figure(
        go.Bar(
            x=df[metric],
            y=df["model"],
            orientation="h",
            marker_color="#0f8a5f",
            text=[f"{v:.3f}" for v in df[metric]],
            textposition="outside",
        )
    )
    return apply_layout(fig, f"Model Comparison ({metric})")


def sunburst_from_counts(df: pd.DataFrame, path: List[str], values: str, title: str = "") -> go.Figure:
    fig = px.sunburst(df, path=path, values=values)
    fig.update_layout(**PLOTLY_LAYOUT, title=title)
    return fig


def treemap_from_counts(labels: List[str], values: List[float], title: str = "") -> go.Figure:
    fig = go.Figure(go.Treemap(labels=labels, parents=[""] * len(labels), values=values, marker=dict(colorscale="Teal")))
    return apply_layout(fig, title)


def radar_chart(categories: List[str], values: List[float], title: str = "") -> go.Figure:
    fig = go.Figure(
        go.Scatterpolar(
            r=values + [values[0]],
            theta=categories + [categories[0]],
            fill="toself",
            line=dict(color="#0b7ea4"),
        )
    )
    fig.update_layout(**PLOTLY_LAYOUT, title=title, polar=dict(bgcolor="rgba(0,0,0,0)"))
    return fig


def correlation_heatmap(df: pd.DataFrame, title: str = "Correlation Matrix") -> go.Figure:
    corr = df.corr(numeric_only=True)
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=list(corr.columns),
            y=list(corr.index),
            colorscale="RdBu",
            zmid=0,
        )
    )
    return apply_layout(fig, title)


def hourly_heatmap(df: pd.DataFrame) -> go.Figure:
    if "hour" not in df.columns or "day_of_week" not in df.columns:
        return apply_layout(go.Figure(), "Hour × Weekday Heatmap")
    pivot = (
        df.groupby(["day_of_week", "hour"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=range(7), columns=range(24), fill_value=0)
    )
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=list(range(24)),
            y=days,
            colorscale="Viridis",
        )
    )
    return apply_layout(fig, "Crime Intensity: Hour × Weekday")
