"""Model Performance – leaderboard and evaluation visuals."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frontend.components.api_client import cached_metrics, inject_sidebar_brand, load_css
from frontend.components.charts import (
    confusion_matrix_fig,
    feature_importance_fig,
    model_leaderboard_fig,
    pr_curve_fig,
    roc_curve_fig,
)
from frontend.components.ui import hero, section_header
from backend.utils.helpers import load_json
from backend.config import get_config

st.set_page_config(page_title="Model Performance | CrimeScope AI", page_icon="🧠", layout="wide")
load_css()
inject_sidebar_brand()

hero(
    "Model Performance",
    "Compare classical ML models, inspect curves, feature importance, and SHAP global factors.",
    badges=["ROC-AUC", "SHAP", "Leaderboard"],
)

metrics = cached_metrics()
if isinstance(metrics, dict) and metrics.get("_error"):
    metrics = load_json(get_config().model.metrics_path, default={})

if not metrics or not metrics.get("models"):
    st.warning(
        "No trained models found. Run `make generate-sample && make train` "
        "or call `POST /train` on the API."
    )
    if st.button("Train models now (local)"):
        with st.spinner("Training all models — this may take a few minutes…"):
            from backend.ml.pipeline import run_training_pipeline

            result = run_training_pipeline()
            st.success(result["message"])
            st.rerun()
    st.stop()

section_header(
    f"Best model: {metrics.get('best_model')}",
    f"Selected by {metrics.get('metric', 'roc_auc')} = {metrics.get('best_score', 0):.4f} "
    f"| samples={metrics.get('n_samples')} features={metrics.get('n_features')}",
)

board = metrics.get("leaderboard") or []
st.plotly_chart(
    model_leaderboard_fig(board, metric=metrics.get("metric", "roc_auc")),
    use_container_width=True,
)
st.dataframe(pd.DataFrame(board), use_container_width=True)

model_names = list(metrics.get("models", {}).keys())
selected = st.selectbox("Inspect model", model_names, index=model_names.index(metrics["best_model"]) if metrics.get("best_model") in model_names else 0)
m = metrics["models"][selected]

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Accuracy", f"{m.get('accuracy', 0):.3f}")
c2.metric("Precision", f"{m.get('precision', 0):.3f}")
c3.metric("Recall", f"{m.get('recall', 0):.3f}")
c4.metric("F1", f"{m.get('f1_score', 0):.3f}")
c5.metric("ROC-AUC", f"{m.get('roc_auc', 0):.3f}")
c6.metric("PR-AUC", f"{m.get('pr_auc', 0):.3f}")

if m.get("best_params"):
    with st.expander("Best hyperparameters"):
        st.json(m["best_params"])
st.caption(f"Training time: {m.get('training_time_seconds', 0):.1f}s | CV score: {m.get('best_cv_score')}")

t1, t2, t3, t4 = st.tabs(["Curves", "Confusion Matrix", "Feature Importance", "SHAP Global"])

with t1:
    col_a, col_b = st.columns(2)
    roc = m.get("roc_curve") or {}
    pr = m.get("pr_curve") or {}
    with col_a:
        if roc:
            st.plotly_chart(roc_curve_fig(roc["fpr"], roc["tpr"], m.get("roc_auc", 0)), use_container_width=True)
    with col_b:
        if pr:
            st.plotly_chart(pr_curve_fig(pr["precision"], pr["recall"], m.get("pr_auc", 0)), use_container_width=True)
    lc = m.get("learning_curve")
    if lc:
        import plotly.graph_objects as go
        from frontend.components.charts import apply_layout

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=lc["train_sizes"], y=lc["train_scores_mean"], name="Train", line=dict(color="#0b7ea4")))
        fig.add_trace(go.Scatter(x=lc["train_sizes"], y=lc["val_scores_mean"], name="Validation", line=dict(color="#0f8a5f")))
        st.plotly_chart(apply_layout(fig, "Learning Curve"), use_container_width=True)
    cal = m.get("calibration_curve")
    if cal:
        import plotly.graph_objects as go
        from frontend.components.charts import apply_layout

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=cal["prob_pred"], y=cal["prob_true"], mode="lines+markers", name="Model"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect", line=dict(dash="dash")))
        st.plotly_chart(apply_layout(fig, "Calibration Curve"), use_container_width=True)

with t2:
    cm = m.get("confusion_matrix")
    if cm:
        st.plotly_chart(confusion_matrix_fig(cm), use_container_width=True)

with t3:
    fi = m.get("feature_importance") or {}
    if fi:
        st.plotly_chart(feature_importance_fig(fi), use_container_width=True)
    pi = m.get("permutation_importance") or {}
    if pi:
        st.plotly_chart(feature_importance_fig(pi), use_container_width=True)
        st.caption("Permutation importance (top features)")

with t4:
    shap_global = metrics.get("shap_global") or []
    if shap_global:
        shap_dict = {x["feature"]: x["importance"] for x in shap_global}
        st.plotly_chart(feature_importance_fig(shap_dict), use_container_width=True)
        st.dataframe(pd.DataFrame(shap_global), use_container_width=True)
    else:
        st.info("SHAP summary not available for this run.")
