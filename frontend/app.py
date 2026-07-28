"""CrimeScope AI – Streamlit landing page / home dashboard."""

from __future__ import annotations

import base64
import sys
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frontend.components.api_client import (  # noqa: E402
    api_available,
    get_stats,
    inject_sidebar_brand,
    load_css,
)
from frontend.components.ui import nav_cards, render_kpi_row, section_header  # noqa: E402

ASSETS = ROOT / "frontend" / "assets" / "images"


def _img_data_uri(path: Path) -> str:
    raw = path.read_bytes()
    mime = "image/jpeg" if path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


st.set_page_config(
    page_title="CrimeScope AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_css()
inject_sidebar_brand()
st.sidebar.caption("Navigate using the pages menu above.")

stats = get_stats()
online = api_available()

hero_uri = _img_data_uri(ASSETS / "hero_chicago.jpg")
ops_uri = _img_data_uri(ASSETS / "ops_desk.jpg")
night_uri = _img_data_uri(ASSETS / "night_patrol.jpg")

# ── Hero: one composition (brand + headline + CTA + dominant image) ─────────
components.html(
    f"""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@700;800&family=Source+Sans+3:wght@400;600&display=swap');
      .cs-land {{
        position: relative;
        width: 100%;
        min-height: 420px;
        border-radius: 22px;
        overflow: hidden;
        font-family: 'Source Sans 3', sans-serif;
        color: #fff;
        box-shadow: 0 18px 48px rgba(15, 30, 50, 0.22);
        animation: rise 0.85s ease-out both;
      }}
      .cs-land img.bg {{
        position: absolute; inset: 0;
        width: 100%; height: 100%;
        object-fit: cover;
        transform: scale(1.04);
        animation: kenburns 18s ease-in-out infinite alternate;
      }}
      .cs-land .veil {{
        position: absolute; inset: 0;
        background: linear-gradient(105deg,
          rgba(8, 28, 42, 0.88) 0%,
          rgba(8, 28, 42, 0.62) 42%,
          rgba(8, 28, 42, 0.28) 100%);
      }}
      .cs-land .scan {{
        position: absolute; left: 0; right: 0; height: 2px;
        background: linear-gradient(90deg, transparent, rgba(56, 189, 248, 0.85), transparent);
        animation: scan 4.5s linear infinite;
        opacity: 0.7;
      }}
      .cs-land .copy {{
        position: relative; z-index: 2;
        padding: 2.6rem 2.4rem 2.2rem;
        max-width: 560px;
      }}
      .cs-land .brand {{
        font-family: 'Manrope', sans-serif;
        font-size: clamp(2.4rem, 5vw, 3.4rem);
        font-weight: 800;
        letter-spacing: -0.03em;
        margin: 0 0 0.55rem 0;
        line-height: 1.02;
        animation: rise 0.9s 0.1s ease-out both;
      }}
      .cs-land .tag {{
        display: inline-flex; align-items: center; gap: 0.4rem;
        font-size: 0.78rem; font-weight: 700; letter-spacing: 0.08em;
        text-transform: uppercase; color: #9fdbef;
        margin-bottom: 0.85rem;
        animation: rise 0.9s 0.18s ease-out both;
      }}
      .cs-land .tag::before {{
        content: ""; width: 8px; height: 8px; border-radius: 50%;
        background: #34d399; box-shadow: 0 0 0 4px rgba(52,211,153,0.25);
        animation: blink 2s infinite;
      }}
      .cs-land .line {{
        font-size: 1.08rem; line-height: 1.55; color: rgba(255,255,255,0.9);
        margin: 0 0 1.4rem 0; max-width: 460px;
        animation: rise 0.9s 0.25s ease-out both;
      }}
      .cs-land .ctas {{
        display: flex; flex-wrap: wrap; gap: 0.65rem;
        animation: rise 0.9s 0.35s ease-out both;
      }}
      .cs-land .cta {{
        display: inline-block; padding: 0.72rem 1.15rem;
        border-radius: 999px; font-weight: 700; font-size: 0.92rem;
        text-decoration: none; color: #073447;
        background: linear-gradient(135deg, #7dd3fc, #5eead4);
        box-shadow: 0 8px 22px rgba(14,165,233,0.28);
        transition: transform 0.15s ease;
      }}
      .cs-land .cta.ghost {{
        background: rgba(255,255,255,0.12);
        color: #fff; border: 1px solid rgba(255,255,255,0.35);
        box-shadow: none;
      }}
      .cs-land .badge-row {{
        position: absolute; right: 1.4rem; bottom: 1.2rem; z-index: 2;
        display: flex; gap: 0.45rem; flex-wrap: wrap; justify-content: flex-end;
        max-width: 46%;
        animation: rise 1s 0.4s ease-out both;
      }}
      .cs-land .chip {{
        padding: 0.35rem 0.7rem; border-radius: 999px;
        font-size: 0.72rem; font-weight: 700; letter-spacing: 0.03em;
        background: rgba(255,255,255,0.14);
        border: 1px solid rgba(255,255,255,0.28);
        backdrop-filter: blur(8px);
        color: #eaf6fb;
      }}
      @keyframes rise {{
        from {{ opacity: 0; transform: translateY(16px); }}
        to {{ opacity: 1; transform: translateY(0); }}
      }}
      @keyframes kenburns {{
        from {{ transform: scale(1.04) translate(0,0); }}
        to {{ transform: scale(1.1) translate(-1.5%, -1%); }}
      }}
      @keyframes scan {{
        0% {{ top: 8%; opacity: 0; }}
        10% {{ opacity: 0.8; }}
        90% {{ opacity: 0.8; }}
        100% {{ top: 90%; opacity: 0; }}
      }}
      @keyframes blink {{
        0%, 100% {{ opacity: 1; }}
        50% {{ opacity: 0.35; }}
      }}
      @media (max-width: 720px) {{
        .cs-land {{ min-height: 480px; }}
        .cs-land .badge-row {{ position: relative; right: auto; bottom: auto; max-width: 100%;
          padding: 0 1.5rem 1.4rem; }}
        .cs-land .copy {{ padding: 2rem 1.4rem 1rem; }}
      }}
    </style>
    <div class="cs-land">
      <img class="bg" src="{hero_uri}" alt="Chicago skyline at dusk" />
      <div class="veil"></div>
      <div class="scan"></div>
      <div class="copy">
        <div class="tag">Public Safety Intelligence</div>
        <h1 class="brand">CrimeScope AI</h1>
        <p class="line">Predict tomorrow’s crime hotspots across Chicago — so patrols arrive before risk peaks.</p>
        <div class="ctas">
          <span class="cta">Open Prediction →</span>
          <span class="cta ghost">Explore Hotspots</span>
        </div>
      </div>
      <div class="badge-row">
        <span class="chip">Classical ML</span>
        <span class="chip">SHAP Explainability</span>
        <span class="chip">Grid Hotspots</span>
      </div>
    </div>
    """,
    height=460,
    scrolling=False,
)

st.caption(
    "Use the **sidebar pages** to open Prediction, Hotspot Explorer, Trends, and Model Performance."
)
if online:
    st.success("● Command link online — API connected")
else:
    st.warning("● Local mode — start the API for live endpoints")

# ── Situation board KPIs ────────────────────────────────────────────────────
section_header("City Situation Board", "Live snapshot from the loaded Chicago crime window.")
render_kpi_row(
    [
        {
            "label": "Total Crimes",
            "value": f"{stats.get('total_crimes', 0):,}",
            "icon": "▣",
        },
        {
            "label": "Active Hotspots",
            "value": f"{stats.get('hotspots', 0):,}",
            "icon": "◎",
            "delta": "Last 7 days",
            "delta_class": "up",
        },
        {
            "label": "Avg Daily Crimes",
            "value": f"{stats.get('average_daily_crimes', 0):,.1f}",
            "icon": "▤",
        },
        {
            "label": "Crime Growth",
            "value": f"{stats.get('crime_growth', 0):+.1f}%",
            "icon": "↗",
            "delta": "30-day vs prior",
            "delta_class": "up" if stats.get("crime_growth", 0) > 0 else "down",
        },
        {
            "label": "Arrest Rate",
            "value": f"{stats.get('arrest_rate', 0):.1f}%",
            "icon": "✓",
        },
        {
            "label": "Domestic %",
            "value": f"{stats.get('domestic_crime_pct', 0):.1f}%",
            "icon": "◉",
        },
        {
            "label": "Safest Area",
            "value": str(stats.get("safest_area") or "—")[:22],
            "icon": "◇",
        },
        {
            "label": "Most Dangerous",
            "value": str(stats.get("most_dangerous_area") or "—")[:22],
            "icon": "⚠",
        },
    ]
)

# ── Field & ops story strip ─────────────────────────────────────────────────
st.markdown("---")
section_header(
    "From street to command desk",
    "Built for analysts and patrol planners who need clear hotspot signals.",
)

c1, c2 = st.columns(2, gap="large")
with c1:
    components.html(
        f"""
        <style>
          .story {{
            border-radius: 18px; overflow: hidden; position: relative;
            box-shadow: 0 10px 28px rgba(21,32,51,0.12);
            animation: up 0.8s ease-out both;
            font-family: 'Source Sans 3', sans-serif;
          }}
          .story img {{ width: 100%; height: 250px; object-fit: cover; display: block;
            transition: transform 8s ease; }}
          .story:hover img {{ transform: scale(1.05); }}
          .story .cap {{
            position: absolute; left: 0; right: 0; bottom: 0;
            padding: 1.1rem 1.15rem 1rem;
            background: linear-gradient(transparent, rgba(8,24,36,0.88));
            color: #fff;
          }}
          .story h3 {{ margin: 0 0 0.25rem; font-size: 1.15rem; font-weight: 800; }}
          .story p {{ margin: 0; font-size: 0.88rem; opacity: 0.9; line-height: 1.4; }}
          @keyframes up {{ from {{opacity:0; transform:translateY(12px)}} to {{opacity:1; transform:none}} }}
        </style>
        <div class="story">
          <img src="{night_uri}" alt="Night street under streetlights" />
          <div class="cap">
            <h3>Street-level risk</h3>
            <p>Spot corridors where crime density and night activity spike before the next week.</p>
          </div>
        </div>
        """,
        height=260,
        scrolling=False,
    )
with c2:
    components.html(
        f"""
        <style>
          .story {{
            border-radius: 18px; overflow: hidden; position: relative;
            box-shadow: 0 10px 28px rgba(21,32,51,0.12);
            animation: up 0.9s 0.1s ease-out both;
            font-family: 'Source Sans 3', sans-serif;
          }}
          .story img {{ width: 100%; height: 250px; object-fit: cover; display: block;
            transition: transform 8s ease; }}
          .story:hover img {{ transform: scale(1.05); }}
          .story .cap {{
            position: absolute; left: 0; right: 0; bottom: 0;
            padding: 1.1rem 1.15rem 1rem;
            background: linear-gradient(transparent, rgba(8,24,36,0.88));
            color: #fff;
          }}
          .story h3 {{ margin: 0 0 0.25rem; font-size: 1.15rem; font-weight: 800; }}
          .story p {{ margin: 0; font-size: 0.88rem; opacity: 0.9; line-height: 1.4; }}
          @keyframes up {{ from {{opacity:0; transform:translateY(12px)}} to {{opacity:1; transform:none}} }}
        </style>
        <div class="story">
          <img src="{ops_uri}" alt="Police operations desk with city map" />
          <div class="cap">
            <h3>Command-ready briefings</h3>
            <p>SHAP explanations and patrol recommendations for every hotspot call.</p>
          </div>
        </div>
        """,
        height=260,
        scrolling=False,
    )

# ── Modules ─────────────────────────────────────────────────────────────────
st.markdown("---")
section_header("Platform Modules", "Jump into prediction, maps, trends, and model diagnostics.")
nav_cards(
    [
        {
            "icon": "🎯",
            "title": "Prediction",
            "desc": "Score any location for hotspot risk with SHAP explanations and action recommendations.",
        },
        {
            "icon": "🗺️",
            "title": "Hotspot Explorer",
            "desc": "Interactive Chicago maps — heatmaps, clusters, hexbins, and predicted grids.",
        },
        {
            "icon": "📈",
            "title": "Crime Trends",
            "desc": "Temporal patterns across hours, days, seasons, holidays, and neighbourhoods.",
        },
        {
            "icon": "🧠",
            "title": "Model Performance",
            "desc": "Leaderboard across classical models with ROC, PR, SHAP, and learning curves.",
        },
        {
            "icon": "🔬",
            "title": "EDA Studio",
            "desc": "Distributions, correlations, missingness, and spatial comparisons.",
        },
        {
            "icon": "⚙️",
            "title": "Settings",
            "desc": "Tune grid size, hotspot threshold, and prediction window for experiments.",
        },
    ]
)

# ── How it works + quick start ──────────────────────────────────────────────
st.markdown("---")
col1, col2 = st.columns(2, gap="large")
with col1:
    section_header("How the watch works")
    st.markdown(
        """
1. **Ingest** Chicago crime records  
2. **Grid** the city into configurable cells  
3. **Engineer** temporal, spatial, and historical features  
4. **Label** hotspots when weekly crimes exceed a threshold  
5. **Train** classical models and select by ROC-AUC  
6. **Explain** every prediction with SHAP factors  
        """
    )
with col2:
    section_header("Quick start")
    st.code(
        "make generate-sample\n"
        "make train\n"
        "make api\n"
        "make frontend",
        language="bash",
    )
    top = stats.get("top_crime_types") or {}
    if top:
        st.markdown("**Top crime types in view**")
        for k, v in list(top.items())[:5]:
            st.markdown(f"- **{k}**: {v:,}")
