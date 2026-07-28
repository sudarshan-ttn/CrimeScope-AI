"""Frontend shared utilities and API client."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import streamlit as st

from backend.config import ROOT_DIR, get_config


def load_css() -> None:
    css_path = ROOT_DIR / "frontend" / "assets" / "styles.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)


def api_base() -> str:
    return get_config().frontend.api_base_url.rstrip("/")


def api_get(path: str, params: Optional[Dict[str, Any]] = None, timeout: float = 30.0) -> Any:
    url = f"{api_base()}{path}"
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            return resp.json()
    except Exception as exc:  # noqa: BLE001
        return {"_error": str(exc)}


def api_post(path: str, payload: Dict[str, Any], timeout: float = 600.0) -> Any:
    url = f"{api_base()}{path}"
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            return resp.json()
    except Exception as exc:  # noqa: BLE001
        return {"_error": str(exc)}


def api_available() -> bool:
    data = api_get("/health", timeout=3.0)
    return isinstance(data, dict) and data.get("status") == "ok"


@st.cache_data(ttl=120, show_spinner=False)
def cached_statistics() -> Dict[str, Any]:
    return api_get("/statistics")


@st.cache_data(ttl=120, show_spinner=False)
def cached_metrics() -> Dict[str, Any]:
    return api_get("/model-metrics")


@st.cache_data(ttl=60, show_spinner=False)
def cached_hotspots(limit: int = 100) -> Dict[str, Any]:
    return api_get("/hotspots", params={"limit": limit})


def local_statistics_fallback() -> Dict[str, Any]:
    """Compute stats directly when API is offline."""
    try:
        from backend.services import StatisticsService

        return StatisticsService.compute()
    except Exception:  # noqa: BLE001
        return {
            "total_crimes": 0,
            "hotspots": 0,
            "safest_area": "—",
            "most_dangerous_area": "—",
            "average_daily_crimes": 0,
            "crime_growth": 0,
            "arrest_rate": 0,
            "domestic_crime_pct": 0,
            "top_crime_types": {},
            "by_district": {},
            "by_hour": {},
        }


def get_stats() -> Dict[str, Any]:
    data = cached_statistics()
    if isinstance(data, dict) and "_error" in data:
        return local_statistics_fallback()
    return data


def inject_sidebar_brand() -> None:
    st.sidebar.title("CrimeScope AI")
    st.sidebar.caption("Hotspot Intelligence")
