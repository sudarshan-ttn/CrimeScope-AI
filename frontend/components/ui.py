"""Reusable UI components using native Streamlit widgets."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import streamlit as st


def render_kpi_row(cards: List[Dict[str, Any]]) -> None:
    """Render KPI metrics in responsive column rows."""
    if not cards:
        return
    # Two rows of up to 4 metrics keeps layout readable
    for start in range(0, len(cards), 4):
        chunk = cards[start : start + 4]
        cols = st.columns(len(chunk))
        for col, card in zip(cols, chunk):
            with col:
                label = f"{card.get('icon', '◆')} {card['label']}"
                delta = card.get("delta")
                st.metric(
                    label=label,
                    value=card["value"],
                    delta=delta,
                    delta_color="inverse" if card.get("delta_class") == "up" else "normal",
                )


def section_header(title: str, subtitle: str = "") -> None:
    st.subheader(title)
    if subtitle:
        st.caption(subtitle)


def risk_badge(level: str) -> None:
    """Show a colour-coded risk level using Streamlit status helpers."""
    key = (level or "Moderate").strip().lower()
    label = f"Risk: {level.upper()}"
    if key == "low":
        st.success(label)
    elif key == "moderate":
        st.warning(label)
    elif key in {"high", "critical"}:
        st.error(label)
    else:
        st.info(label)


def explanation_list(factors: List[Dict[str, Any]]) -> None:
    if not factors:
        st.info("No explanation factors available.")
        return
    for f in factors:
        direction = f.get("direction", "")
        contrib = float(f.get("contribution", 0) or 0)
        label = f.get("human_label") or f.get("feature", "Factor")
        arrow = "↑ risk" if "increase" in direction else "↓ risk"
        st.markdown(f"**{label}** — `{contrib:+.4f}` ({arrow})")


def recommendation_list(actions: List[str]) -> None:
    if not actions:
        return
    for a in actions:
        st.markdown(f"- {a}")


def hero(
    brand: str,
    subtitle: str,
    badges: Optional[List[str]] = None,
) -> None:
    st.title(brand)
    st.write(subtitle)
    if badges:
        st.caption(" · ".join(badges))


def nav_cards(items: List[Dict[str, str]]) -> None:
    """Render module cards with native Streamlit containers."""
    if not items:
        return
    for start in range(0, len(items), 3):
        chunk = items[start : start + 3]
        cols = st.columns(len(chunk))
        for col, it in zip(cols, chunk):
            with col:
                with st.container(border=True):
                    st.markdown(f"### {it.get('icon', '▸')} {it['title']}")
                    st.write(it["desc"])


def panel_start() -> None:
    """No-op kept for compatibility."""
    return None


def panel_end() -> None:
    """No-op kept for compatibility."""
    return None
