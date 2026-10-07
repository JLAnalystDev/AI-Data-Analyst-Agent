from __future__ import annotations

from typing import Any, Dict

import streamlit as st


def create_layout() -> Dict[str, Any]:
    """Return common layout metadata used by the dashboard."""
    return {"page_title": "AI Data Analyst Agent", "layout": "wide"}


def render_dashboard_header(title: str, subtitle: str) -> None:
    st.markdown(f"## {title}")
    if subtitle:
        st.caption(subtitle)
