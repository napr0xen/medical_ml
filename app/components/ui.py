"""Shared UI building blocks."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from app.components import visuals
from src.config import get_settings

CSS = Path(__file__).resolve().parents[1] / "styles" / "theme.css"


def inject_theme() -> None:
    st.markdown(f"<style>{CSS.read_text()}</style>", unsafe_allow_html=True)


def disclaimer() -> None:
    st.markdown(
        f"<div class='disclaimer'><b>Research use only.</b> {get_settings().disclaimer}</div>",
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str) -> None:
    left, right = st.columns([5, 2], vertical_alignment="bottom")
    left.html(visuals.page_header_html(title, subtitle))
    with right:
        visuals.embed(visuals.curve_art(title), 100)


def coming_soon(milestone: str, planned: list[str]) -> None:
    st.info(f"This page is implemented in {milestone}.")
    st.markdown("**Planned content**\n" + "\n".join(f"- {p}" for p in planned))
