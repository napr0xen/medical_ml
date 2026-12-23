"""Streamlit entry point: `streamlit run app/main.py`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from app.components import ui, visuals  # noqa: E402
from app.views.registry import build_pages  # noqa: E402
from src.config import get_settings  # noqa: E402

st.set_page_config(page_title=get_settings().name, page_icon=":material/biotech:", layout="wide")
ui.inject_theme()
with st.sidebar:
    mark, name = st.columns([1, 4], vertical_alignment="center")
    mark.image(visuals.logo_mark(34), width=34)
    name.html(f'<div class="brand-name">{get_settings().name}</div><div class="brand-sub">v{get_settings().version} · in-vitro research tool</div>')
st.navigation(build_pages()).run()
