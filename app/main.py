"""Streamlit entry point: `streamlit run app/main.py`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from app.components import ui  # noqa: E402
from app.pages.registry import build_pages  # noqa: E402
from src.config import get_settings  # noqa: E402

st.set_page_config(page_title=get_settings().name, page_icon=":material/biotech:", layout="wide")
ui.inject_theme()
with st.sidebar:
    st.markdown(f"### {get_settings().name}")
    st.caption(f"v{get_settings().version} · in-vitro research tool")
st.navigation(build_pages()).run()
