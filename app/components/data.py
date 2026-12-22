"""Cached data access for the dashboard (Streamlit-aware wrapper around src.data.loaders)."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.config import ROOT
from src.data import loaders
from src.features.drug_features import descriptor_table


def require_data() -> None:
    """Stop the page with an actionable message when the processed data has not been built."""
    if not loaders.data_available():
        st.error("Processed data not found. Build it once with `python scripts/prepare_data.py` "
                 "(downloads ~0.5 GB, takes about a minute), then reload this page.")
        st.stop()


@st.cache_data(show_spinner=False)
def response() -> pd.DataFrame:
    return loaders.load_response()


@st.cache_data(show_spinner=False)
def compounds() -> pd.DataFrame:
    return loaders.load_compounds()


@st.cache_data(show_spinner=False)
def cell_lines() -> pd.DataFrame:
    return loaders.load_cell_lines()


@st.cache_data(show_spinner=False)
def manifest() -> dict:
    return loaders.load_manifest()


@st.cache_data(show_spinner="Computing chemical descriptors...")
def compound_descriptors() -> pd.DataFrame:
    c = compounds()
    return pd.concat([c, descriptor_table(c["smiles"])], axis=1)


@st.cache_data(show_spinner=False)
def gene_expression(gene: str) -> pd.Series:
    return loaders.load_genes("expression", [gene])[gene]


@st.cache_data(show_spinner=False)
def gene_list(table: str) -> list[str]:
    return loaders.gene_columns(table)


@st.cache_data(show_spinner=False)
def eda_summary() -> dict | None:
    p = ROOT / "reports" / "eda_summary.json"
    return json.loads(p.read_text()) if p.exists() else None
