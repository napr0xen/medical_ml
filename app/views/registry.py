"""Page registry for the dashboard shell.

Each page is (url_path, title, icon, subtitle, milestone, planned content). Pages are
filled in by later milestones; until then they render an honest status panel.
"""
from __future__ import annotations

import importlib
from collections.abc import Callable

import streamlit as st

from app.components import ui

PAGES = [
    ("overview", "Research Overview", ":material/dashboard:", "Dataset, endpoint and model status at a glance.", "milestone 3",
     ["Drug / cell-line / observation counts", "Selected target endpoint", "Best validated model and metrics", "Dataset provenance"]),
    ("drugs", "Drug Explorer", ":material/science:", "Compounds, chemistry and observed sensitivity.", "milestone 3",
     ["Compound search and properties", "SMILES and targets", "Observed response across cell lines"]),
    ("cell-lines", "Cell-Line Explorer", ":material/biotech:", "Cancer lineages and molecular characteristics.", "milestone 3",
     ["Lineage filters", "Expression and mutation views", "Observed response patterns"]),
    ("predictor", "Drug Response Predictor", ":material/query_stats:", "Predicted in-vitro response for a drug and cell line.", "milestone 6",
     ["Drug and cell-line selection", "Predicted value with uncertainty", "Per-prediction explanation and limitations"]),
    ("model-lab", "Model Laboratory", ":material/experiment:", "Train, compare and evaluate models.", "milestone 6",
     ["Model comparison", "Cross-validation and residuals", "Experiment history"]),
    ("explainability", "Explainability", ":material/lightbulb:", "Statistical explanation of model behaviour.", "milestone 6",
     ["SHAP summaries", "Feature importance", "Individual explanations"]),
    ("datasets", "Dataset Explorer", ":material/database:", "Sources, metadata, missingness and provenance.", "milestone 3",
     ["Source metadata and citations", "Missingness", "Preprocessing history"]),
    ("methodology", "Research & Methodology", ":material/menu_book:", "Objective, methods, validation and limitations.", "milestone 3",
     ["Objective and dataset selection", "Validation design", "Limitations and licences"]),
]


IMPLEMENTED = {"overview": "overview", "drugs": "drug_explorer", "cell-lines": "cell_line_explorer",
               "datasets": "dataset_explorer", "methodology": "methodology", "predictor": "predictor",
               "model-lab": "model_lab", "explainability": "explainability"}


def _lazy(module: str) -> Callable[[], None]:
    def render() -> None:
        importlib.import_module(f"app.views.{module}").render()

    return render


def _make(title: str, subtitle: str, milestone: str, planned: list[str]) -> Callable[[], None]:
    def render() -> None:
        ui.page_header(title, subtitle)
        ui.disclaimer()
        ui.coming_soon(milestone, planned)

    return render


def build_pages() -> list:
    return [
        st.Page(_lazy(IMPLEMENTED[path]) if path in IMPLEMENTED else _make(t, sub, ms, pl), title=t, icon=ic, url_path=path, default=(path == "overview"))
        for path, t, ic, sub, ms, pl in PAGES
    ]
