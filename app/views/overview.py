from __future__ import annotations

import plotly.express as px
import streamlit as st

from app.components import charts, data, ui, visuals
from src.config import get_settings


def model_status() -> tuple[str, str]:
    """(status, detail) from the model registry; detail names the validation-selected model and its held-out metrics."""
    import json

    from src.models import model_registry

    best = model_registry.read_registry().get("best")
    if not best:
        return "Not trained", "No trained model artifact found. Train one with `python scripts/train_models.py --deploy`."
    meta = json.loads((model_registry.models_dir() / best["name"] / best["version"] / "metadata.json").read_text())
    pooled = meta["test_metrics"]["pooled"]
    return "Available", (f"`{best['name']}` v{best['version']} ({meta['validation_strategy']} split, held-out test): "
                         f"RMSE {pooled['rmse']:.3f}, Spearman {pooled['spearman']:.3f}, R\u00b2 {pooled['r2']:.3f}")


def render() -> None:
    ui.page_header("Research overview", "Experimental in-vitro drug response across cancer cell lines")
    ui.disclaimer()
    data.require_data()
    resp, comp, cells, man = data.response(), data.compounds(), data.cell_lines(), data.manifest()
    st.html(visuals.kpi_row([("Compounds", f"{resp.compound_id.nunique():,}", "structure-level IDs"),
                             ("Cancer cell lines", f"{resp.depmap_id.nunique():,}", "after STR and QC filters"),
                             ("Measured observations", f"{len(resp):,}", "median of replicate curves, not predicted"),
                             ("Target endpoint", get_settings().endpoint.upper(), "lower = more sensitive")]))
    status, detail = model_status()
    with st.container(border=True):
        m = st.columns([2, 5])
        m[0].metric("Model status", status)
        m[1].markdown(f"**Best validated model**  \n{detail}  \nSources: {len(man['sources'])} datasets (PRISM Repurposing 20Q2 response, DepMap 22Q2 molecular)")

    left, right = st.columns(2)
    fig = px.histogram(resp.sample(min(len(resp), 150_000), random_state=0), x="auc", nbins=80, color_discrete_sequence=[charts.TEAL],
                       title="Distribution of measured AUC")
    fig.update_xaxes(title="AUC (lower = more sensitive)")
    left.plotly_chart(charts.style(fig), width="stretch")
    lin = cells[cells.depmap_id.isin(resp.depmap_id)].lineage.value_counts().head(15).sort_values()
    fig2 = px.bar(lin, orientation="h", title="Cell lines per lineage (top 15)", color_discrete_sequence=[charts.TEAL])
    fig2.update_layout(showlegend=False).update_xaxes(title="cell lines").update_yaxes(title="")
    right.plotly_chart(charts.style(fig2), width="stretch")

    s = data.eda_summary()
    if s:
        st.subheader("Research highlights")
        st.markdown(
            f"- Compound identity alone explains **{s['var_explained_by_compound']:.0%}** of AUC variance; cell-line identity alone "
            f"explains **{s['var_explained_by_cell_line']:.0%}**. Models must therefore be validated on unseen compounds and unseen cell lines.\n"
            f"- **{s['flat_compounds_sd_lt_0.1']}** compounds show nearly uniform response across cell lines (AUC sd < 0.1).\n"
            f"- Expression varies strongly by lineage (lineage explains {s['pca_lineage_eta2_pc1']:.0%} of PC1 variance).")
    with st.expander("Dataset sources and provenance"):
        for k, v in man["sources"].items():
            st.markdown(f"**{v['name']}** (release {v['version']}) - [{v['source']}]({v['source']})  \n_Citation:_ {v['citation']}")
