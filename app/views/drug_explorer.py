from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from rdkit.Chem import Draw

from app.components import charts, data, ui
from src.analysis import curves
from src.features.drug_features import parse_smiles


def render() -> None:
    ui.page_header("Drug Explorer", "Compounds, chemistry and observed (measured) sensitivity.")
    ui.disclaimer()
    data.require_data()
    resp, comp = data.response(), data.compound_descriptors()
    comp = comp[comp.compound_id.isin(resp.compound_id)].sort_values("name")
    q = st.text_input("Search compound name, target or mechanism", placeholder="e.g. selumetinib, MEK, HDAC")
    if q:
        mask = comp[["name", "moa", "target"]].fillna("").apply(lambda c: c.str.contains(q, case=False, regex=False)).any(axis=1)
        comp = comp[mask]
    if comp.empty:
        st.warning("No compounds match that search.")
        return
    label = comp.set_index("compound_id")["name"].fillna("(unnamed)")
    cid = st.selectbox("Compound", label.index, format_func=lambda i: f"{label[i]}  [{i}]")
    row = comp[comp.compound_id == cid].iloc[0]
    obs = resp[resp.compound_id == cid].merge(data.cell_lines()[["depmap_id", "lineage", "cell_line_name"]], on="depmap_id", how="left")

    a, b = st.columns([1, 2])
    mol = parse_smiles(row.smiles)
    with a:
        if mol is not None:
            st.markdown(Draw.MolsToGridImage([mol], molsPerRow=1, subImgSize=(300, 220), useSVG=True), unsafe_allow_html=True)
        else:
            st.info("No valid structure available for this compound.")
    with b:
        st.markdown(f"**Mechanism (Broad annotation):** {row.moa or 'n/a'}  \n**Reported targets:** {row.target or 'n/a'}  \n"
                    f"**Highest clinical phase annotated:** {row.phase or 'n/a'}")
        d1, d2 = st.columns(2), st.columns(2)
        d1[0].metric("Mol. weight", f"{row.mol_weight:.1f}" if pd.notna(row.mol_weight) else "n/a")
        d1[1].metric("LogP", f"{row.logp:.2f}" if pd.notna(row.logp) else "n/a")
        d2[0].metric("TPSA", f"{row.tpsa:.1f}" if pd.notna(row.tpsa) else "n/a")
        d2[1].metric("Cell lines measured", len(obs))
        st.code(row.smiles or "", language=None)

    st.subheader("Observed response across cell lines")
    st.caption(charts.AUC_NOTE + " These are measurements, not predictions.")
    m1, m2 = st.columns(2)
    fig = px.histogram(obs, x="auc", nbins=50, color_discrete_sequence=[charts.TEAL], title="Measured AUC distribution")
    m1.plotly_chart(charts.style(fig), width="stretch")
    top = obs.lineage.value_counts().head(12).index
    fig = px.box(obs[obs.lineage.isin(top)], x="lineage", y="auc", color_discrete_sequence=[charts.RUST], title="By lineage (12 largest)")
    m2.plotly_chart(charts.style(fig).update_xaxes(tickangle=-40), width="stretch")

    st.subheader("Fitted dose-response curves")
    st.caption("4-parameter log-logistic fits from the PRISM screen (0.0006-10 uM). Only well-behaved fits are drawn.")
    ok = obs[obs.apply(lambda r: curves.curve_is_plottable(r.upper_limit, r.lower_limit, r.slope, r.ec50_uM), axis=1)]
    names = ok.sort_values("auc").cell_line_name.fillna(ok.depmap_id)
    default = list(names.iloc[[0, len(names) // 2, -1]]) if len(names) >= 3 else list(names)
    pick = st.multiselect("Cell lines", list(names), default=default)
    grid = np.logspace(np.log10(curves.DOSES_UM[0]), np.log10(curves.DOSES_UM[-1]), 120)
    fig = go.Figure()
    for _, r in ok.assign(nm=names).query("nm in @pick").iterrows():
        fig.add_scatter(x=grid, y=curves.viability(grid, r.upper_limit, r.lower_limit, r.slope, r.ec50_uM), mode="lines",
                        name=f"{r.nm} (AUC {r.auc:.2f})")
    fig.update_xaxes(type="log", title="dose (uM)").update_yaxes(title="fitted viability (1 = untreated)")
    st.plotly_chart(charts.style(fig, 400), width="stretch")

    st.subheader("Compare with other compounds")
    others = st.multiselect("Add compounds", list(label.index), format_func=lambda i: label[i], max_selections=5)
    cmp = resp[resp.compound_id.isin([cid, *others])].assign(compound=lambda d: d.compound_id.map(label))
    fig = px.violin(cmp, x="compound", y="auc", box=True, color="compound", color_discrete_sequence=px.colors.qualitative.Safe)
    st.plotly_chart(charts.style(fig).update_layout(showlegend=False), width="stretch")
