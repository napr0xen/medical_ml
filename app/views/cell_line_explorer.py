from __future__ import annotations

import plotly.express as px
import streamlit as st

from app.components import charts, data, ui


def render() -> None:
    ui.page_header("Cancer Cell-Line Explorer", "Lineages, molecular characteristics and observed response patterns.")
    ui.disclaimer()
    data.require_data()
    resp, cells, comp = data.response(), data.cell_lines(), data.compounds()
    cells = cells[cells.depmap_id.isin(resp.depmap_id)].copy()
    cells["lineage"] = cells.lineage.fillna("unknown")
    lineages = st.multiselect("Filter by lineage", sorted(cells.lineage.unique()))
    if lineages:
        cells = cells[cells.lineage.isin(lineages)]
    q = st.text_input("Search cell line", placeholder="e.g. A549, MCF7")
    if q:
        cells = cells[cells.cell_line_name.fillna("").str.contains(q, case=False, regex=False) | cells.ccle_name.fillna("").str.contains(q, case=False, regex=False)]
    if cells.empty:
        st.warning("No cell lines match these filters.")
        return
    nm = cells.set_index("depmap_id").apply(lambda r: f"{r.cell_line_name or r.ccle_name} - {r.lineage}", axis=1)
    cid = st.selectbox("Cell line", nm.index, format_func=lambda i: f"{nm[i]}  [{i}]")
    row = cells[cells.depmap_id == cid].iloc[0]
    st.markdown(f"**Disease:** {row.primary_disease or 'n/a'}  \n**Subtype:** {row.disease_subtype or 'n/a'}  \n"
                f"**Primary / metastasis:** {row.primary_or_metastasis or 'n/a'}")
    k = st.columns(3)
    k[0].metric("Compounds measured", int((resp.depmap_id == cid).sum()))
    k[1].metric("Expression profile", "available" if row.has_expression else "missing")
    k[2].metric("Mutation profile", "available" if row.has_mutation else "missing")

    obs = resp[resp.depmap_id == cid].merge(comp[["compound_id", "name", "moa"]], on="compound_id", how="left")
    st.subheader("Observed response (measured)")
    c1, c2 = st.columns(2)
    fig = px.histogram(resp.sample(min(len(resp), 100_000), random_state=0), x="auc", nbins=70, opacity=0.5, color_discrete_sequence=[charts.GREY],
                       title="All cell lines (grey) vs this cell line (rust)")
    fig.add_histogram(x=obs.auc, nbinsx=70, marker_color=charts.RUST, opacity=0.7, histnorm="")
    fig.update_layout(barmode="overlay", showlegend=False)
    c1.plotly_chart(charts.style(fig), width="stretch")
    c2.markdown("**Most sensitive compounds in this cell line** (lowest measured AUC)")
    c2.dataframe(obs.sort_values("auc").head(15)[["name", "moa", "auc", "n_obs"]], hide_index=True, width="stretch")

    st.subheader("Molecular characteristics")
    if row.has_expression:
        gene = st.selectbox("Gene expression (log2 TPM+1)", data.gene_list("expression"), index=data.gene_list("expression").index("EGFR (1956)") if "EGFR (1956)" in data.gene_list("expression") else 0)
        e = data.gene_expression(gene).rename("expr").to_frame().join(cells.set_index("depmap_id").lineage, how="inner")
        fig = px.box(e, x="lineage", y="expr", points=False, color_discrete_sequence=[charts.TEAL], title=f"{gene} by lineage")
        if cid in e.index:
            fig.add_scatter(x=[e.loc[cid, "lineage"]], y=[e.loc[cid, "expr"]], mode="markers", marker=dict(size=12, color=charts.RUST), name="selected")
        st.plotly_chart(charts.style(fig).update_xaxes(tickangle=-40), width="stretch")
    else:
        st.info("No expression profile is available for this cell line.")
    if row.has_mutation:
        from src.data import loaders

        genes = loaders.gene_columns("mutations_damaging")
        mut = loaders.load_genes("mutations_damaging", genes).loc[cid]
        hit = [g for g, v in mut.items() if v == 1]
        st.markdown(f"**Damaging mutations recorded (DepMap 22Q2):** {len(hit)}")
        st.caption(", ".join(hit[:60]) + (" ..." if len(hit) > 60 else ""))
