from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from app.components import charts, data, ui


def render() -> None:
    ui.page_header("Dataset Explorer", "Sources, provenance, quality control and distributions.")
    ui.disclaimer()
    data.require_data()
    man, resp = data.manifest(), data.response()
    t1, t2, t3, t4, t5 = st.tabs(["Sources & citations", "Sample records", "Missingness", "Distributions & endpoints", "Preprocessing history"])
    with t1:
        for v in man["sources"].values():
            st.markdown(f"### {v['name']}\n- Release: `{v['version']}`  \n- Source: {v['source']}  \n- Repository: {v['repository']}  \n"
                        f"- Licence / terms: {v['license']}  \n- Citation: {v['citation']}")
            st.dataframe(pd.DataFrame([{"file": k, "md5": f['md5']} for k, f in v["files"].items()]), hide_index=True, width="stretch")
    with t2:
        st.caption("Experimental measurements (median over replicate curves).")
        st.dataframe(resp.sample(min(200, len(resp)), random_state=1).sort_values(["compound_id", "depmap_id"]), hide_index=True, width="stretch")
    with t3:
        miss = pd.Series(man["quality"]["raw_missingness"]).sort_values(ascending=False)
        st.caption("Share of missing values per column in the raw HTS002/all-screen curve file.")
        fig = px.bar(miss[miss > 0], orientation="h", color_discrete_sequence=[charts.RUST])
        st.plotly_chart(charts.style(fig).update_layout(showlegend=False).update_xaxes(tickformat=".0%"), width="stretch")
        r = man["quality"]["response"]
        st.info(f"IC50 is right-censored (no finite IC50) for {r['ic50_censored_fraction']:.1%} of compound x cell-line pairs, "
                "so AUC is used as the target; IC50 values are never treated as exact measurements.")
    with t4:
        desc = data.compound_descriptors()
        col = st.selectbox("Compound descriptor", ["mol_weight", "logp", "tpsa", "hbd", "hba", "rotatable_bonds", "aromatic_rings"])
        st.plotly_chart(charts.style(px.histogram(desc, x=col, nbins=60, color_discrete_sequence=[charts.TEAL], title=f"{col} across compounds")), width="stretch")
        fin = resp.dropna(subset=["ic50_uM"]).sample(min(5000, len(resp.dropna(subset=["ic50_uM"]))), random_state=0)
        fig = px.scatter(fin, x="auc", y=np.log10(fin.ic50_uM), opacity=0.25, color_discrete_sequence=[charts.TEAL], title="AUC vs log10 IC50 (non-censored pairs only)")
        fig.update_yaxes(title="log10 IC50 (uM)")
        st.plotly_chart(charts.style(fig), width="stretch")
        st.caption("Endpoints are never combined: AUC is defined for every pair, IC50 only where viability crosses 50%.")
    with t5:
        st.dataframe(pd.DataFrame(man["processing_operations"]), hide_index=True, width="stretch")
        st.caption(f"Built {man['build_date']}. Target direction: {man['target']['direction']}.")
