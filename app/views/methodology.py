from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from app.components import charts, ui
from src.analysis import curves

TEXT = """
### Research objective
Can machine learning predict how sensitive a cancer **cell line** is to a **compound**, given the compound's chemistry
and the cell line's molecular profile? Outputs are *experimental in-vitro* response estimates for research.
They are **not** clinical efficacy statements, patient suitability, or treatment recommendations.

### Datasets
- **Primary:** PRISM Repurposing 20Q2, screen HTS002 (Broad Institute): pooled viability profiling, 8 doses (4-fold from 10 uM).
  Corsello et al., *Nat Cancer* 2020.
- **Molecular features:** DepMap 22Q2 (CCLE) expression and damaging/hotspot mutation calls, joined on DepMap ID.
- **External validation (planned):** GDSC2, kept separate because assay, compounds and conventions differ.
- Licence status of PRISM/DepMap files could not be verified automatically and is recorded as such in the manifest.

### Response definitions
- **AUC** is the mean fitted viability over the screened dose range (verified: reproduces stored AUC, r = 0.99).
  **Lower AUC = stronger in-vitro killing.** Values above 1 mean the curve sits above untreated control.
- **IC50 / EC50** come from the same curve fits. IC50 is *right-censored* for ~46% of pairs (viability never reaches 50%),
  so it is not used as a target; EC50 contains degenerate values and is not used.
- Replicate/batch curves are collapsed by the median. Observations with AUC outside [0, 2] and cell lines failing STR profiling are removed.

### Validation design
Compound identity explains ~62% of AUC variance and cell-line identity ~4%, so random splits would be over-optimistic.
Models are evaluated on random pairs (reference only), **unseen cell lines**, **unseen compounds**, and **double cold-start**,
with preprocessing and feature selection fitted on training data only.

### Known scientific limitations
- Cell lines are not patients; in-vitro viability does not establish clinical effect.
- PRISM measures pooled short-term viability, not full pharmacology; some compounds are inactive at the tested doses (max 10 uM).
- Feature importance and associations describe model behaviour and correlations, not causal biology.
- Mutation and expression data come from a different release/time than the screen; some cell lines lack profiles.
"""


def render() -> None:
    ui.page_header("Research & methodology", "Objective, data, definitions, validation and limitations")
    ui.disclaimer()
    st.markdown(TEXT)
    playground()
    with st.expander("References"):
        st.markdown("- Corsello SM et al. (2020) *Nat Cancer* 1:235-248, doi:10.1038/s43018-019-0018-6\n"
                    "- Ghandi M et al. (2019) *Nature* 569:503-508 (CCLE)\n- DepMap 22Q2 Public, doi:10.6084/m9.figshare.19700056.v2")


def playground() -> None:
    """Interactive: reshape a 4-parameter curve and watch the AUC (the project's target) respond."""
    st.subheader("Try it: how AUC summarises a curve")
    st.caption("AUC is the mean fitted viability over the screened dose range (0.0006 to 10 uM, 8 doses). Move the sliders to see how curve shape sets the target value.")
    c1, c2 = st.columns([1, 2])
    with c1:
        log_ec50 = st.slider("Potency: log10 EC50 (uM)", -3.0, 1.5, -0.5, 0.1, help="Lower = the curve drops at a lower dose")
        slope = st.slider("Steepness (slope)", 0.5, 6.0, 2.0, 0.1)
        lower = st.slider("Maximal effect: viability floor", 0.0, 1.0, 0.1, 0.05, help="Viability the curve reaches at high dose")
        upper = 1.0
    ec50 = 10 ** log_ec50
    auc = curves.auc_from_params(upper, lower, slope, ec50)
    grid = np.logspace(np.log10(curves.DOSES_UM[0]), np.log10(curves.DOSES_UM[-1]), 200)
    v = curves.viability(grid, upper, lower, slope, ec50)
    fig = go.Figure()
    fig.add_scatter(x=grid, y=v, mode="lines", line=dict(color=charts.TEAL, width=3), fill="tozeroy", fillcolor="rgba(15,123,143,.12)", name="fitted curve")
    fig.add_scatter(x=curves.DOSES_UM, y=curves.viability(curves.DOSES_UM, upper, lower, slope, ec50), mode="markers", marker=dict(size=8, color="white", line=dict(color=charts.TEAL, width=2)), name="8 screened doses")
    fig.add_hline(y=auc, line_dash="dot", line_color=charts.RUST, annotation_text=f"mean viability = AUC {auc:.2f}", annotation_position="top right")
    fig.update_xaxes(type="log", title="dose (uM)").update_yaxes(title="fitted viability (1 = untreated)", range=[0, 1.1])
    with c2:
        st.plotly_chart(charts.style(fig, 340), width="stretch")
    verdict = "strongly sensitive" if auc < 0.5 else "moderately sensitive" if auc < 0.8 else "weak or no response in this dose range"
    st.metric("AUC from these settings", f"{auc:.3f}", help="Lower = more sensitive")
    st.caption(f"In this dataset an AUC like this would sit in the **{verdict}** part of the scale (cut-offs are illustrative, not clinical thresholds). "
               "A compound whose curve never falls within 10 uM has AUC near 1, even if it would act at a higher dose.")
