from __future__ import annotations

import streamlit as st

from app.components import ui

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
    ui.page_header("Research & Methodology", "Objective, data, definitions, validation and limitations.")
    ui.disclaimer()
    st.markdown(TEXT)
    with st.expander("References"):
        st.markdown("- Corsello SM et al. (2020) *Nat Cancer* 1:235-248, doi:10.1038/s43018-019-0018-6\n"
                    "- Ghandi M et al. (2019) *Nature* 569:503-508 (CCLE)\n- DepMap 22Q2 Public, doi:10.6084/m9.figshare.19700056.v2")
