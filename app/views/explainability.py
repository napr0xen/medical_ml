from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from app.components import charts, data, ui
from src.config import ROOT

DIR = ROOT / "reports" / "explainability"


@st.cache_data(show_spinner=False)
def _load() -> tuple[dict, pd.DataFrame] | None:
    p = DIR / "global_explanations.json"
    if not p.exists():
        return None
    return json.loads(p.read_text()), pd.read_parquet(DIR / "shap_sample.parquet")


def render() -> None:
    ui.page_header("Explainability", "How the fitted model uses its inputs (statistical explanation, not biological causation)")
    ui.disclaimer()
    st.warning("**Feature importance and SHAP values describe model behaviour on associations in the training data. They do not show that a gene, "
               "mutation or chemical property causes drug sensitivity.** Drug features here largely encode compound identity.")
    loaded = _load()
    if loaded is None:
        st.info("No explainability report found. Generate it with `python scripts/run_explainability.py` after training a model.")
        return
    s, sample = loaded
    st.caption(f"Model `{s['model']}` v{s['version']} - {s['shap_rows']:,} SHAP rows and {s['permutation_rows']:,} permutation rows from the {s['partition']} partition.")
    t1, t2, t3, t4 = st.tabs(["Global importance", "SHAP effects", "Partial dependence", "Individual prediction"])
    g = s["global"]
    with t1:
        a, b = st.columns(2)
        share = pd.Series(g["group_share_of_mean_abs_shap"]).sort_values()
        a.plotly_chart(charts.style(px.bar(share, orientation="h", title="Share of mean |SHAP| by feature group", color_discrete_sequence=[charts.TEAL])
                                    .update_layout(showlegend=False).update_xaxes(tickformat=".0%", title="").update_yaxes(title="")), width="stretch")
        pg = pd.DataFrame(s["group_permutation"]).sort_values("rmse_increase_mean")
        b.plotly_chart(charts.style(px.bar(pg, x="rmse_increase_mean", y="group", orientation="h", error_x="rmse_increase_sd", title="Group permutation: RMSE increase when shuffled",
                                           color_discrete_sequence=[charts.TEAL], labels={"rmse_increase_mean": "RMSE increase"}).update_yaxes(title="")), width="stretch")
        top = pd.DataFrame(g["top_features"]).sort_values("mean_abs_shap").tail(20)
        st.plotly_chart(charts.style(px.bar(top, x="mean_abs_shap", y="label", color="group", orientation="h", title="Top 20 features by mean |SHAP|").update_yaxes(title=""), 520), width="stretch")
        ip = g["interaction_proxy"]
        st.caption(f"Interaction proxy: {ip['cell_side_within_compound_fraction']:.0%} of the variance of the summed cell-side SHAP is within-compound, but cell-side SHAP variance "
                   f"is only {ip['cell_to_drug_variance_ratio']:.0%} of the drug-side variance. SHAP interaction values were not computed.")
        st.dataframe(pd.DataFrame(s["feature_permutation_top15"])[["label", "rmse_increase_mean", "rmse_increase_sd"]].round(4), hide_index=True, width="stretch")
    with t2:
        feats = [f["feature"] for f in g["top_features"][:15] if f["feature"] in sample.columns]
        labels = {f["feature"]: f["label"] for f in g["top_features"]}
        f = st.selectbox("Feature", feats, format_func=lambda x: labels[x])
        df = pd.DataFrame({"feature value": sample[f], "SHAP value": sample[f"shap::{f}"]})
        st.plotly_chart(charts.style(px.scatter(df, x="feature value", y="SHAP value", opacity=0.4, color_discrete_sequence=[charts.TEAL], title=f"SHAP dependence: {labels[f]}")), width="stretch")
        st.caption("Positive SHAP raises the predicted AUC (less sensitive). Feature values are standardised on training data.")
    with t3:
        pdp = s["partial_dependence"]
        k = st.selectbox("Feature ", list(pdp), format_func=lambda x: pdp[x]["label"])
        st.plotly_chart(charts.style(px.line(pd.DataFrame(pdp[k]), x="grid", y="average_prediction", markers=True, title=f"Partial dependence: {pdp[k]['label']}",
                                             color_discrete_sequence=[charts.RUST])), width="stretch")
        st.caption("Average predicted AUC as one standardised feature varies with the others as observed. Marginal association only.")
    with t4:
        from app.views.predictor import get_predictor
        from src.models import model_registry

        if not model_registry.read_registry().get("best"):
            st.info("No registered model to explain.")
            return
        data.require_data()
        pred = get_predictor()
        comp, cells = data.compounds(), data.cell_lines()
        cid = st.selectbox("Compound", comp[comp.smiles_valid].compound_id, format_func=lambda i: comp.set_index("compound_id").name.get(i) or i, key="xc")
        did = st.selectbox("Cell line", cells[cells.has_expression & cells.depmap_id.isin(pred.expr.index)].depmap_id,
                           format_func=lambda i: cells.set_index("depmap_id").cell_line_name.get(i) or i, key="xd")
        ex = pred.explain(did, compound_id=cid, top=15)
        if ex is None:
            st.info("The registered model type has no SHAP explanation.")
        else:
            st.metric("Model prediction (AUC)", f"{ex['prediction']:.3f}", delta=f"{ex['prediction'] - ex['base_value']:+.3f} vs. model baseline {ex['base_value']:.3f}", delta_color="off")
            df = pd.DataFrame(ex["top_contributions"]).iloc[::-1]
            st.plotly_chart(charts.style(px.bar(df, x="contribution", y="label", color="group", orientation="h", title="Top contributions for this pair").update_yaxes(title=""), 480), width="stretch")
            st.dataframe(pd.Series(ex["group_contributions"], name="summed SHAP").round(4).to_frame(), width="stretch")
