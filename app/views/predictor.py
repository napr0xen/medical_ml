from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.components import charts, data, ui
from src.models import model_registry
from src.models.prediction import Predictor

SCENARIO_LABEL = {"random": "random pairs (optimistic)", "cell_line": "unseen cell lines", "compound": "unseen compounds",
                  "double_cold": "unseen compound AND cell line", "scaffold": "unseen chemical scaffolds"}


@st.cache_resource(show_spinner="Loading registered model...")
def get_predictor() -> Predictor:
    return Predictor()


def _interval_for(pred, meta: dict) -> tuple[str, dict | None]:
    """Choose the conformal interval whose validation scenario matches what is novel about this request."""
    gen = meta.get("generalization", {})
    new_c = any("compound was not" in w or "Out of domain" in w or "could not be parsed" in w for w in pred.warnings)
    new_l = any("cell line was not" in w for w in pred.warnings)
    key = "double_cold" if new_c and new_l else "compound" if new_c else "cell_line" if new_l else "random"
    iv = gen.get(key, {}).get("interval_90") if gen else None
    if iv is None and key == "random":
        iv = meta.get("uncertainty", {}).get("90")
    return key, iv


def render() -> None:
    ui.page_header("Drug response predictor", "Predicted in-vitro response (PRISM AUC) of a cancer cell line to a compound")
    ui.disclaimer()
    data.require_data()
    if not model_registry.read_registry().get("best"):
        st.warning("No trained model is registered yet. Train one with `python scripts/train_models.py --deploy` and reload.")
        return
    try:
        pred = get_predictor()
    except (FileNotFoundError, ValueError, KeyError) as e:  # missing / tampered artifact
        st.error(f"The registered model could not be loaded safely: {e}")
        return
    meta = pred.meta
    comp, cells = data.compounds(), data.cell_lines()
    comp = comp[comp.smiles_valid & comp.compound_id.isin(data.response().compound_id)].sort_values("name")
    cells = cells[cells.has_expression & cells.depmap_id.isin(pred.expr.index)].sort_values("cell_line_name")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("1. Compound")
        cid = st.selectbox("Compound", comp.compound_id, format_func=lambda i: f"{comp.set_index('compound_id').name.get(i) or i}  [{i}]")
        row = comp[comp.compound_id == cid].iloc[0]
        st.caption(f"Mechanism: {row.get('moa') or 'n/a'} - Targets: {row.get('target') or 'n/a'} - Phase annotation: {row.get('phase') or 'n/a'}")
        st.code(row.smiles, language=None)
        with st.expander("Or test a custom SMILES (out-of-domain demonstration)"):
            custom = st.text_input("SMILES", "", help="Overrides the selected compound when filled in.")
    with c2:
        st.subheader("2. Cancer cell line")
        lin = st.selectbox("Lineage filter", ["(all)"] + sorted(cells.lineage.dropna().unique()))
        sub = cells if lin == "(all)" else cells[cells.lineage == lin]
        did = st.selectbox("Cell line", sub.depmap_id, format_func=lambda i: f"{sub.set_index('depmap_id').cell_line_name.get(i) or i}  [{i}]")
        r = sub[sub.depmap_id == did].iloc[0]
        st.caption(f"Lineage: {r.lineage} - Disease: {r.get('primary_disease') or 'n/a'} - Expression profile: available; mutation profile: {'available' if r.get('has_mutation') else 'missing'}")

    st.subheader("3. Predict")
    if not st.button("Predict response", type="primary"):
        st.caption("Inputs used by the model: compound structure (descriptors + Morgan fingerprint), cell-line expression of selected genes, "
                   "damaging mutations and lineage.")
        return
    try:
        res = pred.predict(did, smiles=custom.strip()) if custom.strip() else pred.predict(did, compound_id=cid)
    except (KeyError, ValueError) as e:
        st.error(f"Prediction failed: {e}")
        return

    st.divider()
    k = st.columns(3)
    scen, iv = _interval_for(res, meta)
    k[0].metric("Predicted AUC (model estimate)", f"{res.predicted_auc:.3f}", help="Lower = more sensitive in vitro. This is a prediction, not a measurement.")
    k[1].metric(f"90% interval: {SCENARIO_LABEL[scen]}", f"{res.predicted_auc - iv['halfwidth']:.2f} to {res.predicted_auc + iv['halfwidth']:.2f}" if iv else "n/a",
                help=(f"Split-conformal interval from validation residuals; measured test coverage {iv['test_coverage']:.0%}." if iv else "No interval available."))
    k[2].metric("Measured AUC, this pair (experiment)", f"{res.measured_auc:.3f}" if res.measured_auc is not None else "not measured",
                help="Experimental value from PRISM, shown separately. If present, the model may have been trained on it.")
    for w in res.warnings:
        st.warning(w)
    if res.measured_auc is not None:
        st.info("A measurement exists for this pair and the model may have been trained on it, so this prediction can be in-sample and optimistic.")
    if not res.warnings:
        st.success("No domain warnings: compound and cell line appear in the model's training entities and the structure is close to training compounds.")

    ref = res.reference
    if ref:
        fig = go.Figure()
        fig.add_shape(type="rect", x0=ref["q5"], x1=ref["q95"], y0=-0.3, y1=0.3, fillcolor="#e1ecef", line_width=0, layer="below")
        fig.add_shape(type="rect", x0=ref["q25"], x1=ref["q75"], y0=-0.3, y1=0.3, fillcolor="#b9d3da", line_width=0, layer="below")
        fig.add_vline(x=ref["q50"], line_dash="dot", line_color=charts.GREY)
        fig.add_scatter(x=[res.predicted_auc], y=[0], mode="markers", marker=dict(size=16, color="white", line=dict(color=charts.TEAL, width=3)), name="Predicted (hollow)")
        if res.measured_auc is not None:
            fig.add_scatter(x=[res.measured_auc], y=[0], mode="markers", marker=dict(size=14, color=charts.RUST), name="Measured (solid)")
        fig.update_yaxes(visible=False, range=[-1, 1]).update_xaxes(title="AUC (lower = more sensitive)")
        fig.update_layout(title="Position in the training AUC distribution (light 5-95%, dark 25-75%, dotted median)")
        st.plotly_chart(charts.style(fig, 230), width="stretch")

    st.subheader("Why did the model predict this?")
    ex = pred.explain(did, compound_id=None if custom.strip() else cid, smiles=custom.strip() or None)
    if ex is None:
        st.info("This model type has no per-prediction SHAP explanation.")
    else:
        df = pd.DataFrame(ex["top_contributions"])
        fig = px.bar(df.iloc[::-1], x="contribution", y="label", orientation="h", color="group", title=f"Top feature contributions (model baseline {ex['base_value']:.3f})")
        fig.update_xaxes(title="SHAP contribution to AUC (positive = toward less sensitive)").update_yaxes(title="")
        st.plotly_chart(charts.style(fig, 360), width="stretch")
        st.caption("**Statistical explanation of the model, not biological causation.** Contributions show how the fitted model combined its inputs; "
                   "drug features largely act as a compound-identity signal.")

    st.subheader("Model and validation information")
    m1, m2 = st.columns(2)
    m1.markdown(f"**Model:** `{res.model_name}` &nbsp; **Version:** `{res.model_version}`  \n**Endpoint:** {res.endpoint.upper()} ({meta['target_direction']})  \n"
                f"**Trained:** {meta['training_date'][:10]} on split `{meta['validation_strategy']}`  \n**Datasets:** "
                + ", ".join(f"{k} {v}" for k, v in meta["dataset_version"].items() if k in ("prism", "depmap")) + f"  \n**Features:** {meta['features']['n_features']}")
    gen = meta.get("generalization", {})
    if gen:
        tbl = pd.DataFrame([{"validation scenario": SCENARIO_LABEL[s], "test R2": v["test_pooled"]["r2"], "test RMSE": v["test_pooled"]["rmse"],
                             "compound-mean baseline RMSE": v["compound_mean_baseline_test_rmse"], "within-compound Spearman": v["within_compound_spearman"]}
                            for s, v in gen.items()])
        m2.dataframe(tbl.round(3), hide_index=True, width="stretch")
    st.markdown("**Known limitations**\n"
                "- Predicts an *in-vitro* viability summary of cell lines; it says nothing about clinical efficacy or any patient.\n"
                "- For unseen cell lines the model does not outperform using the compound's average AUC; for unseen compounds R\u00b2 is ~0.03-0.10.\n"
                "- Intervals are marginal and wide for unseen entities; treat predictions near the dataset average as uninformative.\n"
                "- Trained only on PRISM HTS002 with DepMap 22Q2 features (no copy-number); agreement with GDSC2 is weak.")
