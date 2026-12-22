from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from app.components import charts, data, ui
from src.config import ROOT
from src.models import model_registry, training
from src.models.baseline import load_model_config

EXP = ROOT / "reports" / "experiments"
SCEN = {"random": "random pairs", "cell_line": "unseen cell lines", "compound": "unseen compounds", "double_cold": "double cold-start", "scaffold": "unseen scaffolds"}
LIGHT = ["dummy_mean", "compound_mean", "ridge", "random_forest", "hist_gradient_boosting", "xgboost", "lightgbm"]


@st.cache_data(show_spinner=False)
def load_experiments() -> list[dict]:
    out = []
    for p in sorted(EXP.glob("m*_*.json")):
        d = json.loads(p.read_text())
        if isinstance(d, dict) and "experiment" in d:
            d["_file"] = p.name
            out.append(d)
    return out


@st.cache_data(show_spinner="Rebuilding the held-out test partition and scoring the registered model...")
def deployed_test_predictions() -> pd.DataFrame:
    art, meta = model_registry.load_model()
    sub, X = training.rebuild_test_partition(meta, art, training.load_modelling_tables())
    pred = np.asarray(art["model"].predict(None, compound_ids=sub.compound_id) if meta["model_name"] == "compound_mean" else art["model"].predict(X), float)
    lin = data.cell_lines().set_index("depmap_id").lineage
    return sub[["compound_id", "depmap_id", "auc"]].assign(pred=pred, lineage=sub.depmap_id.map(lin))


def render() -> None:
    ui.page_header("Model Laboratory", "Compare algorithms, inspect validation and residuals, and run small controlled experiments.")
    ui.disclaimer()
    data.require_data()
    exps = load_experiments()
    t = st.tabs(["Comparison", "Cross-validation", "Residuals", "Configuration", "Experiment history", "Train (controlled)"])
    with t[0]:
        if not exps:
            st.info("No experiment results found. Run `python scripts/train_models.py`.")
        else:
            by = {}
            for e in exps:
                by.setdefault(e["experiment"]["strategy"], []).append(e)
            strat = st.selectbox("Validation strategy", list(by), format_func=lambda s: SCEN.get(s, s))
            e = sorted(by[strat], key=lambda d: d["experiment"]["date"])[-1]
            rows = [{"model": m, "val RMSE": r["val"]["pooled"]["rmse"], "test MAE": r["test"]["pooled"]["mae"], "test RMSE": r["test"]["pooled"]["rmse"],
                     "test R2": r["test"]["pooled"]["r2"], "test Spearman": r["test"]["pooled"]["spearman"],
                     "within-compound Spearman": r["test"]["within_compound_spearman"]["mean"], "train rows": r["n_train_rows_used"], "fit s": r["fit_seconds"]}
                    for m, r in e["results"].items()]
            df = pd.DataFrame(rows)
            x = e["experiment"]
            st.caption(f"{SCEN.get(strat, strat)}: {x['rows']:,} pairs, partitions {x['partition_rows']}, {x['n_features']} features {x['feature_groups']}. "
                       f"Selected on validation RMSE: **{e['best_by_validation']}**. Test metrics were not used for selection.")
            st.dataframe(df.round(4), hide_index=True, width="stretch")
            fig = px.bar(df.sort_values("test RMSE"), x="test RMSE", y="model", orientation="h", color_discrete_sequence=[charts.TEAL], title="Test RMSE (lower is better)")
            base = df.loc[df.model == "compound_mean", "test RMSE"]
            if len(base):
                fig.add_vline(x=float(base.iloc[0]), line_dash="dash", line_color=charts.RUST, annotation_text="compound-mean baseline")
            st.plotly_chart(charts.style(fig, 400), width="stretch")
            st.info("A learned model only demonstrates cell-line- or compound-specific learning if it beats the compound-mean baseline under the matching validation strategy.")
    with t[1]:
        p = EXP / "m5_groupcv.json"
        if not p.exists():
            st.info("Grouped cross-validation results not found (`python scripts/run_cv.py`).")
        else:
            rows = []
            for r in json.loads(p.read_text()):
                s = r["summary"]
                rows.append({"held-out group": r["group"], "model": r["model"], "folds": r["n_splits"], "RMSE": f"{s['rmse']['mean']:.3f} \u00b1 {s['rmse']['sd']:.3f}",
                             "R2": f"{s['r2']['mean']:.3f} \u00b1 {s['r2']['sd']:.3f}", "Spearman": f"{s['spearman']['mean']:.3f}"})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption("GroupKFold: every fold holds out whole cell lines (or whole compounds); the featuriser is re-fitted inside each fold.")
    with t[2]:
        if not model_registry.read_registry().get("best"):
            st.info("No registered model.")
        else:
            try:
                d = deployed_test_predictions()
            except (ValueError, FileNotFoundError, KeyError) as err:
                st.error(f"Could not rebuild the held-out partition: {err}")
            else:
                d = d.assign(residual=d.pred - d.auc)
                s = d.sample(min(6000, len(d)), random_state=0)
                a, b = st.columns(2)
                fig = px.scatter(s, x="auc", y="pred", opacity=0.25, color_discrete_sequence=[charts.TEAL], title="Predicted vs measured AUC (held-out test sample)")
                fig.add_shape(type="line", x0=0, y0=0, x1=2, y1=2, line=dict(color=charts.RUST, dash="dash"))
                fig.update_xaxes(title="measured AUC").update_yaxes(title="predicted AUC")
                a.plotly_chart(charts.style(fig), width="stretch")
                b.plotly_chart(charts.style(px.scatter(s, x="pred", y="residual", opacity=0.25, color_discrete_sequence=[charts.RUST], title="Residual (predicted - measured) vs predicted")
                                            .add_hline(y=0, line_color=charts.INK)), width="stretch")
                c, e2 = st.columns(2)
                c.plotly_chart(charts.style(px.histogram(d, x="residual", nbins=80, color_discrete_sequence=[charts.TEAL], title="Residual distribution")), width="stretch")
                lin = d.groupby("lineage").residual.agg(lambda r: float(np.sqrt(np.mean(r ** 2)))).rename("RMSE").to_frame().join(d.groupby("lineage").size().rename("n"))
                lin = lin[lin.n >= 100].sort_values("RMSE")
                e2.plotly_chart(charts.style(px.bar(lin, x="RMSE", y=lin.index, orientation="h", title="RMSE by lineage (n>=100)", color_discrete_sequence=[charts.RUST]).update_yaxes(title="")), width="stretch")
                dr = d.groupby("compound_id").residual.agg(lambda r: float(np.sqrt(np.mean(r ** 2)))).rename("RMSE")
                names = data.compounds().set_index("compound_id").name
                worst = dr.sort_values(ascending=False).head(10).to_frame().assign(name=lambda x: x.index.map(names))
                st.markdown("**Compounds with the largest test RMSE**")
                st.dataframe(worst[["name", "RMSE"]].round(3), width="stretch")
    with t[3]:
        cfg = load_model_config()
        st.json(cfg["featurizer"])
        st.dataframe(pd.DataFrame([{"model": k, "params": json.dumps(v["params"]), "max train rows": str(v.get("max_train_rows", "all"))} for k, v in cfg["models"].items()]),
                     hide_index=True, width="stretch")
        st.markdown("**Split strategies:** random pairs (reference only), unseen cell lines, unseen compounds, unseen Bemis-Murcko scaffolds, double cold-start. "
                    "70/15/15 train/validation/test, seed 42; preprocessing is fitted on training entities only.")
        best = model_registry.read_registry().get("best")
        if best:
            meta = json.loads((model_registry.models_dir() / best["name"] / best["version"] / "metadata.json").read_text())
            st.markdown(f"**Registered model:** `{best['name']}` v{best['version']} - trained {meta['training_date'][:10]} - feature groups: {', '.join(f'{k} ({len(v)})' for k, v in meta['features']['groups'].items())}")
    with t[4]:
        if exps:
            st.dataframe(pd.DataFrame([{"file": e["_file"], "date": e["experiment"]["date"], "strategy": e["experiment"]["strategy"], "pairs": e["experiment"]["rows"],
                                        "models": len(e["results"]), "selected": e["best_by_validation"]} for e in exps]).sort_values("date"), hide_index=True, width="stretch")
        reg = model_registry.read_registry()
        if reg["models"]:
            st.markdown("**Registered model artifacts**")
            st.dataframe(pd.json_normalize(reg["models"]).drop(columns=["path"], errors="ignore"), hide_index=True, width="stretch")
    with t[5]:
        st.markdown("Run a **small** experiment in-session (<= 30,000 pairs, fast models only). Results are shown here and are **not** registered or saved; "
                    "the registered model is unchanged. Use `scripts/train_models.py` for full runs.")
        cfg = load_model_config()
        models = st.multiselect("Models", LIGHT, default=["compound_mean", "ridge", "lightgbm"])
        strategy = st.selectbox("Validation strategy ", list(SCEN), format_func=lambda s: SCEN[s], index=1)
        rows = st.slider("Pairs (random subsample)", 5000, 30000, 15000, step=5000)
        if st.button("Train and evaluate", type="primary") and models:
            small = {"featurizer": cfg["featurizer"], "models": {m: {**cfg["models"][m], "params": {**cfg["models"][m]["params"], **({"n_estimators": 150} if m in ("lightgbm", "xgboost", "random_forest") else {})}} for m in models}}
            with st.spinner("Training..."):
                try:
                    res = training.run_experiment(strategy, models, rows, config=small)
                except Exception as err:  # surfaced to the user, never silently swallowed
                    st.error(f"Training failed: {err}")
                    return
            df = pd.DataFrame([{"model": m, "val RMSE": r["val"]["pooled"]["rmse"], "test RMSE": r["test"]["pooled"]["rmse"], "test R2": r["test"]["pooled"]["r2"],
                                "within-compound Spearman": r["test"]["within_compound_spearman"]["mean"], "fit s": r["fit_seconds"]} for m, r in res["results"].items()])
            st.dataframe(df.round(4), hide_index=True, width="stretch")
            st.caption(f"Selected on validation: {res['best_by_validation']}. Small samples give noisy estimates.")
