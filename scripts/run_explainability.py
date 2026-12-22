"""Global explainability for the registered best model -> reports/explainability/*.json (+ shap_sample.parquet).

    python scripts/run_explainability.py
Explanations describe MODEL behaviour (associations), not biological causation.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import ROOT  # noqa: E402
from src.explainability import shap_analysis as sa  # noqa: E402
from src.models import model_registry, training  # noqa: E402


def main(n_shap: int = 3000, n_perm: int = 8000) -> None:
    art, meta = model_registry.load_model()
    model, groups = art["model"], art["featurizer"].feature_groups
    names = art["featurizer"].feature_names
    sub, X = training.rebuild_test_partition(meta, art, training.load_modelling_tables())
    y = sub.auc.to_numpy()
    rng = np.random.default_rng(0)
    si = rng.choice(len(X), min(n_shap, len(X)), replace=False)
    sv, base = sa.tree_shap(model, X[si])
    g = sa.global_importance(sv, names, groups)
    g["interaction_proxy"] = sa.within_compound_cell_share(sv, names, groups, sub.compound_id.to_numpy()[si])
    pi = rng.choice(len(X), min(n_perm, len(X)), replace=False)
    perm_groups = sa.group_permutation_importance(model, X[pi], y[pi], names, groups)
    top_feats = [f["feature"] for f in g["top_features"][:15]]
    perm_feats = sa.feature_permutation_importance(model, X[pi], y[pi], names, top_feats)
    idx = {n: i for i, n in enumerate(names)}
    pdp = {f: sa.partial_dependence_1d(model, X, idx[f]) | {"label": sa.feature_label(f)} for f in top_feats[:6]}
    out = ROOT / "reports" / "explainability"
    out.mkdir(parents=True, exist_ok=True)
    summary = {"model": meta["model_name"], "version": meta["version"], "partition": f"held-out {meta['validation_strategy']} test",
               "shap_rows": int(len(si)), "permutation_rows": int(len(pi)), "base_value": base, "global": g,
               "group_permutation": perm_groups, "feature_permutation_top15": perm_feats, "partial_dependence": pdp,
               "caveat": "Model-behaviour explanations; associations only, not causal biology. SHAP interaction values were not computed."}
    (out / "global_explanations.json").write_text(json.dumps(summary, indent=2, default=float))
    cols = {f: X[si][:, idx[f]] for f in top_feats} | {f"shap::{f}": sv[:, idx[f]] for f in top_feats}
    pd.DataFrame(cols).astype("float32").to_parquet(out / "shap_sample.parquet", index=False)
    print(json.dumps({"group_share": g["group_share_of_mean_abs_shap"], "interaction_proxy": g["interaction_proxy"], "perm_groups": perm_groups,
                      "top": [(f["label"], round(f["mean_abs_shap"], 4)) for f in g["top_features"][:10]]}, indent=1, default=float))


if __name__ == "__main__":
    main()
