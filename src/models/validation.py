"""Grouped cross-validation: every fold holds out whole cell lines or whole compounds.

The featuriser (gene selection, scaling, ...) is re-fitted inside every fold on that fold's training entities only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.data import splits
from src.models import evaluation
from src.models.baseline import load_model_config
from src.models.training import NEEDS_IDS, build_features, fit_predict, subsample_pairs


def grouped_cv(tables: dict, model_name: str, group: str = "cell_line", n_splits: int = 5, rows: int | None = 150_000,
               seed: int = 42, config: dict | None = None) -> dict:
    if group not in ("cell_line", "compound"):
        raise ValueError("group must be 'cell_line' or 'compound'")
    config = config or load_model_config()
    pairs = subsample_pairs(tables["response"], rows, seed)
    col = "depmap_id" if group == "cell_line" else "compound_id"
    lineage = tables["cells"].set_index("depmap_id").lineage
    folds = []
    for k, (tr, te) in enumerate(GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(pairs, groups=pairs[col])):
        rng = np.random.default_rng(seed + k)
        groups_tr = pairs[col].to_numpy()[tr]
        uniq = rng.permutation(np.unique(groups_tr))
        val_groups = set(uniq[: max(1, int(0.1 * len(uniq)))])
        is_val = np.isin(groups_tr, list(val_groups))
        split = {"train": tr[~is_val], "val": tr[is_val], "test": te}
        splits.assert_no_leakage(pairs, split, group)
        _, X = build_features(tables, pairs, split, config["featurizer"])
        _, preds, n_fit = fit_predict(model_name, config["models"][model_name], X, pairs, split, seed)
        rep = evaluation.full_report(pairs.iloc[split["test"]], preds["test"], lineage)
        folds.append({"fold": k, "n_test": int(len(te)), "n_test_groups": int(pairs[col].iloc[te].nunique()), "n_train_rows_used": n_fit,
                      "pooled": rep["pooled"], "within_compound_spearman": rep["within_compound_spearman"]["mean"]})
    agg = {}
    for m in ("rmse", "mae", "r2", "spearman"):
        v = np.array([f["pooled"][m] for f in folds], float)
        agg[m] = {"mean": float(np.nanmean(v)), "sd": float(np.nanstd(v))}
    w = np.array([f["within_compound_spearman"] for f in folds], float)
    agg["within_compound_spearman"] = {"mean": float(np.nanmean(w)) if not np.isnan(w).all() else float("nan"), "sd": float(np.nanstd(w)) if not np.isnan(w).all() else float("nan")}
    return {"model": model_name, "group": group, "n_splits": n_splits, "rows": int(len(pairs)), "folds": folds, "summary": agg,
            "needs_ids": model_name in NEEDS_IDS}
