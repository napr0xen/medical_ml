"""Model explanations: SHAP, permutation importance, partial dependence and per-pair contributions.

IMPORTANT: these describe the behaviour of the fitted MODEL on associations in training data. They do not establish
that any gene, mutation or chemical property causes drug sensitivity.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd


def feature_label(name: str) -> str:
    """'expr:TP53 (7157)' -> 'TP53 expression'; 'mut:KRAS (3845)' -> 'KRAS damaging mutation'; 'desc:logp' -> 'descriptor: logp' etc."""
    kind, _, rest = name.partition(":")
    sym = re.sub(r"\s*\(\d+\)$", "", rest)
    return {"expr": f"{sym} expression", "mut": f"{sym} damaging mutation", "lineage": f"lineage: {rest}",
            "fp": f"Morgan bit {rest}", "desc": f"descriptor: {rest}"}.get(kind, name)


def group_of(name: str, groups: dict[str, list[str]]) -> str:
    for g, cols in groups.items():
        if name in cols:
            return g
    return "unknown"


def tree_shap(model, X: np.ndarray) -> tuple[np.ndarray, float]:
    """SHAP values (n, p) and the expected value for a tree-based regressor."""
    import shap

    ex = shap.TreeExplainer(model)
    sv = ex.shap_values(X, check_additivity=False)
    return np.asarray(sv), float(np.ravel(ex.expected_value)[0])


def global_importance(shap_values: np.ndarray, feature_names: list[str], groups: dict[str, list[str]], top: int = 30) -> dict:
    mean_abs = np.abs(shap_values).mean(0)
    order = np.argsort(mean_abs)[::-1][:top]
    idx = {n: i for i, n in enumerate(feature_names)}
    by_group = {g: float(sum(mean_abs[idx[c]] for c in cols)) for g, cols in groups.items()}
    total = sum(by_group.values()) or 1.0
    return {"top_features": [{"feature": feature_names[i], "label": feature_label(feature_names[i]),
                              "group": group_of(feature_names[i], groups), "mean_abs_shap": float(mean_abs[i])} for i in order],
            "group_share_of_mean_abs_shap": {g: v / total for g, v in by_group.items()}}


def within_compound_cell_share(shap_values: np.ndarray, feature_names: list[str], groups: dict[str, list[str]], compound_ids: np.ndarray) -> dict:
    """Interaction proxy: of the variance of the summed CELL-side SHAP, how much is within-compound (varies with the cell line
    for a fixed drug) vs. between compounds? A large between-compound part means cell features act mostly as a function of which drug."""
    cell_cols = [i for i, n in enumerate(feature_names) if group_of(n, groups).startswith("cell_")]
    drug_cols = [i for i, n in enumerate(feature_names) if group_of(n, groups).startswith("drug_")]
    s, d = pd.Series(shap_values[:, cell_cols].sum(1)), pd.Series(shap_values[:, drug_cols].sum(1))
    cid = pd.Series(compound_ids)
    within, total = float((s - s.groupby(cid).transform("mean")).var()), float(s.var())
    return {"cell_side_shap_variance": total, "cell_side_within_compound_fraction": within / total if total else float("nan"),
            "drug_side_shap_variance": float(d.var()), "cell_to_drug_variance_ratio": total / float(d.var()) if d.var() else float("nan")}


def group_permutation_importance(model, X: np.ndarray, y: np.ndarray, feature_names: list[str], groups: dict[str, list[str]],
                                 n_repeats: int = 3, seed: int = 0) -> list[dict]:
    """Increase in RMSE when a feature GROUP is shuffled across rows (breaks its link to the target)."""
    rng = np.random.default_rng(seed)
    base = float(np.sqrt(np.mean((model.predict(X) - y) ** 2)))
    idx = {n: i for i, n in enumerate(feature_names)}
    out = []
    for g, cols in groups.items():
        ci = [idx[c] for c in cols]
        inc = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, ci] = Xp[rng.permutation(len(X))][:, ci]
            inc.append(float(np.sqrt(np.mean((model.predict(Xp) - y) ** 2))) - base)
        out.append({"group": g, "n_features": len(ci), "rmse_increase_mean": float(np.mean(inc)), "rmse_increase_sd": float(np.std(inc)), "baseline_rmse": base})
    return sorted(out, key=lambda r: -r["rmse_increase_mean"])


def feature_permutation_importance(model, X: np.ndarray, y: np.ndarray, feature_names: list[str], candidates: list[str],
                                   n_repeats: int = 3, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    base = float(np.sqrt(np.mean((model.predict(X) - y) ** 2)))
    idx = {n: i for i, n in enumerate(feature_names)}
    out = []
    for c in candidates:
        i, inc = idx[c], []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, i] = Xp[rng.permutation(len(X)), i]
            inc.append(float(np.sqrt(np.mean((model.predict(Xp) - y) ** 2))) - base)
        out.append({"feature": c, "label": feature_label(c), "rmse_increase_mean": float(np.mean(inc)), "rmse_increase_sd": float(np.std(inc))})
    return sorted(out, key=lambda r: -r["rmse_increase_mean"])


def partial_dependence_1d(model, X: np.ndarray, feature_idx: int, n_grid: int = 15, max_rows: int = 2000, seed: int = 0) -> dict:
    """Average prediction as one feature is set to grid values (other features as observed). Marginal, not causal."""
    rng = np.random.default_rng(seed)
    Xs = X[rng.choice(len(X), min(max_rows, len(X)), replace=False)].copy()
    grid = np.unique(np.quantile(X[:, feature_idx], np.linspace(0.02, 0.98, n_grid)))
    avg = []
    for v in grid:
        Xs[:, feature_idx] = v
        avg.append(float(model.predict(Xs).mean()))
    return {"grid": [float(g) for g in grid], "average_prediction": avg}


def explain_row(model, x: np.ndarray, feature_names: list[str], groups: dict[str, list[str]], top: int = 10) -> dict:
    """SHAP contributions for one pair. contribution > 0 pushes the predicted AUC UP (less sensitive); < 0 pushes it down."""
    sv, base = tree_shap(model, x.reshape(1, -1))
    s = sv[0]
    idx = {n: i for i, n in enumerate(feature_names)}
    order = np.argsort(np.abs(s))[::-1][:top]
    return {"base_value": base, "prediction": float(base + s.sum()),
            "top_contributions": [{"feature": feature_names[i], "label": feature_label(feature_names[i]), "group": group_of(feature_names[i], groups),
                                   "contribution": float(s[i]), "feature_value": float(x[i])} for i in order],
            "group_contributions": {g: float(sum(s[idx[c]] for c in cols)) for g, cols in groups.items()}}
