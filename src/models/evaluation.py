"""Regression metrics and grouped evaluation.

Pooled metrics are dominated by between-compound differences (compound identity explains ~62% of AUC variance), so
we also report WITHIN-compound ranking (mean per-compound Spearman across cell lines) and within-cell-line ranking.
These measure whether a model distinguishes sensitive from resistant cell lines for the same drug.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if len(y_true) < 3 or np.ptp(y_pred) == 0:
        sp = pr = float("nan")
    else:
        sp, pr = float(stats.spearmanr(y_true, y_pred)[0]), float(stats.pearsonr(y_true, y_pred)[0])
    return {"n": int(len(y_true)), "mae": float(mean_absolute_error(y_true, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))), "r2": float(r2_score(y_true, y_pred)),
            "spearman": sp, "pearson": pr}


def within_group_spearman(df: pd.DataFrame, group: str, min_n: int = 10) -> dict[str, float]:
    """Mean/median Spearman of (y_true, y_pred) computed inside each group (e.g. each compound)."""
    vals = []
    for _, g in df.groupby(group):
        if len(g) >= min_n and g.y_true.nunique() > 1 and g.y_pred.nunique() > 1:
            vals.append(stats.spearmanr(g.y_true, g.y_pred)[0])
    v = np.array(vals, float)
    return {"mean": float(np.nanmean(v)) if len(v) else float("nan"), "median": float(np.nanmedian(v)) if len(v) else float("nan"),
            "n_groups": int(len(v))}


def full_report(pairs: pd.DataFrame, y_pred, lineage: pd.Series | None = None) -> dict:
    """pairs needs columns compound_id, depmap_id, auc. Returns pooled, within-compound, within-cell-line, per-lineage."""
    d = pd.DataFrame({"compound_id": pairs["compound_id"].to_numpy(), "depmap_id": pairs["depmap_id"].to_numpy(),
                      "y_true": pairs["auc"].to_numpy(), "y_pred": np.asarray(y_pred, float)})
    out = {"pooled": regression_metrics(d.y_true, d.y_pred),
           "within_compound_spearman": within_group_spearman(d, "compound_id"),
           "within_cell_line_spearman": within_group_spearman(d, "depmap_id")}
    if lineage is not None:
        d["lineage"] = d.depmap_id.map(lineage)
        out["by_lineage"] = {k: regression_metrics(g.y_true, g.y_pred) for k, g in d.groupby("lineage") if len(g) >= 30}
    return out
