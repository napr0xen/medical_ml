"""Exploratory-analysis computations (pure pandas/numpy; used by the dashboard and scripts/run_eda.py).

All results describe associations in experimental in-vitro data. They do not identify causal mechanisms.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def drug_summary(response: pd.DataFrame, compounds: pd.DataFrame, sensitive_auc: float) -> pd.DataFrame:
    """Per-compound response statistics. `sensitive_auc` is a dataset-derived cut (not a clinical threshold)."""
    g = response.groupby("compound_id")["auc"]
    s = pd.DataFrame({"n_cell_lines": g.size(), "median_auc": g.median(), "sd_auc": g.std(), "min_auc": g.min(),
                      "frac_below_cut": response.assign(b=response.auc < sensitive_auc).groupby("compound_id")["b"].mean()})
    return s.reset_index().merge(compounds, on="compound_id", how="left")


def cell_summary(response: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    g = response.groupby("depmap_id")["auc"]
    s = pd.DataFrame({"n_compounds": g.size(), "median_auc": g.median(), "sd_auc": g.std()}).reset_index()
    return s.merge(cells, on="depmap_id", how="left")


def lineage_summary(response: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    m = response.merge(cells[["depmap_id", "lineage"]], on="depmap_id", how="left")
    return (m.groupby("lineage")["auc"].agg(n_cell_lines=lambda s: 0, n_obs="size", median_auc="median", sd_auc="std")
            .assign(n_cell_lines=m.groupby("lineage")["depmap_id"].nunique()).reset_index().sort_values("n_obs", ascending=False))


def mad_outliers(response: pd.DataFrame, z: float = 3.5) -> pd.DataFrame:
    """Flag observations whose AUC is extreme relative to the same compound (robust modified z-score)."""
    g = response.groupby("compound_id")["auc"]
    med = g.transform("median")
    mad = (response["auc"] - med).abs().groupby(response["compound_id"]).transform("median")
    score = 0.6745 * (response["auc"] - med) / mad.replace(0, np.nan)
    return response.assign(robust_z=score, is_outlier=score.abs() > z)


def response_matrix(response: pd.DataFrame, compounds: list[str], cells: list[str]) -> pd.DataFrame:
    sub = response[response.compound_id.isin(compounds) & response.depmap_id.isin(cells)]
    return sub.pivot(index="compound_id", columns="depmap_id", values="auc")


def gene_response_association(expr: pd.DataFrame, auc: pd.Series, min_cells: int = 30, top: int = 20) -> pd.DataFrame:
    """Spearman correlation of every gene's expression with one compound's AUC across cell lines.

    Association only: a gene correlated with AUC is not shown to cause sensitivity. Negative rho means higher
    expression goes with lower AUC (greater sensitivity).
    """
    common = expr.index.intersection(auc.index)
    if len(common) < min_cells:
        return pd.DataFrame(columns=["gene", "rho", "abs_rho", "n"])
    x = expr.loc[common].rank().to_numpy()
    y = auc.loc[common].rank().to_numpy()
    xc, yc = x - x.mean(0), y - y.mean()
    denom = np.sqrt((xc ** 2).sum(0) * (yc ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = (xc * yc[:, None]).sum(0) / denom
    out = pd.DataFrame({"gene": expr.columns, "rho": rho, "n": len(common)}).dropna()
    out["abs_rho"] = out.rho.abs()
    return out.sort_values("abs_rho", ascending=False).head(top).reset_index(drop=True)


def pca_embedding(expr: pd.DataFrame, n_genes: int = 2000, n_components: int = 2) -> tuple[pd.DataFrame, np.ndarray]:
    """PCA of the most variable genes (unsupervised; descriptive use only)."""
    from sklearn.decomposition import PCA

    top = expr.var().nlargest(n_genes).index
    x = expr[top].to_numpy(dtype=float)
    x = x - x.mean(0)
    pca = PCA(n_components=n_components, random_state=0).fit(x)
    emb = pd.DataFrame(pca.transform(x), index=expr.index, columns=[f"PC{i + 1}" for i in range(n_components)])
    return emb, pca.explained_variance_ratio_


def descriptor_response_correlation(df: pd.DataFrame, cols: list[str], target: str = "median_auc") -> pd.DataFrame:
    rows = []
    for c in cols:
        ok = df[[c, target]].dropna()
        if len(ok) > 10 and ok[c].nunique() > 1:
            r, p = stats.spearmanr(ok[c], ok[target])
            rows.append({"descriptor": c, "spearman_rho": r, "p_value": p, "n": len(ok)})
    return pd.DataFrame(rows).sort_values("spearman_rho", key=abs, ascending=False)
