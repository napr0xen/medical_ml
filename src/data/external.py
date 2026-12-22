"""GDSC2 external-validation data: loading and conservative mapping to PRISM compounds and DepMap cell lines.

GDSC2 and PRISM are DIFFERENT experiments (assay chemistry, dose ranges per drug, curve fitting, AUC definition), so
GDSC values are never merged into training data and AUC values are not directly comparable. Only RANK agreement is
assessed (per drug across cell lines). Mapping rules, all reported in the output:
  * compounds are matched on normalised names (lower-case alphanumerics); names that map to >1 PRISM compound are dropped;
  * GDSC drugs screened more than once are averaged per (drug name, cell line);
  * cell lines are matched through Sanger_Model_ID -> DepMap_ID from DepMap's sample_info.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

GDSC_COLS = ["DRUG_NAME", "SANGER_MODEL_ID", "LN_IC50", "AUC", "CELL_LINE_NAME"]


def norm_name(s: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def load_gdsc2(path: Path) -> pd.DataFrame:
    return pd.read_excel(path, usecols=GDSC_COLS)


def map_gdsc_to_prism(gdsc: pd.DataFrame, compounds: pd.DataFrame, sample_info: pd.DataFrame, response: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    comp = compounds.assign(key=compounds["name"].map(norm_name))
    counts = comp.groupby("key")["compound_id"].nunique()
    ambiguous = set(counts[counts > 1].index)
    comp = comp[~comp.key.isin(ambiguous)][["key", "compound_id"]].drop_duplicates()
    g = gdsc.assign(key=gdsc["DRUG_NAME"].map(norm_name))
    n_rows_in = len(g)
    g = g.groupby(["key", "SANGER_MODEL_ID"], as_index=False).agg(gdsc_auc=("AUC", "mean"), gdsc_ln_ic50=("LN_IC50", "mean"), n_gdsc_screens=("AUC", "size"))
    m = g.merge(comp, on="key").merge(sample_info[["DepMap_ID", "Sanger_Model_ID"]].dropna().drop_duplicates("Sanger_Model_ID"),
                                      left_on="SANGER_MODEL_ID", right_on="Sanger_Model_ID").rename(columns={"DepMap_ID": "depmap_id"})
    m = m.merge(response[["compound_id", "depmap_id", "auc"]].rename(columns={"auc": "prism_auc"}), on=["compound_id", "depmap_id"], how="inner")
    info = {"gdsc_rows": int(n_rows_in), "gdsc_drugs": int(gdsc["DRUG_NAME"].map(norm_name).nunique()),
            "ambiguous_prism_names_dropped": len(ambiguous), "overlap_pairs": int(len(m)), "overlap_drugs": int(m.compound_id.nunique()),
            "overlap_cell_lines": int(m.depmap_id.nunique())}
    return m[["compound_id", "depmap_id", "gdsc_auc", "gdsc_ln_ic50", "prism_auc", "n_gdsc_screens"]], info


def per_drug_spearman(df: pd.DataFrame, a: str, b: str, min_cells: int = 20) -> dict:
    """Rank agreement between columns a and b inside each compound (across cell lines)."""
    rhos = []
    for _, g in df.groupby("compound_id"):
        if len(g) >= min_cells and g[a].nunique() > 1 and g[b].nunique() > 1:
            rhos.append(stats.spearmanr(g[a], g[b])[0])
    r = np.array(rhos, float)
    return {"n_drugs": int(len(r)), "median": float(np.nanmedian(r)) if len(r) else float("nan"),
            "mean": float(np.nanmean(r)) if len(r) else float("nan"),
            "frac_positive": float(np.mean(r > 0)) if len(r) else float("nan")}
