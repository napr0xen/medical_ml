"""Quality-control filtering and replicate collapsing of PRISM dose-response curves.

AUC convention (verified empirically, see docs/data_processing.md): AUC is the area under the
fitted viability curve, so LOWER AUC = stronger cell killing = higher sensitivity.
IC50 is NA/inf when the curve never reaches 50% viability in the tested range (right-censored);
such values are never treated as exact measurements.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.dataset_mapping import compound_id, normalize_cell_id


def clean_curves(raw: pd.DataFrame, screen_id: str = "HTS002", max_auc: float = 2.0,
                 require_str_pass: bool = True) -> tuple[pd.DataFrame, list[dict]]:
    """Returns (cleaned curves, ordered log of operations with record counts)."""
    log: list[dict] = []

    def step(name: str, df: pd.DataFrame) -> pd.DataFrame:
        log.append({"operation": name, "records": int(len(df))})
        return df

    df = step("raw", raw)
    df = step(f"keep screen_id == {screen_id}", df[df["screen_id"] == screen_id].copy())
    df["depmap_id"] = df["depmap_id"].map(normalize_cell_id)
    df["compound_id"] = df["broad_id"].map(compound_id)
    df = step("drop invalid cell-line / compound identifiers", df.dropna(subset=["depmap_id", "compound_id"]))
    df = step("drop non-finite AUC", df[np.isfinite(df["auc"])])
    df = step(f"drop AUC > {max_auc} (extrapolation artefacts) or < 0", df[(df["auc"] <= max_auc) & (df["auc"] >= 0)])
    if require_str_pass:
        df = step("drop cell lines failing STR profiling", df[df["passed_str_profiling"].astype(bool)])
    return df, log


def collapse_replicates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """One row per (compound_id, depmap_id): median AUC across batches/replicate curves.

    IC50 is summarised as the median of finite values and flagged censored when no finite value exists.
    """
    ic50 = df["ic50"].where(np.isfinite(df["ic50"]))
    g = df.assign(ic50_finite=ic50).groupby(["compound_id", "depmap_id"], sort=True)
    out = g.agg(auc=("auc", "median"), auc_sd=("auc", "std"), n_obs=("auc", "size"),
                ic50_uM=("ic50_finite", "median"), r2_median=("r2", "median"),
                upper_limit=("upper_limit", "median"), lower_limit=("lower_limit", "median"),
                slope=("slope", "median"), ec50_uM=("ec50", "median")).reset_index()
    out["ic50_censored"] = out["ic50_uM"].isna()
    stats = {"input_curves": int(len(df)), "output_pairs": int(len(out)),
             "pairs_with_multiple_curves": int((out["n_obs"] > 1).sum()),
             "ic50_censored_fraction": round(float(out["ic50_censored"].mean()), 4)}
    return out, stats


def compound_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per structure-level compound (first non-null annotation wins)."""
    cols = ["name", "smiles", "moa", "target", "phase", "disease.area", "indication"]
    cols = [c for c in cols if c in df.columns]
    return df.sort_values("broad_id").groupby("compound_id")[cols].first().reset_index()
