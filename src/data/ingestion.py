"""Memory-conscious readers for raw PRISM and DepMap files."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

CURVE_COLS = ["broad_id", "depmap_id", "ccle_name", "screen_id", "auc", "ic50", "ec50", "r2", "upper_limit", "lower_limit", "slope", "passed_str_profiling",
              "name", "moa", "target", "disease.area", "indication", "smiles", "phase"]


def read_curves(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, usecols=CURVE_COLS, low_memory=False)


def read_matrix(path: Path, row_ids: set[str] | None = None, chunksize: int = 200) -> pd.DataFrame:
    """Read a DepMap cell-line x gene matrix (first column = DepMap id), keeping only `row_ids`.

    Chunked so the full matrix is never held in memory; values stored as float32.
    """
    parts = []
    for chunk in pd.read_csv(path, index_col=0, chunksize=chunksize, dtype={0: str}):
        if row_ids is not None:
            chunk = chunk[chunk.index.isin(row_ids)]
        parts.append(chunk.astype("float32"))
    out = pd.concat(parts) if parts else pd.DataFrame()
    out.index.name = "depmap_id"
    return out


def gene_symbol(col: str) -> str:
    """'TSPAN6 (7105)' -> 'TSPAN6'."""
    return col.split(" (")[0]
