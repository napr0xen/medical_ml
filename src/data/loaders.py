"""Read processed tables. Pure pandas (no Streamlit) so it is usable from scripts and tests."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.config import get_settings


def processed_dir() -> Path:
    return get_settings().paths["data_processed"]


def data_available(d: Path | None = None) -> bool:
    d = d or processed_dir()
    return all((d / f).exists() for f in ("response.parquet", "compounds.parquet", "cell_lines.parquet", "manifest.json"))


def load_response(d: Path | None = None) -> pd.DataFrame:
    return pd.read_parquet((d or processed_dir()) / "response.parquet")


def load_compounds(d: Path | None = None) -> pd.DataFrame:
    return pd.read_parquet((d or processed_dir()) / "compounds.parquet")


def load_cell_lines(d: Path | None = None) -> pd.DataFrame:
    return pd.read_parquet((d or processed_dir()) / "cell_lines.parquet")


def load_manifest(d: Path | None = None) -> dict:
    return json.loads(((d or processed_dir()) / "manifest.json").read_text())


def load_genes(table: str, genes: list[str], d: Path | None = None) -> pd.DataFrame:
    """Read selected gene columns only (column-pruned Parquet read; never loads the full matrix)."""
    return pd.read_parquet((d or processed_dir()) / f"{table}.parquet", columns=genes)


def gene_columns(table: str, d: Path | None = None) -> list[str]:
    import pyarrow.parquet as pq

    return [c for c in pq.ParquetFile((d or processed_dir()) / f"{table}.parquet").schema.names
            if c not in ("depmap_id", "__index_level_0__")]
