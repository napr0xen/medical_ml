"""Identifier normalisation and cross-table mapping."""
from __future__ import annotations

import re

import pandas as pd

CELL_RE = re.compile(r"^ACH-\d{6}$")
COMPOUND_RE = re.compile(r"^(BRD-[A-Z]\d{8})")


def normalize_cell_id(x: object) -> str | None:
    """DepMap model id, e.g. 'ach-000824 ' -> 'ACH-000824'; None if invalid."""
    s = str(x).strip().upper() if x is not None and not pd.isna(x) else ""
    return s if CELL_RE.match(s) else None


def compound_id(broad_id: object) -> str | None:
    """Structure-level id: strips the batch suffix ('BRD-K00003406-001-01-9' -> 'BRD-K00003406')."""
    m = COMPOUND_RE.match(str(broad_id).strip().upper()) if broad_id is not None and not pd.isna(broad_id) else None
    return m.group(1) if m else None


def mapping_report(cell_ids: pd.Series, **tables: pd.Index) -> dict:
    """Coverage of the response cell lines in each molecular table."""
    ids = set(cell_ids.dropna().unique())
    return {name: {"covered": len(ids & set(idx)), "total": len(ids), "missing": sorted(ids - set(idx))}
            for name, idx in tables.items()}
