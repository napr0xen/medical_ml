"""Schema and sanity validation for raw and processed tables."""
from __future__ import annotations

import pandas as pd

RAW_CURVE_COLUMNS = ["broad_id", "depmap_id", "screen_id", "auc", "ic50", "ec50", "r2", "name", "smiles",
                     "passed_str_profiling", "moa", "target", "phase"]
RESPONSE_COLUMNS = ["compound_id", "depmap_id", "auc", "n_obs"]


class ValidationError(ValueError):
    pass


def require_columns(df: pd.DataFrame, cols: list[str], table: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValidationError(f"{table}: missing columns {missing}")


def validate_raw_curves(df: pd.DataFrame) -> None:
    require_columns(df, RAW_CURVE_COLUMNS, "raw curves")
    if df.empty:
        raise ValidationError("raw curves: empty")
    if not pd.api.types.is_numeric_dtype(df["auc"]):
        raise ValidationError("raw curves: auc not numeric")


def validate_response(df: pd.DataFrame) -> dict:
    """Checks for the processed response table; returns summary counts."""
    require_columns(df, RESPONSE_COLUMNS, "response")
    if df["auc"].isna().any() or (df["auc"] < 0).any():
        raise ValidationError("response: auc must be finite and >= 0")
    if df.duplicated(["compound_id", "depmap_id"]).any():
        raise ValidationError("response: duplicate compound/cell-line pairs")
    if df["depmap_id"].isna().any() or df["compound_id"].isna().any():
        raise ValidationError("response: missing identifiers")
    return {"rows": len(df), "compounds": df.compound_id.nunique(), "cell_lines": df.depmap_id.nunique()}


def missingness(df: pd.DataFrame) -> dict[str, float]:
    return df.isna().mean().round(6).to_dict()
