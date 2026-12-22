"""Integrity checks on the REAL processed data. Skipped when `scripts/prepare_data.py` has not been run."""
import pandas as pd
import pytest

from src.config import get_settings
from src.data import splits, validation

P = get_settings().paths["data_processed"]
pytestmark = pytest.mark.skipif(not (P / "response.parquet").exists(), reason="processed data not built")


@pytest.fixture(scope="module")
def resp():
    return pd.read_parquet(P / "response.parquet")


def test_response_integrity(resp):
    s = validation.validate_response(resp)
    assert s["compounds"] > 1000 and s["cell_lines"] > 400
    assert resp.auc.between(0, 2).all()


def test_compounds_and_cells_cover_response(resp):
    comp, cells = pd.read_parquet(P / "compounds.parquet"), pd.read_parquet(P / "cell_lines.parquet")
    assert set(resp.compound_id) <= set(comp.compound_id)
    assert set(resp.depmap_id) <= set(cells.depmap_id)
    assert comp.smiles_valid.mean() > 0.95


def test_molecular_tables_aligned_and_float32():
    expr = pd.read_parquet(P / "expression.parquet")
    dmg = pd.read_parquet(P / "mutations_damaging.parquet")
    assert expr.index.is_unique and expr.shape[1] > 15000
    assert str(expr.dtypes.iloc[0]) == "float32"
    assert set(dmg.to_numpy().ravel().tolist()) <= {0, 1}


def test_real_double_cold_split_is_leak_free(resp):
    sp = splits.make_split(resp, "double_cold", seed=7)
    splits.assert_no_leakage(resp, sp, "double_cold")
    assert len(sp["train"]) > 0 and len(sp["test"]) > 0
