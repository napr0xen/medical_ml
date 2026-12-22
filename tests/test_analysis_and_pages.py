"""EDA / curve / descriptor tests and dashboard page tests (synthetic data only, see conftest)."""
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.analysis import curves, eda
from src.features import drug_features


def test_curve_function_limits_and_ec50():
    d = np.array([1e-6, 1.0, 1e6])
    v = curves.viability(d, upper=1.0, lower=0.2, slope=2.0, ec50_um=1.0)
    assert v[0] == pytest.approx(1.0, abs=1e-3) and v[2] == pytest.approx(0.2, abs=1e-3)
    assert v[1] == pytest.approx(0.6)  # halfway at EC50
    assert curves.auc_from_params(1.0, 0.2, 2.0, 1.0) < curves.auc_from_params(1.0, 0.2, 2.0, 100.0)  # potent -> lower AUC
    assert not curves.curve_is_plottable(1.0, 0.0, 2.0, 1e300) and not curves.curve_is_plottable(np.nan, 0, 1, 1)
    assert len(curves.DOSES_UM) == 8 and curves.DOSES_UM[-1] == 10.0


def test_descriptors_valid_invalid_and_salt():
    d = drug_features.descriptors("CC(=O)Oc1ccccc1C(=O)O")
    assert d["mol_weight"] == pytest.approx(180.16, abs=0.1) and d["hbd"] == 1
    assert all(np.isnan(v) for v in drug_features.descriptors("not a smiles").values())
    assert all(np.isnan(v) for v in drug_features.descriptors(None).values())
    salt = drug_features.descriptors("CC(=O)Oc1ccccc1C(=O)[O-].[Na+]")
    assert salt["mol_weight"] < 200  # sodium counter-ion stripped
    assert list(drug_features.descriptor_table(pd.Series(["CCO", "bad"])).columns) == drug_features.DESCRIPTOR_COLUMNS


def test_gene_association_recovers_planted_signal():
    rng = np.random.default_rng(1)
    idx = [f"c{i}" for i in range(100)]
    expr = pd.DataFrame(rng.normal(size=(100, 20)), index=idx, columns=[f"g{i}" for i in range(20)])
    auc = pd.Series(-expr["g3"] + rng.normal(0, 0.3, 100), index=idx)
    top = eda.gene_response_association(expr, auc, top=3)
    assert top.gene.iloc[0] == "g3" and top.rho.iloc[0] < -0.8
    assert eda.gene_response_association(expr.iloc[:5], auc.iloc[:5]).empty  # too few cell lines


def test_outliers_and_summaries(synthetic_processed):
    from src.data import loaders

    r, c, cl = loaders.load_response(), loaders.load_compounds(), loaders.load_cell_lines()
    r = r.copy()
    r.loc[0, "auc"] = 5.0
    o = eda.mad_outliers(r)
    assert bool(o.loc[0, "is_outlier"])
    assert len(eda.drug_summary(r, c, 0.5)) == r.compound_id.nunique()
    assert eda.lineage_summary(r, cl).n_cell_lines.sum() == r.depmap_id.nunique()
    emb, evr = eda.pca_embedding(loaders.load_genes("expression", loaders.gene_columns("expression")), n_genes=10)
    assert emb.shape == (40, 2) and 0 < evr.sum() <= 1


@pytest.mark.parametrize("module", ["overview", "drug_explorer", "cell_line_explorer", "dataset_explorer", "methodology"])
def test_page_renders_without_exception(synthetic_processed, module):
    def run(m=module):
        import importlib
        importlib.import_module(f"app.views.{m}").render()

    src = f"import importlib\nimportlib.import_module('app.views.{module}').render()"
    at = AppTest.from_string(src, default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Research use only" in m.value for m in at.markdown)


def test_pages_show_actionable_error_without_data(tmp_path, monkeypatch):
    from src.data import loaders
    monkeypatch.setattr(loaders, "processed_dir", lambda: tmp_path)
    at = AppTest.from_string("from app.views import overview\noverview.render()", default_timeout=30).run()
    assert not at.exception
    assert any("prepare_data.py" in e.value for e in at.error)


def test_drug_search_filters_and_handles_no_match(synthetic_processed):
    at = AppTest.from_string("from app.views import drug_explorer\ndrug_explorer.render()", default_timeout=60).run()
    at.text_input[0].set_value("zzz-no-such-drug").run()
    assert not at.exception and any("No compounds match" in w.value for w in at.warning)
    at.text_input[0].set_value("synthetic-drug-2").run()
    assert not at.exception and at.selectbox[0].value == "BRD-K00000002"
