"""Grouped CV, explainability and external-mapping tests (synthetic data only)."""
import numpy as np
import pandas as pd
import pytest

from src.data import external
from src.explainability import shap_analysis as sa
from src.features.pipeline import PairFeaturizer
from src.models import training, validation
from tests.test_ml_pipeline import FAST, ml_processed  # noqa: F401  (fixture reuse)


@pytest.mark.parametrize("group", ["cell_line", "compound"])
def test_grouped_cv_folds_isolate_groups_and_report(ml_processed, group):  # noqa: F811
    t = training.load_modelling_tables(ml_processed)
    r = validation.grouped_cv(t, "ridge", group, n_splits=3, rows=None, config=FAST)
    assert len(r["folds"]) == 3 and all(f["n_test_groups"] > 0 for f in r["folds"])
    assert set(r["summary"]) >= {"rmse", "mae", "r2", "spearman"}
    assert sum(f["n_test"] for f in r["folds"]) == len(t["response"])  # each pair is tested exactly once
    with pytest.raises(ValueError):
        validation.grouped_cv(t, "ridge", "nope", config=FAST)


def test_shap_additivity_group_importance_and_row_explanation(ml_processed):  # noqa: F811
    r = training.run_experiment("random", ["lightgbm"], config=FAST, seed=1, processed=ml_processed, keep_models=True)
    inter = r["_internal"]
    fz: PairFeaturizer = inter["featurizer"]
    model, X = inter["models"]["lightgbm"], inter["X"]["test"]
    y = inter["pairs"].auc.to_numpy()[inter["split"]["test"]]
    sv, base = sa.tree_shap(model, X[:200])
    assert np.abs(base + sv.sum(1) - model.predict(X[:200])).max() < 1e-3  # SHAP additivity (efficiency axiom)
    g = sa.global_importance(sv, fz.feature_names, fz.feature_groups, top=5)
    assert abs(sum(g["group_share_of_mean_abs_shap"].values()) - 1) < 1e-6 and len(g["top_features"]) == 5
    perm = sa.group_permutation_importance(model, X, y, fz.feature_names, fz.feature_groups, n_repeats=2)
    assert {p["group"] for p in perm} == set(fz.feature_groups) and perm[0]["rmse_increase_mean"] > 0
    # planted signal lives in expression gene G0 for half the drugs: the expression group must matter
    assert next(p for p in perm if p["group"] == "cell_expression")["rmse_increase_mean"] > 0.005
    e = sa.explain_row(model, X[0], fz.feature_names, fz.feature_groups, top=5)
    assert e["prediction"] == pytest.approx(float(model.predict(X[:1])[0]), abs=1e-3) and len(e["top_contributions"]) == 5
    pdp = sa.partial_dependence_1d(model, X, 0, n_grid=5)
    assert len(pdp["grid"]) == len(pdp["average_prediction"]) >= 2
    proxy = sa.within_compound_cell_share(sv, fz.feature_names, fz.feature_groups, inter["pairs"].compound_id.to_numpy()[inter["split"]["test"]][:200])
    assert 0 <= proxy["cell_side_within_compound_fraction"] <= 1


def test_feature_labels_are_readable():
    assert sa.feature_label("expr:TP53 (7157)") == "TP53 expression"
    assert sa.feature_label("mut:KRAS (3845)") == "KRAS damaging mutation"
    assert sa.feature_label("lineage:lung") == "lineage: lung" and sa.feature_label("weird") == "weird"


def test_external_mapping_is_conservative_and_rank_metric_works():
    comp = pd.DataFrame({"compound_id": ["c1", "c2", "c3", "c4"], "name": ["Selumetinib", "Dup-Drug", "dup drug", "Other"]})
    sample = pd.DataFrame({"DepMap_ID": ["ACH-000001", "ACH-000002"], "Sanger_Model_ID": ["SIDM1", "SIDM2"]})
    resp = pd.DataFrame({"compound_id": ["c1", "c1", "c4"], "depmap_id": ["ACH-000001", "ACH-000002", "ACH-000001"], "auc": [0.2, 0.9, 0.5]})
    gdsc = pd.DataFrame({"DRUG_NAME": ["selumetinib", "Selumetinib", "selumetinib", "DUP DRUG", "Unmatched"], "SANGER_MODEL_ID": ["SIDM1", "SIDM1", "SIDM2", "SIDM1", "SIDM1"],
                         "LN_IC50": [1.0, 3.0, 5.0, 1.0, 1.0], "AUC": [0.3, 0.5, 0.8, 0.1, 0.1], "CELL_LINE_NAME": "x"})
    m, info = external.map_gdsc_to_prism(gdsc, comp, sample, resp)
    assert info["ambiguous_prism_names_dropped"] == 1  # 'dup drug' maps to two PRISM compounds -> dropped, not guessed
    assert set(m.compound_id) == {"c1"} and len(m) == 2
    assert m.loc[m.depmap_id == "ACH-000001", "gdsc_auc"].iloc[0] == pytest.approx(0.4)  # repeated GDSC screens averaged
    df = pd.DataFrame({"compound_id": "c1", "a": np.arange(30.0), "b": np.arange(30.0) * 2})
    assert external.per_drug_spearman(df, "a", "b")["median"] == pytest.approx(1.0)
    assert external.per_drug_spearman(df.head(5), "a", "b")["n_drugs"] == 0  # too few cell lines -> not reported
