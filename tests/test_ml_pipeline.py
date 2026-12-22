"""ML pipeline tests on SYNTHETIC data with a planted signal (never scientific results)."""
import json

import numpy as np
import pandas as pd
import pytest

from src.data import loaders
from src.features.pipeline import PairFeaturizer
from src.models import baseline, evaluation, model_registry, training
from src.models.prediction import Predictor

SMILES = ["CCO", "CCCO", "CCCCO", "c1ccccc1", "Cc1ccccc1", "CC(=O)O", "CCN", "CCCN", "c1ccncc1", "CC(C)O", "CCOCC", "C1CCCCC1",
          "CC(=O)Oc1ccccc1C(=O)O", "O=C(O)c1ccccc1O", "CN1CCC[C@H]1c1cccnc1", "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "OCC(O)CO", "CCS", "CCCl", "CC#N"]
FAST = {"featurizer": {"n_genes": 20, "min_mut_freq": 0.05, "max_mut_genes": 10},
        "models": {"dummy_mean": {"params": {}}, "compound_mean": {"params": {}}, "ridge": {"params": {"alpha": 1.0}},
                   "lightgbm": {"params": {"n_estimators": 60, "learning_rate": 0.1, "num_leaves": 15, "min_child_samples": 5}}}}


@pytest.fixture
def ml_processed(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    n_c, n_g = 90, 40
    cells = [f"ACH-{i + 1:06d}" for i in range(n_c)]
    drugs = [f"BRD-K{i:08d}" for i in range(len(SMILES))]
    expr = pd.DataFrame(rng.normal(0, 1, (n_c, n_g)).astype("float32"), index=pd.Index(cells, name="depmap_id"), columns=[f"G{i} ({i})" for i in range(n_g)])
    mut = pd.DataFrame((rng.random((n_c, 6)) < 0.3).astype("int8"), index=expr.index, columns=[f"M{i} ({i})" for i in range(6)])
    drug_eff = rng.normal(0, 0.3, len(drugs))
    rows = []
    for di, d in enumerate(drugs):
        for c in cells:
            y = 1.0 + drug_eff[di] - 0.25 * expr.loc[c, "G0 (0)"] * (di % 2) + rng.normal(0, 0.05)  # planted cell-line signal
            rows.append({"compound_id": d, "depmap_id": c, "auc": float(np.clip(y, 0.02, 1.9)), "auc_sd": 0.0, "n_obs": 1})
    resp = pd.DataFrame(rows)
    comp = pd.DataFrame({"compound_id": drugs, "name": [f"syn{i}" for i in range(len(drugs))], "smiles": SMILES, "smiles_valid": True,
                         "smiles_raw": SMILES, "moa": "x", "target": "y", "phase": "z"})
    lin = np.array(["lung", "skin", "breast"])[np.arange(n_c) % 3]
    cl = pd.DataFrame({"depmap_id": cells, "lineage": lin, "cell_line_name": [f"S{i}" for i in range(n_c)], "ccle_name": "x", "has_expression": True, "has_mutation": True})
    resp.to_parquet(tmp_path / "response.parquet", index=False)
    comp.to_parquet(tmp_path / "compounds.parquet", index=False)
    cl.to_parquet(tmp_path / "cell_lines.parquet", index=False)
    expr.to_parquet(tmp_path / "expression.parquet")
    mut.to_parquet(tmp_path / "mutations_damaging.parquet")
    (tmp_path / "manifest.json").write_text(json.dumps({"build_date": "2000-01-01", "target": {"screen_id": "SYN"}, "sources": {
        "prism": {"version": "0", "source": "s", "repository": "r", "citation": "c"}}}))
    models = tmp_path / "models"
    monkeypatch.setattr(loaders, "processed_dir", lambda: tmp_path)
    monkeypatch.setattr(model_registry, "models_dir", lambda: models)
    return tmp_path


def test_featurizer_selection_uses_training_cells_only(ml_processed):
    t = training.load_modelling_tables(ml_processed)
    expr, mut, cells, comp = t["expr"].copy(), t["mut"], t["cells"], t["compounds"]
    train_ids, test_ids = list(expr.index[:60]), list(expr.index[60:])
    expr.loc[test_ids, "G5 (5)"] *= 1000  # huge variance ONLY in held-out cells
    fz = PairFeaturizer(n_genes=5).fit(comp, expr.loc[train_ids], mut.loc[train_ids], cells[cells.depmap_id.isin(train_ids)])
    assert "G5 (5)" not in fz.genes
    leaky = PairFeaturizer(n_genes=5).fit(comp, expr, mut, cells)
    assert "G5 (5)" in leaky.genes  # control: fitting on all cells WOULD select it


def test_feature_order_consistency_and_missing_data(ml_processed):
    t = training.load_modelling_tables(ml_processed)
    fz = PairFeaturizer(n_genes=10, max_mut_genes=3).fit(t["compounds"], t["expr"], t["mut"], t["cells"])
    d, c = fz.drug_matrix(t["compounds"]), fz.cell_matrix(t["expr"], t["mut"], t["cells"])
    assert list(d.columns) + list(c.columns) == fz.feature_names
    assert np.array_equal(c.to_numpy(), fz.cell_matrix(t["expr"], t["mut"], t["cells"]).to_numpy())
    broken = t["expr"].drop(columns=fz.genes[:2]).iloc[:3]  # genes absent at prediction time -> neutral values, no crash
    assert fz.cell_matrix(broken, t["mut"], t["cells"]).shape == (3, c.shape[1])
    assert np.isfinite(fz.cell_matrix(broken, t["mut"], t["cells"]).to_numpy()).all()
    with pytest.raises(KeyError):
        PairFeaturizer.assemble(pd.DataFrame({"compound_id": ["nope"], "depmap_id": [c.index[0]]}), d, c)


def test_model_factory():
    for n in baseline.load_model_config()["models"]:
        assert baseline.make_model(n, {}) is not None
    with pytest.raises(ValueError):
        baseline.make_model("nope")


def test_evaluation_metrics_edge_cases():
    m = evaluation.regression_metrics([1, 2, 3, 4], [1, 2, 3, 4])
    assert m["rmse"] == 0 and m["r2"] == 1 and m["spearman"] == pytest.approx(1)
    assert np.isnan(evaluation.regression_metrics([1, 2, 3, 4], [5, 5, 5, 5])["spearman"])  # constant prediction


def test_experiment_beats_baselines_and_is_reproducible(ml_processed):
    r1 = training.run_experiment("random", config=FAST, seed=1, processed=ml_processed)
    r2 = training.run_experiment("random", config=FAST, seed=1, processed=ml_processed)
    res = r1["results"]
    assert res["ridge"]["test"]["pooled"]["rmse"] < res["dummy_mean"]["test"]["pooled"]["rmse"]
    assert res["lightgbm"]["test"]["pooled"]["rmse"] < res["compound_mean"]["test"]["pooled"]["rmse"]  # learned the planted cell signal
    assert r1["best_by_validation"] in {"ridge", "lightgbm"}  # baselines are never selected
    assert r1["results"]["lightgbm"]["test"]["pooled"] == r2["results"]["lightgbm"]["test"]["pooled"]
    assert r1["experiment"]["feature_groups"]["cell_expression"] == 20


@pytest.mark.parametrize("strategy", ["cell_line", "compound", "double_cold"])
def test_group_strategies_run_and_isolate(ml_processed, strategy):
    r = training.run_experiment(strategy, model_names=["dummy_mean", "ridge"], config=FAST, seed=2, processed=ml_processed, keep_models=True)
    inter = r["_internal"]
    from src.data import splits
    splits.assert_no_leakage(inter["pairs"], inter["split"], strategy)
    assert all(v > 0 for v in r["experiment"]["partition_rows"].values())


def test_register_load_predict_roundtrip(ml_processed):
    r = training.run_experiment("random", config=FAST, seed=1, processed=ml_processed, keep_models=True)
    tables = training.load_modelling_tables(ml_processed)
    d = training.deploy(r, tables, processed=ml_processed)
    meta = json.loads((d / "metadata.json").read_text())
    for key in ("model_name", "version", "dataset_version", "target_endpoint", "features", "training_date", "validation_strategy",
                "test_metrics", "configuration", "training_data_provenance"):
        assert key in meta
    art, meta2 = model_registry.load_model()
    assert meta2["version"] == meta["version"] and "featurizer" in art

    p = Predictor(processed=ml_processed)
    cid, cell = "BRD-K00000000", "ACH-000001"
    pr = p.predict(cell, compound_id=cid)
    assert np.isfinite(pr.predicted_auc) and pr.measured_auc is not None  # measured value kept separate from prediction
    assert pr.model_version == meta["version"] and pr.endpoint == "auc"
    novel = p.predict(cell, smiles="CCCCCCCCCCCCCCCCCCCCCCCCCCCC(F)(F)F")
    assert novel.measured_auc is None and any("not in the model's training data" in w for w in novel.warnings)
    with pytest.raises(ValueError):
        p.predict(cell, compound_id=cid, smiles="CCO")
    with pytest.raises(KeyError):
        p.predict("ACH-999999", compound_id=cid)
    bad = p.predict(cell, smiles="not-a-smiles")
    assert any("could not be parsed" in w for w in bad.warnings)


def test_registry_integrity_and_errors(ml_processed):
    r = training.run_experiment("random", model_names=["ridge"], config=FAST, seed=1, processed=ml_processed, keep_models=True)
    d = training.deploy(r, training.load_modelling_tables(ml_processed), processed=ml_processed)
    with open(d / "model.joblib", "ab") as f:
        f.write(b"tamper")
    with pytest.raises(ValueError, match="integrity"):
        model_registry.load_model()
    with pytest.raises(KeyError):
        model_registry.set_best("ghost", "v0")
    with pytest.raises(FileNotFoundError):
        model_registry.load_model("ghost")


def test_report_renders_selected_model_and_handles_nan():
    from src.experiments import report

    def r(rmse, wc):
        m = {"pooled": {"rmse": rmse, "mae": 0.1, "r2": 0.5, "spearman": 0.7}, "within_compound_spearman": {"mean": wc},
             "within_cell_line_spearman": {"mean": 0.6}}
        return {"val": m, "test": m, "fit_seconds": 1.0, "n_train_rows_used": 10}

    exp = {"experiment": {"strategy": "random", "rows": 10, "seed": 1, "partition_rows": {}, "n_features": 3, "feature_groups": {},
                          "selection_rule": "x"}, "results": {"a": r(0.3, float("nan")), "b": r(0.2, 0.3)}, "best_by_validation": "b"}
    md = report.render([exp])
    assert "b **(selected)**" in md and "n/a" in md


def test_predictor_explanation_matches_prediction_and_baselines_return_none(ml_processed):
    r = training.run_experiment("random", ["compound_mean", "lightgbm"], config=FAST, seed=1, processed=ml_processed, keep_models=True)
    training.deploy(r, training.load_modelling_tables(ml_processed), name="lightgbm", processed=ml_processed)
    p = Predictor(processed=ml_processed)
    e = p.explain("ACH-000003", compound_id="BRD-K00000001", top=4)
    pred = p.predict("ACH-000003", compound_id="BRD-K00000001")
    assert e["prediction"] == pytest.approx(pred.predicted_auc, abs=1e-3) and len(e["top_contributions"]) == 4
    training.deploy(r, training.load_modelling_tables(ml_processed), name="compound_mean", processed=ml_processed)
    assert Predictor(processed=ml_processed).explain("ACH-000003", compound_id="BRD-K00000001") is None


def test_registry_rejects_path_traversal():
    with pytest.raises(ValueError, match="invalid model"):
        model_registry.load_model("../etc", "v1")
