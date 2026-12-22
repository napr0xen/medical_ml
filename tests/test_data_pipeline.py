"""Data-pipeline tests. All fixtures are SYNTHETIC (generated here) and never used for scientific claims."""
import hashlib

import numpy as np
import pandas as pd
import pytest

from src.data import cleaning, download, splits, validation
from src.features.dataset_mapping import compound_id, mapping_report, normalize_cell_id


def synthetic_curves(n_cells=12, n_drugs=10, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_drugs):
        for c in range(n_cells):
            rows.append({"broad_id": f"BRD-K{d:08d}-001-01-9", "depmap_id": f"ACH-{c + 1:06d}", "ccle_name": f"CL{c}",
                         "screen_id": "HTS002", "auc": rng.uniform(0.1, 1.6), "ic50": rng.uniform(0.01, 20), "ec50": 1.0, "upper_limit": 1.0, "lower_limit": 0.1, "slope": 2.0,
                         "r2": 0.5, "passed_str_profiling": True, "name": f"drug{d}", "moa": "x", "target": "y",
                         "disease.area": None, "indication": None, "smiles": "CCO", "phase": "Launched"})
    return pd.DataFrame(rows)


def test_identifier_normalisation():
    assert normalize_cell_id(" ach-000824 ") == "ACH-000824"
    assert normalize_cell_id("ACH-12") is None and normalize_cell_id(None) is None and normalize_cell_id(float("nan")) is None
    assert compound_id("BRD-K00003406-001-01-9") == "BRD-K00003406"
    assert compound_id("not-an-id") is None and compound_id(None) is None


def test_cleaning_filters_and_logs():
    df = synthetic_curves()
    extra = df.iloc[:4].copy()
    extra["screen_id"] = "MTS010"
    bad = df.iloc[:3].copy()
    bad["auc"] = [np.nan, 5.0, -1.0]
    bad2 = df.iloc[3:5].copy()
    bad2["depmap_id"] = ["bogus", None]
    bad3 = df.iloc[5:6].copy()
    bad3["passed_str_profiling"] = False
    out, log = cleaning.clean_curves(pd.concat([df, extra, bad, bad2, bad3]))
    assert set(out.screen_id) == {"HTS002"}
    assert np.isfinite(out.auc).all() and out.auc.between(0, 2).all()
    assert out.depmap_id.notna().all() and out.passed_str_profiling.all()
    assert log[0]["operation"] == "raw" and log[0]["records"] > log[-1]["records"]


def test_collapse_replicates_unique_pairs_and_censoring():
    df = synthetic_curves(3, 2)
    dup = df.iloc[:1].copy()
    dup["broad_id"] = "BRD-K00000000-001-02-9"  # another batch of the same structure
    dup["auc"] = df.iloc[0].auc + 0.2
    df.loc[df.index[1], "ic50"] = np.inf
    df.loc[df.index[2], "ic50"] = np.nan
    df, _ = cleaning.clean_curves(pd.concat([df, dup], ignore_index=True))
    out, stats = cleaning.collapse_replicates(df)
    assert not out.duplicated(["compound_id", "depmap_id"]).any()
    assert stats["pairs_with_multiple_curves"] == 1
    assert out.loc[out.ic50_censored, "ic50_uM"].isna().all()  # censored values are never exact numbers
    assert out.ic50_censored.sum() == 2
    validation.validate_response(out)


def test_validation_rejects_bad_tables():
    with pytest.raises(validation.ValidationError):
        validation.validate_raw_curves(pd.DataFrame({"auc": [1.0]}))
    ok = pd.DataFrame({"compound_id": ["a", "a"], "depmap_id": ["x", "x"], "auc": [0.5, 0.6], "n_obs": [1, 1]})
    with pytest.raises(validation.ValidationError):
        validation.validate_response(ok)  # duplicate pair
    with pytest.raises(validation.ValidationError):
        validation.validate_response(ok.assign(depmap_id=["x", "y"], auc=[np.nan, 1.0]))


def test_mapping_report_lists_missing_cell_lines():
    rep = mapping_report(pd.Series(["ACH-000001", "ACH-000002"]), expr=pd.Index(["ACH-000001"]))
    assert rep["expr"]["covered"] == 1 and rep["expr"]["missing"] == ["ACH-000002"]


@pytest.mark.parametrize("strategy", splits.STRATEGIES)
def test_splits_have_no_leakage(strategy):
    df, _ = cleaning.clean_curves(synthetic_curves(40, 30))
    df, _ = cleaning.collapse_replicates(df)
    smap = {c: f"scaf{i % 8}" for i, c in enumerate(sorted(df.compound_id.unique()))}  # synthetic scaffold groups
    sp = splits.make_split(df, strategy, seed=1, scaffold_map=smap)
    assert all(len(v) > 0 for v in sp.values())
    splits.assert_no_leakage(df, sp, strategy, scaffold_map=smap)
    again = splits.make_split(df, strategy, seed=1, scaffold_map=smap)
    assert all((sp[k] == again[k]).all() for k in sp)  # reproducible


def test_leakage_detector_catches_violation():
    df = pd.DataFrame({"depmap_id": ["a", "a", "b"], "compound_id": ["x", "y", "x"]})
    with pytest.raises(AssertionError):
        splits.assert_no_leakage(df, {"train": np.array([0]), "test": np.array([1])}, "cell_line")
    with pytest.raises(ValueError):
        splits.make_split(df, "nope")


def test_checksum_verification(tmp_path, monkeypatch):
    payload = b"synthetic file"
    good = hashlib.md5(payload).hexdigest()  # noqa: S324

    class R:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def raise_for_status(self): pass
        def iter_content(self, n): yield payload

    monkeypatch.setattr(download.requests, "get", lambda *a, **k: R())
    rec = download.download_file("http://x", tmp_path / "f.csv", good)
    assert rec["md5"] == good and (tmp_path / "f.csv").read_bytes() == payload
    with pytest.raises(ValueError, match="checksum mismatch"):
        download.download_file("http://x", tmp_path / "g.csv", "0" * 32)
    assert not (tmp_path / "g.csv").exists()


def test_scaffold_split_keeps_scaffolds_together_and_detects_violation():
    from src.features.drug_features import scaffold_groups

    comp = pd.DataFrame({"compound_id": ["a", "b", "c", "d", "e"],
                         "smiles": ["c1ccccc1CC", "c1ccccc1CCC", "C1CCCCC1N", "CCO", "CCCO"]})
    g = scaffold_groups(comp)
    assert g["a"] == g["b"]  # both benzene scaffold
    assert g["d"] != g["e"] and g["d"].startswith("singleton:")  # acyclic compounds never merged into one group
    df, _ = cleaning.clean_curves(synthetic_curves(30, 24))
    df, _ = cleaning.collapse_replicates(df)
    smap = {c: f"s{i // 3}" for i, c in enumerate(sorted(df.compound_id.unique()))}  # groups of 3 compounds
    sp = splits.make_split(df, "scaffold", seed=3, scaffold_map=smap)
    sc = df.compound_id.map(smap).to_numpy()
    assert not set(sc[sp["train"]]) & set(sc[sp["test"]])
    bad = {"train": sp["train"], "val": sp["val"], "test": np.array([sp["train"][0]])}
    with pytest.raises(AssertionError):
        splits.assert_no_leakage(df, bad, "scaffold", scaffold_map=smap)
    with pytest.raises(ValueError):
        splits.make_split(df, "scaffold")


def test_conformal_intervals_cover_nominal_level_under_exchangeability():
    from src.models import uncertainty

    rng = np.random.default_rng(0)
    yv, yt = rng.normal(size=5000), rng.normal(size=5000)
    pv = yv + rng.normal(0, 0.3, 5000)
    pt = yt + rng.normal(0, 0.3, 5000)
    rep = uncertainty.interval_report(yv, pv, yt, pt)
    assert rep["90"]["test_coverage"] == pytest.approx(0.9, abs=0.02) and rep["80"]["test_coverage"] == pytest.approx(0.8, abs=0.02)
    assert rep["90"]["halfwidth"] > rep["80"]["halfwidth"]
    shifted = uncertainty.coverage(yt, pt + 0.5, rep["90"]["halfwidth"])  # under bias/shift coverage must drop
    assert shifted < 0.8
    with pytest.raises(ValueError):
        uncertainty.conformal_halfwidth([], [])


def test_scaffold_split_rejects_incomplete_map():
    df = pd.DataFrame({"depmap_id": list("abcd"), "compound_id": ["x", "y", "z", "w"]})
    with pytest.raises(ValueError, match="misses"):
        splits.make_split(df, "scaffold", scaffold_map={"x": "s1", "y": "s2"})
