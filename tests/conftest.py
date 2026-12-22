"""Shared fixtures. The processed dataset built here is SYNTHETIC (random numbers) - for software tests only."""
import json

import numpy as np
import pandas as pd
import pytest

SMILES = ["CCO", "CC(=O)Oc1ccccc1C(=O)O", "c1ccccc1", "CN1CCC[C@H]1c1cccnc1", "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "O=C(O)c1ccccc1O"]


@pytest.fixture
def synthetic_processed(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    n_c, n_d, n_g = 40, 6, 25
    cells = [f"ACH-{i + 1:06d}" for i in range(n_c)]
    drugs = [f"BRD-K{i:08d}" for i in range(n_d)]
    rows = []
    for d in drugs:
        for c in cells:
            rows.append({"compound_id": d, "depmap_id": c, "auc": float(rng.uniform(0.1, 1.6)), "auc_sd": 0.0, "n_obs": 1,
                         "ic50_uM": float(rng.uniform(0.1, 9)) if rng.random() > 0.5 else np.nan, "r2_median": 0.5,
                         "upper_limit": 1.0, "lower_limit": 0.2, "slope": 2.0, "ec50_uM": float(rng.uniform(0.05, 5))})
    resp = pd.DataFrame(rows)
    resp["ic50_censored"] = resp.ic50_uM.isna()
    comp = pd.DataFrame({"compound_id": drugs, "name": [f"synthetic-drug-{i}" for i in range(n_d)], "smiles": SMILES,
                         "smiles_raw": SMILES, "moa": "synthetic", "target": "SYN1", "phase": "Preclinical", "smiles_valid": True,
                         "disease.area": None, "indication": None})
    lineages = np.array(["lung", "skin", "breast", "colorectal"])
    cl = pd.DataFrame({"depmap_id": cells, "ccle_name": [f"SYN{i}_X" for i in range(n_c)], "cell_line_name": [f"SYN{i}" for i in range(n_c)],
                       "lineage": lineages[np.arange(n_c) % 4], "lineage_subtype": "x", "primary_disease": "synthetic", "disease_subtype": "x",
                       "primary_or_metastasis": "Primary", "primary_tissue": "x", "secondary_tissue": "x", "has_expression": True, "has_mutation": True})
    genes = [f"GENE{i} ({i})" for i in range(n_g)] + ["EGFR (1956)"]
    expr = pd.DataFrame(rng.normal(5, 2, (n_c, len(genes))).astype("float32"), index=pd.Index(cells, name="depmap_id"), columns=genes)
    mut = pd.DataFrame(rng.integers(0, 2, (n_c, 8)).astype("int8"), index=pd.Index(cells, name="depmap_id"), columns=[f"MUT{i} ({i})" for i in range(8)])
    resp.to_parquet(tmp_path / "response.parquet", index=False)
    comp.to_parquet(tmp_path / "compounds.parquet", index=False)
    cl.to_parquet(tmp_path / "cell_lines.parquet", index=False)
    expr.to_parquet(tmp_path / "expression.parquet")
    mut.to_parquet(tmp_path / "mutations_damaging.parquet")
    mut.to_parquet(tmp_path / "mutations_hotspot.parquet")
    man = {"build_date": "2000-01-01", "target": {"endpoint": "auc", "direction": "lower AUC = more sensitive", "screen_id": "SYN"},
           "processing_operations": [{"operation": "synthetic", "records": len(resp)}],
           "quality": {"raw_missingness": {"ic50": 0.5}, "response": {"ic50_censored_fraction": 0.5, "rows": len(resp)}},
           "sources": {"prism": {"name": "SYNTHETIC TEST DATA", "source": "https://example.invalid", "repository": "n/a", "version": "0",
                                 "license": "n/a", "citation": "none", "files": {"x.csv": {"md5": "0" * 32, "url": "x"}}}}}
    (tmp_path / "manifest.json").write_text(json.dumps(man))
    from src.data import loaders

    monkeypatch.setattr(loaders, "processed_dir", lambda: tmp_path)
    import streamlit as st

    st.cache_data.clear()
    return tmp_path
