"""Reproducible training / evaluation pipeline shared by all models and validation strategies."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ROOT, get_logger, get_settings
from src.data import loaders, splits
from src.features.pipeline import PairFeaturizer
from src.features.drug_features import scaffold_groups
from src.models import evaluation, uncertainty
from src.models.baseline import load_model_config, make_model

log = get_logger(__name__)
NEEDS_IDS = {"compound_mean"}
BASELINES = {"dummy_mean", "compound_mean", "linear", "ridge", "elastic_net"}


def load_modelling_tables(processed: Path | None = None) -> dict:
    """Response restricted to compounds with a valid structure and cell lines with an expression profile."""
    resp, comp, cells = loaders.load_response(processed), loaders.load_compounds(processed), loaders.load_cell_lines(processed)
    expr = loaders.load_genes("expression", loaders.gene_columns("expression", processed), processed)
    mut = loaders.load_genes("mutations_damaging", loaders.gene_columns("mutations_damaging", processed), processed)
    comp = comp[comp.smiles_valid].reset_index(drop=True)
    resp = resp[resp.compound_id.isin(comp.compound_id) & resp.depmap_id.isin(expr.index)].reset_index(drop=True)
    return {"response": resp, "compounds": comp, "cells": cells, "expr": expr, "mut": mut}


def subsample_pairs(resp: pd.DataFrame, rows: int | None, seed: int) -> pd.DataFrame:
    if rows is None or rows >= len(resp):
        return resp.reset_index(drop=True)
    return resp.sample(rows, random_state=seed).reset_index(drop=True)


def build_features(tables: dict, pairs: pd.DataFrame, split: dict, fcfg: dict, **toggles) -> tuple[PairFeaturizer, dict]:
    """Fit featuriser on TRAIN entities only, then transform every partition."""
    tr = pairs.iloc[split["train"]]
    comp = tables["compounds"]
    fz = PairFeaturizer(**fcfg, **toggles).fit(comp[comp.compound_id.isin(tr.compound_id)], tables["expr"].loc[tr.depmap_id.unique()],
                                               tables["mut"].reindex(tr.depmap_id.unique()).fillna(0), tables["cells"][tables["cells"].depmap_id.isin(tr.depmap_id)])
    present_c = comp[comp.compound_id.isin(pairs.compound_id)]
    cell_ids = pairs.depmap_id.unique()
    drug_m = fz.drug_matrix(present_c)
    cell_m = fz.cell_matrix(tables["expr"].loc[cell_ids], tables["mut"].reindex(cell_ids), tables["cells"])
    X = {k: PairFeaturizer.assemble(pairs.iloc[idx], drug_m, cell_m) for k, idx in split.items()}
    return fz, X


def fit_predict(name: str, cfg: dict, X: dict, pairs: pd.DataFrame, split: dict, seed: int):
    """Fit one model on (possibly capped) training rows; return estimator and predictions per partition."""
    tr_idx = np.arange(len(split["train"]))
    cap = cfg.get("max_train_rows")
    if cap and cap < len(tr_idx):
        tr_idx = np.random.default_rng(seed).choice(tr_idx, cap, replace=False)
    y = pairs.auc.to_numpy()
    model = make_model(name, cfg.get("params"), seed)
    ytr = y[split["train"]][tr_idx]
    if name in NEEDS_IDS:
        ids = lambda k, sel=slice(None): pairs.compound_id.to_numpy()[split[k]][sel]  # noqa: E731
        model.fit(None, ytr, compound_ids=ids("train", tr_idx))
        preds = {k: model.predict(None, compound_ids=ids(k)) for k in ("val", "test")}
    else:
        model.fit(X["train"][tr_idx], ytr)
        preds = {k: model.predict(X[k]) for k in ("val", "test")}
    return model, preds, int(len(tr_idx))


def run_experiment(strategy: str = "random", model_names: list[str] | None = None, rows: int | None = None, seed: int | None = None,
                   processed: Path | None = None, tables: dict | None = None, config: dict | None = None,
                   feature_toggles: dict | None = None, keep_models: bool = False) -> dict:
    """Train/evaluate models under one split strategy. Selection uses VALIDATION only; test is reported, never used to choose."""
    seed = get_settings().seed if seed is None else seed
    config = config or load_model_config()
    tables = tables or load_modelling_tables(processed)
    pairs = subsample_pairs(tables["response"], rows, seed)
    smap = scaffold_groups(tables["compounds"]) if strategy == "scaffold" else None
    split = splits.make_split(pairs, strategy, seed=seed, scaffold_map=smap)
    splits.assert_no_leakage(pairs, split, strategy, scaffold_map=smap)
    fz, X = build_features(tables, pairs, split, config["featurizer"], **(feature_toggles or {}))
    lineage = tables["cells"].set_index("depmap_id").lineage
    log.info("%s split: train %d / val %d / test %d rows, %d features", strategy, *(len(split[k]) for k in ("train", "val", "test")), len(fz.feature_names))
    results, fitted, all_preds = {}, {}, {}
    for name in model_names or list(config["models"]):
        t = time.time()
        model, preds, n_fit = fit_predict(name, config["models"][name], X, pairs, split, seed)
        rep = {k: evaluation.full_report(pairs.iloc[split[k]], preds[k], lineage) for k in ("val", "test")}
        all_preds[name] = preds
        yv, yt = pairs.auc.to_numpy()[split["val"]], pairs.auc.to_numpy()[split["test"]]
        rep["intervals"] = uncertainty.interval_report(yv, preds["val"], yt, preds["test"])
        results[name] = {"fit_seconds": round(time.time() - t, 1), "n_train_rows_used": n_fit, "params": config["models"][name].get("params"), **rep}
        if keep_models:
            fitted[name] = model
        log.info("%-24s val RMSE %.4f  within-cpd rho %.3f  (%.0fs)", name, rep["val"]["pooled"]["rmse"],
                 rep["val"]["within_compound_spearman"]["mean"], results[name]["fit_seconds"])
    learned = {k: v for k, v in results.items() if k not in {"dummy_mean", "compound_mean"}}
    best = min(learned, key=lambda k: learned[k]["val"]["pooled"]["rmse"]) if learned else None
    out = {"experiment": {"strategy": strategy, "seed": seed, "rows": len(pairs), "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                          "partition_rows": {k: int(len(v)) for k, v in split.items()},
                          "n_features": len(fz.feature_names), "feature_groups": {k: len(v) for k, v in fz.feature_groups.items()},
                          "selection_rule": "lowest validation RMSE among learned-feature models (dummy and compound_mean excluded)",
                          "target": get_settings().endpoint, "feature_toggles": feature_toggles or {}},
           "results": results, "best_by_validation": best}
    if keep_models:
        out["_internal"] = {"preds": all_preds, "featurizer": fz, "models": fitted, "pairs": pairs, "split": split, "X": X}
    return out


def save_experiment(result: dict, tag: str) -> Path:
    d = ROOT / "reports" / "experiments"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{tag}.json"
    p.write_text(json.dumps({k: v for k, v in result.items() if not k.startswith("_")}, indent=2, default=float))
    return p


def generalization_summary(results_by_strategy: dict[str, dict], name: str) -> dict:
    """Held-out test metrics of `name` (and the compound-mean baseline) under every validation strategy that was run."""
    out = {}
    for strat, res in results_by_strategy.items():
        if name in res["results"]:
            r, b = res["results"][name], res["results"].get("compound_mean")
            out[strat] = {"test_pooled": r["test"]["pooled"], "within_compound_spearman": r["test"]["within_compound_spearman"]["mean"],
                          "compound_mean_baseline_test_rmse": b["test"]["pooled"]["rmse"] if b else None,
                          "interval_90": r["intervals"]["90"], "interval_80": r["intervals"]["80"]}
    return out


def deploy(result: dict, tables: dict, name: str | None = None, processed: Path | None = None,
           generalization: dict | None = None) -> Path:
    """Persist a fitted model (needs run_experiment(..., keep_models=True)) with full metadata and mark it best in the registry."""
    from src.models import model_registry

    inter = result["_internal"]
    name = name or result["best_by_validation"]
    pairs, split, fz = inter["pairs"], inter["split"], inter["featurizer"]
    tr = pairs.iloc[split["train"]]
    man = loaders.load_manifest(processed)
    meta = {
        "model_name": name, "target_endpoint": result["experiment"]["target"], "target_direction": "lower AUC = more sensitive (in vitro)",
        "training_date": result["experiment"]["date"], "validation_strategy": result["experiment"]["strategy"],
        "selection_rule": result["experiment"]["selection_rule"], "seed": result["experiment"]["seed"],
        "dataset_version": {k: v["version"] for k, v in man["sources"].items()} | {"build_date": man["build_date"], "screen": man["target"]["screen_id"]},
        "training_data_provenance": {k: {"source": v["source"], "repository": v["repository"], "citation": v["citation"]} for k, v in man["sources"].items()},
        "features": {"groups": fz.feature_groups, "n_features": len(fz.feature_names)},
        "configuration": result["results"][name]["params"], "n_train_rows_used": result["results"][name]["n_train_rows_used"],
        "partition_rows": result["experiment"]["partition_rows"],
        "validation_metrics": result["results"][name]["val"], "test_metrics": result["results"][name]["test"],
        "training_compound_ids": sorted(tr.compound_id.unique()), "training_cell_line_ids": sorted(tr.depmap_id.unique()),
        "training_target_range": [float(tr.auc.min()), float(tr.auc.max())],
        "reference_distribution": {f"q{int(q * 100)}": float(tr.auc.quantile(q)) for q in (.05, .25, .5, .75, .95)},
        "uncertainty": {"method": "split-conformal on validation residuals (absolute error)", **result["results"][name]["intervals"]},
        "generalization": generalization or {},
        "scientific_note": "Predicts experimental in-vitro cell-line AUC; not a clinical treatment recommendation.",
    }
    artifact = {"featurizer": fz, "model": inter["models"][name]}
    d = model_registry.save_model(artifact, meta)
    model_registry.set_best(name, meta["version"])
    return d


def rebuild_test_partition(meta: dict, artifact: dict, tables: dict, part: str = "test") -> tuple[pd.DataFrame, np.ndarray]:
    """Recreate the exact held-out partition of a deployed model (same seed/rows/strategy) and featurise it with the
    model's FROZEN featuriser. Returns (pairs, X). Raises if the rebuilt partition size differs from the recorded one."""
    seed, strategy = meta["seed"], meta["validation_strategy"]
    rows = sum(meta["partition_rows"].values())
    pairs = subsample_pairs(tables["response"], rows, seed)
    smap = scaffold_groups(tables["compounds"]) if strategy == "scaffold" else None
    split = splits.make_split(pairs, strategy, seed=seed, scaffold_map=smap)
    if len(split[part]) != meta["partition_rows"][part]:
        raise ValueError("rebuilt partition differs from the recorded one (data or code changed since training)")
    sub = pairs.iloc[split[part]].reset_index(drop=True)
    fz: PairFeaturizer = artifact["featurizer"]
    drug_m = fz.drug_matrix(tables["compounds"][tables["compounds"].compound_id.isin(sub.compound_id)])
    cell_ids = sub.depmap_id.unique()
    cell_m = fz.cell_matrix(tables["expr"].loc[cell_ids], tables["mut"].reindex(cell_ids), tables["cells"])
    return sub, PairFeaturizer.assemble(sub, drug_m, cell_m)
