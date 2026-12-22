"""End-to-end build of the processed datasets and manifest."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

from src.config import ROOT, get_logger, get_settings
from src.data import cleaning, ingestion, reporting, validation
from src.data.download import load_registry
from src.features.dataset_mapping import mapping_report, normalize_cell_id

log = get_logger(__name__)
RDLogger.DisableLog("rdApp.*")


def smiles_valid(s: object) -> bool:
    return isinstance(s, str) and Chem.MolFromSmiles(s) is not None


def primary_smiles(s: object) -> str | None:
    """PRISM stores several comma-separated alternative SMILES (stereo variants / duplicates) per compound.
    Return the first that RDKit can parse, else None."""
    if not isinstance(s, str):
        return None
    return next((p.strip() for p in s.split(",") if smiles_valid(p.strip())), None)


def build_cell_lines(raw_depmap: Path, prism_cells: Path, ids: set[str], expr_ids: set, mut_ids: set) -> pd.DataFrame:
    info = pd.read_csv(raw_depmap / "sample_info.csv", usecols=["DepMap_ID", "CCLE_Name", "stripped_cell_line_name", "lineage",
                       "lineage_subtype", "primary_disease", "Subtype", "primary_or_metastasis"])
    info = info.rename(columns={"DepMap_ID": "depmap_id", "CCLE_Name": "ccle_name", "stripped_cell_line_name": "cell_line_name",
                                "Subtype": "disease_subtype"})
    info["depmap_id"] = info["depmap_id"].map(normalize_cell_id)
    prism = pd.read_csv(prism_cells, usecols=["depmap_id", "primary_tissue", "secondary_tissue"])
    prism["depmap_id"] = prism["depmap_id"].map(normalize_cell_id)
    out = pd.DataFrame({"depmap_id": sorted(ids)}).merge(info, on="depmap_id", how="left").merge(
        prism.drop_duplicates("depmap_id"), on="depmap_id", how="left")
    out["lineage"] = out["lineage"].fillna(out["primary_tissue"])
    out["has_expression"] = out["depmap_id"].isin(expr_ids)
    out["has_mutation"] = out["depmap_id"].isin(mut_ids)
    return out


def build(raw_dir: Path | None = None, out_dir: Path | None = None) -> dict:
    s = get_settings()
    raw_dir, out_dir = raw_dir or s.paths["data_raw"], out_dir or s.paths["data_processed"]
    reg = load_registry()
    proc = reg["processing"]
    prism_dir, dep_dir = raw_dir / "prism", raw_dir / "depmap"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = ingestion.read_curves(prism_dir / "secondary-dose-response-curve-parameters.csv")
    validation.validate_raw_curves(raw)
    raw_missing = validation.missingness(raw)
    curves, ops = cleaning.clean_curves(raw, proc["screen_id"], proc["max_auc"], proc["require_str_pass"])
    response, collapse_stats = cleaning.collapse_replicates(curves)
    ops.append({"operation": "collapse batches/replicates to one median-AUC row per compound x cell line",
                "records": len(response)})
    summary = validation.validate_response(response)
    compounds = cleaning.compound_table(curves)
    compounds = compounds[compounds.compound_id.isin(response.compound_id.unique())].copy()
    compounds = compounds.rename(columns={"smiles": "smiles_raw"})
    compounds["smiles"] = compounds["smiles_raw"].map(primary_smiles)
    compounds["smiles_valid"] = compounds["smiles"].notna()

    cells = set(response.depmap_id.unique())
    expr = ingestion.read_matrix(dep_dir / "CCLE_expression.csv", cells)
    dmg = ingestion.read_matrix(dep_dir / "CCLE_mutations_bool_damaging.csv", cells)
    hot = ingestion.read_matrix(dep_dir / "CCLE_mutations_bool_hotspot.csv", cells)
    keep = proc["min_mutation_cell_lines"]
    dmg, hot = dmg.loc[:, dmg.sum() >= keep], hot.loc[:, hot.sum() >= keep]
    cell_df = build_cell_lines(dep_dir, prism_dir / "secondary-cell-line-info.csv", cells, set(expr.index), set(dmg.index))
    mapping = mapping_report(response.depmap_id, expression=expr.index, mutations_damaging=dmg.index, mutations_hotspot=hot.index)

    response.to_parquet(out_dir / "response.parquet", index=False)
    compounds.to_parquet(out_dir / "compounds.parquet", index=False)
    cell_df.to_parquet(out_dir / "cell_lines.parquet", index=False)
    expr.to_parquet(out_dir / "expression.parquet")
    dmg.astype("int8").to_parquet(out_dir / "mutations_damaging.parquet")
    hot.astype("int8").to_parquet(out_dir / "mutations_hotspot.parquet")

    quality = {
        "response": summary | collapse_stats,
        "auc_summary": response["auc"].describe().round(4).to_dict(),
        "raw_missingness": raw_missing,
        "compounds_with_valid_smiles": int(compounds["smiles_valid"].sum()), "compounds_total": int(len(compounds)),
        "expression_shape": list(expr.shape), "mutation_damaging_shape": list(dmg.shape), "mutation_hotspot_shape": list(hot.shape),
        "cell_lines_by_lineage": cell_df["lineage"].value_counts(dropna=False).to_dict(),
        "mapping": {k: {"covered": v["covered"], "total": v["total"], "missing": v["missing"][:20]} for k, v in mapping.items()},
    }
    manifest = {"build_date": date.today().isoformat(), "target": {"endpoint": "auc", "direction": "lower AUC = more sensitive",
                "screen_id": proc["screen_id"]}, "processing_operations": ops, "quality": quality,
                "sources": {k: {m: reg[k][m] for m in ("name", "source", "repository", "version", "license", "citation")}
                            | {"files": reg[k]["files"]} for k in ("prism", "depmap")}}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    reporting.write_reports(manifest, ROOT / "docs")
    log.info("built %d response rows, %d compounds, %d cell lines", len(response), len(compounds), len(cell_df))
    return manifest
