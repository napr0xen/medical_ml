# Data processing methodology

Run: `python scripts/prepare_data.py` (download with md5 verification, then build). Re-run is idempotent;
cached files are re-verified. Outputs go to `data/processed/` (git-ignored) plus
`docs/data_quality_report.md` and `docs/dataset_manifest.json` (committed, small).

## Steps (implemented in `src/data/`)

1. **Download** (`download.py`): URLs and md5 checksums come from `configs/datasets.yaml`; a mismatch
   raises and deletes the partial file.
2. **Schema validation** (`validation.py`): required columns, numeric AUC, non-empty table.
3. **Cleaning** (`cleaning.py`): keep screen HTS002; normalise cell-line IDs (`ACH-xxxxxx`) and
   structure-level compound IDs (`BRD-Kxxxxxxxx`, batch suffix removed); drop invalid IDs, non-finite
   AUC, AUC outside [0, 2], and cell lines failing STR profiling (these appear with a missing
   `depmap_id` in the raw file and are removed by the identifier step). Every step logs record counts.
4. **Replicate collapsing**: one row per (compound, cell line), median AUC; `auc_sd`, `n_obs`,
   median finite IC50 (uM) and an `ic50_censored` flag are retained.
5. **Compound table**: name, MoA, target, phase, validated primary SMILES.
6. **Molecular tables** (`ingestion.py`): DepMap 22Q2 expression (log2(TPM+1)), damaging and hotspot
   mutation booleans, read in chunks, filtered to response cell lines, stored as float32/int8 Parquet.
   Mutation columns present in fewer than 3 cell lines are dropped.
7. **Splitting** (`splits.py`): random, unseen cell line, unseen compound, and double cold-start
   strategies, seeded, with `assert_no_leakage`. Feature selection and scaling are fitted later inside
   training folds only.

## Tables

| File | Key | Content |
|---|---|---|
| `response.parquet` | compound_id, depmap_id | auc, auc_sd, n_obs, ic50_uM, ic50_censored, r2_median |
| `compounds.parquet` | compound_id | name, smiles, smiles_raw, moa, target, phase, smiles_valid |
| `cell_lines.parquet` | depmap_id | lineage, subtype, disease, has_expression, has_mutation |
| `expression.parquet` | depmap_id | one column per gene, "SYMBOL (entrez)" |
| `mutations_*.parquet` | depmap_id | 0/1 per gene |

Cell lines lacking a molecular profile (4 of 480 lack expression) are kept in the response table and
flagged in `cell_lines.parquet`; the modelling code excludes them.

## Target definition

`auc`: area under the fitted PRISM viability curve over the tested dose range; lower = more sensitive.
It is an experimental summary of in-vitro viability. It is not a clinical measure.
