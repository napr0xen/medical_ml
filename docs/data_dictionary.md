# Data dictionary (processed tables in `data/processed/`)

| Table | Key | Column | Type | Meaning |
|---|---|---|---|---|
| response | compound_id, depmap_id | auc | float | **Target.** Median over replicate/batch curves of the PRISM AUC: mean fitted viability over 0.0006-10 uM (lower = more sensitive; can exceed 1) |
| | | auc_sd, n_obs | float, int | spread and number of curves collapsed |
| | | ic50_uM | float/NaN | median finite IC50 in uM; NaN when right-censored (viability never reached 50%) |
| | | ic50_censored | bool | no finite IC50 (46% of pairs). Never treated as an exact value |
| | | r2_median | float | curve-fit R2 (low for inactive compounds; not used as a filter) |
| | | upper_limit, lower_limit, slope, ec50_uM | float | 4-parameter log-logistic (drc LL.4) fit parameters; used only to draw curves; ec50 can be degenerate |
| compounds | compound_id | name, moa, target, phase | str | Broad Repurposing Hub annotations (`BRD-Kxxxxxxxx` structure-level ID) |
| | | smiles, smiles_raw, smiles_valid | str, str, bool | first RDKit-parseable SMILES; original multi-SMILES string; parse flag |
| cell_lines | depmap_id | cell_line_name, ccle_name | str | identifiers |
| | | lineage, lineage_subtype, primary_disease, disease_subtype, primary_or_metastasis | str | DepMap annotations (lineage falls back to PRISM primary tissue) |
| | | has_expression, has_mutation | bool | molecular profile available |
| expression | depmap_id | "SYMBOL (entrez)" x ~19k | float32 | DepMap 22Q2 log2(TPM+1) |
| mutations_damaging / mutations_hotspot | depmap_id | "SYMBOL (entrez)" | int8 | 0/1 call; columns mutated in >= 3 cell lines |

Model feature names (`PairFeaturizer.feature_names`): `desc:*` descriptors, `fp:<bit>` Morgan bits, `expr:<gene>`, `mut:<gene>`, `lineage:<name>`.
Prediction output (`Prediction`): `predicted_auc`, `measured_auc` (None unless measured), `model_name`, `model_version`, `endpoint`, `warnings`, `nearest_training_similarity`, `reference` (training AUC quantiles).
