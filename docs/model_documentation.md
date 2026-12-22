# Model documentation

Task: regress the PRISM HTS002 **AUC** (lower = more sensitive; experimental, in vitro) for a (compound, cell line) pair.
Catalogue and fixed hyper-parameters: `configs/models.yaml`. Full results: `reports/MODEL_COMPARISON.md`
(generated from `reports/experiments/*.json`). Pipeline: `src/models/training.py`; CLI: `scripts/train_models.py`.

| Model | Role | Notes |
|---|---|---|
| `dummy_mean` | baseline | global training mean |
| `compound_mean` | baseline | per-compound training mean; no cell-line information. Compound identity explains ~62% of AUC variance, so this is the bar a model must clear to show cell-line-specific learning |
| `linear`, `ridge`, `elastic_net` | baselines | additive in drug and cell features |
| `random_forest`, `extra_trees` | ensembles | row-capped for compute (see `max_train_rows`) |
| `svr` (RBF) | kernel | trained on 12,000 rows only (cost scales ~quadratically); not comparable in data volume |
| `hist_gradient_boosting`, `xgboost`, `lightgbm` | boosted trees | full training partition |

No deep learning: ~600k tabular rows with hand-engineered features do not justify it here.

## Selection and honesty rules
- Models are selected by **lowest validation RMSE among learned-feature models** (baselines excluded from selection, always reported).
- Test metrics are reported for all models and never used to choose.
- Pooled metrics (RMSE, R2, Spearman) are dominated by between-compound differences. We therefore also report
  **within-compound Spearman** (does the model rank cell lines correctly for the same drug?) and within-cell-line Spearman.
- A subsample of 150,000 of the 591,082 pairs was used for all comparisons (compute budget); partitions are 70/15/15.

## Persistence
`src/models/model_registry.py` stores `models/<name>/<version>/{model.joblib, metadata.json}` and `models/registry.json`
(git-ignored). Metadata records model name, version, dataset versions, endpoint, feature groups, training date, validation
strategy, validation and test metrics, configuration, provenance and the SHA-256 of the artifact (verified on load; joblib is
pickle-based and must never be loaded from untrusted sources). The featuriser is stored with the estimator so prediction uses
identical preprocessing. The dashboard loads the registered artifact; it never retrains on page load.

## Prediction pipeline
`src/models/prediction.py::Predictor.predict(cell_line, compound_id | smiles)` returns the predicted AUC, the *measured* AUC
if that pair exists (kept separate), model version, training reference quantiles and warnings: compound or cell line absent from
training, nearest-training-compound Tanimoto < 0.40, unseen lineage, missing genes, prediction outside the training range.

## Milestone 4 results (150,000-pair subsample, seed 42; see MODEL_COMPARISON.md for every number)

| Split | Selected (validation RMSE) | Test RMSE / R2 | `compound_mean` baseline RMSE / R2 | within-compound Spearman (selected) |
|---|---|---|---|---|
| random pairs (optimistic reference) | lightgbm | 0.172 / 0.636 | 0.180 / 0.600 | 0.30 |
| unseen cell lines | random_forest | 0.173 / 0.616 | 0.172 / 0.619 | 0.08 |

Interpretation, stated plainly:
- On random pairs, boosted trees beat the compound-mean baseline by ~0.036 R2: most of the apparent skill is knowing which compound it is.
- **On unseen cell lines no learned model beat the compound-mean baseline**, and within-compound ranking is weak (Spearman ~0.06-0.09).
  With these features, cell-line-specific response does not generalise well; pooled R2 ~0.6 must not be read as evidence that the
  model predicts how an unseen cell line will respond relative to others.
- Unseen-compound and double cold-start evaluation, grouped cross-validation and scaffold splits arrive in milestone 5.
- `linear` regression is numerically unstable on unseen cell lines (test RMSE ~50) because 1,600 collinear features extrapolate; ridge fixes this.
