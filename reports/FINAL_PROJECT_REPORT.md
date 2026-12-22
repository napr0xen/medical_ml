# Final project report - Drug Response Intelligence Platform

All numbers are actual outputs of the committed pipeline (`reports/experiments/*.json`, `reports/*.md`, `docs/dataset_manifest.json`). Nothing is estimated or hypothetical.
The platform predicts **experimental in-vitro cancer cell-line response**; it makes no clinical claims.

## 1. Problem statement
Given a compound's chemistry and a cancer cell line's molecular profile, can machine learning predict the cell line's experimental sensitivity (viability AUC)?
This is a computational drug-response research question, not a question about patients or treatment.

## 2. Scientific background
PRISM pools barcoded cell lines and measures viability after an 8-dose, 4-fold dilution series from 10 uM; a 4-parameter log-logistic curve is fitted per compound and cell line
(Corsello et al. 2020). We verified that the stored AUC equals the mean fitted viability over the screened dose range (r = 0.994, MAE 0.0035 on 2,000 well-behaved curves), so
**lower AUC = stronger in-vitro killing**. IC50 is right-censored for 46% of pairs (viability never reaches 50%) and is not used as a target.

## 3. Dataset research and selection (`docs/data_assessment.md`)
| Source | Use | Notes |
|---|---|---|
| PRISM Repurposing 20Q2, screen HTS002 | **primary training data** | 591,082 pairs, 1,395 compounds, 480 cell lines after QC; SMILES, MoA, targets included |
| DepMap 22Q2 (official figshare release) | cell-line features | expression (19,221 genes), damaging (7,102) and hotspot (1,002) mutation calls; the portal download API is bot-protected and was not bypassed |
| GDSC2 (Sanger, 27Oct23) | external rank-agreement check only | 286 drugs; 107 map to PRISM by name; never used for training |
| CTRP v2 | investigated, not used | portal responds, no verified bulk download |
| Kaggle GDSC uploads | rejected | mirrors of the official GDSC file |

The `convergence` column listed in the PRISM README does not exist in the file; four screens are mixed in one file and only HTS002 is used. Licence status of the PRISM/DepMap files could not be
verified automatically and is recorded as "not verified".

## 4. Data preprocessing (`docs/data_processing.md`, `docs/data_quality_report.md`)
753,778 raw curves -> 602,495 (HTS002) -> 592,912 (valid IDs; this step also removes STR-profiling failures) -> 591,538 (AUC in [0, 2]) -> 591,082 (one median-AUC row per pair).
Checksums verified for every file; schema validation; identifier normalisation; 4 of 480 cell lines lack expression; 1,395 of 1,395 compounds have a parseable SMILES (first valid of the multi-SMILES field).

## 5. Exploratory analysis (`reports/EDA_REPORT.md`)
Compound identity explains **61.6%** of AUC variance, cell-line identity **4.1%**; 185 compounds respond almost uniformly (sd < 0.1). Larger compounds tend to have lower median AUC
(molecular weight Spearman -0.28). Lineage explains 63% of expression PC1 variance. Expression associations (e.g. selumetinib vs ITGA6, rho -0.35) are associations only.

## 6. Feature engineering (`docs/feature_engineering.md`)
Per pair (1,606 features): 11 RDKit descriptors, <=1,024 Morgan bits, the 500 most-variable training-cell-line genes, 51 frequent damaging mutations, 20 lineage indicators. All selection and scaling is
fitted on training entities only and stored with the model; a control test shows a gene that varies only in held-out cells is not selected.

## 7. Model architectures and comparison (`reports/MODEL_COMPARISON.md`, `docs/model_documentation.md`)
Eleven models (dummy, compound-mean, linear, ridge, elastic net, random forest, extra trees, SVR, HistGB, XGBoost, LightGBM); fixed presets; 150,000-pair subsample (105k train / 22.5k val / 22.5k test).
Random-pair test results (RMSE / MAE / R2): LightGBM 0.172 / 0.125 / 0.636 (Spearman 0.809); XGBoost 0.172 / 0.125 / 0.636; HistGB 0.173 / 0.126 / 0.632; random forest 0.177 / 0.128 / 0.616;
compound-mean baseline 0.180 / 0.129 / 0.600; ridge 0.198 / 0.150 / 0.518; SVR (12k rows) 0.242 / 0.182 / 0.279; dummy 0.285 / 0.221 / 0.000. Selection by validation RMSE chose LightGBM.

## 8. Validation (`docs/validation_and_explainability.md`, `reports/VALIDATION_COMPARISON.md`)
| Split | LightGBM test R2 / RMSE | compound-mean (or global mean) R2 / RMSE | within-compound Spearman |
|---|---|---|---|
| random pairs | 0.636 / 0.172 | 0.600 / 0.180 | 0.30 |
| unseen cell lines | 0.609 / 0.175 | 0.619 / 0.172 | 0.08 |
| unseen compounds | 0.032 / 0.269 | -0.035 / 0.279 | 0.29 |
| unseen scaffolds | 0.043 / 0.281 | -0.003 / 0.287 | 0.31 |
| double cold-start | 0.081 / 0.260 | -0.001 / 0.271 | 0.05 |

Grouped 5-fold CV: unseen cell lines LightGBM R2 0.596 +- 0.008 (baseline 0.607 +- 0.008); unseen compounds 0.100 +- 0.029. Leakage assertions run before every experiment.
**GDSC2 external check** (9,174 pairs, 107 drugs, 104 cell lines held out of training; per-drug statistics over the 104 drugs with >= 20 cell lines): within-drug Spearman, PRISM-vs-GDSC2 measured
median 0.20 (the cross-platform ceiling) vs model-vs-GDSC2 median 0.04.
**Uncertainty:** split-conformal 90% intervals had measured test coverage 0.89-0.94 across strategies with half-widths from 0.28 (random) to 0.49 (double cold-start).

## 9. Explainability findings
Share of mean |SHAP|: Morgan bits 52%, descriptors 14%, expression 34%, mutation 0.2%, lineage 0.1%. Permutation (RMSE increase): Morgan 0.111, descriptors 0.066, expression 0.025.
The top features are size descriptors, i.e. a compound-identity signal. These statements concern the model; they do not identify causal biology.

## 10. Dashboard and architecture
Eight pages (Overview, Drug Explorer, Cell-Line Explorer, Predictor, Model Laboratory, Explainability, Dataset Explorer, Methodology) on Streamlit + Plotly; see `docs/user_guide.md` and
`docs/architecture.md`. The predictor separates predicted from measured values, shows scenario-matched intervals, domain warnings, a SHAP explanation, model version, the validation table and the disclaimer.

## 11. Setup
`docs/installation_reproducibility.md` and the README (venv, `prepare_data.py`, `train_models.py --deploy`, `streamlit run app/main.py`).

## 12. Known and scientific limitations (`docs/limitations.md`)
Weak cell-line-specific signal; poor new-compound prediction; headline R2 mostly compound identity; weak cross-platform agreement; 150k-pair subsample and fixed hyper-parameters; no copy-number;
marginal (non-adaptive) intervals; SHAP interactions not computed; pickle-based artifacts; unverified dataset licences.

## 13. Future research
Target-aware interaction features (e.g. drug-target gene expression/mutation), copy-number and pathway-level features, per-compound or multi-task models, molecular graph models only if they beat the
compound-mean baselines on unseen-compound splits, hyper-parameter search under grouped CV, adaptive (conditional) conformal intervals, multi-source training with explicit GDSC/CTRP harmonisation, and protein-level data.

## 14. Git milestone history and links
See `docs/milestone_history.md` for each branch, pull request and merge commit. Repository: https://github.com/napr0xen/medical_ml

## 15. Release record
Branch [`release/v1.0.0`](https://github.com/napr0xen/medical_ml/tree/release/v1.0.0), pull request [#7](https://github.com/napr0xen/medical_ml/pull/7), tag `v1.0.0`
(https://github.com/napr0xen/medical_ml/releases/tag/v1.0.0). Checks run on the release branch (all executed):
- Full test suite: 59 passed (CI `pytest` also required to pass on the PR).
- Data pipeline: `prepare_data.py` re-run; all 7 source files re-verified by md5; rebuilt response table identical to the one used for training; manifest operations and quality statistics identical.
- Model loading and prediction: registered LightGBM artifact loads with hash check; known-pair and novel-SMILES predictions run; novel structure triggers the out-of-domain and not-in-training warnings.
- Dashboard: all pages render on real data (AppTest) and the predictor and model laboratory were exercised in a browser against the deployed model.
- Security: no tracked file >1 MB, no data/model/env files tracked, no secret patterns, no private paths; `git fsck` clean (one harmless dangling blob).
- Independent review (read-only reviewer agent): no leakage or prediction-as-measurement defect found. Fixed before release: unparseable SMILES now use the unseen-compound interval; in-sample notice when a measurement exists;
  registry name/version validated against path traversal; incomplete scaffold maps rejected; integrity-hash comment corrected (it detects corruption only, not tampering by someone with write access).
  Left as documented limitations: limitation text on the predictor page is static, empty validation partitions with very few groups raise an error, and SVG/HTML rendering uses trusted dataset/static content only.
