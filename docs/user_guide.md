# Dashboard user guide

Launch: `streamlit run app/main.py` (after `python scripts/prepare_data.py`; the Predictor needs a registered model from `python scripts/train_models.py --deploy`).
Every page shows a **research-use-only** banner: results describe experimental in-vitro cell-line response, never clinical efficacy or treatment advice.

| Page | What you can do |
|---|---|
| Research Overview | Counts of compounds, cell lines and measured observations, the target endpoint (AUC; lower = more sensitive), model status with the validation-selected model, AUC distribution, lineage counts, research highlights, dataset provenance |
| Drug Explorer | Search compounds by name, target or mechanism; see structure, SMILES, RDKit properties, measured AUC across cell lines and by lineage, fitted dose-response curves for chosen cell lines, and compare sensitivity distributions of up to 5 more compounds |
| Cell-Line Explorer | Filter by lineage, search by name, view disease metadata, gene expression by lineage (selected cell line highlighted), damaging mutations and the most sensitive measured compounds |
| Drug Response Predictor | Choose a compound (or paste a SMILES) and a cell line, press *Predict*: predicted AUC, 90% interval (matched to the validation scenario), the **measured** value if one exists (kept separate), domain warnings, reference range, SHAP explanation, model version and validation table, limitations |
| Model Laboratory | Compare all models per validation strategy against the compound-mean baseline; grouped CV; residual and actual-vs-predicted plots on the registered model's exact held-out partition; configuration; experiment history; a small controlled training run (<=30k pairs, not registered) |
| Explainability | SHAP and permutation importance by feature group and feature, SHAP dependence, partial dependence, and per-pair explanations |
| Dataset Explorer | Sources, citations and licence status, sample records, missingness, descriptor and endpoint distributions, ordered preprocessing history |
| Research & Methodology | Objective, datasets, response definitions, validation design, limitations, references |

## Reading a prediction responsibly
1. Lower AUC = stronger in-vitro killing; AUC near the dataset median (~0.9) is uninformative.
2. Look at the warnings first: an unseen compound or cell line, a nearest-training-compound Tanimoto below 0.40, or an unseen lineage means the
   estimate is far less reliable. The interval switches to the scenario that matches what is novel.
3. The pooled validation R2 (~0.6) is mostly compound identity. For unseen cell lines the model does not beat the compound's average; for unseen compounds
   R2 is only ~0.03-0.10 (table on the page).
4. Explanations show how the model used its inputs; they are not biological mechanisms.
