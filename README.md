# Drug Response Intelligence Platform

A research dashboard and reproducible machine-learning pipeline that estimates how strongly a
cancer cell line responds to a drug compound in vitro, using real experimental drug-response data.

> **Scientific scope.** This project predicts *experimental in-vitro cell-line response*. It does
> **not** establish clinical efficacy, patient suitability, or any treatment recommendation.
> Predictions are always distinguished from measured results.

## Status

Under staged development (milestone branches `phase/01` … `phase/06`, release `v1.0.0`).
Milestones 1-3 are complete: foundation, data ingestion, and the exploratory dashboard (Overview, Drug Explorer,
Cell-Line Explorer, Dataset Explorer, Methodology) with an EDA report (`reports/EDA_REPORT.md`, regenerate with
`python scripts/run_eda.py`). Milestone 4 adds features, 11 compared models, persistence and the prediction pipeline. Predictor, Model Laboratory and Explainability pages arrive in milestones 5-6.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
streamlit run app/main.py
```

## Prepare the data (milestone 2)

```bash
python scripts/prepare_data.py      # downloads ~0.5 GB (md5-verified) into data/raw, builds data/processed (~40 s)
```

Sources: PRISM Repurposing 20Q2 (figshare 20564034) and DepMap 22Q2 (figshare 19700056).
Raw and processed data are git-ignored. See `docs/data_assessment.md` (why these datasets),
`docs/data_processing.md` (methods) and `docs/data_quality_report.md` (counts, missingness).
Primary endpoint: PRISM **AUC** (lower AUC = more sensitive; IC50 is right-censored for 46% of pairs).

## Train and compare models (milestone 4)

```bash
python scripts/train_models.py --rows 150000 --strategies random cell_line --deploy --tag m4   # ~25 min on 15 cores
python scripts/make_model_report.py                                                           # -> reports/MODEL_COMPARISON.md
```
Models are saved under `models/` (git-ignored) with a registry; see `docs/model_documentation.md` and `docs/feature_engineering.md`.

## Validate and explain (milestone 5)

```bash
python scripts/train_models.py --rows 150000 --strategies random cell_line compound double_cold scaffold --deploy --tag m5
python scripts/run_cv.py --models compound_mean lightgbm --folds 5       # grouped CV
python scripts/run_external_validation.py                                 # GDSC2 rank agreement (downloads 22 MB)
python scripts/run_explainability.py                                      # SHAP / permutation / partial dependence
```
Results and interpretation: `docs/validation_and_explainability.md`. **Headline:** pooled R2 ~0.6 is mostly compound identity; on unseen cell
lines no learned model beats the compound-mean baseline, and unseen compounds give R2 of only ~0.03-0.10.

## Layout

| Path | Purpose |
|---|---|
| `app/` | Streamlit dashboard (`main.py`, `views/`, `components/`, `styles/`) |
| `src/` | Data, features, models, explainability code (UI-independent) |
| `configs/` | Central configuration (`config.yaml`) |
| `data/` | `raw/ interim/ processed/` are git-ignored and rebuilt by the pipeline |
| `models/` | Trained artifacts (git-ignored) |
| `tests/` | Automated tests |
| `docs/`, `reports/` | Research documentation and reports |

## Planned data sources

PRISM Repurposing secondary screen (Broad/DepMap), DepMap/CCLE molecular profiles, with GDSC2 and
CTRP investigated for external validation. Details and licences will be in `docs/`.

License: MIT (code). Datasets keep their original licences.
