# Drug Response Intelligence Platform

A research dashboard and reproducible machine-learning pipeline that predicts how strongly a **cancer cell line** responds to a **compound in vitro**,
using real experimental drug-response data (PRISM Repurposing secondary screen), DepMap molecular profiles, machine learning and explainable AI.

> **Scientific scope.** Outputs are predictions of *experimental in-vitro cell-line response*. They are **not** clinical efficacy statements, patient
> suitability assessments or treatment recommendations. Measured results and model predictions are always shown separately.

## Demo

**[▶ See the walkthrough](https://napr0xen.github.io/medical_ml/)** — saved screenshots of the dashboard pages, including one prediction. It is not the live app.

![Tour of the dashboard: research overview, drug explorer, a response prediction, explainability](docs/demo/tour.gif)

Captured locally on public PRISM / DepMap cell-line data. Full-size screenshots: [overview](docs/demo/overview.png) · [drug explorer](docs/demo/drug-explorer.png) · [predictor](docs/demo/predictor.png) · [explainability](docs/demo/explainability.png)

To run it, follow [Install and run](#install-and-run).

## What it does
- **Data pipeline:** checksum-verified download, schema validation, quality control, identifier mapping, replicate collapsing, provenance manifest, leakage-aware splits.
- **Models:** 11 compared (dummy, compound-mean, linear, ridge, elastic net, random forest, extra trees, SVR, HistGB, XGBoost, LightGBM) on drug descriptors + Morgan
  fingerprints and cell-line expression / damaging mutations / lineage; versioned, hash-checked artifacts.
- **Validation:** random, unseen cell line, unseen compound, scaffold and double cold-start splits; grouped CV; conformal intervals; GDSC2 rank-agreement check.
- **Explainability:** SHAP, permutation importance, partial dependence, per-prediction explanations (model behaviour, not mechanism).
- **Dashboard (Streamlit + Plotly, 8 pages):** Overview, Drug Explorer, Cell-Line Explorer, Drug Response Predictor, Model Laboratory, Explainability, Dataset Explorer, Methodology.

## Headline results (honest summary; details in `docs/validation_and_explainability.md`)
| Validation | LightGBM test R2 | compound-mean baseline R2 |
|---|---|---|
| random pairs (optimistic) | 0.636 | 0.600 |
| unseen cell lines | 0.609 | 0.619 |
| unseen compounds | 0.032 | -0.035 (global mean) |
| double cold-start | 0.081 | -0.001 (global mean) |

Pooled R2 is mostly *compound identity* (62% of AUC variance). On unseen cell lines no learned model beats the compound's average, and new compounds
are poorly predicted from chemistry alone. The platform reports this prominently rather than hiding it.

## Install and run
```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python scripts/prepare_data.py                         # downloads ~0.7 GB (md5-verified) and builds data/processed (~40 s)
python scripts/train_models.py --rows 150000 --strategies random cell_line compound double_cold scaffold \
    --models dummy_mean compound_mean ridge random_forest hist_gradient_boosting xgboost lightgbm --deploy --tag m5   # ~15 min
python scripts/run_explainability.py                   # SHAP / permutation reports (needs the deployed model)
streamlit run app/main.py
python -m pytest -q                                    # automated tests (real-data tests skip when data is absent)
```
Full reproduction (EDA, comparison reports, grouped CV, GDSC2 check): `docs/installation_reproducibility.md`.

## Repository layout
| Path | Purpose |
|---|---|
| `app/` | Streamlit dashboard: `main.py`, `views/` (pages), `components/`, `styles/` |
| `src/` | `data/` pipeline, `features/`, `models/`, `explainability/`, `experiments/` reporting (UI-independent) |
| `configs/` | `config.yaml`, `datasets.yaml` (sources, checksums, citations), `models.yaml` |
| `scripts/` | CLI entry points (prepare data, EDA, train, CV, external validation, explainability, reports) |
| `tests/` | automated tests (synthetic fixtures are labelled; no synthetic data in any reported result) |
| `docs/`, `reports/` | methodology, guides, generated reports and experiment results |
| `data/`, `models/` | git-ignored local data and artifacts |

## Documentation
Architecture `docs/architecture.md` - Dataset assessment `docs/data_assessment.md` - Data processing `docs/data_processing.md` - Quality report `docs/data_quality_report.md` -
Data dictionary `docs/data_dictionary.md` - Feature engineering `docs/feature_engineering.md` - Models `docs/model_documentation.md` -
Validation, uncertainty and explainability `docs/validation_and_explainability.md` - User guide `docs/user_guide.md` - Install/reproduce `docs/installation_reproducibility.md` -
Limitations `docs/limitations.md` - References `docs/references.md` - Milestone history `docs/milestone_history.md` - Final report `reports/FINAL_PROJECT_REPORT.md`.

## Licence and data terms
Code: MIT (`LICENSE`). Datasets keep their original terms (PRISM / DepMap / GDSC); licence status could not be machine-verified for PRISM and DepMap and is recorded as such in
`docs/dataset_manifest.json`. No raw datasets, models or credentials are committed.
