# Drug Response Intelligence Platform

A research dashboard and reproducible machine-learning pipeline that estimates how strongly a
cancer cell line responds to a drug compound in vitro, using real experimental drug-response data.

> **Scientific scope.** This project predicts *experimental in-vitro cell-line response*. It does
> **not** establish clinical efficacy, patient suitability, or any treatment recommendation.
> Predictions are always distinguished from measured results.

## Status

Under staged development (milestone branches `phase/01` … `phase/06`, release `v1.0.0`).
Milestone 1 delivers the project skeleton, configuration, tests, CI and the dashboard shell
(8 pages). Data, models and analysis arrive in later milestones.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
streamlit run app/main.py
```

## Layout

| Path | Purpose |
|---|---|
| `app/` | Streamlit dashboard (`main.py`, `pages/`, `components/`, `styles/`) |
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
