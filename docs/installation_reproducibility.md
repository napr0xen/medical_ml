# Installation and reproducibility

## Install
Requires Python 3.12+ (developed on 3.13), ~4 GB free disk for raw data, 8 GB RAM recommended (peak ~6 GB while featurising 150k pairs). No GPU.
```bash
python -m venv .venv && source .venv/bin/activate      # or: uv venv && uv pip install -r requirements.txt
pip install -r requirements.txt
python -m pytest -q                                    # ~57 tests; real-data tests skip until data is built
```

## Reproduce the results
```bash
python scripts/prepare_data.py            # download (md5-verified, ~0.7 GB) + build data/processed (~40 s)
python scripts/run_eda.py                 # reports/EDA_REPORT.md
python scripts/train_models.py --rows 150000 --strategies random cell_line --tag m4                       # ~25 min, 11 models
python scripts/make_model_report.py "m4_*.json" MODEL_COMPARISON.md
python scripts/train_models.py --rows 150000 --strategies random cell_line compound double_cold scaffold \
    --models dummy_mean compound_mean ridge random_forest hist_gradient_boosting xgboost lightgbm --deploy --tag m5   # ~15 min
python scripts/make_model_report.py "m5_*.json" VALIDATION_COMPARISON.md
python scripts/run_cv.py --models compound_mean lightgbm --folds 5
python scripts/run_external_validation.py                    # downloads GDSC2 (22 MB)
python scripts/run_explainability.py
streamlit run app/main.py
```
Seeds are fixed (42) in `configs/config.yaml`. Gradient-boosting libraries use multithreading, so re-runs can differ in the last decimals; the
committed JSON results in `reports/experiments/` are the numbers quoted in the documentation.

## Data sources and what is (not) in Git
Raw and processed data and trained models are **git-ignored** and rebuilt from the registered sources (`configs/datasets.yaml`: URLs, md5, versions, citations).
Committed: code, configuration, tests, small manifests, experiment/report JSON and Markdown, and a 300 KB SHAP sample parquet (derived from model features, no raw data).
No secrets are stored; `.env` files are ignored. DepMap's portal download API is protected by a bot challenge and is not used; the official figshare releases are.
