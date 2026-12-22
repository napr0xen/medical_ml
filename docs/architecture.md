# System architecture

```
 raw sources (figshare / Sanger)            data/raw        (git-ignored, md5-verified)
        |  src/data/download.py
        v
 ingestion -> validation -> cleaning -> preprocessing        data/processed  (Parquet, git-ignored)
   src/data/{ingestion,validation,cleaning,preprocessing,reporting}.py     + docs/dataset_manifest.json (committed)
        |
        v
 features: src/features/{drug_features,cell_line via pipeline,dataset_mapping}.py
        |  PairFeaturizer (fit on TRAIN entities only; saved with the model)
        v
 models: src/models/{baseline,training,evaluation,validation,uncertainty,model_registry,prediction}.py
        |  -> models/<name>/<version>/{model.joblib,metadata.json} + registry.json   (git-ignored)
        |  -> reports/experiments/*.json (committed results)
        v
 explainability: src/explainability/shap_analysis.py -> reports/explainability/*
        |
        v
 dashboard: app/main.py (st.navigation) -> app/views/*.py   (UI only; no ML logic)
```

## Layers and rules
- **`src/` is UI-independent** (no Streamlit import): data, features, models, explainability, experiments reporting. It is what the scripts and tests drive.
- **`app/`** only renders. It reads processed tables via `app/components/data.py` (cached), models via the registry (`st.cache_resource`), and
  reports from `reports/`. The dashboard never retrains on refresh; the optional in-app training tab runs a small, unregistered experiment.
- **Configuration:** `configs/config.yaml` (paths, seed, endpoint, disclaimer), `configs/datasets.yaml` (sources, checksums, citations, processing choices),
  `configs/models.yaml` (model catalogue and fixed hyper-parameters). Loaded through `src/config.py`.
- **Provenance:** every build writes `data/processed/manifest.json` (copied to `docs/dataset_manifest.json`) with source versions, checksums, licence status,
  citations, ordered processing operations with record counts, and quality statistics. Every model's `metadata.json` carries dataset versions, features,
  metrics, configuration, training date, validation strategy, provenance and an artifact SHA-256 verified on load.
- **Error handling:** missing data -> actionable message (`require_data`); missing/tampered model -> error panel, no crash; invalid SMILES / unknown IDs -> warnings or
  explicit errors in `Predictor`; schema problems -> `ValidationError`; checksum mismatch -> download aborted.
- **Logging:** `src.config.get_logger`; pipelines log counts, split sizes and per-model validation scores.
- **Reproducibility:** fixed seeds, deterministic split generation, cached Parquet intermediates, pinned data releases and checksums.

## Testing layout (`tests/`)
`test_foundation` (config, app start), `test_data_pipeline` (schema, cleaning, mapping, splits, checksum), `test_processed_data` (real data, skipped if absent),
`test_analysis_and_pages` (EDA, curves, descriptors, page rendering), `test_ml_pipeline` (featuriser leakage control, training, registry, predictor),
`test_validation_explain` (grouped CV, SHAP, external mapping), `test_dashboard_full` (predictor / model lab / explainability flows and failure states).
All fixtures are synthetic and labelled; none are used for scientific claims.
