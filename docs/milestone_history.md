# Development milestone history

Each milestone was developed on its own branch from the latest verified `main`, pushed, validated by CI (`pytest`) and merged with a **merge commit** (history preserved);
all branches are retained. Base: https://github.com/napr0xen/medical_ml

| # | Branch | Pull request | Merge commit on main | Delivered |
|---|---|---|---|---|
| 1 | [`phase/01-project-foundation`](https://github.com/napr0xen/medical_ml/tree/phase/01-project-foundation) | [#1](https://github.com/napr0xen/medical_ml/pull/1) | 7495b6e | skeleton, config, requirements, `.gitignore`, CI, 8-page dashboard shell, first tests |
| 2 | [`phase/02-data-ingestion`](https://github.com/napr0xen/medical_ml/tree/phase/02-data-ingestion) | [#2](https://github.com/napr0xen/medical_ml/pull/2) | a061061 | dataset assessment, md5-verified download, provenance manifest, validation, cleaning, mapping, splits, quality report |
| 3 | [`phase/03-exploratory-dashboard`](https://github.com/napr0xen/medical_ml/tree/phase/03-exploratory-dashboard) | [#3](https://github.com/napr0xen/medical_ml/pull/3) | 35413e2 | EDA report, Overview / Drug / Cell-line / Dataset / Methodology pages, curve and descriptor modules |
| 4 | [`phase/04-ml-modeling`](https://github.com/napr0xen/medical_ml/tree/phase/04-ml-modeling) | [#4](https://github.com/napr0xen/medical_ml/pull/4) | bacf850 | featuriser, 11 models, evaluation, registry, prediction pipeline |
| 5 | [`phase/05-validation-explainability`](https://github.com/napr0xen/medical_ml/tree/phase/05-validation-explainability) | [#5](https://github.com/napr0xen/medical_ml/pull/5) | 516399c | group-aware validation, grouped CV, conformal intervals, GDSC2 check, SHAP / permutation / PDP |
| 6 | [`phase/06-platform-integration`](https://github.com/napr0xen/medical_ml/tree/phase/06-platform-integration) | [#6](https://github.com/napr0xen/medical_ml/pull/6) | 5d02a9b | Predictor, Model Laboratory, Explainability pages, hardening, full documentation, final report |

Notable engineering findings along the way (all fixed in the milestone where found): README-documented `convergence` column absent from the data (M2); a duplicate count that was
really STR-failed rows with missing IDs (M2); multi-SMILES strings that RDKit could not parse (M2); Streamlit auto-registering a `pages/` folder, renamed `app/views` (M3);
ExtraTrees `max_samples` misuse (M4); scaffold splitting requiring group maps (M5); predictor page assuming optional metadata columns (M6).
Release: branch [`release/v1.0.0`](https://github.com/napr0xen/medical_ml/tree/release/v1.0.0), PR [#7](https://github.com/napr0xen/medical_ml/pull/7), tag `v1.0.0`. See `reports/FINAL_PROJECT_REPORT.md` section 15.
