# Limitations and scientific disclaimer

## Disclaimer
This software predicts **experimental in-vitro response of cancer cell lines** (PRISM viability AUC). It does **not** establish clinical efficacy, patient
suitability, dosing, or any treatment recommendation, and must not be used for medical decisions. Cell-line results rarely translate directly to patients.

## Scientific limitations (observed in this project's own validation)
1. **Cell-line-specific signal is weak.** On unseen cell lines no learned model beats the compound-mean baseline (test RMSE 0.173 vs 0.172; CV 0.182 vs 0.179); within-compound Spearman ~0.06-0.08.
2. **New compounds are poorly predicted** from descriptors and Morgan fingerprints: R2 0.03-0.10 (unseen compounds), <=0.09 (scaffold, double cold-start).
3. **Headline pooled R2 (~0.6) is mostly compound identity** (62% of AUC variance) and should not be quoted as predictive skill for new situations.
4. **External agreement is weak:** PRISM vs GDSC2 measured agreement is only ~0.20 within-drug Spearman; the model's agreement with GDSC2 is ~0.04. The screens differ in assay, doses and AUC definition.
5. **Interpretation:** SHAP/permutation/partial-dependence describe the fitted model; correlation with expression is not mechanism. Drug features act largely as a compound-identity signal.
6. **Endpoint:** AUC is a summary of a viability curve over 0.0006-10 uM; IC50 is right-censored for 46% of pairs, so it is not modelled; a high AUC may reflect a limited dose range.
7. **Data scope:** one screen (HTS002), DepMap 22Q2 molecular profiles (not contemporaneous with the screen), no copy-number, no proteomics; 4 of 480 cell lines lack expression; the original multi-SMILES field was reduced to the first parseable structure.

## Engineering limitations
- Comparisons use a 150,000-pair subsample (of 591,082) and fixed hyper-parameters without a tuning search; SVR uses 12,000 rows.
- Prediction intervals are marginal split-conformal intervals, not per-prediction adaptive; SHAP interaction values were not computed.
- Model artifacts are pickle-based (joblib): load only locally produced files; an integrity hash is verified.
- Licence status of the PRISM/DepMap files could not be verified automatically (recorded as such in the manifest). Datasets keep their original terms; only code is MIT-licensed.
- CTRP v2 was investigated but not used (no verified bulk download); Kaggle datasets were judged to be mirrors of GDSC and not used.
