# Feature engineering methodology

Implemented in `src/features/drug_features.py` and `src/features/pipeline.py`. Every model records which feature
groups it used in its `metadata.json` (`features.groups`). No biological feature is invented: only data present in
PRISM (SMILES) and DepMap 22Q2 (expression, mutation calls, lineage) are used. Copy-number data is **not** used.

## Feature groups

| Group | Source | Representation | Fitted on |
|---|---|---|---|
| `drug_descriptors` (11) | RDKit from SMILES (largest fragment, salts stripped) | molecular weight, logP, TPSA, H-bond donors/acceptors, rotatable bonds, aromatic rings, heavy atoms, rings, Fsp3, formal charge; median-imputed, standardised | training compounds |
| `drug_morgan` (<=1024) | RDKit Morgan, radius 2, 1024 bits | binary bits; bits constant in training compounds dropped | training compounds |
| `cell_expression` (500) | DepMap 22Q2 `CCLE_expression` (log2 TPM+1) | the 500 most variable genes across training cell lines, standardised | training cell lines |
| `cell_mutation` (<=150) | DepMap 22Q2 damaging-mutation calls | 0/1 for genes mutated in >=5% of training cell lines | training cell lines |
| `cell_lineage` | DepMap lineage | one-hot over lineages seen in training | training cell lines |

A pair is represented as the concatenation `[drug features | cell features]`. Tree ensembles and boosted models can
learn drug x cell-line interactions from this joint vector; the linear baselines are purely additive in the two sides.
There are no hand-crafted interaction features (for example target-gene expression), which is a known limitation.

## Leakage control

Gene selection, bit filtering, imputation values, scaling constants and lineage categories are learned in
`PairFeaturizer.fit()` from the **training** pairs' compounds and cell lines only, then frozen and saved with the
model. Validation and test partitions are transformed with the frozen state. `tests/test_ml_pipeline.py` contains a
control experiment: a gene whose variance exists only in held-out cell lines is *not* selected by the training-only fit
but *is* selected when the featuriser is (incorrectly) fitted on all cells.

## Missing or invalid data

- Compounds without a parseable SMILES are excluded from modelling (none in the current build; the predictor warns for
  unparseable SMILES).
- Cell lines with no expression profile (4 of 480) are excluded from modelling; they remain visible in the explorers.
- Genes missing at prediction time are set to the training mean (0 after standardisation); missing mutation columns become 0.
- Feature order is defined once by `PairFeaturizer.feature_names` and asserted in tests.
