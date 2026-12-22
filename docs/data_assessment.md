# Dataset assessment and selection

Scope: experimental **in-vitro** drug response in cancer cell lines. Nothing here concerns clinical efficacy.

## Candidates

| Criterion | PRISM Repurposing 20Q2 (HTS002) | GDSC2 | CTRP v2 | Kaggle GDSC uploads |
|---|---|---|---|---|
| Status in this project | **Primary training data (inspected, ingested)** | External validation (milestone 5) | Not ingested | Not used |
| Provenance | Broad Institute / DepMap, figshare DOI 10.6084/m9.figshare.20564034 | Sanger Cell Model Passports (official download) | Broad CTD2 portal | Third-party mirror of GDSC |
| Compounds | 1,395 structure-level IDs (inspected) | order of 300 (public description, not inspected) | 481 (per project brief, not inspected) | n/a |
| Cell lines | 480 after QC (inspected) | order of 1,000 (not inspected) | 860 (per brief, not inspected) | n/a |
| Observations | 591,082 pairs after QC (inspected) | not inspected | not inspected | n/a |
| Assay | PRISM pooled barcoded viability, 8 doses, 4-fold from 10 uM | Resazurin/Syto60 viability, fitted IC50/AUC | CellTiter-Glo viability, 16-point | n/a |
| Endpoints | AUC, IC50, EC50, r2 (curve fit parameters) | IC50 (ln), AUC, z-score | AUC, EC50 | copy of GDSC |
| Drug features | SMILES, MoA, target, phase **in the same file** | needs separate compound annotation | needs separate annotation | n/a |
| Molecular features | via DepMap ID join to CCLE expression/mutations | Sanger model IDs, needs ID mapping | CCLE names, needs mapping | n/a |
| Licence | Not stated on the figshare record; DepMap terms apply (**not verified**) | Sanger data usage policy (https://depmap.sanger.ac.uk/documentation/data-usage-policy/) | Not verified | Inherits GDSC terms |
| Compute | 300 MB CSV; processed to ~60 MB Parquet; 36 s pipeline | ~21 MB xlsx | not assessed | n/a |

## Decision

**PRISM Repurposing HTS002 is the primary dataset.** It has the largest compound x cell-line matrix,
ships SMILES and target annotations with each measurement, and shares DepMap identifiers with the CCLE
molecular tables, so no fragile name matching is needed. GDSC2 is reserved for *separate* external
validation (different assay, compounds and conventions; values are never merged into training data).
CTRP v2 is deferred: its portal responds, but no bulk file was verified in this build, and it adds
little beyond GDSC2 for validating generalisation. Kaggle mirrors were rejected in favour of the
original source, per the project rules.

## Facts established by inspecting the data

* The curve-parameter file holds four screens (HTS002 602,495 rows; MTS010; MTS006; MTS005). Protocols
  differ, so only **HTS002** (the 1,448-compound screen of Corsello et al.) is used.
* The README lists a `convergence` column that is **not present** in the file; curve quality is judged
  with `r2` (flagged only, see below).
* **AUC direction (verified empirically):** compounds with the lowest median AUC are potent cytotoxic
  agents (sangivamycin 0.02, triptolide 0.07, dolastatin-10 0.16); the highest are inert compounds
  (~1.5). **Lower AUC = more sensitive.** AUC is defined for every curve.
* **IC50 is right-censored:** 46% of pairs have no finite IC50 (viability never reaches 50% in the
  tested range). IC50 values are never treated as exact measurements, and AUC is the primary endpoint.
  `ec50` contains numerically degenerate values (up to 1e304) and is not used.
* `r2` is low for many curves (median 0.23) because inactive compounds yield flat curves. Filtering on
  r2 would select only responsive pairs and bias the target, so r2 is retained as a descriptor but
  **not used as a filter**.
* An initial duplicate count of 8,188 (compound, cell line) pairs was an artefact of ~8k rows with a
  missing `depmap_id` (1.3% of rows, cell lines that failed STR profiling and have no valid ID); they
  are dropped. After that, **456** compound x cell-line pairs are backed by more than one curve (extra
  batches) and are collapsed by median AUC.
* The `smiles` field often lists several comma-separated alternatives; the first RDKit-parseable one is
  used (1,395 of 1,395 compounds parse).
* DepMap's portal download API is behind a bot challenge and was not bypassed; the official DepMap 22Q2
  release on figshare (DOI 10.6084/m9.figshare.19700056.v2) is used instead. Copy-number data (840 MB)
  is not ingested in this version to bound memory and time.
