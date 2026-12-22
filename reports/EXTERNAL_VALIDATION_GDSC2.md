# External rank-agreement check: PRISM-trained model vs GDSC2

Data: GDSC2 fitted dose-response (Sanger Cell Model Passports, release 27Oct23, md5 `7303bf3b53a3cfb8f03e739f51cc810d`). GDSC2 is **never** used for training.
GDSC and PRISM differ in assay, dose range and AUC definition, so **values are not comparable; only within-drug rank agreement is assessed**.

## Mapping (name-based, conservative)
{
 "gdsc_rows": 242036,
 "gdsc_drugs": 286,
 "ambiguous_prism_names_dropped": 3,
 "overlap_pairs": 29935,
 "overlap_drugs": 107,
 "overlap_cell_lines": 340
}

Evaluated: 9,174 (drug, cell line) pairs, 107 drugs, 104 cell lines that
were **held out of the model's training partition** (unseen-cell-line model, 150k-pair subsample). Per-drug Spearman needs >= 20 cell lines.

| Comparison (within-drug rank agreement across cell lines) | Result |
|---|---|
| PRISM measured AUC vs GDSC2 measured AUC (cross-platform ceiling) | median 0.198, mean 0.202, 89% of 104 drugs positive |
| LightGBM prediction vs GDSC2 AUC | median 0.038, mean 0.047, 59% of 104 drugs positive |
| Ridge prediction vs GDSC2 AUC | median -0.042, mean -0.045, 38% of 104 drugs positive |
| LightGBM prediction vs PRISM measured AUC (same pairs) | median 0.073, mean 0.086, 71% of 104 drugs positive |

Pooled Spearman (LightGBM vs GDSC2, dominated by between-drug differences): 0.513

## Limitations
Name-based drug matching can mis-pair salts/analogues; only ~107 oncology-leaning compounds overlap; screens differ in
cell-line growth conditions and readouts; GDSC AUC spans a different, per-drug dose window. Agreement is evidence about *relative*
in-vitro sensitivity ordering only.
