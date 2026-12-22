"""External rank-agreement check against GDSC2 for a model trained on PRISM with UNSEEN cell lines.

    python scripts/run_external_validation.py   # downloads GDSC2 (22 MB) if absent; writes reports/EXTERNAL_VALIDATION_GDSC2.md

Only cell lines that were NOT in the model's training partition are evaluated, so neither the model nor its feature
selection has seen them. GDSC2 values are never used for training.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402

from src.config import ROOT, get_settings  # noqa: E402
from src.data import external, loaders  # noqa: E402
from src.data.download import md5sum  # noqa: E402
from src.features.pipeline import PairFeaturizer  # noqa: E402
from src.models import training  # noqa: E402

URL = "https://cmp.cog.sanger.ac.uk/download/GDSC2_fitted_dose_response_27Oct23.xlsx"


def main() -> None:
    raw = get_settings().paths["data_raw"] / "gdsc" / "GDSC2_fitted_dose_response_27Oct23.xlsx"
    if not raw.exists():
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_bytes(requests.get(URL, timeout=120).content)
    tables = training.load_modelling_tables()
    sample = pd.read_csv(get_settings().paths["data_raw"] / "depmap" / "sample_info.csv", usecols=["DepMap_ID", "Sanger_Model_ID"])
    ov, info = external.map_gdsc_to_prism(external.load_gdsc2(raw), tables["compounds"], sample, tables["response"])

    res = training.run_experiment("cell_line", ["compound_mean", "lightgbm", "ridge"], rows=150_000, tables=tables, keep_models=True)
    inter = res["_internal"]
    train_cells = set(inter["pairs"].iloc[inter["split"]["train"]].depmap_id)
    ev = ov[~ov.depmap_id.isin(train_cells) & ov.depmap_id.isin(tables["expr"].index)].reset_index(drop=True)
    fz: PairFeaturizer = inter["featurizer"]
    drug_m = fz.drug_matrix(tables["compounds"][tables["compounds"].compound_id.isin(ev.compound_id)])
    cells = ev.depmap_id.unique()
    cell_m = fz.cell_matrix(tables["expr"].loc[cells], tables["mut"].reindex(cells), tables["cells"])
    X = PairFeaturizer.assemble(ev, drug_m, cell_m)
    ev["pred_lightgbm"] = inter["models"]["lightgbm"].predict(X)
    ev["pred_ridge"] = inter["models"]["ridge"].predict(X)
    out = {"mapping": info, "evaluated_pairs": int(len(ev)), "evaluated_drugs": int(ev.compound_id.nunique()),
           "evaluated_unseen_cell_lines": int(ev.depmap_id.nunique()),
           "prism_measured_vs_gdsc2_measured_per_drug": external.per_drug_spearman(ev, "prism_auc", "gdsc_auc"),
           "lightgbm_prediction_vs_gdsc2_per_drug": external.per_drug_spearman(ev, "pred_lightgbm", "gdsc_auc"),
           "ridge_prediction_vs_gdsc2_per_drug": external.per_drug_spearman(ev, "pred_ridge", "gdsc_auc"),
           "lightgbm_prediction_vs_prism_measured_per_drug": external.per_drug_spearman(ev, "pred_lightgbm", "prism_auc"),
           "pooled_spearman_lightgbm_vs_gdsc2": float(ev[["pred_lightgbm", "gdsc_auc"]].corr("spearman").iloc[0, 1]),
           "gdsc2_md5": md5sum(raw)}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "external_validation_gdsc2.json").write_text(json.dumps(out, indent=2, default=float))
    f = lambda d: f"median {d['median']:.3f}, mean {d['mean']:.3f}, {d['frac_positive']:.0%} of {d['n_drugs']} drugs positive"  # noqa: E731
    md = f"""# External rank-agreement check: PRISM-trained model vs GDSC2

Data: GDSC2 fitted dose-response (Sanger Cell Model Passports, release 27Oct23, md5 `{out['gdsc2_md5']}`). GDSC2 is **never** used for training.
GDSC and PRISM differ in assay, dose range and AUC definition, so **values are not comparable; only within-drug rank agreement is assessed**.

## Mapping (name-based, conservative)
{json.dumps(info, indent=1)}

Evaluated: {out['evaluated_pairs']:,} (drug, cell line) pairs, {out['evaluated_drugs']} drugs, {out['evaluated_unseen_cell_lines']} cell lines that
were **held out of the model's training partition** (unseen-cell-line model, 150k-pair subsample). Per-drug Spearman needs >= 20 cell lines.

| Comparison (within-drug rank agreement across cell lines) | Result |
|---|---|
| PRISM measured AUC vs GDSC2 measured AUC (cross-platform ceiling) | {f(out['prism_measured_vs_gdsc2_measured_per_drug'])} |
| LightGBM prediction vs GDSC2 AUC | {f(out['lightgbm_prediction_vs_gdsc2_per_drug'])} |
| Ridge prediction vs GDSC2 AUC | {f(out['ridge_prediction_vs_gdsc2_per_drug'])} |
| LightGBM prediction vs PRISM measured AUC (same pairs) | {f(out['lightgbm_prediction_vs_prism_measured_per_drug'])} |

Pooled Spearman (LightGBM vs GDSC2, dominated by between-drug differences): {out['pooled_spearman_lightgbm_vs_gdsc2']:.3f}

## Limitations
Name-based drug matching can mis-pair salts/analogues; only ~{info['overlap_drugs']} oncology-leaning compounds overlap; screens differ in
cell-line growth conditions and readouts; GDSC AUC spans a different, per-drug dose window. Agreement is evidence about *relative*
in-vitro sensitivity ordering only.
"""
    (ROOT / "reports" / "EXTERNAL_VALIDATION_GDSC2.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
