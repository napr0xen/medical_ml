"""Grouped K-fold CV (whole cell lines / whole compounds held out) -> reports/experiments/m5_groupcv.json.

    python scripts/run_cv.py --models compound_mean lightgbm --folds 5
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ROOT  # noqa: E402
from src.models import training, validation  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["compound_mean", "lightgbm"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--rows", type=int, default=150_000)
    a = ap.parse_args()
    tables = training.load_modelling_tables()
    out = [validation.grouped_cv(tables, m, g, a.folds, a.rows) for g in ("cell_line", "compound") for m in a.models]
    p = ROOT / "reports" / "experiments" / "m5_groupcv.json"
    p.write_text(json.dumps(out, indent=2, default=float))
    for r in out:
        s = r["summary"]
        print(f"{r['group']:10s} {r['model']:14s} RMSE {s['rmse']['mean']:.4f}+-{s['rmse']['sd']:.4f}  R2 {s['r2']['mean']:.3f}+-{s['r2']['sd']:.3f}  within-cpd rho {s['within_compound_spearman']['mean']:.3f}")
