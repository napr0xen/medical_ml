"""CLI: train and compare models, save experiment reports, deploy the validation-selected best model.

    python scripts/train_models.py --rows 150000 --strategies random cell_line --deploy
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models import training  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=int, default=150_000, help="random subsample of compound x cell-line pairs (None = all via 0)")
    ap.add_argument("--strategies", nargs="+", default=["random"], choices=["random", "cell_line", "compound", "double_cold", "scaffold"])
    ap.add_argument("--models", nargs="+", default=None, help="subset of models from configs/models.yaml")
    ap.add_argument("--deploy", action="store_true", help="register the best model (first strategy) for the dashboard")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    tables = training.load_modelling_tables()
    all_res = {}
    for i, strat in enumerate(a.strategies):
        res = training.run_experiment(strat, a.models, a.rows or None, tables=tables, keep_models=a.deploy and i == 0)
        p = training.save_experiment(res, f"{a.tag or 'compare'}_{strat}_{res['experiment']['rows']}")
        all_res[strat] = res
        print(f"[{strat}] best by validation: {res['best_by_validation']}  -> {p}")
    if a.deploy:
        first = all_res[a.strategies[0]]
        name = first["best_by_validation"]
        print("deployed:", training.deploy(first, tables, generalization=training.generalization_summary(all_res, name)))

if __name__ == "__main__":
    main()
