"""Leakage-aware train / validation / test splitting.

Strategies: random pairs, unseen cell lines, unseen compounds, double cold-start (both unseen).
Splits return positional index arrays and never share a pair; group strategies never share a group.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STRATEGIES = ("random", "cell_line", "compound", "double_cold", "scaffold")


def _split_groups(groups: np.ndarray, fracs: tuple[float, float], rng: np.random.Generator) -> tuple[set, set, set]:
    uniq = rng.permutation(np.unique(groups))
    n_test, n_val = int(round(len(uniq) * fracs[1])), int(round(len(uniq) * fracs[0]))
    return set(uniq[n_test + n_val:]), set(uniq[n_test:n_test + n_val]), set(uniq[:n_test])


def make_split(df: pd.DataFrame, strategy: str = "random", val_frac: float = 0.15, test_frac: float = 0.15,
               seed: int = 42, cell_col: str = "depmap_id", drug_col: str = "compound_id",
               scaffold_map: dict[str, str] | None = None) -> dict[str, np.ndarray]:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")
    rng = np.random.default_rng(seed)
    n = len(df)
    if strategy == "random":
        perm = rng.permutation(n)
        n_test, n_val = int(round(n * test_frac)), int(round(n * val_frac))
        return {"test": np.sort(perm[:n_test]), "val": np.sort(perm[n_test:n_test + n_val]),
                "train": np.sort(perm[n_test + n_val:])}
    cells, drugs = df[cell_col].to_numpy(), df[drug_col].to_numpy()
    if strategy == "scaffold":
        if scaffold_map is None:
            raise ValueError("scaffold strategy needs scaffold_map (compound_id -> scaffold)")
        sc = df[drug_col].map(scaffold_map).to_numpy()
        if pd.isna(sc).any():
            raise ValueError("scaffold_map misses some compounds; they would silently drop out of every partition")
        tr, va, te = _split_groups(sc, (val_frac, test_frac), rng)
        return {"train": np.flatnonzero(np.isin(sc, list(tr))), "val": np.flatnonzero(np.isin(sc, list(va))),
                "test": np.flatnonzero(np.isin(sc, list(te)))}
    if strategy == "cell_line":
        tr, va, te = _split_groups(cells, (val_frac, test_frac), rng)
        return {"train": np.flatnonzero(np.isin(cells, list(tr))), "val": np.flatnonzero(np.isin(cells, list(va))),
                "test": np.flatnonzero(np.isin(cells, list(te)))}
    if strategy == "compound":
        tr, va, te = _split_groups(drugs, (val_frac, test_frac), rng)
        return {"train": np.flatnonzero(np.isin(drugs, list(tr))), "val": np.flatnonzero(np.isin(drugs, list(va))),
                "test": np.flatnonzero(np.isin(drugs, list(te)))}
    # double cold-start: test/val pairs have BOTH an unseen cell line and an unseen compound; pairs mixing a
    # held-out entity with a training entity are discarded so neither entity leaks into training.
    ctr, cva, cte = _split_groups(cells, (val_frac, test_frac), rng)
    dtr, dva, dte = _split_groups(drugs, (val_frac, test_frac), rng)
    c, d = pd.Series(cells), pd.Series(drugs)
    return {"train": np.flatnonzero(c.isin(ctr) & d.isin(dtr)), "val": np.flatnonzero(c.isin(cva) & d.isin(dva)),
            "test": np.flatnonzero(c.isin(cte) & d.isin(dte))}


def assert_no_leakage(df: pd.DataFrame, split: dict[str, np.ndarray], strategy: str,
                      cell_col: str = "depmap_id", drug_col: str = "compound_id",
                      scaffold_map: dict[str, str] | None = None) -> None:
    """Raise AssertionError when partitions overlap or violate the strategy's isolation guarantee."""
    names = list(split)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not set(split[a]) & set(split[b]), f"row overlap between {a} and {b}"
    key = lambda idx: set(zip(df[cell_col].to_numpy()[idx], df[drug_col].to_numpy()[idx]))  # noqa: E731
    for a in names:
        for b in names:
            if a < b:
                assert not key(split[a]) & key(split[b]), f"pair overlap between {a} and {b}"
    if strategy in ("cell_line", "double_cold"):
        for a in names:
            for b in names:
                if a < b:
                    assert not set(df[cell_col].to_numpy()[split[a]]) & set(df[cell_col].to_numpy()[split[b]]), \
                        f"cell-line leakage {a}/{b}"
    if strategy == "scaffold":
        assert scaffold_map is not None, "scaffold_map required to verify scaffold isolation"
        sc = df[drug_col].map(scaffold_map).to_numpy()
        for a in names:
            for b in names:
                if a < b:
                    assert not set(sc[split[a]]) & set(sc[split[b]]), f"scaffold leakage {a}/{b}"
    if strategy in ("compound", "double_cold", "scaffold"):
        for a in names:
            for b in names:
                if a < b:
                    assert not set(df[drug_col].to_numpy()[split[a]]) & set(df[drug_col].to_numpy()[split[b]]), \
                        f"compound leakage {a}/{b}"
