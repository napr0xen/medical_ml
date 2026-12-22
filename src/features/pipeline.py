"""Leakage-safe pair featuriser: drug features + cell-line features.

Everything data-dependent (gene selection, bit filtering, scaling, imputation values, lineage categories) is
learned in `fit()` from TRAINING pairs only, then frozen. The fitted object is saved with the model so prediction
uses exactly the same preprocessing.

Feature groups (documented per model in its metadata):
  drug_descriptors   RDKit physicochemical descriptors (scaled)
  drug_morgan        Morgan fingerprint bits, radius 2 (constant-in-training bits dropped)
  cell_expression    top-K most variable genes across TRAINING cell lines (scaled)
  cell_mutation      damaging-mutation flags for genes mutated in >= min_mut_freq of TRAINING cell lines
  cell_lineage       one-hot lineage (categories seen in training)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from src.features.drug_features import DESCRIPTOR_COLUMNS, descriptor_table, parse_smiles

FP_BITS, FP_RADIUS = 1024, 2
_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS)


def morgan_bits(smiles: object) -> np.ndarray:
    mol = parse_smiles(smiles)
    if mol is None:
        return np.zeros(FP_BITS, dtype=np.uint8)
    fp = _GEN.GetFingerprint(mol)
    arr = np.zeros((FP_BITS,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def morgan_fp(smiles: object):
    mol = parse_smiles(smiles)
    return _GEN.GetFingerprint(mol) if mol is not None else None


@dataclass
class PairFeaturizer:
    n_genes: int = 500
    min_mut_freq: float = 0.05
    max_mut_genes: int = 150
    use_drug: bool = True
    use_expression: bool = True
    use_mutation: bool = True
    use_lineage: bool = True
    # learned state
    desc_median: pd.Series | None = None
    desc_mean: pd.Series | None = None
    desc_std: pd.Series | None = None
    bit_idx: np.ndarray | None = None
    genes: list[str] = field(default_factory=list)
    gene_mean: pd.Series | None = None
    gene_std: pd.Series | None = None
    mut_genes: list[str] = field(default_factory=list)
    lineages: list[str] = field(default_factory=list)
    feature_names: list[str] = field(default_factory=list)
    feature_groups: dict[str, list[str]] = field(default_factory=dict)

    # ---------------------------------------------------------------- fit
    def fit(self, train_compounds: pd.DataFrame, train_expr: pd.DataFrame, train_mut: pd.DataFrame,
            train_cells: pd.DataFrame) -> PairFeaturizer:
        """Learn preprocessing from the training compounds / cell lines only."""
        d = descriptor_table(train_compounds["smiles"])
        self.desc_median = d.median()
        d = d.fillna(self.desc_median)
        self.desc_mean, self.desc_std = d.mean(), d.std().replace(0, 1.0)
        bits = np.stack([morgan_bits(s) for s in train_compounds["smiles"]])
        self.bit_idx = np.flatnonzero(bits.std(0) > 0)
        v = train_expr.var().nlargest(self.n_genes)
        self.genes = list(v.index)
        self.gene_mean, self.gene_std = train_expr[self.genes].mean(), train_expr[self.genes].std().replace(0, 1.0)
        freq = train_mut.mean()
        self.mut_genes = list(freq[freq >= self.min_mut_freq].nlargest(self.max_mut_genes).index)
        self.lineages = sorted(train_cells["lineage"].dropna().unique())
        g = {"drug_descriptors": [f"desc:{c}" for c in DESCRIPTOR_COLUMNS] if self.use_drug else [],
             "drug_morgan": [f"fp:{i}" for i in self.bit_idx] if self.use_drug else [],
             "cell_expression": [f"expr:{x}" for x in self.genes] if self.use_expression else [],
             "cell_mutation": [f"mut:{x}" for x in self.mut_genes] if self.use_mutation else [],
             "cell_lineage": [f"lineage:{x}" for x in self.lineages] if self.use_lineage else []}
        self.feature_groups = {k: v for k, v in g.items() if v}
        self.feature_names = [n for v in self.feature_groups.values() for n in v]
        return self

    # ---------------------------------------------------------- transform
    def drug_matrix(self, compounds: pd.DataFrame) -> pd.DataFrame:
        if not self.use_drug:
            return pd.DataFrame(index=compounds["compound_id"].to_numpy())
        d = (descriptor_table(compounds["smiles"]).fillna(self.desc_median) - self.desc_mean) / self.desc_std
        bits = np.stack([morgan_bits(s) for s in compounds["smiles"]])[:, self.bit_idx]
        cols = self.feature_groups["drug_descriptors"] + self.feature_groups["drug_morgan"]
        return pd.DataFrame(np.hstack([d.to_numpy(np.float32), bits.astype(np.float32)]), columns=cols,
                            index=compounds["compound_id"].to_numpy())

    def cell_matrix(self, expr: pd.DataFrame, mut: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
        """Rows for cell lines that have expression; missing genes/mutation columns become 0 after scaling."""
        ids = expr.index
        parts, cols = [], []
        if self.use_expression:
            e = expr.reindex(columns=self.genes)
            e = ((e - self.gene_mean) / self.gene_std).fillna(0.0)
            parts.append(e.to_numpy(np.float32)); cols += self.feature_groups["cell_expression"]
        if self.use_mutation:
            m = mut.reindex(index=ids, columns=self.mut_genes).fillna(0)
            parts.append(m.to_numpy(np.float32)); cols += self.feature_groups["cell_mutation"]
        if self.use_lineage:
            lin = cells.set_index("depmap_id").lineage.reindex(ids)
            parts.append(np.stack([(lin == x).to_numpy(np.float32) for x in self.lineages], 1)); cols += self.feature_groups["cell_lineage"]
        return pd.DataFrame(np.hstack(parts), columns=cols, index=ids)

    @staticmethod
    def assemble(pairs: pd.DataFrame, drug_m: pd.DataFrame, cell_m: pd.DataFrame) -> np.ndarray:
        """Row-wise concat of drug and cell feature vectors for each (compound_id, depmap_id) pair."""
        di = drug_m.index.get_indexer(pairs["compound_id"])
        ci = cell_m.index.get_indexer(pairs["depmap_id"])
        if (di < 0).any() or (ci < 0).any():
            raise KeyError("pairs reference compounds/cell lines without features")
        return np.hstack([drug_m.to_numpy(np.float32)[di], cell_m.to_numpy(np.float32)[ci]])
