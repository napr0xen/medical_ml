"""Prediction pipeline: loads a registered model and predicts in-vitro AUC for a (compound, cell line) pair.

Every prediction carries domain warnings. A prediction is an ESTIMATE of an experimental in-vitro endpoint; if the pair
was actually measured, the measured value is returned separately and must never be conflated with the prediction.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import DataStructs

from src.data import loaders
from src.features.pipeline import PairFeaturizer, morgan_fp
from src.models import model_registry

LOW_SIMILARITY = 0.40


@dataclass
class Prediction:
    predicted_auc: float
    compound: str
    cell_line: str
    measured_auc: float | None
    model_name: str
    model_version: str
    endpoint: str
    warnings: list[str] = field(default_factory=list)
    nearest_training_similarity: float | None = None
    reference: dict = field(default_factory=dict)


class Predictor:
    def __init__(self, name: str | None = None, version: str | None = None, models_root: Path | None = None, processed: Path | None = None):
        self.artifact, self.meta = model_registry.load_model(name, version, models_root)
        self.fz: PairFeaturizer = self.artifact["featurizer"]
        self.model = self.artifact["model"]
        self.processed = processed
        self.compounds = loaders.load_compounds(processed).set_index("compound_id", drop=False)
        self.cells = loaders.load_cell_lines(processed)
        self.response = loaders.load_response(processed)
        cols = self.fz.genes
        self.expr = loaders.load_genes("expression", cols, processed)
        self.mut = loaders.load_genes("mutations_damaging", self.fz.mut_genes, processed) if self.fz.mut_genes else pd.DataFrame(index=self.expr.index)
        tr = self.compounds.loc[self.compounds.index.intersection(self.meta["training_compound_ids"])]
        self._train_fps = [fp for fp in (morgan_fp(s) for s in tr.smiles) if fp is not None]
        self._train_cells = set(self.meta["training_cell_line_ids"])
        self._train_compounds = set(self.meta["training_compound_ids"])
        self._y_range = tuple(self.meta["training_target_range"])

    def _drug_row(self, compound_id: str | None, smiles: str | None) -> tuple[pd.DataFrame, str, str | None]:
        if compound_id is not None:
            row = self.compounds.loc[[compound_id]]
            return self.fz.drug_matrix(row), compound_id, row.smiles.iloc[0]
        tmp = pd.DataFrame({"compound_id": ["custom"], "smiles": [smiles]})
        return self.fz.drug_matrix(tmp), "custom-smiles", smiles

    def features(self, depmap_id: str, compound_id: str | None = None, smiles: str | None = None) -> tuple[np.ndarray, str, str | None]:
        """Frozen-featuriser feature row (1, p) for the pair, plus compound label and SMILES."""
        drug_m, label, smi = self._drug_row(compound_id, smiles)
        cell_m = self.fz.cell_matrix(self.expr.loc[[depmap_id]], self.mut.reindex([depmap_id]), self.cells)
        pair = pd.DataFrame({"compound_id": [drug_m.index[0]], "depmap_id": [depmap_id]})
        return PairFeaturizer.assemble(pair, drug_m, cell_m), label, smi

    def explain(self, depmap_id: str, compound_id: str | None = None, smiles: str | None = None, top: int = 10) -> dict | None:
        """SHAP contributions for one pair (tree models only; None for baselines). Describes the model, not biology."""
        if self.meta["model_name"] in ("compound_mean", "dummy_mean", "linear", "ridge", "elastic_net", "svr"):
            return None
        from src.explainability import shap_analysis as sa

        x, _, _ = self.features(depmap_id, compound_id, smiles)
        return sa.explain_row(self.model, x[0], self.fz.feature_names, self.fz.feature_groups, top)

    def predict(self, depmap_id: str, compound_id: str | None = None, smiles: str | None = None) -> Prediction:
        if (compound_id is None) == (smiles is None):
            raise ValueError("provide exactly one of compound_id or smiles")
        if compound_id is not None and compound_id not in self.compounds.index:
            raise KeyError(f"unknown compound {compound_id}")
        if depmap_id not in self.expr.index:
            raise KeyError(f"cell line {depmap_id} has no expression profile; it cannot be featurised")
        x, label, smi = self.features(depmap_id, compound_id, smiles)
        if self.meta["model_name"] == "compound_mean":
            y = float(self.model.predict(None, compound_ids=[compound_id or "custom"])[0])
        else:
            y = float(self.model.predict(x)[0])
        warns: list[str] = []
        sim = None
        fp = morgan_fp(smi)
        if fp is None:
            warns.append("The structure could not be parsed; the compound features are uninformative.")
        elif self._train_fps:
            sim = float(max(DataStructs.BulkTanimotoSimilarity(fp, self._train_fps)))
            if compound_id is None or compound_id not in self._train_compounds:
                warns.append("This compound was not in the model's training data.")
            if sim < LOW_SIMILARITY:
                warns.append(f"Out of domain: nearest training compound has Tanimoto similarity {sim:.2f} (< {LOW_SIMILARITY}).")
        if depmap_id not in self._train_cells:
            warns.append("This cell line was not in the model's training data (predictions for unseen cell lines are less reliable).")
        lin = self.cells.set_index("depmap_id").lineage.get(depmap_id)
        if lin not in self.fz.lineages:
            warns.append(f"Lineage '{lin}' was not seen during training.")
        n_miss = int(self.expr.loc[depmap_id, self.fz.genes].isna().sum())
        if n_miss:
            warns.append(f"{n_miss} selected genes have missing expression and were set to the training mean.")
        lo, hi = self._y_range
        if not (lo - 0.1 <= y <= hi + 0.1):
            warns.append("The predicted value lies outside the range of AUC values seen in training.")
        meas = self.response[(self.response.compound_id == compound_id) & (self.response.depmap_id == depmap_id)].auc
        return Prediction(predicted_auc=y, compound=label, cell_line=depmap_id, measured_auc=float(meas.iloc[0]) if len(meas) else None,
                          model_name=self.meta["model_name"], model_version=self.meta["version"], endpoint=self.meta["target_endpoint"],
                          warnings=warns, nearest_training_similarity=sim,
                          reference=self.meta.get("reference_distribution", {}))
