"""Drug (compound) features from SMILES via RDKit."""
from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
DESCRIPTOR_COLUMNS = ["mol_weight", "logp", "tpsa", "hbd", "hba", "rotatable_bonds", "aromatic_rings", "heavy_atoms",
                      "ring_count", "fraction_csp3", "formal_charge"]


def largest_fragment(mol: Chem.Mol) -> Chem.Mol:
    """Strip counter-ions / salts so descriptors describe the parent compound."""
    return rdMolStandardize.LargestFragmentChooser().choose(mol)


def parse_smiles(smiles: object) -> Chem.Mol | None:
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    return largest_fragment(mol) if mol is not None else None


def descriptors(smiles: object) -> dict[str, float]:
    """Physicochemical descriptors of the parent compound; all NaN for missing/invalid SMILES."""
    mol = parse_smiles(smiles)
    if mol is None:
        return dict.fromkeys(DESCRIPTOR_COLUMNS, np.nan)
    return {"mol_weight": Descriptors.MolWt(mol), "logp": Descriptors.MolLogP(mol), "tpsa": rdMolDescriptors.CalcTPSA(mol),
            "hbd": Lipinski.NumHDonors(mol), "hba": Lipinski.NumHAcceptors(mol),
            "rotatable_bonds": Lipinski.NumRotatableBonds(mol), "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(mol),
            "heavy_atoms": mol.GetNumHeavyAtoms(), "ring_count": rdMolDescriptors.CalcNumRings(mol),
            "fraction_csp3": rdMolDescriptors.CalcFractionCSP3(mol), "formal_charge": Chem.GetFormalCharge(mol)}


def descriptor_table(smiles: pd.Series) -> pd.DataFrame:
    return pd.DataFrame([descriptors(s) for s in smiles], index=smiles.index, columns=DESCRIPTOR_COLUMNS)


def murcko_scaffold(smiles: object) -> str | None:
    """Bemis-Murcko scaffold SMILES of the parent compound; '' for acyclic molecules; None if unparseable."""
    mol = parse_smiles(smiles)
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol) if mol is not None else None


def scaffold_groups(compounds: pd.DataFrame) -> dict[str, str]:
    """compound_id -> scaffold group. Acyclic / unparseable compounds form singleton groups (their own id) so they
    do not collapse into one giant group."""
    out = {}
    for cid, smi in zip(compounds["compound_id"], compounds["smiles"]):
        sc = murcko_scaffold(smi)
        out[cid] = sc if sc else f"singleton:{cid}"
    return out
