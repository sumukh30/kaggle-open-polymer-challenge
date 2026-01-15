import pandas as pd
from rdkit import Chem

TARGETS = ["Tg", "FFV", "Tc", "Density", "Rg"]

def _is_valid_smiles(s: str) -> bool:
    return Chem.MolFromSmiles(s) is not None

def preprocess_train_for_target(df: pd.DataFrame, target: str) -> pd.DataFrame:
    if target not in TARGETS:
        raise ValueError(f"Unknown target: {target}")

    out = df[["id", "SMILES", target]].copy()

    # 1) Keep only labeled rows for this target (targets are sparse)
    out = out.loc[out[target].notna()]

    # 2) Drop SMILES that RDKit cannot parse (prevents feature failures)
    mask = out["SMILES"].apply(_is_valid_smiles)
    out = out.loc[mask]

    # 3) Ensure numeric target
    out[target] = pd.to_numeric(out[target], errors="coerce")
    out = out.loc[out[target].notna()]

    return out.reset_index(drop=True)

def preprocess_test(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["id", "SMILES"]].copy()
    mask = out["SMILES"].apply(_is_valid_smiles)
    return out.loc[mask].reset_index(drop=True)
