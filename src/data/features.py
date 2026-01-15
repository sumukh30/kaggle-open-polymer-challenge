import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator


def morgan_fp_matrix(smiles: pd.Series, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)

    X = np.zeros((len(smiles), n_bits), dtype=np.uint8)
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s)
        fp = gen.GetFingerprint(mol)  # ExplicitBitVect-like
        # convert to numpy row
        arr = np.zeros((n_bits,), dtype=np.uint8)
        # fp supports ToBitString(); faster conversion is also possible, but this is simple/stable:
        onbits = list(fp.GetOnBits())
        arr[onbits] = 1
        X[i] = arr
    return X


def build_features(df: pd.DataFrame, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    return morgan_fp_matrix(df["SMILES"], radius=radius, n_bits=n_bits)
