import pandas as pd

TARGETS = ["Tg", "FFV", "Tc", "Density", "Rg"]

def load_train(path: str = "data/raw/train.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"id", "SMILES"} | set(TARGETS)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in train: {sorted(missing)}")
    if df["id"].duplicated().any():
        raise ValueError("Duplicate ids in train")
    return df

def load_test(path: str = "data/raw/test.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"id", "SMILES"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in test: {sorted(missing)}")
    if df["id"].duplicated().any():
        raise ValueError("Duplicate ids in test")
    return df
