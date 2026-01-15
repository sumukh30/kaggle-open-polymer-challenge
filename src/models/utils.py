import json
from pathlib import Path
import numpy as np

TARGETS = ["Tg", "FFV", "Tc", "Density", "Rg"]

def set_seed(seed: int) -> None:
    np.random.seed(seed)

def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)

def save_json(path: str, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
