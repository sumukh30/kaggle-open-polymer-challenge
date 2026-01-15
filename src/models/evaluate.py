import numpy as np
from src.models.utils import save_json

def evaluate_main(args):
    y = np.load(f"results/y_{args.target}.npy")
    oof = np.load(f"results/oof_{args.model}_{args.target}.npy")
    mae = float(np.mean(np.abs(y - oof)))
    save_json(f"results/eval_{args.model}_{args.target}.json", {"target": args.target, "model": args.model, "mae": mae})
    print({"target": args.target, "model": args.model, "mae": mae})
