import argparse

from src.models.train import train_main
from src.models.evaluate import evaluate_main

def build_parser():
    p = argparse.ArgumentParser("open-polymer")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="Train one model for one target")
    t.add_argument("--model", choices=["lgbm", "xgb"], required=True)
    t.add_argument("--target", choices=["Tg", "FFV", "Tc", "Density", "Rg"], required=True)
    t.add_argument("--folds", type=int, default=5)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--raw-path", type=str, default="data/raw/train.csv")
    t.add_argument("--out-dir", type=str, default="models")
    t.add_argument("--results-dir", type=str, default="results")
    t.set_defaults(func=train_main)

    e = sub.add_parser("evaluate", help="Evaluate saved OOF predictions")
    e.add_argument("--model", choices=["lgbm", "xgb"], required=True)
    e.add_argument("--target", choices=["Tg", "FFV", "Tc", "Density", "Rg"], required=True)
    e.set_defaults(func=evaluate_main)

    return p

def main():
    args = build_parser().parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
