import numpy as np
import pandas as pd
import joblib

from src.data.load_data import load_test
from src.data.preprocess import preprocess_test
from src.data.features import build_features

TARGETS = ["Tg", "FFV", "Tc", "Density", "Rg"]

def _load_fold_models(model_name: str, target: str, folds: int, models_dir: str):
    models = []
    for fold in range(1, folds + 1):
        path = f"{models_dir}/{model_name}/{target}/fold_{fold}.joblib"
        models.append(joblib.load(path))
    return models

def predict_target(model_name: str, target: str, folds: int, models_dir: str, test_df: pd.DataFrame) -> np.ndarray:
    X_test = build_features(test_df, radius=2, n_bits=2048)
    models = _load_fold_models(model_name, target, folds, models_dir)
    preds = np.mean([m.predict(X_test) for m in models], axis=0)
    return preds

def make_submission(
    model_name: str,
    folds: int,
    models_dir: str = "models",
    test_path: str = "data/raw/test.csv",
    sample_path: str = "data/raw/sample_submission.csv",
    out_path: str = "results/submission.csv",
):
    test = preprocess_test(load_test(test_path))
    sample = pd.read_csv(sample_path)

    # Ensure order exactly matches sample_submission
    sub = sample[["id"]].copy()
    if not sub["id"].isin(test["id"]).all():
        raise ValueError("Some sample_submission ids are missing after test preprocessing (invalid SMILES dropped?)")

    # Map predictions to ids in sample order
    test_index = test.set_index("id")

    for t in TARGETS:
        preds = predict_target(model_name, t, folds, models_dir, test)
        pred_series = pd.Series(preds, index=test["id"])
        sub[t] = sub["id"].map(pred_series)

    sub.to_csv(out_path, index=False)
    return out_path

TARGETS = ["Tg", "FFV", "Tc", "Density", "Rg"]

def make_submission_mixed(
    model_for_target: dict,
    folds: int,
    models_dir: str = "models",
    test_path: str = "data/raw/test.csv",
    sample_path: str = "data/raw/sample_submission.csv",
    out_path: str = "results/submission_mixed.csv",
):
    from src.data.load_data import load_test
    from src.data.preprocess import preprocess_test

    # Load and preprocess test once
    test = preprocess_test(load_test(test_path))
    sample = pd.read_csv(sample_path)

    sub = sample[["id"]].copy()
    test_ids = test["id"].tolist()

    # Predict per target using whichever model you chose for that target
    from src.models.predict import predict_target  # reuse your existing function
    for t in TARGETS:
        model_name = model_for_target[t]  # e.g., "xgb" or "lgbm"
        preds = predict_target(model_name, t, folds, models_dir, test)
        sub[t] = sub["id"].map(pd.Series(preds, index=test_ids))

    sub.to_csv(out_path, index=False)
    return out_path