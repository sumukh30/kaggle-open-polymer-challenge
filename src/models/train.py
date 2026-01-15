import numpy as np
import joblib

from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error

from src.data.load_data import load_train
from src.data.preprocess import preprocess_train_for_target
from src.data.features import build_features
from src.models.utils import set_seed, ensure_dir, save_json


def _make_model(model_name: str, seed: int):
    if model_name == "lgbm":
        import lightgbm as lgb
        return lgb.LGBMRegressor(
            n_estimators=2000,
            learning_rate=0.03,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=-1,
        )
    if model_name == "xgb":
        import xgboost as xgb
        return xgb.XGBRegressor(
            n_estimators=3000,
            learning_rate=0.03,
            max_depth=8,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.0,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=-1,
            tree_method="hist",
        )
    raise ValueError(f"Unknown model: {model_name}")


def train_one_target(
    model_name: str,
    target: str,
    folds: int = 5,
    seed: int = 42,
    raw_path: str = "data/raw/train.csv",
    out_dir: str = "models",
    results_dir: str = "results",
):
    set_seed(seed)
    ensure_dir(out_dir)
    ensure_dir(results_dir)

    df = load_train(raw_path)
    df_t = preprocess_train_for_target(df, target)

    X = build_features(df_t, radius=2, n_bits=2048)
    y = df_t[target].to_numpy(dtype=float)

    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    oof = np.zeros(len(df_t), dtype=float)
    fold_scores = []

    for fold, (tr_idx, va_idx) in enumerate(kf.split(X), start=1):
        model = _make_model(model_name, seed + fold)
        model.fit(X[tr_idx], y[tr_idx])

        pred = model.predict(X[va_idx])
        oof[va_idx] = pred

        mae = mean_absolute_error(y[va_idx], pred)
        fold_scores.append(mae)

        model_path = f"{out_dir}/{model_name}/{target}/fold_{fold}.joblib"
        ensure_dir(f"{out_dir}/{model_name}/{target}")
        joblib.dump(model, model_path)

    metrics = {
        "model": model_name,
        "target": target,
        "folds": folds,
        "seed": seed,
        "mae_by_fold": [float(x) for x in fold_scores],
        "mae_mean": float(np.mean(fold_scores)),
        "n_train_rows": int(len(df_t)),
    }
    save_json(f"{results_dir}/metrics_{model_name}_{target}.json", metrics)

    np.save(f"{results_dir}/oof_{model_name}_{target}.npy", oof)
    np.save(f"{results_dir}/y_{target}.npy", y)
    df_t[["id"]].to_csv(f"{results_dir}/ids_{target}.csv", index=False)

    return metrics


def train_main(args):
    train_one_target(
        model_name=args.model,
        target=args.target,
        folds=args.folds,
        seed=args.seed,
        raw_path=args.raw_path,
        out_dir=args.out_dir,
        results_dir=args.results_dir,
    )
