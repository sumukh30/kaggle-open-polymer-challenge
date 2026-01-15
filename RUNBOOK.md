0) Prereqs (one time)
Download Kaggle files and place them exactly here:

data/raw/train.csv

data/raw/test.csv

data/raw/sample_submission.csv

1) Create & activate environment (one time)
From repo root:

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt

On macOS, source <venv>/bin/activate is the standard activation step for venv.

(Optional, for notebooks/tests/dev tools)

python -m pip install -r requirements-dev.txt

2) Quick sanity checks (every time after changes)
From repo root:

A) Smoke test data + features

python3 -m src.data.smoke_test

B) (Optional) Run unit tests

pytest -q

3) Train models (per target)
From repo root:

A) Train a single target (example: FFV)

python3 -m src.cli train --model lgbm --target FFV --folds 5 --seed 42
python3 -m src.cli train --model xgb  --target FFV --folds 5 --seed 42

B) Train all targets for both models

for t in Tg FFV Tc Density Rg; do python3 -m src.cli train --model lgbm --target $t --folds 5 --seed 42; done
for t in Tg FFV Tc Density Rg; do python3 -m src.cli train --model xgb  --target $t --folds 5 --seed 42; done

4) Inspect training outputs
Your pipeline writes:

Metrics JSON → results/metrics_<model>_<target>.json

Saved fold models → models/<model>/<target>/fold_<k>.joblib

Pretty-print any metrics file:

python3 -m json.tool results/metrics_lgbm_FFV.json

json.tool is a standard library way to pretty-print JSON.
​

5) Choose best model per target
Pick the model with lower mae_mean for each target from the metrics JSON files.

6) Build submission (single-model or mixed-model)
A) Single model submission (example: all targets via XGB)

python3 -c "from src.models.predict import make_submission; print(make_submission('xgb', folds=5, out_path='results/submission_xgb.csv'))"

B) Mixed submission (best model per target)
Example mapping (edit to match your best-per-target results):

python3 - << 'PY'
from src.models.predict import make_submission_mixed

model_for_target = {
    "FFV": "xgb",
    "Tg": "xgb",
    "Tc": "lgbm",
    "Rg": "xgb",
    "Density": "xgb",
}

print(make_submission_mixed(
    model_for_target=model_for_target,
    folds=5,
    out_path="results/submission_mixed.csv"
))
PY

7) Validate submission format (before uploading)
The header must match the sample: id,Tg,FFV,Tc,Density,Rg.

head -n 2 results/submission_mixed.csv

Verify row count, id order, and no missing values:

python3 - << 'PY'
import pandas as pd

sample = pd.read_csv("data/raw/sample_submission.csv")
sub = pd.read_csv("results/submission_mixed.csv")

print("sample rows:", len(sample), "submission rows:", len(sub))
print("same ids in same order:", (sample["id"].values == sub["id"].values).all())
print("missing values per column:\n", sub.isna().sum())
PY
