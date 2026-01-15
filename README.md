# Open Polymer (Kaggle) — LightGBM vs XGBoost

Repo for the Kaggle Open Polymer challenge: predict polymer properties from SMILES.

## Models used (2)

- LightGBM: fast gradient-boosted trees that are strong on tabular RDKit features.
- XGBoost: another top-performing boosted-tree implementation with different regularization/splitting behavior, useful for a fair comparison.

## Repo structure

- data/
  - raw/ Original Kaggle files (do not edit).
  - interim/ Cleaned/intermediate tables.
  - processed/ Model-ready datasets/features.
- notebooks/ EDA and quick experiments.
- src/
  - data/
    - load_data.py Read raw files + basic validation.
    - preprocess.py Cleaning, splitting, target-wise filtering.
    - features.py RDKit fingerprints/descriptors generation.
  - models/
    - train.py Train LightGBM/XGBoost (per target).
    - evaluate.py CV metrics + artifact saving.
    - utils.py Seeds, metrics, IO helpers.
  - visualization.py Plots.
- models/ Saved models (per target, per fold).
- results/ Metrics, OOF predictions, submissions.
- tests/ Unit tests.

## Data placement

Put Kaggle files here:

- data/raw/train.csv
- data/raw/test.csv (if provided)

Never modify `data/raw/*`. All outputs go to `data/interim/` or `data/processed/`.

## Setup

python -m venv .venv
source .venv/bin/activate # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-dev.txt # optional (dev only)

## Train & evaluate

Example commands (per target):
python -m src.models.train --model lgbm --target Tg --folds 5 --seed 42
python -m src.models.train --model xgb --target Tg --folds 5 --seed 42
python -m src.models.evaluate --target Tg

Artifacts:

- Saved models: models/
- Metrics, OOF preds, submissions: results/
