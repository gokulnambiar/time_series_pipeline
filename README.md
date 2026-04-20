# Time Series Pipeline

This project trains a small set of remaining useful life models on the NASA C-MAPSS FD001 turbofan subset. It keeps the workflow simple: parse the raw engine trajectories, build leakage-safe rolling windows, compare tree models against a lightweight 1D CNN, and save the final run artifacts under `outputs/`.

## Problem

The goal is to predict remaining useful life from multivariate engine sensor histories. FD001 is a good starting point because it uses a single operating condition and one fault mode, which keeps the modeling problem narrow enough to explain clearly.

## Dataset

The pipeline uses the standard FD001 files:

- `train_FD001.txt`
- `test_FD001.txt`
- `RUL_FD001.txt`

`main.py` and `data/download_fd001.py` first try the public NASA archive URLs. If the download fails, place those three files directly in `data/` and rerun.

## Pipeline

The run is driven by `configs/fd001.yaml` and covers:

- data ingestion and file checks
- RUL target construction with a configurable cap
- engine-level train/validation splitting
- leakage validation for unit IDs and windows
- near-constant sensor removal and simple correlation ranking
- scaling fit on the training split only
- fixed-length rolling windows
- summary features for tree models
- a small 1D CNN on raw sequence windows
- local experiment tracking with configs, metrics, predictions, and plots

Validation and test are handled differently on purpose:

- validation uses windows from held-out training engines
- test uses the last available window for each FD001 test engine with `RUL_FD001.txt` as the target

That keeps the split engine-safe and avoids mixing windows from the same unit across train and validation.

## Models

The default config compares:

- `xgboost` on compact window summary features
- `lightgbm` if it is installed, otherwise `HistGradientBoostingRegressor`
- a small `torch` 1D CNN on sequence windows

The tree baselines are there to answer the obvious interview question: does a simple engineered representation already get most of the signal, or does the sequence model buy something extra on FD001?

## Evaluation

Each run saves:

- validation and test RMSE, MAE, and R²
- per-model prediction files
- error by RUL band (`near_failure`, `mid_rul`, `high_rul`)
- prediction vs actual scatter
- residual distribution
- model comparison chart
- feature importance for the best tree model

FD001 does not have strong multi-regime variation, so the project focuses on RUL-band error rather than forcing an operating-regime analysis that is weak on this subset.

## Outputs

Artifacts are written directly under `outputs/`:

```text
outputs/
├── artifacts/
├── figures/
├── metrics/
└── predictions/
```

The most useful files after a run are:

- `metrics/model_comparison.csv`
- `metrics/error_by_rul_band.csv`
- `metrics/validation_checks.json`
- `predictions/all_predictions.csv`
- `figures/model_comparison.png`
- `figures/predicted_vs_actual.png`
- `figures/feature_importance.png`

## Run

```bash
cd time_series_pipeline
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
brew install libomp      # needed on macOS if xgboost cannot load libxgboost.dylib
pip install lightgbm  # only if you want the LightGBM branch instead of the fallback
python data/download_fd001.py
python main.py --config configs/fd001.yaml
```

## Project Structure

```text
time_series_pipeline/
├── configs/
│   └── fd001.yaml
├── data/
│   └── download_fd001.py
├── outputs/
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── data_validation.py
│   ├── evaluation.py
│   ├── experiment_tracking.py
│   ├── feature_engineering.py
│   ├── model_cnn.py
│   ├── models_tree.py
│   ├── preprocessing.py
│   ├── training.py
│   ├── visualization.py
│   └── windowing.py
├── main.py
├── requirements.txt
└── README.md
```
