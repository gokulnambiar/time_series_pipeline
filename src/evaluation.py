from __future__ import annotations

import numpy as np
import pandas as pd


def build_prediction_frame(
    model_name: str,
    backend: str,
    split_name: str,
    unit_ids: np.ndarray,
    end_cycles: np.ndarray,
    targets: np.ndarray,
    predictions: np.ndarray,
    rul_bands: list[int],
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "model": model_name,
            "backend": backend,
            "split": split_name,
            "unit_id": unit_ids,
            "end_cycle": end_cycles,
            "y_true": targets,
            "y_pred": predictions,
        }
    )
    frame["error"] = frame["y_pred"] - frame["y_true"]
    frame["absolute_error"] = frame["error"].abs()
    frame["rul_band"] = assign_rul_band(frame["y_true"], rul_bands)
    return frame


def summarize_metrics(predictions: pd.DataFrame, model_types: dict[str, str]) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    grouped = predictions.groupby(["model", "backend", "split"], sort=False)
    for (model_name, backend, split_name), frame in grouped:
        rmse = float(np.sqrt(np.mean((frame["y_pred"] - frame["y_true"]) ** 2)))
        mae = float(np.mean(np.abs(frame["y_pred"] - frame["y_true"])))
        denominator = float(np.sum((frame["y_true"] - frame["y_true"].mean()) ** 2))
        r2 = 1.0 - float(np.sum((frame["y_true"] - frame["y_pred"]) ** 2)) / denominator if denominator > 0 else 0.0
        rows.append(
            {
                "model": model_name,
                "backend": backend,
                "model_type": model_types[model_name],
                "split": split_name,
                "n_samples": int(len(frame)),
                "rmse": rmse,
                "mae": mae,
                "r2": r2,
            }
        )
    return pd.DataFrame(rows).sort_values(["split", "rmse", "mae"]).reset_index(drop=True)


def summarize_error_by_band(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    grouped = predictions.groupby(["model", "backend", "split", "rul_band"], sort=False)
    for (model_name, backend, split_name, rul_band), frame in grouped:
        rmse = float(np.sqrt(np.mean((frame["y_pred"] - frame["y_true"]) ** 2)))
        mae = float(np.mean(np.abs(frame["y_pred"] - frame["y_true"])))
        rows.append(
            {
                "model": model_name,
                "backend": backend,
                "split": split_name,
                "rul_band": rul_band,
                "n_samples": int(len(frame)),
                "rmse": rmse,
                "mae": mae,
                "mean_error": float(frame["error"].mean()),
            }
        )
    return pd.DataFrame(rows)


def assign_rul_band(values: pd.Series, rul_bands: list[int]) -> pd.Series:
    low_threshold, high_threshold = rul_bands
    labels = pd.cut(
        values,
        bins=[-np.inf, low_threshold, high_threshold, np.inf],
        labels=["near_failure", "mid_rul", "high_rul"],
    )
    return labels.astype(str)


def select_best_model(metrics: pd.DataFrame, split_name: str, allowed_models: list[str] | None = None) -> str:
    frame = metrics[metrics["split"] == split_name]
    if allowed_models is not None:
        frame = frame[frame["model"].isin(allowed_models)]
    if frame.empty:
        raise ValueError(f"No metrics are available for split={split_name}.")
    return str(frame.sort_values(["rmse", "mae"]).iloc[0]["model"])

