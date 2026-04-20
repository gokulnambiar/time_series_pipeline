from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_model_comparison(metrics: pd.DataFrame, destination: str) -> None:
    splits = [split for split in ["validation", "test"] if split in metrics["split"].unique()]
    figure, axes = plt.subplots(1, len(splits), figsize=(6 * max(len(splits), 1), 5), squeeze=False)
    for axis, split_name in zip(axes[0], splits, strict=True):
        split_frame = metrics[metrics["split"] == split_name].sort_values("rmse")
        positions = np.arange(len(split_frame))
        width = 0.35
        axis.bar(positions - width / 2, split_frame["rmse"], width=width, label="RMSE")
        axis.bar(positions + width / 2, split_frame["mae"], width=width, label="MAE")
        axis.set_title(f"{split_name.title()} metrics")
        axis.set_xticks(positions)
        axis.set_xticklabels(split_frame["model"], rotation=20)
        axis.set_ylabel("Error")
        axis.legend()
    figure.tight_layout()
    figure.savefig(destination, dpi=200)
    plt.close(figure)


def plot_predicted_vs_actual(predictions: pd.DataFrame, destination: str, title: str) -> None:
    figure, axis = plt.subplots(figsize=(6, 6))
    axis.scatter(predictions["y_true"], predictions["y_pred"], alpha=0.7, s=30)
    minimum = min(predictions["y_true"].min(), predictions["y_pred"].min())
    maximum = max(predictions["y_true"].max(), predictions["y_pred"].max())
    axis.plot([minimum, maximum], [minimum, maximum], color="black", linestyle="--", linewidth=1.0)
    axis.set_xlabel("Actual RUL")
    axis.set_ylabel("Predicted RUL")
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(destination, dpi=200)
    plt.close(figure)


def plot_residual_distribution(predictions: pd.DataFrame, destination: str, title: str) -> None:
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.hist(predictions["error"], bins=25, edgecolor="black", alpha=0.8)
    axis.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    axis.set_xlabel("Prediction error")
    axis.set_ylabel("Count")
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(destination, dpi=200)
    plt.close(figure)


def plot_error_by_band(error_by_band: pd.DataFrame, destination: str, title: str) -> None:
    ordered_bands = ["near_failure", "mid_rul", "high_rul"]
    frame = error_by_band.copy()
    frame["rul_band"] = pd.Categorical(frame["rul_band"], categories=ordered_bands, ordered=True)
    frame = frame.sort_values("rul_band")
    figure, axis = plt.subplots(figsize=(7, 5))
    positions = np.arange(len(frame))
    width = 0.35
    axis.bar(positions - width / 2, frame["rmse"], width=width, label="RMSE")
    axis.bar(positions + width / 2, frame["mae"], width=width, label="MAE")
    axis.set_xticks(positions)
    axis.set_xticklabels(frame["rul_band"])
    axis.set_ylabel("Error")
    axis.set_title(title)
    axis.legend()
    figure.tight_layout()
    figure.savefig(destination, dpi=200)
    plt.close(figure)


def plot_feature_importance(importance: pd.DataFrame, destination: str, title: str, top_n: int = 20) -> None:
    frame = importance.head(top_n).iloc[::-1]
    figure, axis = plt.subplots(figsize=(8, 6))
    axis.barh(frame["feature"], frame["importance"])
    axis.set_xlabel("Importance")
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(destination, dpi=200)
    plt.close(figure)


def plot_cnn_history(history: pd.DataFrame, destination: str) -> None:
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.plot(history["epoch"], history["train_loss"], label="Train loss")
    axis.plot(history["epoch"], history["validation_rmse"], label="Validation RMSE")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Value")
    axis.set_title("CNN training history")
    axis.legend()
    figure.tight_layout()
    figure.savefig(destination, dpi=200)
    plt.close(figure)

