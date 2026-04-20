from __future__ import annotations

import numpy as np


SUMMARY_SUFFIXES = ("last", "mean", "std", "min", "max", "slope")


def summarize_windows(window_array: np.ndarray, feature_names: list[str]) -> tuple[np.ndarray, list[str]]:
    if window_array.size == 0:
        return np.empty((0, len(feature_names) * len(SUMMARY_SUFFIXES)), dtype=np.float32), _build_feature_names(
            feature_names
        )

    last = window_array[:, -1, :]
    mean = window_array.mean(axis=1)
    std = window_array.std(axis=1)
    minimum = window_array.min(axis=1)
    maximum = window_array.max(axis=1)
    denominator = max(window_array.shape[1] - 1, 1)
    slope = (window_array[:, -1, :] - window_array[:, 0, :]) / denominator

    features = np.concatenate([last, mean, std, minimum, maximum, slope], axis=1).astype(np.float32)
    return features, _build_feature_names(feature_names)


def _build_feature_names(feature_names: list[str]) -> list[str]:
    expanded: list[str] = []
    for suffix in SUMMARY_SUFFIXES:
        expanded.extend(f"{feature_name}__{suffix}" for feature_name in feature_names)
    return expanded

