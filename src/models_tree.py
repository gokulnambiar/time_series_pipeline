from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance


@dataclass
class TreeModelBundle:
    name: str
    backend: str
    estimator: Any


def build_xgboost_model(parameters: dict[str, Any], random_seed: int) -> TreeModelBundle:
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:  # pragma: no cover - dependency availability is environment specific
        raise ImportError("xgboost is not installed. Install requirements.txt to enable the XGBoost model.") from exc

    estimator = XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        random_state=random_seed,
        n_jobs=4,
        verbosity=0,
        **parameters,
    )
    return TreeModelBundle(name="xgboost", backend="xgboost", estimator=estimator)


def build_lightgbm_or_fallback(
    parameters: dict[str, Any],
    random_seed: int,
) -> TreeModelBundle:
    try:
        from lightgbm import LGBMRegressor
    except ImportError:
        estimator = HistGradientBoostingRegressor(
            learning_rate=float(parameters.get("learning_rate", 0.05)),
            max_iter=int(parameters.get("n_estimators", 300)),
            max_depth=None if int(parameters.get("max_depth", -1)) <= 0 else int(parameters["max_depth"]),
            max_leaf_nodes=int(parameters.get("num_leaves", 31)),
            l2_regularization=float(parameters.get("reg_lambda", 0.0)),
            random_state=random_seed,
        )
        return TreeModelBundle(name="lightgbm", backend="hist_gradient_boosting", estimator=estimator)

    estimator = LGBMRegressor(
        objective="regression",
        random_state=random_seed,
        n_jobs=4,
        **parameters,
    )
    return TreeModelBundle(name="lightgbm", backend="lightgbm", estimator=estimator)


def compute_feature_importance(
    estimator: Any,
    feature_matrix: np.ndarray,
    targets: np.ndarray,
    feature_names: list[str],
    random_seed: int,
) -> pd.DataFrame:
    if hasattr(estimator, "feature_importances_"):
        importance = np.asarray(estimator.feature_importances_, dtype=float)
    else:
        sample_size = min(len(feature_matrix), 2000)
        if sample_size < len(feature_matrix):
            rng = np.random.default_rng(random_seed)
            sample_indices = rng.choice(len(feature_matrix), size=sample_size, replace=False)
            reference_X = feature_matrix[sample_indices]
            reference_y = targets[sample_indices]
        else:
            reference_X = feature_matrix
            reference_y = targets
        result = permutation_importance(
            estimator,
            reference_X,
            reference_y,
            n_repeats=5,
            random_state=random_seed,
            n_jobs=1,
        )
        importance = result.importances_mean

    frame = pd.DataFrame({"feature": feature_names, "importance": importance})
    frame = frame.sort_values("importance", ascending=False).reset_index(drop=True)
    return frame

