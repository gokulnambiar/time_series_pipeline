from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.model_cnn import predict_cnn, train_cnn_model
from src.models_tree import TreeModelBundle, build_lightgbm_or_fallback, build_xgboost_model


@dataclass
class TrainedModelArtifact:
    name: str
    backend: str
    model_type: str
    estimator: Any
    history: pd.DataFrame | None = None


def train_models(
    train_tree_X: np.ndarray,
    train_y: np.ndarray,
    validation_tree_X: np.ndarray,
    validation_y: np.ndarray,
    train_sequence_X: np.ndarray,
    train_sequence_y: np.ndarray,
    validation_sequence_X: np.ndarray,
    selected_models: list[str],
    model_parameters: dict[str, dict[str, Any]],
    random_seed: int,
) -> tuple[dict[str, TrainedModelArtifact], dict[str, str]]:
    trained_models: dict[str, TrainedModelArtifact] = {}
    skipped_models: dict[str, str] = {}

    if "xgboost" in selected_models:
        try:
            bundle = build_xgboost_model(model_parameters["xgboost"], random_seed)
            bundle.estimator.fit(train_tree_X, train_y)
            trained_models[bundle.name] = TrainedModelArtifact(
                name=bundle.name,
                backend=bundle.backend,
                model_type="tree",
                estimator=bundle.estimator,
            )
        except Exception as exc:  # noqa: BLE001
            skipped_models["xgboost"] = str(exc)

    if "lightgbm" in selected_models:
        try:
            bundle = build_lightgbm_or_fallback(model_parameters["lightgbm"], random_seed)
            bundle.estimator.fit(train_tree_X, train_y)
            trained_models[bundle.name] = TrainedModelArtifact(
                name=bundle.name,
                backend=bundle.backend,
                model_type="tree",
                estimator=bundle.estimator,
            )
        except Exception as exc:  # noqa: BLE001
            skipped_models["lightgbm"] = str(exc)

    if "cnn" in selected_models:
        try:
            estimator, history = train_cnn_model(
                train_sequence_X,
                train_sequence_y,
                validation_sequence_X,
                validation_y,
                model_parameters["cnn"],
                random_seed,
            )
            trained_models["cnn"] = TrainedModelArtifact(
                name="cnn",
                backend="torch_cnn",
                model_type="sequence",
                estimator=estimator,
                history=history,
            )
        except Exception as exc:  # noqa: BLE001
            skipped_models["cnn"] = str(exc)

    return trained_models, skipped_models


def predict_model(
    artifact: TrainedModelArtifact,
    tree_features: np.ndarray | None = None,
    sequence_features: np.ndarray | None = None,
    batch_size: int = 128,
) -> np.ndarray:
    if artifact.model_type == "tree":
        if tree_features is None:
            raise ValueError("Tree features are required for tree-based models.")
        return artifact.estimator.predict(tree_features)
    if sequence_features is None:
        raise ValueError("Sequence features are required for the CNN model.")
    return predict_cnn(artifact.estimator, sequence_features, batch_size=batch_size, device="cpu")

