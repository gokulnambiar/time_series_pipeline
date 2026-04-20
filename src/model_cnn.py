from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
import pandas as pd

try:  # pragma: no cover - dependency availability is environment specific
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:  # pragma: no cover - dependency availability is environment specific
    torch = None
    nn = None
    DataLoader = None
    TensorDataset = None


if nn is not None:
    class RULCNN(nn.Module):  # type: ignore[misc]
        def __init__(self, input_dim: int, hidden_channels: int, kernel_size: int, dropout: float) -> None:
            super().__init__()
            padding = kernel_size // 2
            self.feature_extractor = nn.Sequential(
                nn.Conv1d(input_dim, hidden_channels, kernel_size=kernel_size, padding=padding),
                nn.ReLU(),
                nn.Conv1d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.AdaptiveAvgPool1d(1),
            )
            self.head = nn.Linear(hidden_channels, 1)

        def forward(self, inputs: Any) -> Any:
            features = inputs.transpose(1, 2)
            features = self.feature_extractor(features).squeeze(-1)
            return self.head(features).squeeze(-1)
else:  # pragma: no cover - dependency availability is environment specific
    class RULCNN:  # type: ignore[no-redef]
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            raise ImportError("torch is not installed. Install requirements.txt to enable the CNN model.")


def train_cnn_model(
    train_X: np.ndarray,
    train_y: np.ndarray,
    validation_X: np.ndarray,
    validation_y: np.ndarray,
    parameters: dict[str, Any],
    random_seed: int,
) -> tuple[Any, pd.DataFrame]:
    if torch is None:
        raise ImportError("torch is not installed. Install requirements.txt to enable the CNN model.")

    torch.manual_seed(random_seed)

    device = torch.device("cpu")
    model = RULCNN(
        input_dim=train_X.shape[-1],
        hidden_channels=int(parameters["hidden_channels"]),
        kernel_size=int(parameters["kernel_size"]),
        dropout=float(parameters.get("dropout", 0.0)),
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(parameters["learning_rate"]),
        weight_decay=float(parameters.get("weight_decay", 0.0)),
    )
    criterion = nn.MSELoss()
    batch_size = int(parameters["batch_size"])

    train_dataset = TensorDataset(
        torch.tensor(train_X, dtype=torch.float32),
        torch.tensor(train_y, dtype=torch.float32),
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    history: list[dict[str, float]] = []
    best_state = deepcopy(model.state_dict())
    best_validation_rmse = float("inf")
    patience = int(parameters.get("patience", 4))
    patience_counter = 0

    for epoch in range(1, int(parameters["epochs"]) + 1):
        model.train()
        running_loss = 0.0
        observation_count = 0
        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            predictions = model(batch_X)
            loss = criterion(predictions, batch_y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(batch_X)
            observation_count += len(batch_X)

        validation_predictions = predict_cnn(model, validation_X, batch_size=batch_size, device=device)
        validation_rmse = float(np.sqrt(np.mean((validation_predictions - validation_y) ** 2)))
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": running_loss / max(observation_count, 1),
                "validation_rmse": validation_rmse,
            }
        )
        if validation_rmse < best_validation_rmse:
            best_validation_rmse = validation_rmse
            best_state = deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    model.load_state_dict(best_state)
    return model, pd.DataFrame(history)


def predict_cnn(model: Any, feature_matrix: np.ndarray, batch_size: int, device: Any) -> np.ndarray:
    if torch is None:
        raise ImportError("torch is not installed. Install requirements.txt to enable the CNN model.")

    model.eval()
    outputs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(feature_matrix), batch_size):
            end = start + batch_size
            batch = torch.tensor(feature_matrix[start:end], dtype=torch.float32, device=device)
            predictions = model(batch).detach().cpu().numpy()
            outputs.append(predictions)
    return np.concatenate(outputs, axis=0)
