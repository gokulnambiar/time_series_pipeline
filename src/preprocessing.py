from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.data_loader import OPERATIONAL_SETTING_COLUMNS, SENSOR_COLUMNS


@dataclass
class SensorSelectionResult:
    selected_sensors: list[str]
    removed_low_variance: list[str]
    correlation_ranking: list[dict[str, float]]
    feature_columns: list[str]


def select_sensors(
    train_df: pd.DataFrame,
    target_column: str,
    variance_threshold: float,
    correlation_top_k: int | None,
    include_operational_settings: bool,
) -> SensorSelectionResult:
    sensor_variance = train_df[SENSOR_COLUMNS].var()
    candidate_sensors = sensor_variance[sensor_variance > variance_threshold].index.tolist()
    removed_low_variance = sensor_variance[sensor_variance <= variance_threshold].index.tolist()
    if not candidate_sensors:
        raise ValueError("Sensor selection removed all sensors. Lower the variance threshold.")

    ranking = (
        train_df[candidate_sensors]
        .corrwith(train_df[target_column])
        .abs()
        .fillna(0.0)
        .sort_values(ascending=False)
    )
    if correlation_top_k is not None:
        selected_sensors = ranking.head(correlation_top_k).index.tolist()
    else:
        selected_sensors = ranking.index.tolist()

    feature_columns = selected_sensors.copy()
    if include_operational_settings:
        feature_columns = [*OPERATIONAL_SETTING_COLUMNS, *selected_sensors]

    correlation_ranking = [
        {"feature": feature_name, "abs_correlation": float(score)}
        for feature_name, score in ranking.items()
    ]
    return SensorSelectionResult(
        selected_sensors=selected_sensors,
        removed_low_variance=removed_low_variance,
        correlation_ranking=correlation_ranking,
        feature_columns=feature_columns,
    )


def fit_scaler(train_df: pd.DataFrame, feature_columns: list[str]) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(train_df[feature_columns].to_numpy())
    return scaler


def apply_scaler(frame: pd.DataFrame, feature_columns: list[str], scaler: StandardScaler) -> pd.DataFrame:
    scaled = frame.copy()
    transformed = scaler.transform(scaled[feature_columns].to_numpy()).astype(float)
    scaled = scaled.astype({feature_name: float for feature_name in feature_columns})
    scaled.loc[:, feature_columns] = transformed
    return scaled


def build_scaler_summary(feature_columns: list[str], scaler: StandardScaler) -> list[dict[str, Any]]:
    return [
        {
            "feature": feature_name,
            "mean": float(feature_mean),
            "scale": float(feature_scale),
        }
        for feature_name, feature_mean, feature_scale in zip(
            feature_columns, scaler.mean_, scaler.scale_, strict=True
        )
    ]
