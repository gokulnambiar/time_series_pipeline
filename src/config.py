from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    base_dir: str = "data"
    required_files: list[str] = field(
        default_factory=lambda: ["train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"]
    )
    download_urls: list[str] = field(default_factory=list)


@dataclass
class SensorSelectionConfig:
    variance_threshold: float = 1.0e-6
    correlation_top_k: int | None = None
    include_operational_settings: bool = True


@dataclass
class EvaluationConfig:
    rul_bands: list[int] = field(default_factory=lambda: [30, 80])


@dataclass
class OutputConfig:
    base_dir: str = "outputs"


@dataclass
class PipelineConfig:
    project_root: Path
    subset: str
    random_seed: int
    validation_split_ratio: float
    window_size: int
    window_stride: int
    rul_cap: int
    selected_models: list[str]
    data: DataConfig
    sensor_selection: SensorSelectionConfig
    models: dict[str, dict[str, Any]]
    evaluation: EvaluationConfig
    outputs: OutputConfig

    @classmethod
    def from_dict(cls, payload: dict[str, Any], project_root: Path) -> "PipelineConfig":
        return cls(
            project_root=project_root,
            subset=payload["subset"],
            random_seed=int(payload["random_seed"]),
            validation_split_ratio=float(payload["validation_split_ratio"]),
            window_size=int(payload["window_size"]),
            window_stride=int(payload.get("window_stride", 1)),
            rul_cap=int(payload["rul_cap"]),
            selected_models=list(payload["selected_models"]),
            data=DataConfig(**payload.get("data", {})),
            sensor_selection=SensorSelectionConfig(**payload.get("sensor_selection", {})),
            models=dict(payload.get("models", {})),
            evaluation=EvaluationConfig(**payload.get("evaluation", {})),
            outputs=OutputConfig(**payload.get("outputs", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["project_root"] = str(self.project_root)
        return payload


def load_config(config_path: Path) -> PipelineConfig:
    with config_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    project_root = config_path.resolve().parents[1]
    return PipelineConfig.from_dict(payload, project_root)

