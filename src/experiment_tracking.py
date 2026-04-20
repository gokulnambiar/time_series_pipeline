from __future__ import annotations

import json
import pickle
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


@dataclass
class ExperimentPaths:
    run_dir: Path
    metrics_dir: Path
    predictions_dir: Path
    figures_dir: Path
    artifacts_dir: Path


def create_experiment_paths(project_root: Path, output_dir: str, subset: str) -> ExperimentPaths:
    run_dir = project_root / output_dir
    metrics_dir = run_dir / "metrics"
    predictions_dir = run_dir / "predictions"
    figures_dir = run_dir / "figures"
    artifacts_dir = run_dir / "artifacts"
    legacy_experiments_dir = run_dir / "experiments"
    if legacy_experiments_dir.exists():
        shutil.rmtree(legacy_experiments_dir)
    for directory in [metrics_dir, predictions_dir, figures_dir, artifacts_dir]:
        if directory.exists():
            shutil.rmtree(directory)
    for directory in [metrics_dir, predictions_dir, figures_dir, artifacts_dir]:
        directory.mkdir(parents=True, exist_ok=True)
    return ExperimentPaths(
        run_dir=run_dir,
        metrics_dir=metrics_dir,
        predictions_dir=predictions_dir,
        figures_dir=figures_dir,
        artifacts_dir=artifacts_dir,
    )


def save_dataframe(frame: pd.DataFrame, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)


def save_json(payload: Any, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def save_yaml(payload: Any, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)


def save_pickle(payload: Any, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as handle:
        pickle.dump(payload, handle)
