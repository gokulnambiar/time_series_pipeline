from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


OPERATIONAL_SETTING_COLUMNS = [f"setting_{index}" for index in range(1, 4)]
SENSOR_COLUMNS = [f"sensor_{index}" for index in range(1, 22)]
RAW_COLUMNS = ["unit_id", "cycle", *OPERATIONAL_SETTING_COLUMNS, *SENSOR_COLUMNS]


def resolve_fd001_paths(data_dir: Path, subset: str) -> dict[str, Path]:
    subset = subset.upper()
    return {
        "train": data_dir / f"train_{subset}.txt",
        "test": data_dir / f"test_{subset}.txt",
        "rul": data_dir / f"RUL_{subset}.txt",
    }


def ensure_fd001_available(
    data_dir: Path,
    subset: str,
    download_urls: list[str],
    required_files: list[str],
) -> dict[str, Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    dataset_paths = resolve_fd001_paths(data_dir, subset)
    if all(path.exists() for path in dataset_paths.values()):
        return dataset_paths

    archive_path = data_dir / "CMAPSSData.zip"
    if archive_path.exists():
        try:
            _extract_required_files(archive_path, data_dir, required_files)
        except Exception:  # noqa: BLE001
            archive_path.unlink(missing_ok=True)
        else:
            if all(path.exists() for path in dataset_paths.values()):
                return dataset_paths

    download_errors: list[str] = []
    for url in download_urls:
        try:
            _download_file(url, archive_path)
            _extract_required_files(archive_path, data_dir, required_files)
        except Exception as exc:  # noqa: BLE001
            download_errors.append(f"{url}: {exc}")
            continue
        if all(path.exists() for path in dataset_paths.values()):
            return dataset_paths

    message = [
        "Unable to prepare the NASA C-MAPSS FD001 files automatically.",
        "Place train_FD001.txt, test_FD001.txt, and RUL_FD001.txt in data/ and rerun.",
    ]
    if download_errors:
        message.append("Download attempts:")
        message.extend(download_errors)
    raise RuntimeError("\n".join(message))


def _download_file(url: str, destination: Path) -> None:
    with urllib.request.urlopen(url, timeout=120) as response:
        with destination.open("wb") as handle:
            shutil.copyfileobj(response, handle)


def _extract_required_files(archive_path: Path, data_dir: Path, required_files: list[str]) -> None:
    with zipfile.ZipFile(archive_path, "r") as archive:
        members = {Path(name).name: name for name in archive.namelist()}
        for file_name in required_files:
            if (data_dir / file_name).exists():
                continue
            if file_name not in members:
                raise FileNotFoundError(f"{file_name} was not found inside {archive_path.name}.")
            with archive.open(members[file_name], "r") as source:
                with (data_dir / file_name).open("wb") as destination:
                    shutil.copyfileobj(source, destination)


def load_fd001_data(data_dir: Path, subset: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    dataset_paths = resolve_fd001_paths(data_dir, subset)
    train_df = _load_split(dataset_paths["train"])
    test_df = _load_split(dataset_paths["test"])
    test_rul = _load_test_rul(dataset_paths["rul"])
    return train_df, test_df, test_rul


def _load_split(file_path: Path) -> pd.DataFrame:
    frame = pd.read_csv(file_path, sep=r"\s+", header=None, engine="python")
    if frame.shape[1] < len(RAW_COLUMNS):
        raise ValueError(f"{file_path.name} has {frame.shape[1]} columns, expected at least {len(RAW_COLUMNS)}.")
    if frame.shape[1] > len(RAW_COLUMNS):
        frame = frame.iloc[:, : len(RAW_COLUMNS)]
    frame.columns = RAW_COLUMNS
    frame = frame.apply(pd.to_numeric, errors="coerce")
    frame["unit_id"] = frame["unit_id"].astype(int)
    frame["cycle"] = frame["cycle"].astype(int)
    frame = frame.sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    return frame


def _load_test_rul(file_path: Path) -> pd.Series:
    frame = pd.read_csv(file_path, sep=r"\s+", header=None, engine="python")
    values = pd.to_numeric(frame.iloc[:, 0], errors="coerce")
    rul = pd.Series(values.to_numpy(dtype=float), index=np.arange(1, len(values) + 1), name="final_rul")
    rul.index.name = "unit_id"
    return rul


def attach_train_rul(frame: pd.DataFrame, rul_cap: int | None) -> pd.DataFrame:
    enriched = frame.copy()
    max_cycle = enriched.groupby("unit_id")["cycle"].transform("max")
    enriched["rul"] = max_cycle - enriched["cycle"]
    if rul_cap is not None:
        enriched["rul"] = enriched["rul"].clip(upper=rul_cap)
    return enriched


def attach_test_rul(frame: pd.DataFrame, test_rul: pd.Series, rul_cap: int | None) -> pd.DataFrame:
    enriched = frame.copy()
    max_cycle = enriched.groupby("unit_id")["cycle"].transform("max")
    final_rul = enriched["unit_id"].map(test_rul)
    enriched["rul"] = max_cycle - enriched["cycle"] + final_rul
    if rul_cap is not None:
        enriched["rul"] = enriched["rul"].clip(upper=rul_cap)
    return enriched


def split_train_validation_units(frame: pd.DataFrame, validation_ratio: float, random_seed: int) -> tuple[np.ndarray, np.ndarray]:
    unit_ids = np.array(sorted(frame["unit_id"].unique()))
    if len(unit_ids) < 2:
        raise ValueError("At least two engine units are required for a train/validation split.")
    rng = np.random.default_rng(random_seed)
    shuffled = unit_ids.copy()
    rng.shuffle(shuffled)
    n_validation = max(1, int(round(len(unit_ids) * validation_ratio)))
    n_validation = min(n_validation, len(unit_ids) - 1)
    validation_units = np.sort(shuffled[:n_validation])
    train_units = np.sort(shuffled[n_validation:])
    return train_units, validation_units


def filter_by_units(frame: pd.DataFrame, unit_ids: np.ndarray) -> pd.DataFrame:
    return frame[frame["unit_id"].isin(unit_ids)].copy()
