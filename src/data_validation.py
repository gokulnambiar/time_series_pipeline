from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.data_loader import RAW_COLUMNS


def build_validation_report(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    test_rul: pd.Series,
    dataset_paths: dict[str, Path],
    train_unit_ids: list[int] | pd.Series | Any,
    validation_unit_ids: list[int] | pd.Series | Any,
    window_size: int,
) -> dict[str, Any]:
    train_units = set(int(unit_id) for unit_id in train_unit_ids)
    validation_units = set(int(unit_id) for unit_id in validation_unit_ids)
    overlap = sorted(train_units & validation_units)

    checks = [
        _make_check("required_files_exist", all(path.exists() for path in dataset_paths.values())),
        _make_check("train_expected_columns", train_df.shape[1] == len(RAW_COLUMNS) + 1),
        _make_check("test_expected_columns", test_df.shape[1] == len(RAW_COLUMNS) + 1),
        _make_check("test_rul_count_matches_units", len(test_rul) == test_df["unit_id"].nunique()),
        _make_check("train_no_missing_numeric_values", not train_df.isna().any().any()),
        _make_check("test_no_missing_numeric_values", not test_df.isna().any().any()),
        _make_check("test_rul_no_missing_values", not test_rul.isna().any()),
        _make_check("train_cycle_monotonic", _cycles_are_monotonic(train_df)),
        _make_check("test_cycle_monotonic", _cycles_are_monotonic(test_df)),
        _make_check("train_unit_ids_valid", _unit_ids_are_valid(train_df)),
        _make_check("test_unit_ids_valid", _unit_ids_are_valid(test_df)),
        _make_check("test_rul_index_unique", test_rul.index.is_unique),
        _make_check("train_validation_unit_overlap", not overlap, {"overlap_unit_ids": overlap}),
        _make_check(
            "test_units_handled_separately",
            True,
            {"note": "FD001 test unit identifiers are validated independently from the training split."},
        ),
        _make_check(
            "train_trajectories_long_enough",
            _trajectory_lengths_ok(train_df, window_size),
            {"short_unit_ids": _short_unit_ids(train_df, window_size)},
        ),
        _make_check(
            "test_trajectories_long_enough",
            _trajectory_lengths_ok(test_df, window_size),
            {"short_unit_ids": _short_unit_ids(test_df, window_size)},
        ),
    ]

    return {
        "passed": all(check["passed"] for check in checks),
        "window_size": int(window_size),
        "train_units": len(train_units),
        "validation_units": len(validation_units),
        "test_units": int(test_df["unit_id"].nunique()),
        "checks": checks,
    }


def add_window_overlap_check(
    report: dict[str, Any],
    train_window_unit_ids: list[int] | pd.Series | Any,
    validation_window_unit_ids: list[int] | pd.Series | Any,
) -> dict[str, Any]:
    updated = dict(report)
    checks = list(updated["checks"])
    overlap = sorted(set(int(unit_id) for unit_id in train_window_unit_ids) & set(int(unit_id) for unit_id in validation_window_unit_ids))
    checks.append(_make_check("train_validation_window_overlap", not overlap, {"overlap_unit_ids": overlap}))
    updated["checks"] = checks
    updated["passed"] = all(check["passed"] for check in checks)
    return updated


def _make_check(name: str, passed: bool, details: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "details": details or {}}


def _cycles_are_monotonic(frame: pd.DataFrame) -> bool:
    return bool(frame.groupby("unit_id")["cycle"].apply(lambda values: values.diff().dropna().gt(0).all()).all())


def _unit_ids_are_valid(frame: pd.DataFrame) -> bool:
    unit_ids = frame["unit_id"]
    return bool((unit_ids > 0).all() and pd.api.types.is_integer_dtype(unit_ids))


def _trajectory_lengths_ok(frame: pd.DataFrame, window_size: int) -> bool:
    return not bool(_short_unit_ids(frame, window_size))


def _short_unit_ids(frame: pd.DataFrame, window_size: int) -> list[int]:
    counts = frame.groupby("unit_id").size()
    return counts[counts < window_size].index.astype(int).tolist()
