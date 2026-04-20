from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class WindowSet:
    X: np.ndarray
    y: np.ndarray
    unit_ids: np.ndarray
    end_cycles: np.ndarray


def create_rolling_windows(
    frame: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    window_size: int,
    stride: int = 1,
    only_last: bool = False,
) -> WindowSet:
    sequences: list[np.ndarray] = []
    labels: list[float] = []
    unit_ids: list[int] = []
    end_cycles: list[int] = []

    for unit_id, unit_frame in frame.groupby("unit_id"):
        unit_frame = unit_frame.sort_values("cycle")
        if len(unit_frame) < window_size:
            continue
        feature_matrix = unit_frame[feature_columns].to_numpy(dtype=np.float32)
        targets = unit_frame[target_column].to_numpy(dtype=np.float32)
        cycles = unit_frame["cycle"].to_numpy(dtype=np.int32)
        if only_last:
            start_positions = [len(unit_frame) - window_size]
        else:
            start_positions = range(0, len(unit_frame) - window_size + 1, stride)
        for start in start_positions:
            end = start + window_size
            end_index = end - 1
            sequences.append(feature_matrix[start:end])
            labels.append(float(targets[end_index]))
            unit_ids.append(int(unit_id))
            end_cycles.append(int(cycles[end_index]))

    if not sequences:
        return WindowSet(
            X=np.empty((0, window_size, len(feature_columns)), dtype=np.float32),
            y=np.empty((0,), dtype=np.float32),
            unit_ids=np.empty((0,), dtype=np.int32),
            end_cycles=np.empty((0,), dtype=np.int32),
        )

    return WindowSet(
        X=np.stack(sequences).astype(np.float32),
        y=np.asarray(labels, dtype=np.float32),
        unit_ids=np.asarray(unit_ids, dtype=np.int32),
        end_cycles=np.asarray(end_cycles, dtype=np.int32),
    )

