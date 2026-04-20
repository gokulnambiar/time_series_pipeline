from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.data_loader import (
    attach_test_rul,
    attach_train_rul,
    ensure_fd001_available,
    filter_by_units,
    load_fd001_data,
    split_train_validation_units,
)
from src.data_validation import add_window_overlap_check, build_validation_report
from src.evaluation import build_prediction_frame, select_best_model, summarize_error_by_band, summarize_metrics
from src.experiment_tracking import (
    create_experiment_paths,
    save_dataframe,
    save_json,
    save_pickle,
    save_yaml,
)
from src.feature_engineering import summarize_windows
from src.models_tree import compute_feature_importance
from src.preprocessing import apply_scaler, build_scaler_summary, fit_scaler, select_sensors
from src.training import predict_model, train_models
from src.visualization import (
    plot_cnn_history,
    plot_error_by_band,
    plot_feature_importance,
    plot_model_comparison,
    plot_predicted_vs_actual,
    plot_residual_distribution,
)
from src.windowing import create_rolling_windows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the FD001 remaining useful life pipeline.")
    parser.add_argument("--config", default="configs/fd001.yaml")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    _set_random_seed(config.random_seed)
    experiment_paths = create_experiment_paths(config.project_root, config.outputs.base_dir, config.subset)
    save_yaml(config.to_dict(), experiment_paths.artifacts_dir / "config_snapshot.yaml")

    data_dir = config.project_root / config.data.base_dir
    dataset_paths = ensure_fd001_available(
        data_dir=data_dir,
        subset=config.subset,
        download_urls=config.data.download_urls,
        required_files=config.data.required_files,
    )

    train_df, test_df, test_rul = load_fd001_data(data_dir, config.subset)
    train_df = attach_train_rul(train_df, config.rul_cap)
    test_df = attach_test_rul(test_df, test_rul, config.rul_cap)

    train_unit_ids, validation_unit_ids = split_train_validation_units(
        train_df, config.validation_split_ratio, config.random_seed
    )
    train_split_df = filter_by_units(train_df, train_unit_ids)
    validation_split_df = filter_by_units(train_df, validation_unit_ids)

    validation_report = build_validation_report(
        train_df=train_df,
        test_df=test_df,
        test_rul=test_rul,
        dataset_paths=dataset_paths,
        train_unit_ids=train_unit_ids.tolist(),
        validation_unit_ids=validation_unit_ids.tolist(),
        window_size=config.window_size,
    )

    sensor_selection = select_sensors(
        train_df=train_split_df,
        target_column="rul",
        variance_threshold=config.sensor_selection.variance_threshold,
        correlation_top_k=config.sensor_selection.correlation_top_k,
        include_operational_settings=config.sensor_selection.include_operational_settings,
    )
    feature_columns = sensor_selection.feature_columns
    scaler = fit_scaler(train_split_df, feature_columns)

    scaled_train_df = apply_scaler(train_df, feature_columns, scaler)
    scaled_test_df = apply_scaler(test_df, feature_columns, scaler)
    scaled_train_split_df = filter_by_units(scaled_train_df, train_unit_ids)
    scaled_validation_split_df = filter_by_units(scaled_train_df, validation_unit_ids)

    train_windows = create_rolling_windows(
        frame=scaled_train_split_df,
        feature_columns=feature_columns,
        target_column="rul",
        window_size=config.window_size,
        stride=config.window_stride,
        only_last=False,
    )
    validation_windows = create_rolling_windows(
        frame=scaled_validation_split_df,
        feature_columns=feature_columns,
        target_column="rul",
        window_size=config.window_size,
        stride=config.window_stride,
        only_last=False,
    )
    test_windows = create_rolling_windows(
        frame=scaled_test_df,
        feature_columns=feature_columns,
        target_column="rul",
        window_size=config.window_size,
        stride=config.window_stride,
        only_last=True,
    )

    validation_report = add_window_overlap_check(
        validation_report,
        train_window_unit_ids=train_windows.unit_ids.tolist(),
        validation_window_unit_ids=validation_windows.unit_ids.tolist(),
    )
    save_json(validation_report, experiment_paths.metrics_dir / "validation_checks.json")
    if not validation_report["passed"]:
        raise ValueError("Validation checks failed. Inspect outputs/experiments/.../metrics/validation_checks.json.")

    train_tree_X, tree_feature_names = summarize_windows(train_windows.X, feature_columns)
    validation_tree_X, _ = summarize_windows(validation_windows.X, feature_columns)
    test_tree_X, _ = summarize_windows(test_windows.X, feature_columns)

    trained_models, skipped_models = train_models(
        train_tree_X=train_tree_X,
        train_y=train_windows.y,
        validation_tree_X=validation_tree_X,
        validation_y=validation_windows.y,
        train_sequence_X=train_windows.X,
        train_sequence_y=train_windows.y,
        validation_sequence_X=validation_windows.X,
        selected_models=config.selected_models,
        model_parameters=config.models,
        random_seed=config.random_seed,
    )
    if not trained_models:
        raise RuntimeError("No models were trained successfully. Check dependencies and configuration.")

    prediction_frames: list[pd.DataFrame] = []
    model_types = {name: artifact.model_type for name, artifact in trained_models.items()}

    for model_name, artifact in trained_models.items():
        validation_predictions = predict_model(
            artifact=artifact,
            tree_features=validation_tree_X,
            sequence_features=validation_windows.X,
            batch_size=int(config.models.get("cnn", {}).get("batch_size", 128)),
        )
        test_predictions = predict_model(
            artifact=artifact,
            tree_features=test_tree_X,
            sequence_features=test_windows.X,
            batch_size=int(config.models.get("cnn", {}).get("batch_size", 128)),
        )

        model_validation_frame = build_prediction_frame(
            model_name=model_name,
            backend=artifact.backend,
            split_name="validation",
            unit_ids=validation_windows.unit_ids,
            end_cycles=validation_windows.end_cycles,
            targets=validation_windows.y,
            predictions=validation_predictions,
            rul_bands=config.evaluation.rul_bands,
        )
        model_test_frame = build_prediction_frame(
            model_name=model_name,
            backend=artifact.backend,
            split_name="test",
            unit_ids=test_windows.unit_ids,
            end_cycles=test_windows.end_cycles,
            targets=test_windows.y,
            predictions=test_predictions,
            rul_bands=config.evaluation.rul_bands,
        )
        combined = pd.concat([model_validation_frame, model_test_frame], ignore_index=True)
        prediction_frames.append(combined)
        save_dataframe(combined, experiment_paths.predictions_dir / f"{model_name}_predictions.csv")
        if artifact.history is not None:
            save_dataframe(artifact.history, experiment_paths.metrics_dir / f"{model_name}_history.csv")
            plot_cnn_history(artifact.history, str(experiment_paths.figures_dir / f"{model_name}_history.png"))

    combined_predictions = pd.concat(prediction_frames, ignore_index=True)
    metrics = summarize_metrics(combined_predictions, model_types)
    error_by_band = summarize_error_by_band(combined_predictions)

    save_dataframe(metrics, experiment_paths.metrics_dir / "model_comparison.csv")
    save_dataframe(error_by_band, experiment_paths.metrics_dir / "error_by_rul_band.csv")
    save_dataframe(combined_predictions, experiment_paths.predictions_dir / "all_predictions.csv")
    save_json(skipped_models, experiment_paths.metrics_dir / "skipped_models.json")
    save_json(
        {
            "selected_sensors": sensor_selection.selected_sensors,
            "removed_low_variance": sensor_selection.removed_low_variance,
            "correlation_ranking": sensor_selection.correlation_ranking,
            "feature_columns": feature_columns,
        },
        experiment_paths.artifacts_dir / "selected_sensors.json",
    )
    save_dataframe(
        pd.DataFrame(sensor_selection.correlation_ranking),
        experiment_paths.metrics_dir / "sensor_ranking.csv",
    )
    save_json(build_scaler_summary(feature_columns, scaler), experiment_paths.artifacts_dir / "scaler_summary.json")
    save_pickle(scaler, experiment_paths.artifacts_dir / "feature_scaler.pkl")
    save_json(
        {
            "train_units": train_unit_ids.tolist(),
            "validation_units": validation_unit_ids.tolist(),
            "test_units": sorted(test_df["unit_id"].unique().tolist()),
        },
        experiment_paths.artifacts_dir / "split_summary.json",
    )

    best_model = select_best_model(metrics, split_name="validation")
    tree_model_names = [name for name, artifact in trained_models.items() if artifact.model_type == "tree"]
    best_tree_model = select_best_model(metrics, split_name="validation", allowed_models=tree_model_names) if tree_model_names else None

    plot_model_comparison(metrics, str(experiment_paths.figures_dir / "model_comparison.png"))
    best_model_test_predictions = combined_predictions[
        (combined_predictions["model"] == best_model) & (combined_predictions["split"] == "test")
    ]
    plot_predicted_vs_actual(
        best_model_test_predictions,
        str(experiment_paths.figures_dir / "predicted_vs_actual.png"),
        f"{best_model} predicted vs actual RUL",
    )
    plot_residual_distribution(
        best_model_test_predictions,
        str(experiment_paths.figures_dir / "residual_distribution.png"),
        f"{best_model} residual distribution",
    )
    plot_error_by_band(
        error_by_band[(error_by_band["model"] == best_model) & (error_by_band["split"] == "test")],
        str(experiment_paths.figures_dir / "error_by_rul_band.png"),
        f"{best_model} error by RUL band",
    )

    if best_tree_model is not None:
        best_tree_artifact = trained_models[best_tree_model]
        feature_importance = compute_feature_importance(
            estimator=best_tree_artifact.estimator,
            feature_matrix=validation_tree_X,
            targets=validation_windows.y,
            feature_names=tree_feature_names,
            random_seed=config.random_seed,
        )
        save_dataframe(feature_importance, experiment_paths.metrics_dir / "feature_importance.csv")
        plot_feature_importance(
            feature_importance,
            str(experiment_paths.figures_dir / "feature_importance.png"),
            f"{best_tree_model} feature importance",
        )

    save_json(
        {
            "best_validation_model": best_model,
            "best_validation_tree_model": best_tree_model,
            "run_dir": str(experiment_paths.run_dir),
        },
        experiment_paths.metrics_dir / "run_summary.json",
    )

    print(f"Run directory: {experiment_paths.run_dir}")
    print(metrics.to_string(index=False))


def _set_random_seed(random_seed: int) -> None:
    random.seed(random_seed)
    np.random.seed(random_seed)


if __name__ == "__main__":
    main()
