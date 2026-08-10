from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.train_model import train_and_compare_models
from src.visualization import (
    plot_actual_vs_predicted,
    plot_sale_price_distribution,
    save_figure,
)


@dataclass
class RegressionArtifacts:
    results_table: pd.DataFrame
    results: dict
    train_shape: tuple[int, int]
    test_shape: tuple[int, int]


def run_regression_workflow(X, y, output_dir: Path) -> RegressionArtifacts:
    """Train project baselines and persist the core visual artifacts."""
    results, X_train, X_test, y_train, y_test = train_and_compare_models(X, y)

    results_table = pd.DataFrame(
        {
            model_name: {
                "RMSE": values["rmse"],
                "MAE": values["mae"],
                "R2": values["r2"],
            }
            for model_name, values in results.items()
        }
    ).T.sort_values(by="RMSE")

    best_model_name = results_table.index[0]
    best_predictions = results[best_model_name]["predictions"]
    comparison_fig = plot_actual_vs_predicted(
        y_test,
        best_predictions,
        title=f"Actual vs predicted values - {best_model_name}",
    )
    save_figure(comparison_fig, output_dir / "actual_vs_predicted.png")

    return RegressionArtifacts(
        results_table=results_table,
        results=results,
        train_shape=X_train.shape,
        test_shape=X_test.shape,
    )


def generate_distribution_artifact(dataframe: pd.DataFrame, output_dir: Path) -> Path:
    """Create and save the target distribution chart."""
    distribution_fig = plot_sale_price_distribution(dataframe)
    return save_figure(distribution_fig, output_dir / "sale_price_distribution.png")
