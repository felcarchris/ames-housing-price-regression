from pathlib import Path

from src.data_loader import load_housing_data, split_features_target
from src.workflow import generate_distribution_artifact, run_regression_workflow


def test_run_regression_workflow_returns_ranked_metrics(tmp_path: Path) -> None:
    dataframe = load_housing_data()
    X, y = split_features_target(dataframe)

    artifacts = run_regression_workflow(X, y, tmp_path)

    assert list(artifacts.results_table.columns) == ["RMSE", "MAE", "R2"]
    assert artifacts.results_table.iloc[0]["RMSE"] <= artifacts.results_table.iloc[-1]["RMSE"]
    assert "LinearRegression" in artifacts.results
    assert "RandomForestRegressor" in artifacts.results
    assert (tmp_path / "actual_vs_predicted.png").exists()


def test_generate_distribution_artifact_saves_target_chart(tmp_path: Path) -> None:
    dataframe = load_housing_data()

    output_path = generate_distribution_artifact(dataframe, tmp_path)

    assert output_path.exists()
    assert output_path.name == "sale_price_distribution.png"
