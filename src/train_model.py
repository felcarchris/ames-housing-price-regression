from __future__ import annotations

import math

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor


def build_models():
    """Return the initial portfolio baselines for comparison."""
    return {
        "LinearRegression": LinearRegression(),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
        ),
    }


def evaluate_regressor(model, X_train, X_test, y_train, y_test):
    """Fit a model and return predictions and regression metrics."""
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    return {
        "rmse": math.sqrt(mse),
        "mae": mean_absolute_error(y_test, predictions),
        "r2": r2_score(y_test, predictions),
        "predictions": predictions,
    }


def train_and_compare_models(X, y, test_size: float = 0.2, random_state: int = 42):
    """Train baseline regressors behind a shared preprocessing step."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    preprocessor = build_preprocessor(X)
    results = {}

    for model_name, estimator in build_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )
        metrics = evaluate_regressor(pipeline, X_train, X_test, y_train, y_test)
        results[model_name] = {
            "pipeline": pipeline,
            "rmse": metrics["rmse"],
            "mae": metrics["mae"],
            "r2": metrics["r2"],
            "predictions": metrics["predictions"],
        }

    return results, X_train, X_test, y_train, y_test

