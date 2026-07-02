from pathlib import Path

import pandas as pd


DEFAULT_DATA_PATH = Path("data/raw/AmesHousing.csv")


def load_housing_data(csv_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the Ames Housing dataset from the expected project path."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Place AmesHousing.csv in data/raw/."
        )
    return pd.read_csv(path)


def split_features_target(dataframe: pd.DataFrame, target: str = "SalePrice"):
    """Return feature matrix and target vector for the configured target column."""
    if target not in dataframe.columns:
        raise KeyError(f"Target column '{target}' was not found in the dataset.")
    X = dataframe.drop(columns=[target])
    y = dataframe[target].copy()
    return X, y

