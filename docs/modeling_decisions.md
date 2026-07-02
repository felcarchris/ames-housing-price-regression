# Modeling Decisions

## Target
The project predicts `SalePrice`, the house sale price provided by the Ames Housing dataset.

## Split strategy
The notebook uses a holdout train-test split with `random_state=42` for a reproducible first baseline.

## Preprocessing
- numeric columns use median imputation
- categorical columns use most-frequent imputation and one-hot encoding
- preprocessing is wrapped in a `ColumnTransformer` to avoid ad hoc notebook transformations

## Model choices
### LinearRegression
Used as an interpretable baseline that is fast to train and easy to explain.

### RandomForestRegressor
Used as a more flexible non-linear benchmark that can capture interactions without manual feature engineering.

## Metrics
- `RMSE` is the primary metric because large pricing errors matter more
- `MAE` is kept for a more intuitive error reading
- `R2` is used as a compact summary of explained variance

## Scope control
This first refactor intentionally avoids aggressive feature engineering. The goal is to turn the academic notebook into a reproducible baseline project before optimizing for leaderboard-style performance.

