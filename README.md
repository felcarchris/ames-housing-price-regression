# Ames Housing Price Regression

## Overview
This project refactors an academic notebook into a reproducible portfolio repository focused on house price regression with the Ames Housing dataset.

## Highlights
- academic notebook rebuilt into a cleaner portfolio structure
- reproducible local workflow without Google Colab or interactive `kaggle.json` upload
- baseline comparison between `LinearRegression` and `RandomForestRegressor`
- modular preprocessing and evaluation code in `src/`
- cleaned notebook for exploration and result communication

## Quick navigation
- main notebook: [notebooks/ames_housing_analysis.ipynb](notebooks/ames_housing_analysis.ipynb)
- original notebook snapshot: [notebooks/original/analise_meg_colab_original.ipynb](notebooks/original/analise_meg_colab_original.ipynb)
- project explanation: [docs/project_explanation.md](docs/project_explanation.md)
- modeling decisions: [docs/modeling_decisions.md](docs/modeling_decisions.md)

## Problem
Estimate `SalePrice` from structural and contextual housing features in the Ames Housing dataset.

## Objective
Build a regression workflow that is easy to run locally, compare a simple linear baseline against a tree-based model, and document the tradeoffs clearly.

## Dataset
Source used by the original notebook:

- Kaggle dataset: `prevek18/ames-housing-dataset`

This repository does not include the dataset file by default. Place `AmesHousing.csv` in `data/raw/` before running the notebook.

Expected file:

```text
data/raw/AmesHousing.csv
```

## Technologies
- Python
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- Jupyter Notebook

## Project structure
```text
ames-housing-price-regression/
|-- README.md
|-- requirements.txt
|-- .gitignore
|-- data/
|   |-- raw/
|   |   `-- .gitkeep
|   `-- processed/
|       `-- .gitkeep
|-- notebooks/
|   |-- original/
|   |   `-- analise_meg_colab_original.ipynb
|   `-- ames_housing_analysis.ipynb
|-- src/
|   |-- __init__.py
|   |-- data_loader.py
|   |-- preprocessing.py
|   |-- train_model.py
|   `-- visualization.py
|-- reports/
|   `-- figures/
|       `-- .gitkeep
`-- docs/
    |-- project_explanation.md
    `-- modeling_decisions.md
```

## Methodology
1. load `AmesHousing.csv`
2. inspect data shape, target distribution and missing values
3. split train and test sets
4. preprocess numeric and categorical features with a `ColumnTransformer`
5. train `LinearRegression` and `RandomForestRegressor`
6. compare models with `RMSE`, `MAE` and `R2`
7. visualize actual vs predicted values for the selected model

## Models
- `LinearRegression`
- `RandomForestRegressor`

## Metrics
- `RMSE`: penalizes larger prediction errors
- `MAE`: average absolute prediction error
- `R2`: proportion of variance explained by the model

## How to run locally
1. Clone the repository:

```bash
git clone <repo-url>
cd ames-housing-price-regression
```

2. Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Download the dataset manually from Kaggle and place `AmesHousing.csv` in `data/raw/`.

5. Execute the notebook:

```bash
python scripts/validate_notebook.py notebooks/ames_housing_analysis.ipynb
```

If you prefer an interactive workflow, open `notebooks/ames_housing_analysis.ipynb` in VS Code or any Jupyter frontend already installed on your machine.

## Tests and validation

```bash
pytest
python scripts/validate_notebook.py notebooks/ames_housing_analysis.ipynb
```

## Current limitations
- dataset distribution is managed manually unless a scripted download step is added later
- feature engineering is intentionally modest in this first refactor
- the notebook compares only two baseline models
- no automated test suite has been added yet

## Suggested commit sequence
- `chore: scaffold ames housing portfolio project`
- `docs: add project overview and dataset instructions`
- `feat: add reusable preprocessing and training modules`
- `refactor: rebuild original notebook into local workflow`
- `docs: document modeling decisions and limitations`

## Author
Christian Felcar

Backend-focused developer interested in SQL, databases, APIs, automations, data pipelines, cloud architecture and Machine Learning.
