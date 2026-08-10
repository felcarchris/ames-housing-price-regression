from __future__ import annotations

import json
from pathlib import Path
import textwrap


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "ames_housing_analysis.ipynb"


def markdown_cell(cell_id: str, source: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": [
            line + "\n"
            for line in textwrap.dedent(source).strip("\n").splitlines()
        ],
    }


def code_cell(cell_id: str, source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": [
            line + "\n"
            for line in textwrap.dedent(source).strip("\n").splitlines()
        ],
    }


cells = [
    markdown_cell(
        "intro",
        """
        # Ames Housing Price Regression

        Este notebook apresenta a versao profissionalizada do estudo academico original.
        O foco aqui nao e esgotar feature engineering, e sim produzir um baseline limpo,
        executavel e comunicavel para o problema de regressao de precos imobiliarios.
        """,
    ),
    markdown_cell(
        "setup-overview",
        """
        ## Setup do projeto

        O notebook assume a estrutura local do repositorio, usa `src/` para concentrar a
        logica reutilizavel e salva os graficos em `reports/figures/`.
        """,
    ),
    code_cell(
        "setup-code",
        """
        from pathlib import Path
        import sys

        PROJECT_ROOT = Path.cwd().resolve()
        if PROJECT_ROOT.name == "notebooks":
            PROJECT_ROOT = PROJECT_ROOT.parent

        if str(PROJECT_ROOT) not in sys.path:
            sys.path.append(str(PROJECT_ROOT))

        FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        PROJECT_ROOT
        """,
    ),
    code_cell(
        "imports",
        """
        import pandas as pd

        from src.data_loader import load_housing_data, split_features_target
        from src.workflow import generate_distribution_artifact, run_regression_workflow
        """,
    ),
    markdown_cell(
        "dataset-audit",
        """
        ## Carga e auditoria inicial

        O dataset e lido a partir de `data/raw/AmesHousing.csv`. Antes do treino,
        fazemos uma leitura resumida de dimensao, valores ausentes e estatisticas da
        variavel-alvo `SalePrice`.
        """,
    ),
    code_cell(
        "load-data",
        """
        data = load_housing_data(PROJECT_ROOT / "data" / "raw" / "AmesHousing.csv")

        summary = pd.DataFrame(
            {
                "rows": [data.shape[0]],
                "columns": [data.shape[1]],
                "missing_values": [int(data.isna().sum().sum())],
                "saleprice_mean": [data["SalePrice"].mean()],
                "saleprice_median": [data["SalePrice"].median()],
            }
        )

        display(summary.round(2))
        display(data.head())
        """,
    ),
    code_cell(
        "missing-summary",
        """
        missing_summary = (
            data.isna()
            .sum()
            .sort_values(ascending=False)
            .rename("missing_values")
            .to_frame()
        )
        missing_summary = missing_summary[missing_summary["missing_values"] > 0]

        distribution_path = generate_distribution_artifact(data, FIGURES_DIR)

        display(data["SalePrice"].describe().to_frame(name="SalePrice").round(2))
        display(missing_summary.head(15))
        distribution_path
        """,
    ),
    markdown_cell(
        "modeling",
        """
        ## Treinamento e comparacao

        O fluxo principal compara dois modelos:

        - `LinearRegression` como baseline interpretable
        - `RandomForestRegressor` como benchmark nao linear

        Ambos compartilham o mesmo preprocessamento com imputacao numerica e codificacao
        categorial por `OneHotEncoder`.
        """,
    ),
    code_cell(
        "run-workflow",
        """
        X, y = split_features_target(data)
        artifacts = run_regression_workflow(X, y, FIGURES_DIR)

        display(artifacts.results_table.round(3))
        print({"train_shape": artifacts.train_shape, "test_shape": artifacts.test_shape})
        """,
    ),
    code_cell(
        "interpret-results",
        """
        results_table = artifacts.results_table.copy()
        results_table["rank_by_rmse"] = range(1, len(results_table) + 1)
        display(results_table.round(3))
        """,
    ),
    markdown_cell(
        "closing",
        """
        ## Encerramento

        Esta refatoracao deixa o notebook como camada de apresentacao:

        - `src/` concentra treino, preprocessamento e visualizacao
        - `tests/` valida o fluxo principal
        - `reports/figures/` armazena os graficos gerados
        - `notebooks/original/` preserva a versao historica

        A proxima evolucao natural seria adicionar validacao cruzada e uma etapa controlada
        de feature engineering para reduzir o erro das baselines.
        """,
    ),
]


notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


NOTEBOOK_PATH.write_text(
    json.dumps(notebook, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
