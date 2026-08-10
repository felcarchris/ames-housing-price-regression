from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns


def plot_sale_price_distribution(dataframe):
    """Plot the target distribution for quick exploratory inspection."""
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(dataframe["SalePrice"], kde=True, ax=ax)
    ax.set_title("SalePrice distribution")
    ax.set_xlabel("SalePrice")
    return fig


def plot_actual_vs_predicted(y_true, y_pred, title: str):
    """Plot actual vs predicted values for a regression model."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, alpha=0.6)
    ax.set_title(title)
    ax.set_xlabel("Actual sale price")
    ax.set_ylabel("Predicted sale price")
    return fig


def save_figure(fig, output_path: str | Path):
    """Persist a matplotlib figure to disk."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
