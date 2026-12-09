from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np

from src.train import load_params

METRICS = ["f1", "roc_auc", "recall", "precision"]
LABELS = ["F1", "ROC-AUC", "Recall", "Precision"]
DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}


def main():
    params = load_params()
    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    runs = mlflow.search_runs(
        experiment_names=[params["mlflow"]["experiment"]],
        order_by=["attributes.start_time DESC"],
        max_results=len(params["models"]),
    )
    if runs.empty:
        print("No runs found. Run: python src/train.py")
        return

    runs = runs.sort_values("params.model_type")
    names = [
        DISPLAY_NAMES.get(n, n.replace("_", " ").title())
        for n in runs["params.model_type"]
    ]

    x = np.arange(len(METRICS))
    width = 0.8 / len(runs)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for i, (_, run) in enumerate(runs.iterrows()):
        values = [run[f"metrics.{m}"] for m in METRICS]
        positions = x + i * width - 0.4 + width / 2
        bars = ax.bar(positions, values, width, label=names[i])
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)

    ax.set_xticks(x)
    ax.set_xticklabels(LABELS)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score on 20% held-out test set")
    ax.set_title("Churn models compared (tracked in MLflow)")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=len(runs),
        frameon=False,
    )
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    out = Path("docs")
    out.mkdir(exist_ok=True)
    fig.savefig(out / "model-comparison.png", dpi=150, bbox_inches="tight")
    print(f"Saved {out / 'model-comparison.png'}")


if __name__ == "__main__":
    main()