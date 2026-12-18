"""Visualization utilities for anomaly detection experiments."""

from __future__ import annotations

from typing import Optional

import numpy as np
import json



def plot_anomaly_scores(scores: np.ndarray, threshold: Optional[float] = None, ax=None):
    """Plot sample-wise anomaly scores."""
    import matplotlib.pyplot as plt

    scores = np.asarray(scores)
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 3))

    ax.plot(scores, linewidth=1)
    ax.set_title("Anomaly scores")
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Score")

    if threshold is not None:
        ax.axhline(y=threshold, linestyle="--")

    return ax

def save_confusion_matrix(matrix,title="Confusion Matrix", output_path: str = "confusion_matrix.png") -> None:
    """Save a confusion matrix as an image."""

    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    disp = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Pure", "Impure"]

    )

    disp.plot(cmap = "viridis", values_format = "d")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi = 300)
    plt.close()

def save_prediction_results(
    file_paths,
    y_true,
    predictions,
    output_path="prediction_results.csv"
) -> None:
    """Save each tested spectrum and its prediction to a CSV."""

    import pandas as pd

    results = pd.DataFrame({
        "file": file_paths,
        "actual": np.where(y_true == -1, "Impure", "Pure"),
        "predicted": np.where(predictions == -1, "Impure", "Pure")
    })

    results.to_csv(output_path, index=False)

def save_metrics(metrics, output_path):
    """Save experimeine tevalaution metrics to a JSON file"""

    serilizable_metrics = {}

    for name, value in metrics.items():
        if isinstance(value, np.ndarray):
            serilizable_metrics[name] = value.tolist()
        elif isinstance(value, np.generic):
            serilizable_metrics[name] = value.item()
        else:
            serilizable_metrics[name] = value
    with open(output_path, "w", encoding = "utf-8") as file:
        json.dump(serilizable_metrics, file, indent = 4)

def save_xgboost_feature_importance(model, output_path, top_n=20):
    """Save a plot of the most importatn XGBoost features"""
    import matplotlib.pyplot as plt
    from xgboost import plot_importance

    fig, ax = plt.subplots(figsize = (9, 7))

    plot_importance(
        model, ax = ax, 
        importancee_type = "gain", 
        max_num_features = top_n,
        show_values = False
    )

    ax.set_title("XGBoost Feature Importance")
    fig.tight_layout()
    fig.savefig(output_path, dpi = 300)
    plt.close(fig)