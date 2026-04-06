"""Display formatting helpers for the Streamlit UI."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from surgical_tool_recognition.ui.inference import probabilities_to_labels


def format_probabilities_dataframe(
    probabilities: Sequence[float],
    class_names: Sequence[str],
    threshold: float,
) -> pd.DataFrame:
    """Format class probabilities for display in a table."""

    rows = []
    for class_name, probability in zip(class_names, probabilities):
        rows.append(
            {
                "tool": class_name,
                "probability": float(probability),
                "predicted": float(probability) > threshold,
            }
        )
    dataframe = pd.DataFrame(rows)
    return dataframe.sort_values("probability", ascending=False).reset_index(drop=True)


def format_metrics_dataframe(metrics_by_method: Mapping[str, Mapping[str, float]]) -> pd.DataFrame:
    """Format metric dictionaries for display in a table."""

    rows = []
    for method_name, metrics in metrics_by_method.items():
        rows.append(
            {
                "method": method_name,
                "precision": float(metrics["precision"]),
                "recall": float(metrics["recall"]),
                "f1": float(metrics["f1"]),
            }
        )
    return pd.DataFrame(rows)


def format_prediction_rows(
    annotations: pd.DataFrame,
    baseline_predictions: np.ndarray,
    ema_predictions: np.ndarray,
    class_names: Sequence[str],
    threshold: float = 0.5,
    num_rows: int = 10,
) -> pd.DataFrame:
    """Format a small frame-level comparison table."""

    rows = []
    for index in range(min(num_rows, len(annotations))):
        filename = str(annotations.iloc[index]["filename"])
        baseline_labels = probabilities_to_labels(
            baseline_predictions[index],
            threshold=threshold,
            class_names=class_names,
        )
        ema_labels = probabilities_to_labels(
            ema_predictions[index],
            threshold=threshold,
            class_names=class_names,
        )
        rows.append(
            {
                "filename": filename,
                "baseline_tools": ", ".join(baseline_labels) if baseline_labels else "None",
                "ema_tools": ", ".join(ema_labels) if ema_labels else "None",
            }
        )
    return pd.DataFrame(rows)
