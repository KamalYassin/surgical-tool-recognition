"""Temporal smoothing helpers for frame-level predictions."""

from __future__ import annotations

import numpy as np


def moving_average_smoothing(predictions: np.ndarray, window_size: int = 5) -> np.ndarray:
    """Apply centered moving-average smoothing to per-frame probabilities.

    Args:
        predictions: Array of shape ``[num_frames, num_classes]`` containing
            per-frame probabilities.
        window_size: Size of the centered temporal window. Must be positive.

    Returns:
        Smoothed probabilities with the same shape as the input.
    """

    predictions_array = np.asarray(predictions, dtype=np.float64)
    if predictions_array.ndim != 2:
        raise ValueError(
            "predictions must have shape [num_frames, num_classes], "
            f"got shape {predictions_array.shape}."
        )
    if window_size <= 0:
        raise ValueError(f"window_size must be positive, got {window_size}.")

    radius = window_size // 2
    num_frames = predictions_array.shape[0]
    smoothed = np.zeros_like(predictions_array, dtype=np.float64)

    for index in range(num_frames):
        start = max(0, index - radius)
        end = min(num_frames, index + radius + 1)
        smoothed[index] = predictions_array[start:end].mean(axis=0)

    return smoothed


def apply_threshold(probs: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Convert probabilities into binary multi-label predictions."""

    probabilities = np.asarray(probs, dtype=np.float64)
    if probabilities.ndim != 2:
        raise ValueError(
            "probs must have shape [num_frames, num_classes], "
            f"got shape {probabilities.shape}."
        )

    return (probabilities > threshold).astype(int)


def exponential_moving_average(predictions: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Apply exponential moving average smoothing to per-frame probabilities.

    Args:
        predictions: Array of shape ``[num_frames, num_classes]`` containing
            per-frame probabilities.
        alpha: EMA smoothing factor in the range ``(0, 1]``.

    Returns:
        Smoothed probabilities with the same shape as the input.
    """

    predictions_array = np.asarray(predictions, dtype=np.float64)
    if predictions_array.ndim != 2:
        raise ValueError(
            "predictions must have shape [num_frames, num_classes], "
            f"got shape {predictions_array.shape}."
        )
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must be in the range (0, 1], got {alpha}.")
    if predictions_array.shape[0] == 0:
        raise ValueError("predictions must contain at least one frame.")

    smoothed = np.zeros_like(predictions_array, dtype=np.float64)
    smoothed[0] = predictions_array[0]

    for index in range(1, predictions_array.shape[0]):
        smoothed[index] = alpha * predictions_array[index] + (1.0 - alpha) * smoothed[index - 1]

    return smoothed
