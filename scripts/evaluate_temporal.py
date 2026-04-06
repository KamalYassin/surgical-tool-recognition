#!/usr/bin/env python3
"""Evaluate raw versus temporally smoothed predictions on the validation split."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from surgical_tool_recognition.constants import NUM_CLASSES
from surgical_tool_recognition.data.dataset import CholecT45ToolDataset
from surgical_tool_recognition.data.transforms import get_eval_transforms
from surgical_tool_recognition.evaluation import compute_multilabel_metrics
from surgical_tool_recognition.models import build_resnet50_tool_classifier
from surgical_tool_recognition.postprocessing import (
    apply_threshold,
    exponential_moving_average,
    moving_average_smoothing,
)


CHECKPOINT_PATH = PROJECT_ROOT / "outputs" / "models" / "baseline_best.pt"
DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "CholecT45"
BATCH_SIZE = 8
NUM_WORKERS = 0
WINDOW_SIZES = [3, 5, 7]
THRESHOLDS = [0.3, 0.4, 0.5]
EMA_ALPHAS = [0.2, 0.4, 0.6, 0.8]
BASELINE_THRESHOLD = 0.5


@torch.no_grad()
def run_inference(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference and collect probabilities and ground-truth labels."""

    model.eval()
    all_probabilities: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    for images, labels, _metadata in dataloader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probabilities = torch.sigmoid(logits).cpu().numpy()

        all_probabilities.append(probabilities)
        all_labels.append(labels.numpy())

    if not all_probabilities:
        raise ValueError("Validation dataloader is empty.")

    return np.concatenate(all_probabilities, axis=0), np.concatenate(all_labels, axis=0)


def main() -> None:
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    annotations_path = DATASET_ROOT / "valid" / "_classes.csv"
    annotations = pd.read_csv(annotations_path).sort_values("filename").reset_index(drop=True)
    sorted_filenames = annotations["filename"].tolist()

    dataset = CholecT45ToolDataset(
        root_dir=DATASET_ROOT,
        split="valid",
        transform=get_eval_transforms(),
    )
    dataset.annotations = annotations

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    model = build_resnet50_tool_classifier(
        num_classes=NUM_CLASSES,
        pretrained=False,
        dropout=0.0,
    ).to(device)

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    probabilities, labels = run_inference(model=model, dataloader=dataloader, device=device)

    baseline_predictions = apply_threshold(probabilities, threshold=BASELINE_THRESHOLD)
    baseline_metrics = compute_multilabel_metrics(y_true=labels, y_pred=baseline_predictions)

    moving_average_results: list[dict[str, float]] = []
    for window_size in WINDOW_SIZES:
        smoothed_probabilities = moving_average_smoothing(probabilities, window_size=window_size)
        for threshold in THRESHOLDS:
            smoothed_predictions = apply_threshold(smoothed_probabilities, threshold=threshold)
            metrics = compute_multilabel_metrics(y_true=labels, y_pred=smoothed_predictions)
            moving_average_results.append(
                {
                    "window_size": float(window_size),
                    "threshold": float(threshold),
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1"],
                }
            )

    best_moving_average_result = max(moving_average_results, key=lambda item: item["f1"])

    ema_results: list[dict[str, float]] = []
    for alpha in EMA_ALPHAS:
        ema_probabilities = exponential_moving_average(probabilities, alpha=alpha)
        for threshold in THRESHOLDS:
            ema_predictions = apply_threshold(ema_probabilities, threshold=threshold)
            metrics = compute_multilabel_metrics(y_true=labels, y_pred=ema_predictions)
            ema_results.append(
                {
                    "alpha": float(alpha),
                    "threshold": float(threshold),
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1"],
                }
            )

    best_ema_result = max(ema_results, key=lambda item: item["f1"])

    print(f"Device: {device}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"Validation samples: {len(dataset)}")
    print(f"Validation annotations: {annotations_path}")
    print(f"Frame order: ascending filename order")
    if sorted_filenames:
        print(f"First filename: {sorted_filenames[0]}")
        print(f"Last filename: {sorted_filenames[-1]}")
    print()
    print("Baseline:")
    print(f"precision={baseline_metrics['precision']:.4f}")
    print(f"recall={baseline_metrics['recall']:.4f}")
    print(f"f1={baseline_metrics['f1']:.4f}")
    print()
    print("Moving Average Grid Search:")
    print(f"{'window':>8} {'threshold':>10} {'precision':>10} {'recall':>10} {'f1':>10}")
    for result in moving_average_results:
        print(
            f"{int(result['window_size']):>8} "
            f"{result['threshold']:>10.1f} "
            f"{result['precision']:>10.4f} "
            f"{result['recall']:>10.4f} "
            f"{result['f1']:>10.4f}"
        )
    print()
    print("Best Moving Average Configuration:")
    print(f"window_size={int(best_moving_average_result['window_size'])}")
    print(f"threshold={best_moving_average_result['threshold']:.1f}")
    print(f"precision={best_moving_average_result['precision']:.4f}")
    print(f"recall={best_moving_average_result['recall']:.4f}")
    print(f"f1={best_moving_average_result['f1']:.4f}")
    print()
    print("EMA Grid Search:")
    print(f"{'alpha':>8} {'threshold':>10} {'precision':>10} {'recall':>10} {'f1':>10}")
    for result in ema_results:
        print(
            f"{result['alpha']:>8.1f} "
            f"{result['threshold']:>10.1f} "
            f"{result['precision']:>10.4f} "
            f"{result['recall']:>10.4f} "
            f"{result['f1']:>10.4f}"
        )
    print()
    print("Best EMA Configuration:")
    print(f"alpha={best_ema_result['alpha']:.1f}")
    print(f"threshold={best_ema_result['threshold']:.1f}")
    print(f"precision={best_ema_result['precision']:.4f}")
    print(f"recall={best_ema_result['recall']:.4f}")
    print(f"f1={best_ema_result['f1']:.4f}")


if __name__ == "__main__":
    main()
