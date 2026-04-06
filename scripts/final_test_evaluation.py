#!/usr/bin/env python3
"""Final fixed-configuration evaluation on the CholecT45 test split."""

from __future__ import annotations

import json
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
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "metrics" / "final_test_results.json"

BATCH_SIZE = 8
NUM_WORKERS = 0

BASELINE_THRESHOLD = 0.5
MOVING_AVERAGE_WINDOW_SIZE = 3
MOVING_AVERAGE_THRESHOLD = 0.4
EMA_ALPHA = 0.8
EMA_THRESHOLD = 0.5


@torch.no_grad()
def run_inference(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Run model inference and collect probabilities and labels."""

    model.eval()
    all_probabilities: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    for images, labels, _metadata in dataloader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probabilities = torch.sigmoid(logits).cpu().numpy()

        all_probabilities.append(probabilities)
        all_labels.append(labels.numpy().astype(int))

    if not all_probabilities:
        raise ValueError("Test dataloader is empty.")

    return np.concatenate(all_probabilities, axis=0), np.concatenate(all_labels, axis=0)


def build_test_dataloader() -> tuple[DataLoader, list[str]]:
    """Build the test dataloader in ascending filename order."""

    annotations_path = DATASET_ROOT / "test" / "_classes.csv"
    annotations = pd.read_csv(annotations_path).sort_values("filename").reset_index(drop=True)

    dataset = CholecT45ToolDataset(
        root_dir=DATASET_ROOT,
        split="test",
        transform=get_eval_transforms(),
    )
    dataset.annotations = annotations

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )
    return dataloader, annotations["filename"].tolist()


def main() -> None:
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataloader, filenames = build_test_dataloader()

    model = build_resnet50_tool_classifier(
        num_classes=NUM_CLASSES,
        pretrained=False,
        dropout=0.0,
    ).to(device)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    probabilities, labels = run_inference(model=model, dataloader=dataloader, device=device)

    baseline_predictions = apply_threshold(probabilities, threshold=BASELINE_THRESHOLD)
    baseline_metrics = compute_multilabel_metrics(labels, baseline_predictions)

    moving_average_probabilities = moving_average_smoothing(
        probabilities,
        window_size=MOVING_AVERAGE_WINDOW_SIZE,
    )
    moving_average_predictions = apply_threshold(
        moving_average_probabilities,
        threshold=MOVING_AVERAGE_THRESHOLD,
    )
    moving_average_metrics = compute_multilabel_metrics(labels, moving_average_predictions)

    ema_probabilities = exponential_moving_average(
        probabilities,
        alpha=EMA_ALPHA,
    )
    ema_predictions = apply_threshold(
        ema_probabilities,
        threshold=EMA_THRESHOLD,
    )
    ema_metrics = compute_multilabel_metrics(labels, ema_predictions)

    results = {
        "baseline": {
            "threshold": BASELINE_THRESHOLD,
            "precision": baseline_metrics["precision"],
            "recall": baseline_metrics["recall"],
            "f1": baseline_metrics["f1"],
        },
        "moving_average": {
            "window_size": MOVING_AVERAGE_WINDOW_SIZE,
            "threshold": MOVING_AVERAGE_THRESHOLD,
            "precision": moving_average_metrics["precision"],
            "recall": moving_average_metrics["recall"],
            "f1": moving_average_metrics["f1"],
        },
        "ema": {
            "alpha": EMA_ALPHA,
            "threshold": EMA_THRESHOLD,
            "precision": ema_metrics["precision"],
            "recall": ema_metrics["recall"],
            "f1": ema_metrics["f1"],
        },
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("Final Test Results")
    print()
    print(f"Device: {device}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"Test samples: {len(filenames)}")
    if filenames:
        print(f"First filename: {filenames[0]}")
        print(f"Last filename: {filenames[-1]}")
    print()
    print("Baseline:")
    print(f"threshold={BASELINE_THRESHOLD}")
    print(f"precision={baseline_metrics['precision']:.4f}")
    print(f"recall={baseline_metrics['recall']:.4f}")
    print(f"f1={baseline_metrics['f1']:.4f}")
    print()
    print("Moving Average:")
    print(f"window_size={MOVING_AVERAGE_WINDOW_SIZE}")
    print(f"threshold={MOVING_AVERAGE_THRESHOLD}")
    print(f"precision={moving_average_metrics['precision']:.4f}")
    print(f"recall={moving_average_metrics['recall']:.4f}")
    print(f"f1={moving_average_metrics['f1']:.4f}")
    print()
    print("EMA:")
    print(f"alpha={EMA_ALPHA}")
    print(f"threshold={EMA_THRESHOLD}")
    print(f"precision={ema_metrics['precision']:.4f}")
    print(f"recall={ema_metrics['recall']:.4f}")
    print(f"f1={ema_metrics['f1']:.4f}")
    print()
    print(f"Saved final results to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
