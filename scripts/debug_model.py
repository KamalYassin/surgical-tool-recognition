#!/usr/bin/env python3
"""Smoke test for the baseline tool classifier."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from surgical_tool_recognition.constants import IMAGE_SIZE, NUM_CLASSES
from surgical_tool_recognition.data.dataset import CholecT45ToolDataset
from surgical_tool_recognition.data.transforms import get_eval_transforms
from surgical_tool_recognition.models import build_resnet50_tool_classifier


def main() -> None:
    try:
        model = build_resnet50_tool_classifier(num_classes=NUM_CLASSES, pretrained=True, dropout=0.0)
        print("Loaded model with ImageNet pretrained weights.")
    except (PermissionError, OSError) as error:
        print(
            "Could not load pretrained weights in this environment; "
            f"falling back to randomly initialized weights. Reason: {error}"
        )
        model = build_resnet50_tool_classifier(num_classes=NUM_CLASSES, pretrained=False, dropout=0.0)

    model.eval()

    dummy_inputs = torch.randn(4, 3, IMAGE_SIZE, IMAGE_SIZE)
    with torch.no_grad():
        dummy_logits = model(dummy_inputs)

    print(f"Dummy input shape: {dummy_inputs.shape}")
    print(f"Dummy output shape: {dummy_logits.shape}")

    dataset = CholecT45ToolDataset(
        root_dir=PROJECT_ROOT / "data" / "raw" / "CholecT45",
        split="train",
        transform=get_eval_transforms(),
    )
    dataloader = DataLoader(dataset, batch_size=4, shuffle=False)
    images, labels, _metadata = next(iter(dataloader))

    with torch.no_grad():
        logits = model(images)

    print(f"Real batch image shape: {images.shape}")
    print(f"Real batch label shape: {labels.shape}")
    print(f"Real batch logits shape: {logits.shape}")

    if logits.shape[0] != labels.shape[0] or logits.shape[1] != labels.shape[1]:
        raise RuntimeError(
            "Model output shape is not compatible with dataset labels: "
            f"logits={tuple(logits.shape)}, labels={tuple(labels.shape)}"
        )

    print("Smoke test passed: dataset batch and model output are shape-compatible.")


if __name__ == "__main__":
    main()
