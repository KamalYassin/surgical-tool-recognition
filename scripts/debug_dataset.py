#!/usr/bin/env python3
"""Debug script for verifying CholecT45 dataset loading."""

from __future__ import annotations

import sys
from pathlib import Path

from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from surgical_tool_recognition.data.dataset import CholecT45ToolDataset
from surgical_tool_recognition.data.transforms import get_eval_transforms


def main() -> None:
    dataset_root = PROJECT_ROOT / "data" / "raw" / "CholecT45"
    dataset = CholecT45ToolDataset(
        root_dir=dataset_root,
        split="train",
        transform=get_eval_transforms(),
    )

    print(f"Dataset root: {dataset_root}")
    print(f"Dataset length: {len(dataset)}")
    print(f"Class names: {dataset.class_names}")

    image, labels, metadata = dataset[0]
    print(f"Sample image shape: {tuple(image.shape)}")
    print(f"Sample label shape: {tuple(labels.shape)}")
    print(f"Sample label tensor: {labels}")
    print(f"Sample metadata: {metadata}")

    dataloader = DataLoader(dataset, batch_size=4, shuffle=False)
    batch_images, batch_labels, batch_metadata = next(iter(dataloader))
    print(f"Batch image shape: {tuple(batch_images.shape)}")
    print(f"Batch label shape: {tuple(batch_labels.shape)}")
    print(f"Batch metadata keys: {list(batch_metadata.keys())}")


if __name__ == "__main__":
    main()
