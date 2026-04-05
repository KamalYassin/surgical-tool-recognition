#!/usr/bin/env python3
"""Train a minimal baseline model for laparoscopic tool recognition."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from surgical_tool_recognition.constants import NUM_CLASSES
from surgical_tool_recognition.data.dataset import CholecT45ToolDataset
from surgical_tool_recognition.data.transforms import get_eval_transforms, get_train_transforms
from surgical_tool_recognition.models import build_resnet50_tool_classifier
from surgical_tool_recognition.training import MultiLabelTrainer


USE_SUBSET = False
TRAIN_SUBSET_SIZE = 200
VALID_SUBSET_SIZE = 50
BATCH_SIZE = 8
LEARNING_RATE = 1e-4
NUM_EPOCHS = 10
NUM_WORKERS = 0


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducible debugging runs."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    set_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset_root = PROJECT_ROOT / "data" / "raw" / "CholecT45"
    checkpoint_path = PROJECT_ROOT / "outputs" / "models" / "baseline_best.pt"
    history_path = PROJECT_ROOT / "outputs" / "metrics" / "baseline_history.json"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.parent.mkdir(parents=True, exist_ok=True)

    train_dataset = CholecT45ToolDataset(
        root_dir=dataset_root,
        split="train",
        transform=get_train_transforms(),
    )
    val_dataset = CholecT45ToolDataset(
        root_dir=dataset_root,
        split="valid",
        transform=get_eval_transforms(),
    )

    if USE_SUBSET:
        train_data = Subset(train_dataset, range(min(TRAIN_SUBSET_SIZE, len(train_dataset))))
        val_data = Subset(val_dataset, range(min(VALID_SUBSET_SIZE, len(val_dataset))))
    else:
        train_data = train_dataset
        val_data = val_dataset

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    model = build_resnet50_tool_classifier(
        num_classes=NUM_CLASSES,
        pretrained=True,
        dropout=0.0,
    ).to(device)
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.BCEWithLogitsLoss()
    trainer = MultiLabelTrainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
    )

    print(f"Device: {device}")
    print(f"Dataset root: {dataset_root}")
    print(f"Subset mode: {'ON' if USE_SUBSET else 'OFF'}")
    print(f"Train dataset size: {len(train_data)}")
    print(f"Valid dataset size: {len(val_data)}")
    print(f"Checkpoint path: {checkpoint_path}")
    print(f"History path: {history_path}")
    print(f"Num epochs: {NUM_EPOCHS}")
    print(f"Batch size: {BATCH_SIZE}")

    history = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=NUM_EPOCHS,
        checkpoint_path=checkpoint_path,
    )

    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    print("Training complete.")
    print(f"Train loss history: {history['train_loss']}")
    print(f"Val loss history: {history['val_loss']}")
    print(f"Val F1 history: {history['val_f1']}")
    print(f"Best validation loss: {trainer.best_val_loss:.4f}")
    if trainer.best_val_metrics:
        print(f"Best validation F1: {trainer.best_val_metrics['f1']:.4f}")
        print(f"Best epoch: {trainer.best_epoch}")


if __name__ == "__main__":
    main()
