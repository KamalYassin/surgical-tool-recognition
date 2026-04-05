"""Training loop utilities for multi-label tool recognition."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from surgical_tool_recognition.evaluation import compute_multilabel_metrics


class MultiLabelTrainer:
    """Minimal trainer for multi-label image classification with PyTorch."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        criterion: nn.Module,
        device: torch.device,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.best_val_loss = float("inf")
        self.best_val_metrics: dict[str, float] = {}
        self.best_epoch = 0

    def train_one_epoch(self, dataloader: DataLoader[Any]) -> float:
        """Train the model for one epoch and return the average loss."""

        self.model.train()
        running_loss = 0.0
        num_samples = 0

        for images, labels, _metadata in dataloader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(images)
            loss = self.criterion(logits, labels)
            loss.backward()
            self.optimizer.step()

            batch_size = images.size(0)
            running_loss += loss.item() * batch_size
            num_samples += batch_size

        if num_samples == 0:
            raise ValueError("Training dataloader is empty.")

        return running_loss / num_samples

    @torch.no_grad()
    def validate_one_epoch(self, dataloader: DataLoader[Any]) -> tuple[float, dict[str, float]]:
        """Evaluate the model for one epoch and return loss and macro metrics."""

        self.model.eval()
        running_loss = 0.0
        num_samples = 0
        all_predictions: list[torch.Tensor] = []
        all_labels: list[torch.Tensor] = []

        for images, labels, _metadata in dataloader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            logits = self.model(images)
            loss = self.criterion(logits, labels)
            probabilities = torch.sigmoid(logits)
            predictions = (probabilities > 0.5).int()

            batch_size = images.size(0)
            running_loss += loss.item() * batch_size
            num_samples += batch_size
            all_predictions.append(predictions.cpu())
            all_labels.append(labels.int().cpu())

        if num_samples == 0:
            raise ValueError("Validation dataloader is empty.")

        y_true = torch.cat(all_labels, dim=0).numpy()
        y_pred = torch.cat(all_predictions, dim=0).numpy()
        metrics = compute_multilabel_metrics(y_true=y_true, y_pred=y_pred)

        return running_loss / num_samples, metrics

    def fit(
        self,
        train_loader: DataLoader[Any],
        val_loader: DataLoader[Any],
        num_epochs: int,
        checkpoint_path: str | Path,
    ) -> dict[str, list[float]]:
        """Train for multiple epochs and save the best checkpoint by validation loss."""

        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        history = {
            "train_loss": [],
            "val_loss": [],
            "val_precision": [],
            "val_recall": [],
            "val_f1": [],
        }

        for epoch in range(1, num_epochs + 1):
            train_loss = self.train_one_epoch(train_loader)
            val_loss, val_metrics = self.validate_one_epoch(val_loader)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_precision"].append(val_metrics["precision"])
            history["val_recall"].append(val_metrics["recall"])
            history["val_f1"].append(val_metrics["f1"])

            print(
                f"Epoch {epoch}/{num_epochs} | "
                f"train_loss={train_loss:.4f} | "
                f"val_loss={val_loss:.4f} | "
                f"val_precision={val_metrics['precision']:.4f} | "
                f"val_recall={val_metrics['recall']:.4f} | "
                f"val_f1={val_metrics['f1']:.4f}"
            )

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_val_metrics = dict(val_metrics)
                self.best_epoch = epoch
                checkpoint = {
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "epoch": epoch,
                    "best_val_loss": self.best_val_loss,
                    "best_val_metrics": self.best_val_metrics,
                }
                torch.save(checkpoint, checkpoint_path)

        return history
