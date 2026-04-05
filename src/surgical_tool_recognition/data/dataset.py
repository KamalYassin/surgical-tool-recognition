"""Dataset definition for CholecT45 laparoscopic tool recognition."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Literal

import pandas as pd
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor

from surgical_tool_recognition.constants import TOOL_CLASS_NAMES


SplitName = Literal["train", "valid", "test"]


class CholecT45ToolDataset(Dataset[tuple[Tensor, Tensor, Dict[str, Any]]]):
    """PyTorch dataset for multi-label laparoscopic tool recognition on CholecT45.

    Expected directory structure:

    ``root_dir/train/_classes.csv``
    ``root_dir/train/<image files>``
    ``root_dir/valid/_classes.csv``
    ``root_dir/test/_classes.csv``

    The ``_classes.csv`` file must contain a ``filename`` column and one binary
    column per tool class.
    """

    def __init__(
        self,
        root_dir: str | Path,
        split: SplitName,
        transform: Callable[[Image.Image], Tensor] | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform
        self.split_dir = self.root_dir / split
        self.annotations_path = self.split_dir / "_classes.csv"

        if not self.root_dir.exists():
            raise FileNotFoundError(f"Dataset root directory does not exist: {self.root_dir}")
        if not self.split_dir.exists():
            raise FileNotFoundError(f"Split directory does not exist: {self.split_dir}")
        if not self.annotations_path.exists():
            raise FileNotFoundError(f"Annotation file not found: {self.annotations_path}")

        self.annotations = pd.read_csv(self.annotations_path)
        if self.annotations.empty:
            raise ValueError(f"Annotation file is empty: {self.annotations_path}")

        self.label_columns = self._validate_and_get_label_columns(self.annotations)
        self.class_names = list(self.label_columns)

    def __len__(self) -> int:
        return len(self.annotations)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Dict[str, Any]]:
        row = self.annotations.iloc[index]
        filename = str(row["filename"])
        image_path = self.split_dir / filename

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image file listed in annotations was not found: {image_path}"
            )

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image_tensor = self.transform(image) if self.transform is not None else to_tensor(image)

        label_values = row[self.label_columns].to_numpy(dtype="float32", copy=True)
        label_tensor = torch.from_numpy(label_values)

        metadata = {
            "filename": filename,
            "split": self.split,
            "image_path": str(image_path.resolve()),
        }
        return image_tensor, label_tensor, metadata

    @staticmethod
    def _validate_and_get_label_columns(dataframe: pd.DataFrame) -> list[str]:
        """Validate the annotation CSV and return the tool label columns."""

        if "filename" not in dataframe.columns:
            raise ValueError("Annotation CSV must contain a 'filename' column.")

        label_columns = [column for column in dataframe.columns if column != "filename"]
        if not label_columns:
            raise ValueError("Annotation CSV must contain at least one label column besides 'filename'.")

        missing_expected_columns = [column for column in TOOL_CLASS_NAMES if column not in label_columns]
        if missing_expected_columns:
            raise ValueError(
                "Annotation CSV is missing expected tool columns: "
                f"{missing_expected_columns}. Found columns: {label_columns}"
            )

        return label_columns
