"""Reusable inference helpers for the Streamlit UI."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import streamlit as st
import torch
from PIL import Image

from surgical_tool_recognition.constants import NUM_CLASSES, TOOL_CLASS_NAMES
from surgical_tool_recognition.data.transforms import get_eval_transforms
from surgical_tool_recognition.models import build_resnet50_tool_classifier


def get_device() -> torch.device:
    """Return the preferred inference device."""

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource(show_spinner=False)
def get_model(checkpoint_path: str | Path, device: torch.device) -> torch.nn.Module:
    """Load the trained baseline model from disk."""

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = build_resnet50_tool_classifier(
        num_classes=NUM_CLASSES,
        pretrained=False,
        dropout=0.0,
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def preprocess_image(image: Image.Image) -> torch.Tensor:
    """Preprocess a PIL image for model inference."""

    transform = get_eval_transforms()
    return transform(image).unsqueeze(0)


@torch.no_grad()
def predict_single_image(
    image: Image.Image,
    model: torch.nn.Module,
    device: torch.device,
) -> np.ndarray:
    """Run inference on a single PIL image and return probabilities."""

    image_tensor = preprocess_image(image).to(device)
    logits = model(image_tensor)
    probabilities = torch.sigmoid(logits).cpu().numpy()[0]
    return probabilities


def probabilities_to_labels(
    probabilities: Sequence[float],
    threshold: float = 0.5,
    class_names: Sequence[str] = TOOL_CLASS_NAMES,
) -> list[str]:
    """Convert per-class probabilities into predicted label names."""

    return [
        class_name
        for class_name, probability in zip(class_names, probabilities)
        if float(probability) > threshold
    ]
