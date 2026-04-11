"""Streamlit demo app for surgical tool recognition."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from surgical_tool_recognition.constants import TOOL_CLASS_NAMES
from surgical_tool_recognition.data.dataset import CholecT45ToolDataset
from surgical_tool_recognition.data.transforms import get_eval_transforms
from surgical_tool_recognition.evaluation import compute_multilabel_metrics
from surgical_tool_recognition.postprocessing import (
    apply_threshold,
    exponential_moving_average,
    moving_average_smoothing,
)
from surgical_tool_recognition.ui.inference import (
    get_device,
    get_model,
    predict_single_image,
    probabilities_to_labels,
)
from surgical_tool_recognition.ui.visualization import (
    format_metrics_dataframe,
    format_prediction_rows,
    format_probabilities_dataframe,
)


CHECKPOINT_PATH = PROJECT_ROOT / "outputs" / "models" / "baseline_best.pt"
DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "CholecT45"


@st.cache_data(show_spinner=False)
def load_split_annotations(split: str) -> pd.DataFrame:
    """Load split annotations in ascending filename order."""

    annotations_path = DATASET_ROOT / split / "_classes.csv"
    dataframe = pd.read_csv(annotations_path).sort_values("filename").reset_index(drop=True)
    return dataframe


@st.cache_data(show_spinner=False)
def run_split_inference(split: str) -> tuple[list[str], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run model inference on a dataset split and cache probabilities/labels."""

    device = get_device()
    model = get_model(CHECKPOINT_PATH, device)
    annotations = load_split_annotations(split)

    dataset = CholecT45ToolDataset(
        root_dir=DATASET_ROOT,
        split=split,
        transform=get_eval_transforms(),
    )
    dataset.annotations = annotations

    dataloader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0,
    )

    all_probabilities: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    model.eval()
    with torch.no_grad():
        for images, labels, _metadata in dataloader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            probabilities = torch.sigmoid(logits).cpu()
            all_probabilities.append(probabilities)
            all_labels.append(labels.cpu())

    probabilities_tensor = torch.cat(all_probabilities, dim=0)
    labels_tensor = torch.cat(all_labels, dim=0)
    probabilities_df = pd.DataFrame(probabilities_tensor.numpy(), columns=TOOL_CLASS_NAMES)
    labels_df = pd.DataFrame(labels_tensor.numpy().astype(int), columns=TOOL_CLASS_NAMES)
    return TOOL_CLASS_NAMES, annotations, probabilities_df, labels_df


def temporal_demo() -> None:
    """Render the temporal comparison page."""

    st.header("Temporal Consistency Demo")
    st.caption("Compare raw frame-level predictions against moving average and EMA smoothing on the test split.")

    if not CHECKPOINT_PATH.exists():
        st.error(f"Checkpoint not found: {CHECKPOINT_PATH}")
        return

    num_rows = st.slider("Example frames to display", min_value=5, max_value=25, value=10, step=5)
    baseline_threshold = st.slider(
        "Baseline Threshold",
        min_value=0.1,
        max_value=0.9,
        value=0.5,
        step=0.1,
    )
    window_size = st.selectbox(
        "Moving Average Window Size",
        options=[3, 5, 7],
        index=0,
    )
    moving_average_threshold = st.slider(
        "Moving Average Threshold",
        min_value=0.1,
        max_value=0.9,
        value=0.4,
        step=0.1,
    )
    ema_alpha = st.slider(
        "EMA Alpha",
        min_value=0.1,
        max_value=0.9,
        value=0.8,
        step=0.1,
    )
    ema_threshold = st.slider(
        "EMA Threshold",
        min_value=0.1,
        max_value=0.9,
        value=0.5,
        step=0.1,
    )

    try:
        class_names, annotations, probabilities_df, labels_df = run_split_inference("test")
    except Exception as error:  # pragma: no cover - UI safety path
        st.error(f"Could not run test inference: {error}")
        return

    probabilities = probabilities_df.to_numpy()
    labels = labels_df.to_numpy()

    baseline_predictions = apply_threshold(probabilities, threshold=baseline_threshold)
    moving_average_probabilities = moving_average_smoothing(
        probabilities,
        window_size=window_size,
    )
    moving_average_predictions = apply_threshold(
        moving_average_probabilities,
        threshold=moving_average_threshold,
    )
    ema_probabilities = exponential_moving_average(probabilities, alpha=ema_alpha)
    ema_predictions = apply_threshold(ema_probabilities, threshold=ema_threshold)

    baseline_metrics = compute_multilabel_metrics(labels, baseline_predictions)
    moving_average_metrics = compute_multilabel_metrics(labels, moving_average_predictions)
    ema_metrics = compute_multilabel_metrics(labels, ema_predictions)

    metric_columns = st.columns(3)
    metric_sets = [
        ("Baseline", baseline_metrics),
        ("Moving Average", moving_average_metrics),
        ("EMA", ema_metrics),
    ]
    for column, (name, metrics) in zip(metric_columns, metric_sets):
        column.subheader(name)
        column.metric("Precision", f"{metrics['precision']:.4f}")
        column.metric("Recall", f"{metrics['recall']:.4f}")
        column.metric("F1", f"{metrics['f1']:.4f}")

    st.markdown("**Metric Summary**")
    metrics_df = format_metrics_dataframe(
        {
            "Baseline": baseline_metrics,
            "Moving Average": moving_average_metrics,
            "EMA": ema_metrics,
        }
    )
    st.dataframe(metrics_df, use_container_width=True)

    st.markdown("**Frame-Level Prediction Comparison**")
    prediction_rows = format_prediction_rows(
        annotations=annotations,
        baseline_predictions=baseline_predictions,
        ema_predictions=ema_predictions,
        class_names=class_names,
        threshold=baseline_threshold,
        num_rows=num_rows,
    )
    st.dataframe(prediction_rows, use_container_width=True)


def single_frame_demo() -> None:
    """Render the single-image upload page."""

    st.header("Single Frame Tool Recognition")
    st.caption("Upload a laparoscopic frame and inspect per-tool probabilities from the trained baseline model.")

    if not CHECKPOINT_PATH.exists():
        st.error(f"Checkpoint not found: {CHECKPOINT_PATH}")
        return

    threshold = st.slider("Prediction threshold", min_value=0.1, max_value=0.9, value=0.5, step=0.1)
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if uploaded_file is None:
        st.info("Upload a laparoscopic image to run single-frame inference.")
        return

    try:
        image = Image.open(uploaded_file).convert("RGB")
        device = get_device()
        model = get_model(CHECKPOINT_PATH, device)
        probabilities = predict_single_image(image=image, model=model, device=device)
    except Exception as error:  # pragma: no cover - UI safety path
        st.error(f"Inference failed: {error}")
        return

    predicted_labels = probabilities_to_labels(probabilities, threshold=threshold)
    probabilities_df = format_probabilities_dataframe(probabilities, TOOL_CLASS_NAMES, threshold)

    left_column, right_column = st.columns([1, 1])
    left_column.image(image, caption="Uploaded frame", use_container_width=True)
    right_column.dataframe(probabilities_df, use_container_width=True)

    st.markdown("**Predicted Tools**")
    if predicted_labels:
        st.success(", ".join(predicted_labels))
    else:
        st.warning("No tool predicted above threshold.")


def main() -> None:
    """Render the Streamlit application."""

    st.set_page_config(page_title="Surgical Tool Recognition Demo", layout="wide")
    st.title("Surgical Tool Recognition Demo")
    st.write(
        "Frame-level laparoscopic tool recognition with a ResNet-50 baseline and temporal post-processing. "
        "Use the demo pages below to inspect single-image predictions and compare raw versus smoothed sequence metrics."
    )

    page = st.sidebar.radio(
        "Navigate",
        options=["Single Frame Tool Recognition", "Temporal Consistency Demo"],
    )
    st.sidebar.markdown("**Model**")
    st.sidebar.write("ResNet-50 baseline")
    st.sidebar.markdown("**Temporal Methods**")
    st.sidebar.write("Baseline, Moving Average, EMA")

    if page == "Single Frame Tool Recognition":
        single_frame_demo()
    else:
        temporal_demo()


if __name__ == "__main__":
    main()
