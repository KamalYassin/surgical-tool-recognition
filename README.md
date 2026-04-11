# Surgical Tool Recognition

PyTorch project for **multi-label laparoscopic surgical tool recognition** on the `CholecT45` dataset, with **temporal post-processing** for prediction consistency analysis.

## Overview

The goal is to predict which surgical tools are present in a laparoscopic frame. Each frame can contain more than one tool, so this is a **multi-label image classification** problem.

Tool classes:

- `bipolar`
- `clipper`
- `grasper`
- `hook`
- `irrigator`
- `scissor`

The project includes:

- a pretrained `ResNet-50` baseline model
- frame-level multi-label classification using `BCEWithLogitsLoss`
- macro precision, recall, and F1 evaluation
- temporal smoothing with moving average and exponential moving average (EMA)
- a Streamlit UI for interactive single-frame and temporal comparison demos

## Repository Structure

```text
app.py
README.md
data/
  raw/
    CholecT45/
outputs/
  metrics/
  models/
scripts/
  evaluate_temporal.py
  final_test_evaluation.py
  train_baseline.py
src/
  surgical_tool_recognition/
    __init__.py
    constants.py
    data/
    evaluation/
    models/
    postprocessing/
    training/
    ui/
```

## Dataset Layout

The dataset is expected at:

```text
data/raw/CholecT45/
```

Expected structure:

```text
data/raw/CholecT45/
├── train/
│   ├── _classes.csv
│   └── *.jpg
├── valid/
│   ├── _classes.csv
│   └── *.jpg
└── test/
    ├── _classes.csv
    └── *.jpg
```

Each `_classes.csv` file contains:

- `filename`
- one binary column per tool class

## Environment Setup

Create and activate a Python environment if desired, then install the required packages:

```bash
python3 -m pip install -r requirements.txt
```

## How To Run

All commands below should be run from the repository root:

```bash
cd /Users/kamalyassin/Desktop/surgical-tool-recognition
```

### 1. Train the Baseline Model

```bash
python3 scripts/train_baseline.py
```

This script:

- loads the `train` and `valid` splits
- trains the ResNet-50 baseline
- saves the best checkpoint to `outputs/models/baseline_best.pt`
- saves training history to `outputs/metrics/baseline_history.json`

### 2. Run Temporal Comparison

```bash
python3 scripts/evaluate_temporal.py
```

This script:

- loads the trained checkpoint
- evaluates ordered frame predictions
- compares raw predictions with moving average and EMA smoothing

### 3. Run Final Test Evaluation

```bash
python3 scripts/final_test_evaluation.py
```

This script:

- evaluates the **test split only**
- uses the final selected temporal settings
- writes final metrics to `outputs/metrics/final_test_results.json`

### 4. Launch the Streamlit UI

```bash
python3 -m streamlit run app.py
```

The UI includes:

- **Single Frame Tool Recognition**
  - upload an image
  - view per-tool probabilities
  - inspect predicted tools after thresholding
- **Temporal Consistency Demo**
  - compare baseline, moving average, and EMA predictions
  - interactively adjust smoothing settings on the test sequence

## Main Outputs

Key output files:

- checkpoint: `outputs/models/baseline_best.pt`
- training history: `outputs/metrics/baseline_history.json`
- final test results: `outputs/metrics/final_test_results.json`

## Model and Training Summary

- backbone: `ResNet-50`
- initialization: ImageNet pretrained weights
- task type: multi-label classification
- loss: `BCEWithLogitsLoss`
- optimizer: `Adam`
- output: 6 logits, one per tool class

## Temporal Post-Processing

Temporal consistency is implemented as **post-processing** on frame-level prediction probabilities. The model itself remains frame-based.

Implemented methods:

- moving average smoothing
- exponential moving average (EMA)

These methods are used to study whether smoothing can improve prediction stability and final multi-label performance.

## Notes

- `train_baseline.py` supports full training mode and an optional subset mode for quick debugging.
- The Streamlit UI requires a trained checkpoint to be present at `outputs/models/baseline_best.pt`.
- The dataset and output folders are kept local and are intentionally excluded from Git tracking through `.gitignore`.
