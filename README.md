# Surgical Tool Recognition

PyTorch baseline for multi-label laparoscopic surgical tool recognition on the `CholecT45` dataset.

## Project Goal

Given a laparoscopic surgery frame, predict which surgical tools are present in the image.

This is a multi-label image classification task with the following tool classes:

- `bipolar`
- `clipper`
- `grasper`
- `hook`
- `irrigator`
- `scissor`

The current codebase includes:

- dataset loading for `CholecT45`
- image transforms
- a ResNet-50 baseline classifier
- training and validation loops
- macro precision, recall, and F1 metrics

## Repository Structure

```text
configs/
data/
notebooks/
outputs/
scripts/
src/
tests/
```

Core package:

```text
src/surgical_tool_recognition/
```

## Dataset Layout

The project expects the dataset at:

```text
data/raw/CholecT45/
```

With the built-in split folders:

```text
data/raw/CholecT45/
├── train/
├── valid/
└── test/
```

Each split contains image files and a `_classes.csv` file.

## Quick Start

Run the dataset smoke test:

```bash
python3 scripts/debug_dataset.py
```

Run the model smoke test:

```bash
python3 scripts/debug_model.py
```

Run baseline training:

```bash
python3 scripts/train_baseline.py
```

## Training Outputs

The training script saves:

- best checkpoint: `outputs/models/baseline_best.pt`
- training history: `outputs/metrics/baseline_history.json`

## Notes

- Full training mode is the default in `scripts/train_baseline.py`.
- A small subset mode is still available there for quick debugging.
- Temporal smoothing and test-set evaluation are not implemented yet.
