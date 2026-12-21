# Vision Scratch Inspection Lab

An experimental computer vision workbench for **industrial surface scratch inspection**. Compare classical image processing, normal-reference modeling and Tiny U-Net segmentation with a Streamlit interface and reproducible command-line experiments.

**Repository:** `vision-scratch-inspection`  
**Technology:** Python 3.11+, OpenCV, Streamlit, classical morphology, normal reference, optional PyTorch Tiny U-Net  
**Visibility:** Public  

[Tiếng Việt — Hướng dẫn đầy đủ](README.vi.md) · [System design](docs/THIET_KE.md) · [Practice guide](docs/THUC_HANH.md) · [Demo results](docs/KET_QUA_DEMO.md)

![Scratch Inspection Lab interface](docs/images/overview.png)

## Features

- Inspect bright and dark scratches using multiscale top-hat/black-hat morphology.
- Learn a position-dependent normal-reference baseline from aligned OK images.
- Train a lightweight U-Net with BCE + Dice loss, validation checkpoint selection and tiled inference.
- Annotate masks, audit dataset manifests and detect group leakage between train, validation and test splits.
- Restrict inspection to an ROI, estimate physical defect dimensions after calibration, and combine scores from aligned illumination views.
- Produce OK / NG / REVIEW decisions, annotated images, masks, CSV predictions and JSON metrics.

## Workflow

```mermaid
flowchart LR
    A[Image and ROI] --> B[Detector]
    B --> C[Score map and mask]
    C --> D[Measure defects]
    D --> E[OK / NG / REVIEW]
    E --> F[Report and evaluate]
```

## Quick start

Use the GitHub **Code** menu to copy the current clone URL, clone the repository, and open its root folder. Follow the environment and project-specific instructions below.

Requires Python 3.11 or later. From a clone of this repository:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open <http://localhost:8501>. The application generates 66 synthetic demo images on its first run. On Linux/macOS, use `.venv/bin/python` in place of the Windows executable path.

For the optional U-Net workflow, install `.[deep,test]` in the same environment. Classical and reference detectors do not require PyTorch.

## Reproducible CLI

From an activated environment:

```bash
python -m scratchlab.cli demo --output data/demo
python -m scratchlab.cli audit --dataset data/demo
python -m scratchlab.cli sweep --dataset data/demo --output artifacts/classical_val
python -m scratchlab.cli evaluate --dataset data/demo --split test --output artifacts/classical_test
```

Select thresholds on validation data and lock the configuration before evaluating on test data. For complete training commands, manifest format and model-loading options, see the [Vietnamese guide](README.vi.md).

## Repository structure

| Path | Purpose |
| --- | --- |
| [app.py](app.py) | Streamlit research interface |
| [scratchlab/](scratchlab/) | Detectors, image processing, datasets, evaluation, reporting and CLI |
| [examples/](examples/) | Sample detector configurations, demo models and reports |
| [docs/](docs/) | Design, exercises and demo results |
| [tests/](tests/) | Automated application and pipeline tests |

## Evaluation and limitations

The included [demo results](docs/KET_QUA_DEMO.md) use synthetic images (36 train, 14 validation and 16 test). They demonstrate software behavior, not production accuracy. Image-level classification and pixel-level segmentation quality are distinct; both must be assessed on representative real data.

The reference method is a local Gaussian baseline, not PatchCore or PaDiM. Tiny U-Net is a small experimental model. This version does not perform automatic image alignment, camera control, depth measurement or PLC integration. Physical measurements assume planar, uniform mm/pixel calibration. Offline pipeline timing does not represent line cycle time.

## Tests

```bash
python -m pytest -q
```

Tests include detector behavior, ROI, mask semantics, data leakage checks, reports and UI workflows. Deep-learning tests require optional PyTorch.

Do not commit production imagery, sensitive configuration, generated datasets or local results.

## Verification checklist

Run the included tests and synthetic CLI demo, then validate on independent real OK/NG images. Track image-level false positives, false negatives and pixel-level overlap separately.

These are recommended verification steps, not a claim that this README update executed builds, tests or device integration. Record the environment, inputs and observed results before relying on the project.

## License and attribution

No root-level license file was found during this review. Do not assume permission to redistribute; retain original credits and check licenses in nested projects, external libraries and assets.
