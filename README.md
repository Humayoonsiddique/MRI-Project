# MRI Brain Tumor Segmentation with 3D U-Net (MONAI)

A deep learning pipeline for volumetric brain tumor segmentation from multi-modal MRI,
built on [MONAI](https://monai.io/), NiBabel, and SimpleITK. Designed to work with the
[Medical Segmentation Decathlon — Task01 BrainTumour](http://medicaldecathlon.com/)
dataset (4-channel MRI: FLAIR, T1w, T1gd, T2w), but the loader also works with any
NIfTI-based segmentation dataset laid out the same way.

> **Status:** Starter / learning project. The pipeline is fully implemented and
> verified end-to-end on synthetic 3D volumes (see `tests/test_pipeline.py`).
> Metrics below will be filled in once trained on a real dataset — see
> [Training on real data](#training-on-real-data).

## Why this project

Built while working through a focused 4-week MRI/medical-imaging study plan:
MRI physics & anatomy → MONAI/NiBabel/SimpleITK tooling & DICOM/NIfTI handling →
diffusion MRI/DTI concepts → a complete applied deep learning project. This repo is
the week-4 deliverable: a real, working segmentation pipeline rather than a toy script.

## Features

- **Data loading**: NIfTI I/O via MONAI's `LoadImaged` (NiBabel backend), with a
  `SimpleITK`-based DICOM→NIfTI conversion utility for raw clinical data.
- **Preprocessing pipeline**: orientation standardization (RAS), spacing resampling,
  intensity normalization per-channel, foreground cropping, and patch-based random
  crops for training.
- **Augmentation**: random flips, rotations, intensity shifts/scaling — all via MONAI
  dictionary transforms.
- **Model**: 3D U-Net (`monai.networks.nets.UNet`), configurable depth/channels.
- **Training**: Dice + Cross-Entropy loss, AMP mixed precision, sliding-window
  inference for validation, checkpointing on best validation Dice.
- **Evaluation**: per-class Dice score (whole tumor / tumor core / enhancing tumor
  convention from BraTS-style labels).
- **Inference & visualization**: overlay predicted masks on MRI slices, export as PNG.

## Project structure

```
mri-brain-segmentation/
├── src/
│   ├── data.py          # Dataset/dataloader construction
│   ├── transforms.py    # MONAI preprocessing & augmentation pipelines
│   ├── model.py          # 3D U-Net definition
│   ├── train.py          # Training loop
│   ├── inference.py      # Inference + visualization
│   └── utils.py           # Dice metric, DICOM->NIfTI helper, misc
├── tests/
│   └── test_pipeline.py  # End-to-end smoke test on synthetic volumes
├── notebooks/
│   └── 01_data_exploration.md
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Quick start (synthetic data smoke test)

No dataset download required — this verifies the full pipeline (data → transforms →
model → training step → validation → checkpoint) runs correctly on synthetically
generated 3D volumes:

```bash
python -m pytest tests/test_pipeline.py -v
```

## Training on real data

1. Download **Task01_BrainTumour** from the
   [Medical Segmentation Decathlon](http://medicaldecathlon.com/) (~7GB) — or use the
   `IXI` or `BraTS` datasets, adjusting `num_channels`/`num_classes` in
   `src/data.py` accordingly.
2. Unzip into `data/Task01_BrainTumour/` (expects `imagesTr/`, `labelsTr/`, `dataset.json`).
3. Run training:

   ```bash
   python -m src.train --data-dir data/Task01_BrainTumour --epochs 100 --batch-size 2
   ```

4. Run inference on a validation case and save an overlay:

   ```bash
   python -m src.inference --checkpoint checkpoints/best_model.pth --case data/Task01_BrainTumour/imagesTr/BRATS_001.nii.gz
   ```

### Results

*(To be filled in after training on real data — planned once week-4 GPU time is
available. Expect to report per-class Dice for whole tumor / tumor core /
enhancing tumor, following standard BraTS evaluation convention.)*

| Class | Dice Score |
|---|---|
| Whole Tumor | TBD |
| Tumor Core | TBD |
| Enhancing Tumor | TBD |

## Working with raw DICOM

`src/utils.py` includes `dicom_series_to_nifti()`, a SimpleITK-based converter for
turning a folder of DICOM slices into a single NIfTI volume — useful when starting
from a raw clinical/PACS export rather than a pre-packaged research dataset.

## License

MIT — see `LICENSE`.
