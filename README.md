MRI Brain Tumor Segmentation with 3D U-Net (MONAI)

A deep learning pipeline for volumetric brain tumor segmentation from multi-modal MRI, built on MONAI, NiBabel and SimpleITK. It is designed for the Medical Segmentation Decathlon, Task01 BrainTumour dataset (4-channel MRI: FLAIR, T1w, T1gd, T2w), and the loader also works with any NIfTI segmentation dataset with the same layout.

Status: learning project. The full pipeline is implemented and tested end to end on synthetic 3D volumes (see tests/test_pipeline.py). Training on the real dataset is the next step.

Why this project

I built this while studying medical imaging step by step: MRI physics and anatomy, then MONAI, NiBabel and SimpleITK with DICOM and NIfTI data, then diffusion MRI and DTI, and finally a complete applied deep learning project. This repo is that final project: a working segmentation pipeline rather than a small script.

Features
Data loading: NIfTI input through MONAI's LoadImaged (NiBabel backend), plus a SimpleITK utility that converts raw DICOM to NIfTI.
Preprocessing: orientation standardisation (RAS), spacing resampling, per-channel intensity normalisation, foreground cropping and random patch crops for training.
Augmentation: random flips, rotations and intensity shifts and scaling, all with MONAI dictionary transforms.
Model: 3D U-Net (monai.networks.nets.UNet) with configurable depth and channels.
Training: Dice plus cross-entropy loss, AMP mixed precision, sliding-window inference for validation, and checkpointing on the best validation Dice.
Evaluation: per-class Dice score for whole tumor, tumor core and enhancing tumor, following the BraTS label convention.
Inference and visualisation: predicted masks overlaid on MRI slices and saved as PNG.
Project structure
mri-brain-segmentation/
├── src/
│   ├── data.py          # Dataset and dataloader construction
│   ├── transforms.py    # MONAI preprocessing and augmentation pipelines
│   ├── model.py         # 3D U-Net definition
│   ├── train.py         # Training loop
│   ├── inference.py     # Inference and visualisation
│   └── utils.py         # Dice metric, DICOM to NIfTI helper, misc
├── tests/
│   └── test_pipeline.py # End-to-end test on synthetic volumes
├── notebooks/
│   └── 01_data_exploration.md
├── requirements.txt
└── README.md
Setup
bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
Quick start (synthetic data test)

No download needed. This checks that the whole pipeline runs (data, transforms, model, a training step, validation and checkpointing) on synthetic 3D volumes:

bash
python -m pytest tests/test_pipeline.py -v
Training on real data
Download Task01_BrainTumour from the Medical Segmentation Decathlon (about 7 GB), or use the IXI or BraTS datasets and adjust num_channels and num_classes in src/data.py.
Unzip into data/Task01_BrainTumour/ (it expects imagesTr/, labelsTr/ and dataset.json).
Train:
bash
python -m src.train --data-dir data/Task01_BrainTumour --epochs 100 --batch-size 2
Run inference on a validation case and save an overlay:
bash
python -m src.inference --checkpoint checkpoints/best_model.pth --case data/Task01_BrainTumour/imagesTr/BRATS_001.nii.gz
Results

Results on the real dataset will be added after training. They will report per-class Dice for whole tumor, tumor core and enhancing tumor, following the standard BraTS evaluation.

Working with raw DICOM

src/utils.py includes dicom_series_to_nifti(), a SimpleITK converter that turns a folder of DICOM slices into one NIfTI volume. This is useful when starting from a raw clinical or PACS export rather than a ready-made research dataset.

License

MIT, see LICENSE.
