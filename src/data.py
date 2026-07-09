"""
Dataset construction for the Medical Segmentation Decathlon Task01_BrainTumour
layout (imagesTr/, labelsTr/, dataset.json), and a synthetic-data generator used
for pipeline testing without needing a real download.
"""

import json
import os
from pathlib import Path

from monai.data import CacheDataset, DataLoader, Dataset
from monai.data.synthetic import create_test_image_3d

from src.transforms import get_train_transforms, get_val_transforms


def load_decathlon_datalist(data_dir, val_fraction=0.2):
    """Read dataset.json from a Medical Segmentation Decathlon task folder and
    build train/val lists of {"image": path, "label": path} dicts."""
    data_dir = Path(data_dir)
    with open(data_dir / "dataset.json") as f:
        meta = json.load(f)

    datalist = [
        {
            "image": str(data_dir / d["image"].lstrip("./")),
            "label": str(data_dir / d["label"].lstrip("./")),
        }
        for d in meta["training"]
    ]

    n_val = max(1, int(len(datalist) * val_fraction))
    return datalist[n_val:], datalist[:n_val]


def get_dataloaders(data_dir, patch_size=(96, 96, 96), batch_size=2, num_workers=4,
                     cache_rate=1.0):
    """Build train/val DataLoaders from a real Decathlon-format dataset on disk."""
    train_files, val_files = load_decathlon_datalist(data_dir)

    train_ds = CacheDataset(
        data=train_files,
        transform=get_train_transforms(patch_size=patch_size),
        cache_rate=cache_rate,
        num_workers=num_workers,
    )
    val_ds = CacheDataset(
        data=val_files,
        transform=get_val_transforms(),
        cache_rate=cache_rate,
        num_workers=num_workers,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                             num_workers=num_workers)
    return train_loader, val_loader


def make_synthetic_dataset(tmp_dir, n_samples=4, size=(64, 64, 64), num_channels=4,
                            num_classes=3, rad_max=None, rad_min=3):
    """Generate small synthetic 3D volumes + labels on disk in Decathlon-like
    shape, for smoke-testing the pipeline without a real dataset. Returns a
    list of {"image": path, "label": path} dicts."""
    import nibabel as nib
    import numpy as np

    os.makedirs(tmp_dir, exist_ok=True)
    if rad_max is None:
        rad_max = max(4, min(size) // 3)  # keep objects comfortably inside the volume

    datalist = []
    for i in range(n_samples):
        # stack multiple single-channel synthetic images to mimic multi-modal MRI
        channels = []
        label = None
        for _ in range(num_channels):
            img, seg = create_test_image_3d(
                *size, num_objs=3, rad_max=rad_max, rad_min=rad_min,
                num_seg_classes=num_classes - 1,
            )
            channels.append(img)
            label = seg
        image = np.stack(channels, axis=0)  # (C, H, W, D)

        image_path = os.path.join(tmp_dir, f"synthetic_img_{i}.nii.gz")
        label_path = os.path.join(tmp_dir, f"synthetic_lbl_{i}.nii.gz")

        # NIfTI expects channel-last or 3D; save each modality-stacked volume
        nib.save(nib.Nifti1Image(image.transpose(1, 2, 3, 0).astype("float32"), affine=None),
                  image_path)
        nib.save(nib.Nifti1Image(label.astype("uint8"), affine=None), label_path)

        datalist.append({"image": image_path, "label": label_path})
    return datalist
