# Data Exploration Notes

Quick notes/snippets for exploring a NIfTI-based MRI dataset before training.
(Kept as markdown rather than a `.ipynb` so it's easy to read in GitHub's file
viewer — copy snippets into a real notebook or a Python shell as needed.)

## Loading and inspecting a volume

```python
import nibabel as nib
import matplotlib.pyplot as plt

img = nib.load("data/Task01_BrainTumour/imagesTr/BRATS_001.nii.gz")
print("Shape:", img.shape)          # (H, W, D, C) for multi-modal MRI
print("Voxel spacing:", img.header.get_zooms())
print("Orientation:", nib.aff2axcodes(img.affine))

data = img.get_fdata()
mid = data.shape[2] // 2
plt.imshow(data[:, :, mid, 0], cmap="gray")  # FLAIR channel, middle axial slice
plt.title("FLAIR — axial mid-slice")
plt.axis("off")
plt.show()
```

## Inspecting label distribution

```python
import numpy as np

label = nib.load("data/Task01_BrainTumour/labelsTr/BRATS_001.nii.gz").get_fdata()
values, counts = np.unique(label, return_counts=True)
for v, c in zip(values, counts):
    print(f"class {int(v)}: {c} voxels ({100 * c / label.size:.3f}%)")
```

Typical BraTS-style labels: `0` = background, `1` = necrotic/non-enhancing tumor
core, `2` = peritumoral edema, `3` (or `4`) = enhancing tumor.

## Converting raw DICOM to NIfTI

```python
from src.utils import dicom_series_to_nifti

dicom_series_to_nifti("raw_dicom/patient_001/", "converted/patient_001.nii.gz")
```

## Checking spacing/orientation consistency across a dataset

Uneven voxel spacing across cases is one of the most common causes of silent
bugs in MRI pipelines — worth checking before training:

```python
import json
from pathlib import Path

data_dir = Path("data/Task01_BrainTumour")
with open(data_dir / "dataset.json") as f:
    meta = json.load(f)

for entry in meta["training"][:10]:
    img = nib.load(data_dir / entry["image"].lstrip("./"))
    print(entry["image"], img.header.get_zooms(), nib.aff2axcodes(img.affine))
```
