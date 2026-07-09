"""Metric helpers and a SimpleITK-based DICOM series -> NIfTI converter."""

import SimpleITK as sitk


def dicom_series_to_nifti(dicom_dir: str, output_path: str) -> str:
    """Read a folder of DICOM slices (a single series) with SimpleITK and
    write it out as a single NIfTI (.nii.gz) volume.

    Args:
        dicom_dir: path to a folder containing one DICOM series
        output_path: path to write the resulting .nii.gz file

    Returns:
        The output_path, for convenience.
    """
    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(dicom_dir)
    if not series_ids:
        raise ValueError(f"No DICOM series found in {dicom_dir}")

    file_names = reader.GetGDCMSeriesFileNames(dicom_dir, series_ids[0])
    reader.SetFileNames(file_names)
    image = reader.Execute()

    sitk.WriteImage(image, output_path)
    return output_path


def dice_score(pred, target, epsilon=1e-6):
    """Simple Dice coefficient for binary masks (torch tensors), used for
    quick sanity checks outside of MONAI's DiceMetric during development."""
    pred = pred.float()
    target = target.float()
    intersection = (pred * target).sum()
    return (2.0 * intersection + epsilon) / (pred.sum() + target.sum() + epsilon)
